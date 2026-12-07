"""B7: Matched 5-way DRENDS comparison (Static, Phase A, Frozen Phase B, Endo-4DGS, EndoGaussian TMI-2025)
plus EndoGaussian on EndoEgoSim Dev 6 and runtime/VRAM benchmark."""
import argparse
import copy
import json
import random
import runpy
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
for _sp in ("/root/.cache/tmi-endo4/libs", "/root/.cache/tmi-drends"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import cv2
import numpy as np
import torch

import drends_metrology as metro
from drends_mesh_reference import mesh_reference
from drends_physical import EGO, H, OUT as PHYSICAL, RAFT, TEST, W
from dynamic_motion import interpolate_motion
from dynamic_scene_study import Surface, normalize_poses, prepare_window
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, STUDY
from geometry import project
from material_motion import estimate_track_motion
from oracle_propagation_study import load_base
from phase_b.b1_writeback import (
    bilateral_surfel_graph,
    confidence_prior_weights,
    fit_b1,
    map_nodes_to_surfels,
    solve_bilateral_field,
)
from phase_b.b3_proposals import propose_multiframe_ray_triangulation
from phase_b.b5_joint_ba import CLIPS as DEV6, scale_align_rotated_depths, select_and_refine_fit_poses
from splat import seed_surfels

ENDOGAUSSIAN_DIR = Path("/mnt/e/third_party/EndoGaussian")
OUT = Path("runs/phase_b/b7_baselines")


def install_endogaussian_rasterizer_shim():
    """
    Map EndoGaussian's `diff_gaussian_rasterization` import (expecting `(color, radii, depth)`)
    onto the compiled Linux CUDA `diff_gaussian_rasterization_depth` module (returning `(color, radii, depth, alpha)`),
    preserving exact metric depth rendering without modifying the third-party repo.
    """
    import diff_gaussian_rasterization_depth as dgrd

    mod = types.ModuleType("diff_gaussian_rasterization")
    mod.GaussianRasterizationSettings = dgrd.GaussianRasterizationSettings

    class GaussianRasterizer(dgrd.GaussianRasterizer):
        def forward(self, *args, **kwargs):
            color, radii, depth, _weight = super().forward(*args, **kwargs)
            if depth.ndim == 2:
                depth = depth.unsqueeze(0)
            return color, radii, depth

    mod.GaussianRasterizer = GaussianRasterizer
    sys.modules["diff_gaussian_rasterization"] = mod


def run_endogaussian_window(
    rgb, depth, mask, fit, poses, K, scale, test_idx, times, eval_poses, *, seed=14, coarse=9, fine=63, mode="binocular", native_schedule=False
):
    """Run upstream EndoGaussian (TMI 2025) under matched 72-step budget or native cutting.py schedule (1000+3000)."""
    install_endogaussian_rasterizer_shim()
    eg_path = str(ENDOGAUSSIAN_DIR.resolve())
    # Isolate EndoGaussian modules cleanly from Endo-4DGS if present
    for k in list(sys.modules):
        if k in ("arguments", "scene", "gaussian_renderer", "train", "utils") or k.startswith(
            ("arguments.", "scene.", "gaussian_renderer.", "utils.")
        ):
            del sys.modules[k]
    sys.path.insert(0, eg_path)
    try:
        from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
        from gaussian_renderer import render
        from scene import GaussianModel
        from scene.cameras import Camera
        from train import scene_reconstruction
        from utils.graphics_utils import BasicPointCloud
        from utils.timer import Timer

        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        parser = argparse.ArgumentParser()
        groups = [ModelParams(parser), ModelHiddenParams(parser), OptimizationParams(parser), PipelineParams(parser)]
        config = parser.parse_args([])
        cfg_file = "cutting.py" if mode == "binocular" else "cutting_mono.py"
        settings = runpy.run_path(str(ENDOGAUSSIAN_DIR / "arguments/endonerf" / cfg_file))
        for group in groups:
            if type(group).__name__ in settings:
                vars(config).update(settings[type(group).__name__])
        mp, hyper, opt, pipe = [group.extract(config) for group in groups]
        mp.render_process = False
        opt.render_process = False
        if native_schedule:
            coarse = int(opt.coarse_iterations)
            fine = int(opt.iterations)
        else:
            opt.iterations = fine + 1

        height, width = depth.shape[1:]
        times_arr = np.arange(int(max(fit[-1], max(test_idx))) + 1, dtype=np.float64) if times is None else np.asarray(times, dtype=np.float64)
        denom = max(float(times_arr[fit[-1]] - times_arr[fit[0]]), 1e-6)

        def make_cam(index, pose, im, z, tissue):
            w2c = np.linalg.inv(pose.astype(np.float64))
            c = Camera(
                index,
                w2c[:3, :3].T,
                w2c[:3, 3],
                2 * np.arctan(width / (2 * K[0, 0])),
                2 * np.arctan(height / (2 * K[1, 1])),
                torch.from_numpy(im).permute(2, 0, 1).float(),
                torch.from_numpy(z)[None].float(),
                torch.from_numpy(tissue.astype(np.float32))[None],
                None,
                str(index),
                index,
                time=float((times_arr[index] - times_arr[fit[0]]) / denom),
                Znear=0.01,
                Zfar=float(8 * scale),
            )
            proj = c.projection_matrix
            proj[2, 0] = float((2 * K[0, 2] + 1) / width - 1)
            proj[2, 1] = float((2 * K[1, 2] + 1) / height - 1)
            c.full_proj_transform = c.world_view_transform @ proj
            return c

        cameras = [make_cam(int(i), p, im, z, m) for i, p, im, z, m in zip(fit, poses, rgb, depth, mask)]
        masked0 = np.where(mask[:1], depth[:1], 0.0)
        seeds = seed_surfels(rgb[:1], masked0, np.ones_like(masked0), K, poses[:1], 16000)
        xyz = seeds["means"].astype(np.float32)
        color = (1.0 / (1.0 + np.exp(-seeds["color_logits"]))).astype(np.float32)

        model = GaussianModel(mp.sh_degree, hyper)
        model._deformation.deformation_net.grid.set_aabb(xyz.max(0), xyz.min(0))
        model.create_from_pcd(BasicPointCloud(xyz, color, np.zeros_like(xyz)), mp.camera_extent, int(fit[-1]) + 1)
        captured_renders = []

        def render_test_views():
            out_r = []
            bg = torch.zeros(3, device="cuda")
            with torch.no_grad():
                for idx in test_idx:
                    c = make_cam(int(idx), eval_poses[int(idx)], np.zeros_like(rgb[0]), np.zeros_like(depth[0]), np.ones_like(mask[0]))
                    pkg = render(c, model, pipe, bg, stage="fine")
                    z = pkg["depth"].squeeze().detach().cpu().numpy()
                    valid = np.isfinite(z) & (z > 0.03 * scale) & (z < 4.0 * scale)
                    out_r.append(np.where(valid, z, 0.0).astype(np.float32))
            return np.stack(out_r)

        def save_hook(iteration, stg):
            # Capture exact saved checkpoint in train.py BEFORE post-save opacity reset at iter==3000
            if stg == "fine" and int(iteration) == int(fine):
                captured_renders.append(render_test_views())

        scene = SimpleNamespace(
            getTrainCameras=lambda: cameras,
            getTestCameras=lambda: [],
            getVideoCameras=lambda: [],
            mode=mode,
            cameras_extent=mp.camera_extent,
            model_path=str(OUT),
            gaussians=model,
            save=save_hook,
        )
        timer = Timer()
        timer.start()
        for stage, n_iter in (("coarse", coarse), ("fine", fine)):
            save_iters = [fine] if stage == "fine" else []
            scene_reconstruction(mp, opt, hyper, pipe, [], save_iters, [], None, -1, model, scene, stage, None, n_iter, timer)

        renders = captured_renders[-1] if captured_renders else render_test_views()
        n_gauss = int(model._xyz.shape[0])
        elapsed = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        return renders, float(elapsed), float(peak_mb), n_gauss
    finally:
        if eg_path in sys.path:
            sys.path.remove(eg_path)


def eval_drends_5way(*, augment=False):
    """Evaluate Static, Phase A, Frozen Phase B, Endo-4DGS (72-step), EndoGaussian (72-step bino/mono),
    and native-schedule EndoGaussian (1000+3000 steps) on exact matched rays, including signed depth bias."""
    annotations = json.loads(Path("drends_landmarks.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    b6_drends = Path("runs/phase_b/b6_extension/drends")
    prev = json.loads((OUT / "summary.json").read_text()) if (augment and (OUT / "summary.json").exists()) else None

    per_organ = {}
    runtimes = {
        "phase_b_s": prev["drends_5way"]["runtimes"]["phase_b_s"] if prev else [],
        "endogaussian_s": prev["drends_5way"]["runtimes"]["endogaussian_s"] if prev else [],
        "phase_b_vram_mb": prev["drends_5way"]["runtimes"]["phase_b_vram_mb"] if prev else [],
        "endogaussian_vram_mb": prev["drends_5way"]["runtimes"]["endogaussian_vram_mb"] if prev else [],
        "endogaussian_mono_s": [],
        "endogaussian_mono_vram_mb": [],
        "endogaussian_native_s": [],
        "endogaussian_native_vram_mb": [],
        "endogaussian_native_gaussians": [],
    }

    for s_idx, seq in enumerate(metro.SEQUENCES):
        dest = PHYSICAL / seq / "input"
        args = SimpleNamespace(
            start=0, window=26, stride=3, rounds=2, sequence=dest,
            egolite_root=EGO, egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth", raft_checkpoint=RAFT,
        )
        (_, train, _, tests, rgb, K, depth, scale, masks, xy, nodes, fit_tracks, fit_cycles, _, anchors, _, cam_orig, _, _) = prepare_window(args)
        times = np.genfromtxt(Path(metro.ROOT) / seq / "timestamps.csv", delimiter=",", names=True)["left"]
        eval_poses = np.repeat(np.eye(4)[None], len(times), axis=0)

        # 1a. EndoGaussian (TMI 2025, matched 72 steps, binocular)
        eg_npz = OUT / f"{seq}_endogaussian.npz"
        if augment and eg_npz.exists():
            eg_depth = np.load(eg_npz)["depth"]
        else:
            eg_depth, eg_sec, eg_vram, _ = run_endogaussian_window(
                rgb, depth, masks, train, cam_orig, K, scale, tests, times, eval_poses, seed=14, coarse=9, fine=63, mode="binocular"
            )
            np.savez_compressed(eg_npz, depth=eg_depth, test=tests)
            runtimes["endogaussian_s"].append(eg_sec)
            runtimes["endogaussian_vram_mb"].append(eg_vram)

        # 1b. EndoGaussian (matched 72 steps, monocular Pearson loss)
        eg_mono_npz = OUT / f"{seq}_endogaussian_mono.npz"
        eg_mono_depth, egm_sec, egm_vram, _ = run_endogaussian_window(
            rgb, depth, masks, train, cam_orig, K, scale, tests, times, eval_poses, seed=14, coarse=9, fine=63, mode="monocular"
        )
        np.savez_compressed(eg_mono_npz, depth=eg_mono_depth, test=tests)
        runtimes["endogaussian_mono_s"].append(egm_sec)
        runtimes["endogaussian_mono_vram_mb"].append(egm_vram)

        # 1c. EndoGaussian under authors' native cutting.py schedule (1000 coarse + 3000 fine iterations)
        eg_nat_npz = OUT / f"{seq}_endogaussian_native.npz"
        eg_nat_depth, egn_sec, egn_vram, egn_n = run_endogaussian_window(
            rgb, depth, masks, train, cam_orig, K, scale, tests, times, eval_poses, seed=14, mode="binocular", native_schedule=True
        )
        np.savez_compressed(eg_nat_npz, depth=eg_nat_depth, test=tests, runtime_s=egn_sec, vram_mb=egn_vram, n_gaussians=egn_n)
        runtimes["endogaussian_native_s"].append(egn_sec)
        runtimes["endogaussian_native_vram_mb"].append(egn_vram)
        runtimes["endogaussian_native_gaussians"].append(egn_n)

        # 2. Time Frozen Phase B on the same organ (if not reusing cached timing)
        if not prev:
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            motion_orig, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_orig, anchors, scale)
            cam_b5, b5_diag = select_and_refine_fit_poses(nodes, fit_tracks, fit_cycles, anchors, motion_orig, cam_orig, K, scale)
            motion_b5, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_b5, anchors, scale)
            depths_b5 = scale_align_rotated_depths(depth, cam_b5, K) if b5_diag["mode"] == "pure_rotation" else depth.copy()
            surf_b5 = Surface(rgb, depths_b5, masks, K, cam_b5, nodes, motion_b5, scale, 16000, reference_seed=True)
            fixed_b5 = dict(rgb=rgb, depths=depths_b5, masks=masks, poses=cam_b5, anchor=anchors, steps=36, seed=15, freeze_field=True)
            surf_b5.fit(rgb, depths_b5, masks, cam_b5, anchors, 36, 14, freeze_field=True)
            means_b5 = surf_b5.model.params["means"].detach().cpu().numpy()
            quats_b5 = surf_b5.model.params["quats"].detach().cpu().numpy()
            uv_b5, _ = project(means_b5, K, cam_b5[0])
            L_b5, edges_b5, ew_b5 = bilateral_surfel_graph(means_b5, quats_b5, depth[0], np.rint(uv_b5).astype(int).clip([0, 0], [W - 1, H - 1]), scale)
            if b5_diag["mode"] == "joint_ba_6dof":
                d_b3, p_b3, _, _ = propose_multiframe_ray_triangulation(nodes, xy, fit_tracks, fit_cycles, cam_b5, motion_b5, anchors, K, scale)
                s_b3 = np.flatnonzero(p_b3)
            else:
                d_b3, s_b3 = np.zeros_like(nodes), np.array([], dtype=int)
            if len(s_b3):
                c_ids, c_sh = map_nodes_to_surfels(surf_b5, s_b3, d_b3, nodes)
                df_b5, cf_b5 = solve_bilateral_field(L_b5, c_ids, c_sh, lam_anchor=0.50)
                act_b5 = np.flatnonzero(cf_b5 >= 0.05)
                kw_b5 = confidence_prior_weights(surf_b5, act_b5, cf_b5[act_b5], cam_b5, motion_b5, K, (H, W))
                _ = fit_b1(surf_b5, fixed_b5, df_b5, cf_b5, edges_b5, ew_b5, prior_keep_w=kw_b5)
            else:
                _ = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)
            pb_sec = time.perf_counter() - t0
            pb_vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            runtimes["phase_b_s"].append(pb_sec)
            runtimes["phase_b_vram_mb"].append(pb_vram)

        # 3. Load exact archived Phase A, Frozen Phase B, and Endo-4DGS predictions + ToF refs
        K_ref, refs = metro.project_reference(seq)
        _, mesh_refs = mesh_reference(seq, (0, *TEST))
        with np.load(b6_drends / seq / "predictions.npz") as pb_npz:
            prior = pb_npz["first_prior"]
            z_phase_a = pb_npz["phase_a"]
            z_phase_b = pb_npz["phase_b"]
        with np.load(PHYSICAL / seq / "endo4.npz") as e4_npz:
            z_endo4 = e4_npz["depth"]

        ann = annotations[seq]
        cal = metro.region(ann["0"]["polygon"]) & (refs[0] > 0) & (prior > 0) & np.isfinite(prior)
        gauge = float(np.median(refs[0][cal] / prior[cal]))
        core5 = ("static", "phase_a", "phase_b", "endo4", "endogaussian")
        preds = {
            "static": np.broadcast_to(prior * gauge, z_phase_a.shape),
            "phase_a": z_phase_a * gauge,
            "phase_b": z_phase_b * gauge,
            "endo4": z_endo4 * gauge,
            "endogaussian": eg_depth * gauge,
            "endogaussian_mono": eg_mono_depth * gauge,
            "endogaussian_native": eg_nat_depth * gauge,
        }

        arm_names = list(preds.keys())
        res_5way = {a: {"abs": 0.0, "signed": 0.0, "n": 0} for a in arm_names}
        res_own = {a: {"abs": 0.0, "signed": 0.0, "n": 0, "w2": 0, "lab": 0, "chords": []} for a in arm_names}
        patch_rows = []

        for i, t in enumerate(TEST):
            roi = metro.region(ann[str(t)]["polygon"])
            ref = refs[i + 1]
            mref = mesh_refs[i + 1]
            valid = roi & (ref > 0)
            masks_t = {a: valid & np.isfinite(preds[a][i]) & (preds[a][i] > 0) for a in arm_names}
            common5 = np.logical_and.reduce([masks_t[a] for a in core5])
            p_mae = {}
            for a in arm_names:
                signed_diff = preds[a][i] - ref
                err = np.abs(signed_diff)
                c_mask = common5 & masks_t[a]
                res_5way[a]["abs"] += float(err[c_mask].sum())
                res_5way[a]["signed"] += float(signed_diff[c_mask].sum())
                res_5way[a]["n"] += int(c_mask.sum())
                res_own[a]["abs"] += float(err[masks_t[a]].sum())
                res_own[a]["signed"] += float(signed_diff[masks_t[a]].sum())
                res_own[a]["n"] += int(masks_t[a].sum())
                res_own[a]["w2"] += int((masks_t[a] & (err <= 2.0)).sum())
                res_own[a]["lab"] += int(valid.sum())
                p_mae[a] = float(err[c_mask].mean()) if c_mask.any() else np.nan
            patch_rows.append(dict(frame=int(t), labeled=int(valid.sum()), common5=int(common5.sum()), mae5=p_mae))

            # Triangle-interpolated chord sizing on each arm's own valid support intersected with mref
            pts = ann[str(t)]["chord"]
            m_valid = roi & (mref > 0)
            ref_ab = [metro.endpoint(pt, mref, m_valid, K_ref) for pt in pts]
            if ref_ab[0] is not None and ref_ab[1] is not None:
                L_ref = float(np.linalg.norm(ref_ab[0] - ref_ab[1]))
                for a in arm_names:
                    m_a = roi & np.isfinite(preds[a][i]) & (preds[a][i] > 0)
                    ab = [metro.endpoint(pt, preds[a][i], m_a, K_ref) for pt in pts]
                    if ab[0] is not None and ab[1] is not None:
                        res_own[a]["chords"].append(abs(float(np.linalg.norm(ab[0] - ab[1])) - L_ref))

        per_organ[seq] = {
            "common5_rays": res_5way["static"]["n"],
            "labeled_rays": res_own["static"]["lab"],
            "patches": patch_rows,
            "arms": {
                a: {
                    "mae5_mm": res_5way[a]["abs"] / max(res_5way[a]["n"], 1),
                    "signed_bias5_mm": res_5way[a]["signed"] / max(res_5way[a]["n"], 1),
                    "common5_valid_rays": res_5way[a]["n"],
                    "mae_own_mm": res_own[a]["abs"] / max(res_own[a]["n"], 1),
                    "signed_bias_own_mm": res_own[a]["signed"] / max(res_own[a]["n"], 1),
                    "coverage_pct": 100.0 * res_own[a]["n"] / max(res_own[a]["lab"], 1),
                    "correct2_pct": 100.0 * res_own[a]["w2"] / max(res_own[a]["lab"], 1),
                    "tri_chord_errs": res_own[a]["chords"],
                }
                for a in arm_names
            },
        }
        print(
            f"[DRENDS] {seq} (5-way={res_5way['static']['n']}/{res_own['static']['lab']}): "
            + " | ".join(
                f"{a}={per_organ[seq]['arms'][a]['mae5_mm']:.2f}mm (bias={per_organ[seq]['arms'][a]['signed_bias5_mm']:+.2f}, cov={per_organ[seq]['arms'][a]['coverage_pct']:.1f}%, 2mm={per_organ[seq]['arms'][a]['correct2_pct']:.1f}%)"
                for a in arm_names
            )
            + f" [native {egn_sec:.1f}s, {egn_n} pts]",
            flush=True,
        )

    pooled = {}
    for a in ("static", "phase_a", "phase_b", "endo4", "endogaussian", "endogaussian_mono", "endogaussian_native"):
        all_ch = sum((per_organ[s]["arms"][a]["tri_chord_errs"] for s in metro.SEQUENCES), [])
        pooled[a] = {
            "mean_mae5_mm": float(np.mean([per_organ[s]["arms"][a]["mae5_mm"] for s in metro.SEQUENCES])),
            "mean_signed_bias5_mm": float(np.mean([per_organ[s]["arms"][a]["signed_bias5_mm"] for s in metro.SEQUENCES])),
            "mean_mae_own_mm": float(np.mean([per_organ[s]["arms"][a]["mae_own_mm"] for s in metro.SEQUENCES])),
            "mean_coverage_pct": float(np.mean([per_organ[s]["arms"][a]["coverage_pct"] for s in metro.SEQUENCES])),
            "mean_correct2_pct": float(np.mean([per_organ[s]["arms"][a]["correct2_pct"] for s in metro.SEQUENCES])),
            "tri_chord_mae_mm": float(np.mean(all_ch)) if all_ch else None,
            "tri_chords": len(all_ch),
        }
    print("\n=== DRENDS POOLED (4 ORGANS) ===", flush=True)
    for a, d in pooled.items():
        print(
            f"  {a:<20} 5-way={d['mean_mae5_mm']:.3f}mm (bias={d['mean_signed_bias5_mm']:+.2f}mm) | own={d['mean_mae_own_mm']:.3f}mm | "
            f"cov={d['mean_coverage_pct']:.1f}% | 2mm={d['mean_correct2_pct']:.1f}% | tri-chord({d['tri_chords']})={d['tri_chord_mae_mm']:.3f}mm",
            flush=True,
        )
    print(
        f"Runtime/VRAM: Phase B {np.mean(runtimes['phase_b_s']):.2f}s ({np.mean(runtimes['phase_b_vram_mb']):.0f} MB) | "
        f"EG-72 {np.mean(runtimes['endogaussian_s']):.2f}s ({np.mean(runtimes['endogaussian_vram_mb']):.0f} MB) | "
        f"EG-Native(1k+3k) {np.mean(runtimes['endogaussian_native_s']):.2f}s ({np.mean(runtimes['endogaussian_native_vram_mb']):.0f} MB)",
        flush=True,
    )
    return dict(per_organ=per_organ, pooled=pooled, runtimes=runtimes)


def eval_dev6_endogaussian():
    """Run EndoGaussian (TMI 2025, matched 72 steps) on EndoEgoSim Dev 6 on identical rays."""
    b5_sum = json.loads(Path("runs/phase_b/b5_joint_ba/summary.json").read_text())["clips"]
    rows = {}
    for seq in DEV6:
        prior, ref = STUDY / seq, ARCHIVE / seq
        rep = json.loads((prior / "summary.json").read_text())
        fit, tests, units = np.array(rep["fit"]), np.array(rep["test"]), float(rep["scale_mm"])
        base, fixed, _, _, _, _, _, _, _, _ = load_base(seq)
        rgb, depth, mask, cam_orig = fixed["rgb"], fixed["depths"], fixed["masks"], fixed["poses"]
        K, scale = base.model.K[0].cpu().numpy(), float(base.model.depth_scale)
        truth = np.load(CANDIDATES / seq / "depths.npz")["reference"]
        actual = normalize_poses(np.loadtxt(ref / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])
        actual[:, :3, 3] /= units

        eg_z, eg_sec, eg_vram, _ = run_endogaussian_window(
            rgb, depth, mask, fit, cam_orig, K, scale, tests, None, actual, seed=14, coarse=9, fine=63, mode="binocular"
        )
        eg_mm = eg_z * units
        ok = (truth > 0) & (eg_mm > 0)
        mae = float(np.abs(eg_mm - truth)[ok].mean())
        cov = float(100.0 * ok.sum() / (truth > 0).sum())
        c2 = float(100.0 * ((truth > 0) & (eg_mm > 0) & (np.abs(eg_mm - truth) <= 2.0)).sum() / (truth > 0).sum())
        pb_mae = b5_sum[seq]["surface_mae_mm"]["b5_b3_b1_full"]
        pa_mae = b5_sum[seq]["surface_mae_mm"]["phase_a_zero"]
        rows[seq] = dict(
            endogaussian_mae_mm=mae,
            phase_a_mae_mm=pa_mae,
            phase_b_mae_mm=pb_mae,
            phase_b_gain_vs_eg_mm=mae - pb_mae,
            cov_pct=cov,
            correct2_pct=c2,
            runtime_s=eg_sec,
            vram_mb=eg_vram,
        )
        print(
            f"[Dev6 EndoGaussian] {seq}: EndoGauss={mae:.3f}mm (cov={cov:.1f}%, 2mm={c2:.1f}%) | "
            f"PhaseA={pa_mae:.3f}mm | PhaseB={pb_mae:.3f}mm (B vs EG={mae - pb_mae:+.3f}mm) [{eg_sec:.2f}s]",
            flush=True,
        )
    eg_vals = [rows[s]["endogaussian_mae_mm"] for s in DEV6]
    pb_vals = [rows[s]["phase_b_mae_mm"] for s in DEV6]
    pa_vals = [rows[s]["phase_a_mae_mm"] for s in DEV6]
    diffs = [rows[s]["phase_b_gain_vs_eg_mm"] for s in DEV6]
    pooled = dict(
        mean_endogaussian_mm=float(np.mean(eg_vals)),
        mean_phase_a_mm=float(np.mean(pa_vals)),
        mean_phase_b_mm=float(np.mean(pb_vals)),
        median_phase_b_vs_eg_mm=float(np.median(diffs)),
        mean_phase_b_vs_eg_mm=float(np.mean(diffs)),
        phase_b_wins=int(sum(d > 0 for d in diffs)),
    )
    print(
        f"==> [Dev6 vs EndoGaussian] mean EG={pooled['mean_endogaussian_mm']:.3f}, "
        f"PhaseA={pooled['mean_phase_a_mm']:.3f}, PhaseB={pooled['mean_phase_b_mm']:.3f}mm | "
        f"PhaseB vs EG med={pooled['median_phase_b_vs_eg_mm']:+.3f}mm (wins {pooled['phase_b_wins']}/6)",
        flush=True,
    )
    return dict(clips=rows, pooled=pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augment", action="store_true", help="Reuse cached 72-step Dev6/DRENDS runs while adding mono, native (1000+3000), and signed bias")
    cli = ap.parse_args()
    cv2.setNumThreads(2)
    prev = json.loads((OUT / "summary.json").read_text()) if (cli.augment and (OUT / "summary.json").exists()) else None
    drends_res = eval_drends_5way(augment=cli.augment)
    dev6_res = prev["dev6_endogaussian"] if prev else eval_dev6_endogaussian()
    out = dict(drends_5way=drends_res, dev6_endogaussian=dev6_res)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nSaved runs/phase_b/b7_baselines/summary.json", flush=True)


if __name__ == "__main__":
    main()
