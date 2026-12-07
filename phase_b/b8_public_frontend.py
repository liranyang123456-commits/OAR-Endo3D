"""B8: Public Frontend Independence Validation on DRENDS Ex Vivo Organs (ZERO EgoLite!).
Evaluates two completely independent published monocular frontends:
  (1) Endo3R (MICCAI 2025) -- joint poses + dense depth maps directly from calibrated RGB
  (2) Depth-Anything-V2 ViT-L (NeurIPS 2024) -- monocular depth maps + unsupervised RAFT/PnP poses
Under each public frontend, compares:
  - Static frame-0 prior
  - Phase A (72-step dynamic 2DGS)
  - Frozen Phase B (B5+B3+B1, 72 steps, ZERO hyperparameter retuning!)
on identical DRENDS independent ToF rays, 2-mm accuracy, and 10-span triangle chord MAE.
"""
import copy
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import torch

import drends_metrology as metro
from drends_mesh_reference import mesh_reference
from drends_physical import H, OUT as PHYSICAL, RAFT, TEST, W
from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, image, normalize_poses, split_frames
from geometry import backproject, project
from material_motion import estimate_track_motion
from phase_b.b1_writeback import (
    bilateral_surfel_graph,
    confidence_prior_weights,
    fit_b1,
    map_nodes_to_surfels,
    solve_bilateral_field,
)
from phase_b.b3_proposals import propose_multiframe_ray_triangulation
from phase_b.b5_joint_ba import scale_align_rotated_depths, select_and_refine_fit_poses

OUT = Path("runs/phase_b/b8_public_frontend")
ENDO3R_ROOT = Path(".local/vendor/endo3r")
ENDO3R_CKPT = Path("/mnt/e/SOTA_Methods/Endo3R/checkpoints/endo3r.pth")
DAV2_ROOT = Path("/mnt/e/SOTA_Methods/Depth-Anything-V2")
DAV2_CKPT = DAV2_ROOT / "checkpoints/depth_anything_v2_vitl.pth"


def predict_endo3r_calibrated(rgb_u8, K_cal):
    """Run official Endo3R (MICCAI 2025) and solve PnP using the calibrated endoscope intrinsics K_cal."""
    root = ENDO3R_ROOT.resolve()
    ckpt = ENDO3R_CKPT.resolve()
    companion = ckpt.parent / "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
    sys.path.insert(0, str(root))
    prev = os.getcwd()
    try:
        os.chdir(ckpt.parent.parent)
        from dust3r import model as endo

        with torch.serialization.safe_globals([Namespace]):
            model = endo.Endo3R(dus3r_name=str(companion), use_feat=False)
            bundle = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(bundle["model"], strict=False)
        del bundle
        model = model.eval().cuda()

        h, w = rgb_u8.shape[1:3]
        pad_h, pad_w = (-h) % 16, (-w) % 16
        images = np.pad(rgb_u8, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        tensor = torch.from_numpy(images).cuda()
        batch = [{"img": im.permute(2, 0, 1)[None].float() / 127.5 - 1.0, "origin_img": im[None]} for im in tensor]

        class InferenceMemory(endo.SpatialTempralMemory):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.sf_model.cuda().eval()

        with torch.no_grad(), patch.object(endo, "SpatialTempralMemory", InferenceMemory):
            predicted, _ = model(batch, eval=True, uncertainty_check=True)

        yy, xx = np.indices((h, w), dtype=np.float32)
        pixels = np.stack([xx, yy], -1)
        poses, depths = [], []
        cv2.setRNGSeed(26)
        for i, (im, pred) in enumerate(zip(rgb_u8, predicted)):
            key = "pts3d" if i == 0 else "pts3d_in_other_view"
            pts = pred[key][0, :h, :w].float().cpu().numpy()
            conf = pred["conf"][0, :h, :w].float().cpu().numpy()
            valid = np.isfinite(pts).all(-1) & np.isfinite(conf) & (im.max(-1) > 10) & (im.max(-1) < 254)
            valid &= conf >= np.quantile(conf[valid], 0.25)
            idx = np.flatnonzero(valid)[::4]
            xyz = np.ascontiguousarray(pts.reshape(-1, 3)[idx])
            uv = np.ascontiguousarray(pixels.reshape(-1, 2)[idx])
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                xyz, uv, K_cal.astype(np.float64), None, flags=cv2.SOLVEPNP_EPNP, iterationsCount=300, reprojectionError=3.0
            )
            if not ok or inliers is None or len(inliers) < 12:
                w2c = np.eye(4, dtype=np.float64)
            else:
                used = inliers.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(xyz[used], uv[used], K_cal.astype(np.float64), None, rvec, tvec)
                w2c = np.eye(4, dtype=np.float64)
                w2c[:3, :3], w2c[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            z = pts @ w2c[2, :3] + w2c[2, 3]
            poses.append(np.linalg.inv(w2c))
            depths.append(np.maximum(z, 0.0))
        del model
        torch.cuda.empty_cache()
        poses = normalize_poses(np.stack(poses).astype(np.float32), 0)
        return poses, np.stack(depths).astype(np.float32)
    finally:
        os.chdir(prev)
        if str(root) in sys.path:
            sys.path.remove(str(root))


def predict_dav2_depths(rgb_u8):
    """Run Depth-Anything-V2 ViT-L (NeurIPS 2024) on RGB frames; convert disparity to positive relative depth."""
    sys.path.insert(0, str(DAV2_ROOT.resolve()))
    try:
        from depth_anything_v2.dpt import DepthAnythingV2

        model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
        model.load_state_dict(torch.load(DAV2_CKPT, map_location="cpu", weights_only=True))
        model = model.cuda().eval()
        disps = []
        for im in rgb_u8:
            bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            d = model.infer_image(bgr, input_size=518).astype(np.float32)
            disps.append(np.maximum(d, 0.0))
        del model
        torch.cuda.empty_cache()
        disps = np.stack(disps)
        d0_med = float(np.median(disps[0][disps[0] > 0]))
        # Bounded inverse-disparity conversion preserving relative depth geometry without division blowup
        depths = 1.0 / (disps / max(d0_med, 1e-6) + 0.15)
        return depths.astype(np.float32)
    finally:
        if str(DAV2_ROOT.resolve()) in sys.path:
            sys.path.remove(str(DAV2_ROOT.resolve()))


def estimate_unsupervised_pnp_poses(nodes, fit_tracks, fit_cycles, K):
    """Estimate initial 6-DoF fit poses via RANSAC-PnP purely from frame-0 depth + RAFT tracks (zero EgoLite)."""
    poses = [np.eye(4, dtype=np.float32)]
    for i in range(1, len(fit_tracks)):
        obs = fit_tracks[i]
        fb = fit_cycles[i]
        ok = np.isfinite(obs).all(-1) & (fb < 2.0)
        if ok.sum() < 12:
            poses.append(np.eye(4, dtype=np.float32))
            continue
        ok_pnp, rvec, tvec, inl = cv2.solvePnPRansac(
            nodes[ok].astype(np.float64),
            obs[ok].astype(np.float64),
            K.astype(np.float64),
            None,
            flags=cv2.SOLVEPNP_EPNP,
            iterationsCount=300,
            reprojectionError=3.0,
        )
        if not ok_pnp or inl is None or len(inl) < 10:
            poses.append(np.eye(4, dtype=np.float32))
        else:
            u = inl.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(nodes[ok][u].astype(np.float64), obs[ok][u].astype(np.float64), K.astype(np.float64), None, rvec, tvec)
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3], w2c[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            poses.append(np.linalg.inv(w2c).astype(np.float32))
    return np.stack(poses)


def sample_nodes_unsupervised(rgb, depth0, mask0, K):
    """Grid-sample well-textured valid tissue nodes purely from frame 0 without EgoLite."""
    gx = np.linspace(12, W - 13, 44)
    gy = np.linspace(12, H - 13, 36)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)
    ix = np.rint(pts[:, 0]).astype(int)
    iy = np.rint(pts[:, 1]).astype(int)
    ok = mask0[iy, ix] & (depth0[iy, ix] > 0) & np.isfinite(depth0[iy, ix])
    xy = pts[ok]
    z = depth0[iy[ok], ix[ok]]
    nodes = np.stack([(xy[:, 0] - K[0, 2]) / K[0, 0] * z, (xy[:, 1] - K[1, 2]) / K[1, 1] * z, z], axis=-1).astype(np.float32)
    return xy, nodes


def run_frontend_on_drends(frontend_name: str):
    """Run Static, Phase A, and Frozen Phase B (B5+B3+B1) on DRENDS 4 organs using a published public frontend."""
    annotations = json.loads(Path("drends_landmarks.json").read_text())
    fe_dir = OUT / frontend_name
    fe_dir.mkdir(parents=True, exist_ok=True)
    per_organ = {}

    for seq in metro.SEQUENCES:
        dest = PHYSICAL / seq / "input"
        paths = sorted((dest / "color").glob("*.png"))
        intr = json.loads((dest / "intrinsics.json").read_text())
        K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=np.float32)
        fit, _, tests = split_frames(Namespace(start=0, window=26, stride=3, rounds=2), paths)
        rgb_u8 = np.stack([image(paths[i], (H, W)) for i in fit])
        rgb = rgb_u8.astype(np.float32) / 255.0
        masks = (rgb.max(-1) > 0.039) & (rgb.max(-1) < 0.996)

        if frontend_name == "endo3r":
            cam_orig, raw_depth = predict_endo3r_calibrated(rgb_u8, K)
        elif frontend_name == "depth_anything_v2":
            raw_depth = predict_dav2_depths(rgb_u8)
            cam_orig = None
        else:
            raise ValueError(frontend_name)

        scale = float(np.median(raw_depth[raw_depth > 0]))
        depth = np.where((raw_depth > 0.1 * scale) & (raw_depth < 4.0 * scale), raw_depth, 0.0).astype(np.float32)
        xy, nodes = sample_nodes_unsupervised(rgb, depth[0], masks[0], K)
        fit_tracks, fit_cycles = reference_tracks(rgb, xy, RAFT)

        # Unsupervised static-anchor reliability from bidirectional RAFT cycle consistency (ZERO EgoLite!)
        med_fb = np.nanmedian(fit_cycles[1:], axis=0)
        anchors = np.where(np.isfinite(med_fb), np.exp(-((med_fb / 1.5) ** 2)), 0.0).clip(0.05, 1.0).astype(np.float32)

        if cam_orig is None:
            cam_orig = estimate_unsupervised_pnp_poses(nodes, fit_tracks, fit_cycles, K)

        times = np.genfromtxt(Path(metro.ROOT) / seq / "timestamps.csv", delimiter=",", names=True)["left"]
        times = times - times[0]

        # Phase A baseline (72 steps, original public-frontend poses)
        motion_orig, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_orig, anchors, scale)
        _, testfield_orig = interpolate_motion(times[fit], times[tests], cam_orig, motion_orig)
        surf_a = Surface(rgb, depth, masks, K, cam_orig, nodes, motion_orig, scale, 16000, reference_seed=True)
        fixed_a = dict(rgb=rgb, depths=depth, masks=masks, poses=cam_orig, anchor=anchors, steps=36, seed=15, freeze_field=True)
        surf_a.fit(rgb, depth, masks, cam_orig, anchors, 36, 14, freeze_field=True)
        means_a = surf_a.model.params["means"].detach().cpu().numpy()
        quats_a = surf_a.model.params["quats"].detach().cpu().numpy()
        uv_a, _ = project(means_a, K, cam_orig[0])
        _, edges_a, ew_a = bilateral_surfel_graph(means_a, quats_a, depth[0], np.rint(uv_a).astype(int).clip([0, 0], [W - 1, H - 1]), scale)
        m_phase_a = fit_b1(surf_a, fixed_a, np.zeros_like(means_a), np.zeros(len(means_a), np.float32), edges_a, ew_a)

        # Frozen Phase B (B5+B3+B1, ZERO retuning!)
        cam_b5, b5_diag = select_and_refine_fit_poses(nodes, fit_tracks, fit_cycles, anchors, motion_orig, cam_orig, K, scale)
        if b5_diag["poses_changed"]:
            motion_b5, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_b5, anchors, scale)
            _, testfield_b5 = interpolate_motion(times[fit], times[tests], cam_b5, motion_b5)
            depths_b5 = scale_align_rotated_depths(depth, cam_b5, K) if b5_diag["mode"] == "pure_rotation" else depth.copy()
            surf_b5 = Surface(rgb, depths_b5, masks, K, cam_b5, nodes, motion_b5, scale, 16000, reference_seed=True)
            fixed_b5 = dict(rgb=rgb, depths=depths_b5, masks=masks, poses=cam_b5, anchor=anchors, steps=36, seed=15, freeze_field=True)
            surf_b5.fit(rgb, depths_b5, masks, cam_b5, anchors, 36, 14, freeze_field=True)
        else:
            motion_b5, testfield_b5, surf_b5, fixed_b5 = motion_orig, testfield_orig, copy.deepcopy(surf_a), fixed_a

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
            m_phase_b = fit_b1(surf_b5, fixed_b5, df_b5, cf_b5, edges_b5, ew_b5, prior_keep_w=kw_b5)
        else:
            m_phase_b = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)

        rec_a = np.stack([m_phase_a.capture(np.eye(4), d)[1] for d in testfield_orig])
        rec_b = np.stack([m_phase_b.capture(np.eye(4), d)[1] for d in testfield_b5])
        seq_out = fe_dir / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            seq_out / "predictions.npz",
            first_prior=depth[0],
            K=K,
            train=fit,
            test=tests,
            rgb=rec_a,
            unchecked=rec_a,
            verified=rec_b,
        )
        (seq_out / "gate.json").write_text(json.dumps({"b5_mode": b5_diag["mode"], "b3_proposed": int(len(s_b3))}))

        # Score via exact official drends_metrology.score()
        orig_out = metro.OUT
        metro.OUT = fe_dir
        try:
            sc_raw = metro.score(seq, annotations[seq])
            sc_mesh = metro.score(seq, annotations[seq], reference=mesh_reference)
        finally:
            metro.OUT = orig_out

        m = sc_raw["metrics"]
        ms = sc_mesh["metrics"]
        per_organ[seq] = dict(
            mode=b5_diag["mode"],
            ratio_6dof_over_rot=float(b5_diag["ratio_6dof_over_rot"]),
            b3_proposed=int(len(s_b3)),
            static=m["static"],
            phase_a=m["rgb"],
            phase_b=m["verified"],
            tri_chord_static=ms["static"]["chord_mae_mm"],
            tri_chord_phase_a=ms["rgb"]["chord_mae_mm"],
            tri_chord_phase_b=ms["verified"]["chord_mae_mm"],
            tri_chords=ms["verified"]["chords"],
        )
        print(
            f"[{frontend_name}] {seq:<20} [{b5_diag['mode']:<13} B3={len(s_b3):>3}] "
            f"ToF MAE: static={m['static']['mae_mm']:.3f} | PhaseA={m['rgb']['mae_mm']:.3f} | PhaseB={m['verified']['mae_mm']:.3f}mm "
            f"(vs A={m['rgb']['mae_mm']-m['verified']['mae_mm']:+.3f}, vs st={m['static']['mae_mm']-m['verified']['mae_mm']:+.3f}) | "
            f"2mm: {100*m['static']['correct2']:.1f}/{100*m['rgb']['correct2']:.1f}/{100*m['verified']['correct2']:.1f}%",
            flush=True,
        )

    st_m = float(np.mean([per_organ[s]["static"]["mae_mm"] for s in metro.SEQUENCES]))
    pa_m = float(np.mean([per_organ[s]["phase_a"]["mae_mm"] for s in metro.SEQUENCES]))
    pb_m = float(np.mean([per_organ[s]["phase_b"]["mae_mm"] for s in metro.SEQUENCES]))
    st_2 = float(np.mean([100 * per_organ[s]["static"]["correct2"] for s in metro.SEQUENCES]))
    pa_2 = float(np.mean([100 * per_organ[s]["phase_a"]["correct2"] for s in metro.SEQUENCES]))
    pb_2 = float(np.mean([100 * per_organ[s]["phase_b"]["correct2"] for s in metro.SEQUENCES]))
    # Compute 10-span tri-chord means weighted by chord count
    def wmean_chord(key):
        tot, cnt = 0.0, 0
        for s in metro.SEQUENCES:
            v = per_organ[s][key]
            c = per_organ[s]["tri_chords"]
            if v is not None and c > 0:
                tot += v * c
                cnt += c
        return tot / max(cnt, 1), cnt

    tc_st, n_ch = wmean_chord("tri_chord_static")
    tc_pa, _ = wmean_chord("tri_chord_phase_a")
    tc_pb, _ = wmean_chord("tri_chord_phase_b")
    summary = dict(
        frontend=frontend_name,
        organs=per_organ,
        mean_mae_mm=dict(static=st_m, phase_a=pa_m, phase_b=pb_m),
        mean_correct2_pct=dict(static=st_2, phase_a=pa_2, phase_b=pb_2),
        tri_chord_mae_mm=dict(static=tc_st, phase_a=tc_pa, phase_b=tc_pb),
        tri_chords=n_ch,
    )
    print(
        f"==> [{frontend_name} POOLED] ToF MAE: static={st_m:.3f}, PhaseA={pa_m:.3f}, PhaseB={pb_m:.3f} mm "
        f"(gain vs A={pa_m-pb_m:+.3f}, vs st={st_m-pb_m:+.3f}) | 2-mm: {st_2:.1f}/{pa_2:.1f}/{pb_2:.1f}% | "
        f"Tri-chord({n_ch}): {tc_st:.3f}/{tc_pa:.3f}/{tc_pb:.3f} mm\n",
        flush=True,
    )
    return summary


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    res_e3r = run_frontend_on_drends("endo3r")
    res_dav2 = run_frontend_on_drends("depth_anything_v2")
    out = dict(endo3r=res_e3r, depth_anything_v2=res_dav2)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Saved runs/phase_b/b8_public_frontend/summary.json", flush=True)


if __name__ == "__main__":
    main()
