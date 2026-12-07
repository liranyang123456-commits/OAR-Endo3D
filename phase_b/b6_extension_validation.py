"""Frozen Phase B (B5+B3+B1) external validation across:
  E1: 8 EndoEgoSim extension sequences
  E2a: 6 never-rendered complementary-casting sequences (sim_unseen)
  E2b: 6 cross-specimen C3VDv2 colon-2 sigmoid sequences (sim_unseen2)
  E3: 4 physical ex vivo DRENDS organs (independent ToF depth + 2-mm coverage + chord sizing)
Zero hyperparameter changes from the 6 development clips.
"""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import drends_metrology as metro
from drends_mesh_reference import mesh_reference
from drends_physical import EGO, H, OUT as PHYSICAL, RAFT, W
from dynamic_motion import interpolate_motion
from dynamic_scene_study import Surface, normalize_poses, prepare_window, read_depth
from geometry import project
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

OUT = Path("runs/phase_b/b6_extension")

EXT_SIM_CLIPS = (
    "seq_00900106",
    "seq_00900107",
    "seq_00900109",
    "seq_00900117",
    "seq_00900147",
    "seq_00900209",
    "seq_00900233",
    "seq_00900248",
)
UNSEEN_CAST_ROOT = Path("/mnt/d/ego_motiion_Camera/sim_unseen/test")
UNSEEN_C2_ROOT = Path("/mnt/d/ego_motiion_Camera/sim_unseen2/test")
EXT_SIM_ROOT = Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test")


def run_sim_clip(seq_dir: Path):
    """Run frozen Phase A baseline (72 steps) vs frozen Phase B (B5+B3+B1, 72 steps) on one sim sequence."""
    seq = seq_dir.name
    args = SimpleNamespace(
        start=0,
        window=26,
        stride=3,
        rounds=2,
        sequence=seq_dir,
        egolite_root=EGO,
        egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
        raft_checkpoint=RAFT,
    )
    try:
        (
            _,
            fit,
            _,
            tests,
            rgb,
            K,
            depth,
            scale,
            masks,
            xy,
            nodes,
            fit_tracks,
            fit_cycles,
            _,
            anchors,
            _,
            cam_orig,
            _,
            _,
        ) = prepare_window(args)
    except ValueError as exc:
        return dict(sequence=seq, status="abstained", reason=str(exc))

    shape = depth.shape[1:]
    # Phase A baseline motion + 72-step fit (36 + 36)
    motion_orig, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_orig, anchors, scale)
    _, test_fields_orig = interpolate_motion(fit, tests, cam_orig, motion_orig)

    surf_a = Surface(rgb, depth, masks, K, cam_orig, nodes, motion_orig, scale, 16000, reference_seed=True)
    fixed_a = dict(rgb=rgb, depths=depth, masks=masks, poses=cam_orig, anchor=anchors, steps=36, seed=15, freeze_field=True)
    surf_a.fit(rgb, depth, masks, cam_orig, anchors, 36, 14, freeze_field=True)

    means_a = surf_a.model.params["means"].detach().cpu().numpy()
    quats_a = surf_a.model.params["quats"].detach().cpu().numpy()
    uv_a, _ = project(means_a, K, cam_orig[0])
    seed_xy_a = np.rint(uv_a).astype(int).clip([0, 0], [shape[1] - 1, shape[0] - 1])
    _, edges_a, ew_a = bilateral_surfel_graph(means_a, quats_a, depth[0], seed_xy_a, scale)
    m_phase_a = fit_b1(surf_a, fixed_a, np.zeros_like(means_a), np.zeros(len(means_a), np.float32), edges_a, ew_a)

    # Frozen Phase B: B5 (pure-rotation degeneracy selection + joint Pose-Depth BA) + B3 + B1
    cam_b5, b5_diag = select_and_refine_fit_poses(
        nodes, fit_tracks, fit_cycles, anchors, motion_orig, cam_orig, K, scale
    )
    if b5_diag["poses_changed"]:
        motion_b5, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_b5, anchors, scale)
        _, test_fields_b5 = interpolate_motion(fit, tests, cam_b5, motion_b5)
        depths_b5 = (
            scale_align_rotated_depths(depth, cam_b5, K)
            if b5_diag["mode"] == "pure_rotation"
            else depth.copy()
        )
        surf_b5 = Surface(rgb, depths_b5, masks, K, cam_b5, nodes, motion_b5, scale, 16000, reference_seed=True)
        fixed_b5 = dict(rgb=rgb, depths=depths_b5, masks=masks, poses=cam_b5, anchor=anchors, steps=36, seed=15, freeze_field=True)
        surf_b5.fit(rgb, depths_b5, masks, cam_b5, anchors, 36, 14, freeze_field=True)
    else:
        motion_b5 = motion_orig
        test_fields_b5 = test_fields_orig
        surf_b5 = copy.deepcopy(surf_a)
        fixed_b5 = fixed_a

    means_b5 = surf_b5.model.params["means"].detach().cpu().numpy()
    quats_b5 = surf_b5.model.params["quats"].detach().cpu().numpy()
    uv_b5, _ = project(means_b5, K, cam_b5[0])
    seed_xy_b5 = np.rint(uv_b5).astype(int).clip([0, 0], [shape[1] - 1, shape[0] - 1])
    L_b5, edges_b5, ew_b5 = bilateral_surfel_graph(means_b5, quats_b5, depth[0], seed_xy_b5, scale)

    if b5_diag["mode"] == "joint_ba_6dof":
        delta_b3, prop_b3, _, b3_stats = propose_multiframe_ray_triangulation(
            nodes, xy, fit_tracks, fit_cycles, cam_b5, motion_b5, anchors, K, scale
        )
        sel_b3 = np.flatnonzero(prop_b3)
    else:
        delta_b3 = np.zeros_like(nodes)
        sel_b3 = np.array([], dtype=int)
        b3_stats = dict(proposed=0, skipped_reason="pure_rotation_degeneracy")

    if len(sel_b3):
        c_ids, c_sh = map_nodes_to_surfels(surf_b5, sel_b3, delta_b3, nodes)
        df_b5, cf_b5 = solve_bilateral_field(L_b5, c_ids, c_sh, lam_anchor=0.50)
        act_b5 = np.flatnonzero(cf_b5 >= 0.05)
        kw_b5 = confidence_prior_weights(surf_b5, act_b5, cf_b5[act_b5], cam_b5, motion_b5, K, shape)
        m_phase_b = fit_b1(surf_b5, fixed_b5, df_b5, cf_b5, edges_b5, ew_b5, prior_keep_w=kw_b5)
    else:
        m_phase_b = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)

    # Evaluation-only reference reading (after all fitting & updates are complete!)
    first_gt = read_depth(seq_dir, [fit[0]], shape)[0]
    valid_s = (first_gt > 0) & (depth[0] > 0)
    if valid_s.sum() < 100:
        return dict(sequence=seq, status="abstained", reason="insufficient_gt_scale_pixels")
    units = float(np.median(first_gt[valid_s] / depth[0][valid_s]))
    gt_all = normalize_poses(np.loadtxt(seq_dir / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])
    gt_fit = gt_all[fit]
    test_cams = gt_all[tests].copy()
    test_cams[:, :3, 3] /= units
    truth = read_depth(seq_dir, tests, shape)

    def pose_err(p_est):
        te = np.sqrt(np.mean(np.sum((p_est[:, :3, 3] * units - gt_fit[:, :3, 3]) ** 2, axis=-1)))
        re = np.median(np.rad2deg(Rotation.from_matrix(p_est[:, :3, :3] @ gt_fit[:, :3, :3].transpose(0, 2, 1)).magnitude()))
        return float(te), float(re)

    t_orig, r_orig = pose_err(cam_orig)
    t_b5, r_b5 = pose_err(cam_b5)

    z_a = np.stack([m_phase_a.capture(p, f)[1] * units for p, f in zip(test_cams, test_fields_orig)])
    z_b = np.stack([m_phase_b.capture(p, f)[1] * units for p, f in zip(test_cams, test_fields_b5)])
    common = (truth > 0) & (z_a > 0) & (z_b > 0)
    if not common.any():
        return dict(sequence=seq, status="abstained", reason="no_common_rays")

    e_a, e_b = np.abs(z_a - truth), np.abs(z_b - truth)
    mae_a = float(e_a[common].mean())
    mae_b = float(e_b[common].mean())
    gain = mae_a - mae_b
    cov2_a = float(100.0 * ((truth > 0) & (z_a > 0) & (e_a <= 2.0)).sum() / (truth > 0).sum())
    cov2_b = float(100.0 * ((truth > 0) & (z_b > 0) & (e_b <= 2.0)).sum() / (truth > 0).sum())

    meta = json.loads((seq_dir / "meta.json").read_text()) if (seq_dir / "meta.json").exists() else {}
    return dict(
        sequence=seq,
        status="scored",
        organ=meta.get("organ"),
        motion_type=meta.get("motion_type"),
        mode=b5_diag["mode"],
        poses_changed=b5_diag["poses_changed"],
        ratio_6dof_over_rot=b5_diag["ratio_6dof_over_rot"],
        b3_proposed=int(len(sel_b3)),
        fit_pose_rmse_mm=dict(orig=t_orig, b5=t_b5),
        fit_rot_deg=dict(orig=r_orig, b5=r_b5),
        mae_mm=dict(phase_a=mae_a, phase_b=mae_b, gain=gain),
        correct_2mm_pct=dict(phase_a=cov2_a, phase_b=cov2_b),
        common_rays=int(common.sum()),
    )


def summarize_sim_cohort(name, seq_dirs):
    rows = []
    for d in seq_dirs:
        r = run_sim_clip(d)
        rows.append(r)
        if r["status"] == "scored":
            print(
                f"[{name}] {r['sequence']} ({r['organ']}/{r['motion_type']}) "
                f"[{r['mode']:<13} 6d/rot={r['ratio_6dof_over_rot']:.2f} chg={int(r['poses_changed'])}] "
                f"pose {r['fit_pose_rmse_mm']['orig']:.2f}->{r['fit_pose_rmse_mm']['b5']:.2f}mm "
                f"({r['fit_rot_deg']['orig']:.2f}->{r['fit_rot_deg']['b5']:.2f}deg) | "
                f"B3={r['b3_proposed']:>3} | MAE {r['mae_mm']['phase_a']:.3f}->{r['mae_mm']['phase_b']:.3f}mm "
                f"(gain={r['mae_mm']['gain']:+.4f}mm) 2mm {r['correct_2mm_pct']['phase_a']:.1f}%->{r['correct_2mm_pct']['phase_b']:.1f}%",
                flush=True,
            )
        else:
            print(f"[{name}] {r['sequence']} ABSTAINED: {r['reason']}", flush=True)

    scored = [r for r in rows if r["status"] == "scored"]
    gains = [r["mae_mm"]["gain"] for r in scored]
    t0 = [r["fit_pose_rmse_mm"]["orig"] for r in scored]
    t1 = [r["fit_pose_rmse_mm"]["b5"] for r in scored]
    r0 = [r["fit_rot_deg"]["orig"] for r in scored]
    r1 = [r["fit_rot_deg"]["b5"] for r in scored]
    summary = dict(
        cohort=name,
        total=len(rows),
        scored=len(scored),
        abstained=len(rows) - len(scored),
        pose_rmse_median_mm=dict(orig=float(np.median(t0)), b5=float(np.median(t1))) if scored else None,
        pose_rot_median_deg=dict(orig=float(np.median(r0)), b5=float(np.median(r1))) if scored else None,
        mae_gain_mm=dict(
            median=float(np.median(gains)),
            mean=float(np.mean(gains)),
            min=float(np.min(gains)),
            max=float(np.max(gains)),
            positive=int(sum(g > 0.005 for g in gains)),
            non_negative=int(sum(g >= -0.01 for g in gains)),
        )
        if scored
        else None,
        clips=rows,
    )
    if scored:
        print(
            f"==> [{name} SUMMARY] scored={len(scored)}/{len(rows)} | "
            f"pose RMSE med {summary['pose_rmse_median_mm']['orig']:.2f}->{summary['pose_rmse_median_mm']['b5']:.2f}mm "
            f"(rot {summary['pose_rot_median_deg']['orig']:.2f}->{summary['pose_rot_median_deg']['b5']:.2f}deg) | "
            f"MAE gain med={summary['mae_gain_mm']['median']:+.4f}mm mean={summary['mae_gain_mm']['mean']:+.4f}mm "
            f"(non-neg {summary['mae_gain_mm']['non_negative']}/{len(scored)}, min={summary['mae_gain_mm']['min']:+.4f}, max={summary['mae_gain_mm']['max']:+.4f})\n",
            flush=True,
        )
    return summary


def run_drends_e3():
    """Run frozen Phase B (B5+B3+B1) on all 4 physical ex vivo DRENDS organs."""
    annotations = json.loads(Path("drends_landmarks.json").read_text())
    drends_dir = OUT / "drends"
    drends_dir.mkdir(parents=True, exist_ok=True)
    meta_by_seq = {}

    for seq in metro.SEQUENCES:
        dest = PHYSICAL / seq / "input"
        args = SimpleNamespace(
            start=0,
            window=26,
            stride=3,
            rounds=2,
            sequence=dest,
            egolite_root=EGO,
            egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
            raft_checkpoint=RAFT,
        )
        (
            _,
            train,
            _,
            tests,
            rgb,
            K,
            depth,
            scale,
            masks,
            xy,
            nodes,
            fit_tracks,
            fit_cycles,
            _,
            anchors,
            _,
            cam_orig,
            _,
            _,
        ) = prepare_window(args)

        times = np.genfromtxt(Path(metro.ROOT) / seq / "timestamps.csv", delimiter=",", names=True)["left"]
        times = times - times[0]
        shape = (H, W)

        # Phase A RGB baseline (72 steps, original EgoLite poses)
        motion_orig, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_orig, anchors, scale)
        _, testfield_orig = interpolate_motion(times[train], times[tests], cam_orig, motion_orig)
        surf_a = Surface(rgb, depth, masks, K, cam_orig, nodes, motion_orig, scale, 16000, reference_seed=True)
        fixed_a = dict(rgb=rgb, depths=depth, masks=masks, poses=cam_orig, anchor=anchors, steps=36, seed=15, freeze_field=True)
        surf_a.fit(rgb, depth, masks, cam_orig, anchors, 36, 14, freeze_field=True)
        means_a = surf_a.model.params["means"].detach().cpu().numpy()
        quats_a = surf_a.model.params["quats"].detach().cpu().numpy()
        uv_a, _ = project(means_a, K, cam_orig[0])
        seed_xy_a = np.rint(uv_a).astype(int).clip([0, 0], [W - 1, H - 1])
        _, edges_a, ew_a = bilateral_surfel_graph(means_a, quats_a, depth[0], seed_xy_a, scale)
        m_phase_a = fit_b1(surf_a, fixed_a, np.zeros_like(means_a), np.zeros(len(means_a), np.float32), edges_a, ew_a)

        # Frozen Phase B (B5+B3+B1)
        cam_b5, b5_diag = select_and_refine_fit_poses(
            nodes, fit_tracks, fit_cycles, anchors, motion_orig, cam_orig, K, scale
        )
        if b5_diag["poses_changed"]:
            motion_b5, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_b5, anchors, scale)
            _, testfield_b5 = interpolate_motion(times[train], times[tests], cam_b5, motion_b5)
            depths_b5 = (
                scale_align_rotated_depths(depth, cam_b5, K)
                if b5_diag["mode"] == "pure_rotation"
                else depth.copy()
            )
            surf_b5 = Surface(rgb, depths_b5, masks, K, cam_b5, nodes, motion_b5, scale, 16000, reference_seed=True)
            fixed_b5 = dict(rgb=rgb, depths=depths_b5, masks=masks, poses=cam_b5, anchor=anchors, steps=36, seed=15, freeze_field=True)
            surf_b5.fit(rgb, depths_b5, masks, cam_b5, anchors, 36, 14, freeze_field=True)
        else:
            motion_b5 = motion_orig
            testfield_b5 = testfield_orig
            surf_b5 = copy.deepcopy(surf_a)
            fixed_b5 = fixed_a

        means_b5 = surf_b5.model.params["means"].detach().cpu().numpy()
        quats_b5 = surf_b5.model.params["quats"].detach().cpu().numpy()
        uv_b5, _ = project(means_b5, K, cam_b5[0])
        seed_xy_b5 = np.rint(uv_b5).astype(int).clip([0, 0], [W - 1, H - 1])
        L_b5, edges_b5, ew_b5 = bilateral_surfel_graph(means_b5, quats_b5, depth[0], seed_xy_b5, scale)

        if b5_diag["mode"] == "joint_ba_6dof":
            delta_b3, prop_b3, _, _ = propose_multiframe_ray_triangulation(
                nodes, xy, fit_tracks, fit_cycles, cam_b5, motion_b5, anchors, K, scale
            )
            sel_b3 = np.flatnonzero(prop_b3)
        else:
            delta_b3 = np.zeros_like(nodes)
            sel_b3 = np.array([], dtype=int)

        if len(sel_b3):
            c_ids, c_sh = map_nodes_to_surfels(surf_b5, sel_b3, delta_b3, nodes)
            df_b5, cf_b5 = solve_bilateral_field(L_b5, c_ids, c_sh, lam_anchor=0.50)
            act_b5 = np.flatnonzero(cf_b5 >= 0.05)
            kw_b5 = confidence_prior_weights(surf_b5, act_b5, cf_b5[act_b5], cam_b5, motion_b5, K, shape)
            m_phase_b = fit_b1(surf_b5, fixed_b5, df_b5, cf_b5, edges_b5, ew_b5, prior_keep_w=kw_b5)
        else:
            m_phase_b = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)

        pred_a = np.stack([m_phase_a.capture(np.eye(4), d)[1] for d in testfield_orig])
        pred_b = np.stack([m_phase_b.capture(np.eye(4), d)[1] for d in testfield_b5])

        folder = drends_dir / seq
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "predictions.npz",
            first_prior=depth[0],
            K=K,
            train=train,
            check=np.array([1, 9, 17]),
            test=tests,
            rgb=pred_a,
            phase_a=pred_a,
            phase_b=pred_b,
        )
        (folder / "gate.json").write_text(
            json.dumps(
                {
                    "b3_proposed": int(len(sel_b3)),
                    "mode": b5_diag["mode"],
                    "poses_changed": bool(b5_diag["poses_changed"]),
                    "ratio_6dof_over_rot": float(b5_diag["ratio_6dof_over_rot"]),
                },
                indent=2,
            )
        )
        meta_by_seq[seq] = dict(
            mode=b5_diag["mode"],
            poses_changed=b5_diag["poses_changed"],
            ratio_6dof_over_rot=b5_diag["ratio_6dof_over_rot"],
            b3_proposed=int(len(sel_b3)),
        )

    # Score against native ToF + 5-mm triangle-interpolated chords
    orig_out, orig_arms = metro.OUT, metro.ARMS
    metro.OUT, metro.ARMS = drends_dir, ("static", "rgb", "phase_b")
    organ_res = {}
    tri_errors = {"static": [], "phase_a": [], "phase_b": []}
    try:
        for seq in metro.SEQUENCES:
            scored = metro.score(seq, annotations[seq])
            m_raw = scored["metrics"]
            m = {"static": m_raw["static"], "phase_a": m_raw["rgb"], "phase_b": m_raw["phase_b"]}
            # Also score triangle-interpolated chords (same 10/12 support as main text)
            with np.load(drends_dir / seq / "predictions.npz") as d:
                tests = d["test"].tolist()
                K_ref, tri_ref = mesh_reference(seq, tests)
                scale_mm = scored["mm_per_model_unit"]
                maps_all = {
                    "static": np.repeat(d["first_prior"][None], len(tests), axis=0) * scale_mm,
                    "phase_a": d["rgb"] * scale_mm,
                    "phase_b": d["phase_b"] * scale_mm,
                }
                for i, t in enumerate(tests):
                    chord = annotations[seq][str(t)]["chord"]
                    common_tri = (tri_ref[i] > 0) & np.logical_and.reduce([maps_all[k][i] > 0 for k in maps_all])
                    ra, rb = [metro.endpoint(pt, tri_ref[i], common_tri, K_ref) for pt in chord]
                    if ra is None or rb is None:
                        continue
                    gt_len = float(np.linalg.norm(ra - rb))
                    for k in maps_all:
                        pa, pb = [metro.endpoint(pt, maps_all[k][i], common_tri, K_ref) for pt in chord]
                        if pa is not None and pb is not None:
                            tri_errors[k].append(abs(float(np.linalg.norm(pa - pb)) - gt_len))
            organ_res[seq] = dict(**meta_by_seq[seq], metrics=m)
            print(
                f"[E3 DRENDS] {seq:<20} [{meta_by_seq[seq]['mode']:<13} 6d/rot={meta_by_seq[seq]['ratio_6dof_over_rot']:.2f}] "
                f"MAE static={m['static']['mae_mm']:.3f} | PhaseA={m['phase_a']['mae_mm']:.3f} | PhaseB={m['phase_b']['mae_mm']:.3f}mm "
                f"(vs A={m['phase_a']['mae_mm']-m['phase_b']['mae_mm']:+.3f}, vs static={m['static']['mae_mm']-m['phase_b']['mae_mm']:+.3f}) | "
                f"2mm: {100*m['static']['correct2']:.1f}% / {100*m['phase_a']['correct2']:.1f}% / {100*m['phase_b']['correct2']:.1f}%",
                flush=True,
            )
    finally:
        metro.OUT, metro.ARMS = orig_out, orig_arms

    mean_mae = {k: float(np.mean([organ_res[s]["metrics"][k]["mae_mm"] for s in metro.SEQUENCES])) for k in ("static", "phase_a", "phase_b")}
    mean_c2 = {k: float(100.0 * np.mean([organ_res[s]["metrics"][k]["correct2"] for s in metro.SEQUENCES])) for k in ("static", "phase_a", "phase_b")}
    tri_mae = {k: float(np.mean(v)) if v else None for k, v in tri_errors.items()}
    print(
        f"==> [E3 DRENDS SUMMARY] 4-organ mean ToF MAE: static={mean_mae['static']:.3f}, "
        f"PhaseA={mean_mae['phase_a']:.3f}, PhaseB={mean_mae['phase_b']:.3f} mm | "
        f"2-mm cov: static={mean_c2['static']:.1f}%, PhaseA={mean_c2['phase_a']:.1f}%, PhaseB={mean_c2['phase_b']:.1f}% | "
        f"Tri-chord MAE ({len(tri_errors['phase_b'])}/12): static={tri_mae['static']:.3f}, PhaseA={tri_mae['phase_a']:.3f}, PhaseB={tri_mae['phase_b']:.3f} mm\n",
        flush=True,
    )
    return dict(organs=organ_res, mean_mae_mm=mean_mae, mean_correct2_pct=mean_c2, tri_chord_mae_mm=tri_mae, tri_chords=len(tri_errors["phase_b"]))


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    e1 = summarize_sim_cohort("E1_EndoEgoSim_Ext8", [EXT_SIM_ROOT / s for s in EXT_SIM_CLIPS])
    e2a = summarize_sim_cohort("E2a_Unseen_Castings6", sorted(UNSEEN_CAST_ROOT.glob("seq_*")))
    e2b = summarize_sim_cohort("E2b_C3VDv2_c2_sigmoid6", sorted(UNSEEN_C2_ROOT.glob("seq_*")))
    e3 = run_drends_e3()
    payload = dict(E1_endosim_ext8=e1, E2a_unseen_castings=e2a, E2b_c3vdv2_c2_sigmoid=e2b, E3_drends_exvivo=e3)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("Saved complete frozen Phase B extension validation to", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
