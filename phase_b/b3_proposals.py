"""B3: Real multi-frame ray-consistent triangulation proposals + end-to-end B1+B2+B3 pipeline."""
import copy
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import torch

from dynamic_motion import ego_sequence, interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, image
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, RAFT, STUDY
from geometry import project, sample
from inverse_appearance import InverseSurfels
from material_motion import estimate_track_motion
from material_motion_study import material_subset
from oracle_propagation_study import load_base
from phase_b.b1_writeback import (
    bilateral_surfel_graph,
    confidence_prior_weights,
    fit_b1,
    map_nodes_to_surfels,
    solve_bilateral_field,
)
from phase_b.b2_verifier import localize_check_poses, verify_b2

EGO = Path("/mnt/d/ego_motiion_Camera")
OUT = Path("runs/phase_b/b3_proposals")
CLIPS = (
    "seq_00900141",
    "seq_00900179",
    "seq_00900187",
    "seq_00900346",
    "seq_00900528",
    "seq_00900669",
)


def propose_multiframe_ray_triangulation(
    nodes,
    xy,
    fit_tracks,
    fit_cycles,
    poses,
    motion,
    anchors,
    K,
    scale,
    *,
    min_parallax_deg=2.0,
    max_fb_px=1.5,
    max_reproj_px=2.0,
    min_reproj_gain_px=0.20,
    min_rel_shift=0.008,
    max_rel_shift=0.18,
    min_views=2,
):
    """
    1-DOF ray-consistent multi-frame triangulation along canonical frame-0 viewing rays
    using ONLY real acquired fit frames (zero virtual stereo, zero check/test leakage).
    """
    n_frames, n_nodes = len(poses), len(nodes)
    # Canonical frame-0 rays (poses[0] is identity in normalized camera-0 coordinates)
    z0 = np.linalg.norm(nodes, axis=-1).astype(np.float64)
    rays = nodes.astype(np.float64) / np.maximum(z0[:, None], 1e-6)

    # Precompute w2c matrices for fit frames 1..T-1
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    R_list, t_list, cam_c = [], [], []
    for i in range(1, n_frames):
        w2c = np.linalg.inv(poses[i].astype(np.float64))
        R_list.append(w2c[:3, :3])
        t_list.append(w2c[:3, 3])
        cam_c.append(poses[i, :3, 3].astype(np.float64))

    # Check parallax between frame 0 and each fit frame i >= 1
    valid_views = np.zeros((n_frames - 1, n_nodes), dtype=bool)
    angles = np.zeros((n_frames - 1, n_nodes), dtype=np.float64)
    e_init = np.full((n_frames - 1, n_nodes), np.nan, dtype=np.float64)
    for k_i in range(n_frames - 1):
        f_idx = k_i + 1
        obs = fit_tracks[f_idx].astype(np.float64)
        fb = fit_cycles[f_idx].astype(np.float64)
        w3d = nodes.astype(np.float64) + motion[f_idx].astype(np.float64)
        uv, zc = project(w3d, K, poses[f_idx])
        err = np.linalg.norm(uv - obs, axis=-1)
        ray_i = w3d - cam_c[k_i]
        ray_i = ray_i / np.maximum(np.linalg.norm(ray_i, axis=-1, keepdims=True), 1e-6)
        cos_a = np.clip((rays * ray_i).sum(-1), -1.0, 1.0)
        ang = np.rad2deg(np.arccos(cos_a))
        ok = np.isfinite(err) & (zc > 0.05 * scale) & (fb <= max_fb_px) & (err < 12.0)
        valid_views[k_i] = ok
        angles[k_i] = np.where(ok, ang, 0.0)
        e_init[k_i] = np.where(ok, err, np.nan)

    max_parallax = angles.max(axis=0)
    support_cnt = valid_views.sum(axis=0)

    # Vectorized 1-DOF Huber-IRLS Gauss-Newton for depth z along canonical ray
    z_cur = z0.copy()
    huber_delta = 1.5
    for _ in range(8):
        num = np.zeros(n_nodes, dtype=np.float64)
        den = np.full(n_nodes, 1e-6, dtype=np.float64)
        for k_i in range(n_frames - 1):
            ok = valid_views[k_i]
            if not ok.any():
                continue
            f_idx = k_i + 1
            obs = fit_tracks[f_idx].astype(np.float64)
            fb = fit_cycles[f_idx].astype(np.float64)
            R, t = R_list[k_i], t_list[k_i]
            d3 = motion[f_idx].astype(np.float64)
            # X_cam(z) = z * (R @ ray) + (R @ d3 + t) = z * a + b
            a = rays @ R.T
            b = d3 @ R.T + t
            p_cam = z_cur[:, None] * a + b
            zc = np.maximum(p_cam[:, 2], 1e-4)
            u = fx * (p_cam[:, 0] / zc) + cx
            v = fy * (p_cam[:, 1] / zc) + cy
            du_dz = fx * (a[:, 0] * zc - p_cam[:, 0] * a[:, 2]) / (zc * zc)
            dv_dz = fy * (a[:, 1] * zc - p_cam[:, 1] * a[:, 2]) / (zc * zc)
            ru = u - obs[:, 0]
            rv = v - obs[:, 1]
            r_norm = np.sqrt(ru * ru + rv * rv)
            w_huber = np.where(r_norm <= huber_delta, 1.0, huber_delta / np.maximum(r_norm, 1e-6))
            w_fb = 1.0 / (0.6**2 + fb * fb)
            w = np.where(ok & (p_cam[:, 2] > 0.05 * scale), w_huber * w_fb, 0.0)
            num += w * (du_dz * ru + dv_dz * rv)
            den += w * (du_dz * du_dz + dv_dz * dv_dz)
        step = np.clip(num / den, -0.15 * scale, 0.15 * scale)
        z_cur = np.clip(z_cur - step, 0.12 * scale, 3.8 * scale)

    # Evaluate post-triangulation reprojection residuals across supported fit views
    e_final = np.full((n_frames - 1, n_nodes), np.nan, dtype=np.float64)
    for k_i in range(n_frames - 1):
        f_idx = k_i + 1
        obs = fit_tracks[f_idx].astype(np.float64)
        w3d = z_cur[:, None] * rays + motion[f_idx].astype(np.float64)
        uv, zc = project(w3d, K, poses[f_idx])
        err = np.linalg.norm(uv - obs, axis=-1)
        ok = valid_views[k_i] & np.isfinite(err) & (zc > 0.05 * scale)
        e_final[k_i] = np.where(ok, err, np.nan)

    with np.errstate(all="ignore"):
        med_e0 = np.nanmedian(e_init, axis=0)
        med_e1 = np.nanmedian(e_final, axis=0)

    # Remove global fit-camera translation-vs-depth gauge drift so only relative multi-view shape shifts are proposed
    well_tri = (
        (support_cnt >= min_views)
        & (max_parallax >= min_parallax_deg)
        & np.isfinite(med_e1)
        & (med_e1 <= max_reproj_px)
        & (anchors >= 0.25)
    )
    if well_tri.sum() >= 10:
        s_gauge = float(np.median(z_cur[well_tri] / np.maximum(z0[well_tri], 1e-5)))
        z_cal = z_cur / np.clip(s_gauge, 0.5, 2.0)
    else:
        z_cal = z_cur

    dz = z_cal - z0
    dz_clipped = np.clip(dz, -max_rel_shift * z0, max_rel_shift * z0)
    delta = (dz_clipped[:, None] * rays).astype(np.float32)
    rel_shift = np.abs(dz_clipped) / np.maximum(z0, 1e-5)

    proposed = (
        well_tri
        & np.isfinite(med_e0)
        & ((med_e0 - med_e1) >= min_reproj_gain_px)
        & (rel_shift >= min_rel_shift)
    )
    conf = np.where(proposed, np.clip((med_e0 - med_e1) / 1.5, 0.1, 1.0) * np.clip(max_parallax / 4.0, 0.25, 1.0), 0.0).astype(
        np.float32
    )
    stats = dict(
        proposed=int(proposed.sum()),
        median_shift_rel=float(np.median(rel_shift[proposed])) if proposed.any() else None,
        median_parallax_deg=float(np.median(max_parallax[proposed])) if proposed.any() else None,
        median_fit_reproj_before=float(np.median(med_e0[proposed])) if proposed.any() else None,
        median_fit_reproj_after=float(np.median(med_e1[proposed])) if proposed.any() else None,
    )
    return delta, proposed, conf, stats


def benchmark_b3_and_integrated():
    """Compare Phase A Virtual DLNR vs B3 Real Multi-Frame Proposals + full B1+B2+B3 end-to-end surface MAE."""
    OUT.mkdir(parents=True, exist_ok=True)
    per_clip = {}
    pool_a = {"prop": 0, "h": 0, "b": 0, "net": 0.0}
    pool_b3 = {"prop": 0, "h": 0, "b": 0, "net": 0.0}
    pool_b3_b2 = {"acc": 0, "h": 0, "b": 0, "net": 0.0}

    for seq in CLIPS:
        prior = STUDY / seq
        ref = ARCHIVE / seq
        report = json.loads((prior / "summary.json").read_text())
        fit, checks = map(np.array, (report["fit"], report["checks"][0]))
        units = float(report["scale_mm"])

        base, fixed, seed_xy, xy, nodes, motion, labels, units_l, test_fields, test_cameras = load_base(seq)
        rgb, depth, mask, camera = fixed["rgb"], fixed["depths"], fixed["masks"], fixed["poses"]
        K = base.model.K[0].cpu().numpy()
        scale = float(base.model.depth_scale)
        shape = depth.shape[1:]

        with np.load(CANDIDATES / seq / "audit.npz") as audit:
            delta_a = audit["delta"]
            prop_a = audit["candidate"]
            labeled = audit["labeled"]
            helpful_a = audit["helpful"]
            harmful_a = audit["harmful"]
            gain_a = audit["gain_mm"]
        with np.load(CANDIDATES / seq / "depths.npz") as deps:
            truth = deps["reference"]

        # Exact fit-frame RAFT tracks + EgoLite anchors (zero check/test data!)
        fit_tracks, fit_cycles = reference_tracks(rgb, xy, RAFT)
        intr = json.loads((ref / "intrinsics.json").read_text())
        _, _, _, _, anchor_maps, _, sigma_maps = ego_sequence(
            [ref / "color" / f"{i:06d}.png" for i in fit], intr, EGO, EGO / "results/egolite/r_v2/best.pth"
        )
        anchor_list = []
        for f_i in range(len(rgb)):
            at = fit_tracks[f_i]
            rel = sample(anchor_maps[f_i] / (1.0 + sigma_maps[f_i]), at)
            anchor_list.append(np.where(np.isfinite(at[:, 0]), rel, np.nan))
        anchors = np.nanmedian(np.stack(anchor_list), axis=0).clip(0.0, 1.0).astype(np.float32)
        _, est_noise = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, camera, anchors, scale)

        # B3 real multi-frame ray-consistent proposals
        delta_b3, prop_b3, conf_b3, b3_stats = propose_multiframe_ray_triangulation(
            nodes, xy, fit_tracks, fit_cycles, camera, motion, anchors, K, scale
        )

        # Ground-truth node evaluation strictly for scoring proposal quality
        true_nodes_mm, _, _, _, _ = material_subset(
            Path("runs/persistent_material_labels") / f"{seq}.npz", xy, shape, np.arange(26)
        )
        valid_gt_node = np.isfinite(true_nodes_mm).all(-1) & (np.linalg.norm(true_nodes_mm, axis=-1) > 0)
        gain_b3 = np.linalg.norm(units * nodes - true_nodes_mm, axis=1) - np.linalg.norm(
            units * (nodes + delta_b3) - true_nodes_mm, axis=1
        )
        h_b3 = prop_b3 & valid_gt_node & (gain_b3 > 0.5)
        b_b3 = prop_b3 & valid_gt_node & (gain_b3 < -0.5)
        net_b3 = float(gain_b3[prop_b3 & valid_gt_node].sum()) if np.any(prop_b3 & valid_gt_node) else 0.0

        # Apply B2 (Anchor-PnP check-camera localization + MDS directional gate) to B3 proposals
        check_camera, check_field = interpolate_motion(fit, checks, camera, motion)
        _, check_noise = interpolate_motion(fit, checks, camera, est_noise)
        check_imgs = np.stack([image(ref / "color" / f"{i:06}.png", shape) for i in checks]).astype(np.float32) / 255.0
        held_tracks, held_cycles = reference_tracks(np.concatenate((rgb[:1], check_imgs)), xy, RAFT)
        pnp_camera, _ = localize_check_poses(
            check_camera, nodes, xy, anchors, check_field, held_tracks[1:], held_cycles[1:], K, shape, scale
        )
        vis_pnp = np.stack([base.capture(p, f)[1] for p, f in zip(pnp_camera, check_field)])
        w_b2, info_b2 = verify_b2(
            nodes, xy, delta_b3, prop_b3, held_tracks[1:], held_cycles[1:], pnp_camera, check_field, check_noise, vis_pnp, K
        )
        sel_b2 = np.flatnonzero(w_b2 > 0)
        h_sel = int((valid_gt_node[sel_b2] & (gain_b3[sel_b2] > 0.5)).sum())
        b_sel = int((valid_gt_node[sel_b2] & (gain_b3[sel_b2] < -0.5)).sum())
        net_sel = float(gain_b3[sel_b2][valid_gt_node[sel_b2]].sum()) if len(sel_b2) and valid_gt_node[sel_b2].any() else 0.0

        # End-to-end surface reconstruction with B1 bilateral+ARAP+prior-decoupled write-back
        # Test BOTH: (1) B3+B2+B1 (check-verified) and (2) B3+B1 (fit-frame multi-view verified, no check frames needed)
        def render(m):
            return np.stack([m.capture(p, f)[1] * units for p, f in zip(test_cameras, test_fields)])

        means = base.model.params["means"].detach().cpu().numpy()
        quats = base.model.params["quats"].detach().cpu().numpy()
        L, edges, ew = bilateral_surfel_graph(means, quats, depth[0], seed_xy, scale)

        # Standard zero-update continuation baseline
        m_zero = fit_b1(base, fixed, np.zeros_like(means), np.zeros(len(means), np.float32), edges, ew)
        z_zero = render(m_zero)

        # Integrated B3 + B2 + B1
        if len(sel_b2):
            c_ids, c_sh = map_nodes_to_surfels(base, sel_b2, delta_b3, nodes)
            df_b2, cf_b2 = solve_bilateral_field(L, c_ids, c_sh, lam_anchor=0.50)
            act_b2 = np.flatnonzero(cf_b2 >= 0.05)
            kw_b2 = confidence_prior_weights(base, act_b2, cf_b2[act_b2], camera, motion, K, shape)
            m_b3_b2_b1 = fit_b1(base, fixed, df_b2, cf_b2, edges, ew, prior_keep_w=kw_b2)
            z_b3_b2_b1 = render(m_b3_b2_b1)
        else:
            z_b3_b2_b1 = z_zero

        # Direct B3 + B1 (all fit-frame multi-view proposals with fit-frame confidence)
        sel_b3 = np.flatnonzero(prop_b3)
        if len(sel_b3):
            c_ids3, c_sh3 = map_nodes_to_surfels(base, sel_b3, delta_b3, nodes)
            df_b3, cf_b3 = solve_bilateral_field(L, c_ids3, c_sh3, lam_anchor=0.50)
            act_b3 = np.flatnonzero(cf_b3 >= 0.05)
            kw_b3 = confidence_prior_weights(base, act_b3, cf_b3[act_b3], camera, motion, K, shape)
            m_b3_b1 = fit_b1(base, fixed, df_b3, cf_b3, edges, ew, prior_keep_w=kw_b3)
            z_b3_b1 = render(m_b3_b1)
        else:
            z_b3_b1 = z_zero

        common = (truth > 0) & (z_zero > 0) & (z_b3_b2_b1 > 0) & (z_b3_b1 > 0)
        e_z = np.abs(z_zero - truth)
        e_21 = np.abs(z_b3_b2_b1 - truth)
        e_31 = np.abs(z_b3_b1 - truth)
        gain_surf_b3_b2_b1 = float(e_z[common].mean() - e_21[common].mean())
        gain_surf_b3_b1 = float(e_z[common].mean() - e_31[common].mean())

        # Accumulate pooled stats
        pool_a["prop"] += int((prop_a & labeled).sum())
        pool_a["h"] += int(helpful_a.sum())
        pool_a["b"] += int(harmful_a.sum())
        pool_a["net"] += float(gain_a[prop_a & labeled].sum()) if np.any(prop_a & labeled) else 0.0

        pool_b3["prop"] += int((prop_b3 & valid_gt_node).sum())
        pool_b3["h"] += int(h_b3.sum())
        pool_b3["b"] += int(b_b3.sum())
        pool_b3["net"] += net_b3

        pool_b3_b2["acc"] += int(len(sel_b2))
        pool_b3_b2["h"] += h_sel
        pool_b3_b2["b"] += b_sel
        pool_b3_b2["net"] += net_sel

        per_clip[seq] = dict(
            phase_a_proposals=dict(
                labeled=int((prop_a & labeled).sum()),
                helpful=int(helpful_a.sum()),
                harmful=int(harmful_a.sum()),
                net_mm=float(gain_a[prop_a & labeled].sum()) if np.any(prop_a & labeled) else 0.0,
            ),
            b3_proposals=dict(
                **b3_stats,
                labeled=int((prop_b3 & valid_gt_node).sum()),
                helpful=int(h_b3.sum()),
                harmful=int(b_b3.sum()),
                net_mm=net_b3,
            ),
            b3_plus_b2=dict(
                **info_b2,
                helpful=h_sel,
                harmful=b_sel,
                net_mm=net_sel,
            ),
            surface_mae_mm=dict(
                zero=float(e_z[common].mean()),
                b3_b2_b1=float(e_21[common].mean()),
                b3_b1=float(e_31[common].mean()),
                gain_b3_b2_b1=gain_surf_b3_b2_b1,
                gain_b3_b1=gain_surf_b3_b1,
            ),
        )
        print(
            f"B3 {seq}: PhaseA prop +{int(helpful_a.sum())}/-{int(harmful_a.sum())} | "
            f"B3 prop={int(prop_b3.sum())} (+{int(h_b3.sum())}/-{int(b_b3.sum())}, net={net_b3:+.1f}mm) | "
            f"B3+B2 acc={len(sel_b2)} (+{h_sel}/-{b_sel}) | "
            f"Surf MAE gain: B3+B2+B1={gain_surf_b3_b2_b1:+.4f}mm, B3+B1={gain_surf_b3_b1:+.4f}mm",
            flush=True,
        )

    pooled = dict(
        phase_a_proposals=pool_a,
        b3_proposals=pool_b3,
        b3_plus_b2=pool_b3_b2,
        median_surface_gain_b3_b2_b1_mm=float(np.median([per_clip[s]["surface_mae_mm"]["gain_b3_b2_b1"] for s in CLIPS])),
        mean_surface_gain_b3_b2_b1_mm=float(np.mean([per_clip[s]["surface_mae_mm"]["gain_b3_b2_b1"] for s in CLIPS])),
        median_surface_gain_b3_b1_mm=float(np.median([per_clip[s]["surface_mae_mm"]["gain_b3_b1"] for s in CLIPS])),
        mean_surface_gain_b3_b1_mm=float(np.mean([per_clip[s]["surface_mae_mm"]["gain_b3_b1"] for s in CLIPS])),
    )
    (OUT / "summary.json").write_text(json.dumps({"clips": per_clip, "pooled": pooled}, indent=2) + "\n")
    print("\n=== B3 + INTEGRATED POOLED (6 CLIPS) ===")
    for lbl, d in (("Phase A Virtual DLNR", pool_a), ("B3 Real Multi-Frame", pool_b3), ("B3 + B2 Gate", pool_b3_b2)):
        prec = "n/a" if (d["h"] + d["b"]) == 0 else f"{100*d['h']/(d['h']+d['b']):.1f}%"
        n = d.get("prop", d.get("acc"))
        print(f"  {lbl:<22} n={n:>4} (+{d['h']:>3}/-{d['b']:>3} prec={prec:>5} net={d['net']:>+8.1f}mm)")
    print(f"  Surface MAE gain B3+B2+B1: median={pooled['median_surface_gain_b3_b2_b1_mm']:+.4f}mm, mean={pooled['mean_surface_gain_b3_b2_b1_mm']:+.4f}mm")
    print(f"  Surface MAE gain B3+B1:    median={pooled['median_surface_gain_b3_b1_mm']:+.4f}mm, mean={pooled['mean_surface_gain_b3_b1_mm']:+.4f}mm")
    return pooled


if __name__ == "__main__":
    cv2.setNumThreads(2)
    benchmark_b3_and_integrated()
