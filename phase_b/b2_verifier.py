"""B2: Anchor-localized check-frame PnP + Minimum-Detectable-Shift (MDS) directional verifier."""
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dynamic_motion import ego_sequence, interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, image, normalize_poses, verify_updates
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, RAFT, STUDY
from geometry import project, sample
from inverse_appearance import InverseSurfels
from material_motion import estimate_track_motion
from track_verification import pixel_roles

EGO = Path("/mnt/d/ego_motiion_Camera")
OUT = Path("runs/phase_b/b2_verifier")
CLIPS = (
    "seq_00900141",
    "seq_00900179",
    "seq_00900187",
    "seq_00900346",
    "seq_00900528",
    "seq_00900669",
)


def localize_check_poses(
    init_poses,
    nodes,
    xy,
    anchors,
    check_fields,
    held_xy,
    fb,
    K,
    shape,
    scale,
):
    """Refine check-frame 6-DoF poses via Huber-weighted nonlinear PnP on disjoint registration tiles."""
    registration, _ = pixel_roles(shape)
    reg_mask = registration[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    refined = init_poses.copy()
    diagnostics = []

    for i in range(len(init_poses)):
        pose0 = init_poses[i].copy()
        world = (nodes + check_fields[i]).astype(np.float64)
        obs = held_xy[i].astype(np.float64)
        uv0, z0 = project(world, K, pose0)
        e0 = np.linalg.norm(uv0 - obs, axis=-1)

        # Strictly use disjoint registration-tile points with valid forward-backward flow and static anchor weight
        valid = reg_mask & np.isfinite(e0) & (z0 > 0) & (fb[i] < 2.5)
        if valid.sum() < 20:
            diagnostics.append({"frame": i, "accepted": False, "reason": "too_few_reg_points"})
            continue

        # Adaptive inlier pre-filter on registration tile
        med0 = float(np.median(e0[valid]))
        inliers = valid & (e0 < max(4.0, 2.5 * med0))
        if inliers.sum() < 15:
            inliers = valid

        pts3d = world[inliers]
        pts2d = obs[inliers]
        # Higher weight for static-tissue anchors and low flow round-trip error
        w_reg = np.sqrt((0.25 + anchors[inliers]) / (0.8**2 + fb[i][inliers] ** 2))
        w_reg = w_reg / np.maximum(np.median(w_reg), 1e-6)

        w2c0 = np.linalg.inv(pose0)
        R0 = w2c0[:3, :3]
        t0 = w2c0[:3, 3]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        # Regularized Huber Gauss-Newton in tangent space (se(3)) around interpolated pose
        # Mild prior keeps pose well-conditioned when anchor geometry is near-planar
        rot_prior = 0.25  # rad scale
        trans_prior = 0.08 * scale

        def residuals(vec):
            dR = Rotation.from_rotvec(vec[:3]).as_matrix()
            R = dR @ R0
            t = t0 + vec[3:6]
            cam = pts3d @ R.T + t
            z = np.maximum(cam[:, 2], 1e-4)
            u = fx * (cam[:, 0] / z) + cx
            v = fy * (cam[:, 1] / z) + cy
            res_u = w_reg * (u - pts2d[:, 0])
            res_v = w_reg * (v - pts2d[:, 1])
            prior = np.concatenate([vec[:3] / rot_prior, vec[3:6] / max(trans_prior, 1e-4)])
            return np.concatenate([res_u, res_v, prior])

        sol = least_squares(residuals, np.zeros(6), loss="huber", f_scale=1.5, max_nfev=40)
        dR = Rotation.from_rotvec(sol.x[:3]).as_matrix()
        w2c1 = np.eye(4, dtype=np.float64)
        w2c1[:3, :3] = dR @ R0
        w2c1[:3, 3] = t0 + sol.x[3:6]
        pose1 = np.linalg.inv(w2c1)

        uv1, z1 = project(world, K, pose1)
        e1 = np.linalg.norm(uv1 - obs, axis=-1)
        med1 = float(np.median(e1[inliers & (z1 > 0)])) if np.any(inliers & (z1 > 0)) else np.inf
        dt = float(np.linalg.norm(pose1[:3, 3] - pose0[:3, 3]))
        d_ang = float(np.rad2deg(np.linalg.norm(sol.x[:3])))

        # Self-guard: accept only if registration residual improves and pose stays physically plausible
        accept = np.isfinite(med1) and (med1 < med0 - 0.02) and (dt < 0.25 * scale) and (d_ang < 8.0)
        if accept:
            refined[i] = pose1.astype(np.float32)
        diagnostics.append(
            dict(
                frame=i,
                accepted=bool(accept),
                reg_inliers=int(inliers.sum()),
                med_e0_px=med0,
                med_e1_px=med1,
                delta_t_rel=dt / max(scale, 1e-6),
                delta_rot_deg=d_ang,
            )
        )
    return refined, diagnostics


def verify_b2(
    nodes,
    xy,
    delta,
    proposed,
    held_xy,
    fb,
    poses,
    fields,
    noise,
    model_depths,
    K,
    *,
    min_parallax_deg=1.0,
    min_du_px=0.20,
    min_snr=0.12,
    min_cos=0.45,
    min_norm_gain=0.025,
    min_views=2,
):
    """Minimum-Detectable-Shift (MDS) + directional-cosine multi-view verifier."""
    registration, scoring = pixel_roles(model_depths.shape[1:])
    reg = registration[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    test = scoring[xy[:, 1].astype(int), xy[:, 0].astype(int)]

    support, gains, du_list, snr_list, cos_list, directions = [], [], [], [], [], []
    e0_list = []
    for i in range(len(poses)):
        world = nodes + fields[i]
        before, z = project(world, K, poses[i])
        after, new_z = project(world + delta, K, poses[i])
        observed = held_xy[i]
        r0_vec = observed - before
        v_vec = after - before
        e0 = np.linalg.norm(r0_vec, axis=-1)
        e1 = np.linalg.norm(observed - after, axis=-1)
        du = np.linalg.norm(v_vec, axis=-1)

        camera_noise = (
            float(np.clip(np.median(e0[reg & np.isfinite(e0)]), 0.5, 12.0))
            if np.any(reg & np.isfinite(e0))
            else 12.0
        )
        front = sample(model_depths[i], before, cv2.INTER_NEAREST)
        sigma = np.sqrt(
            0.8**2 + fb[i] ** 2 + camera_noise**2 + (K[0, 0] * noise[i] / np.maximum(z, 1.0)) ** 2
        )
        valid = (
            np.isfinite(e0)
            & np.isfinite(e1)
            & (z > 0)
            & (new_z > 0)
            & (front > 0)
            & (np.abs(front - z) < 0.09 * z)
            & (e0 < 2.5 * camera_noise + 4.0)
        )
        cos_align = np.sum(v_vec * r0_vec, axis=-1) / np.maximum(du * e0, 1e-6)
        snr = du / np.maximum(e0, 0.5)

        support.append(valid)
        gains.append(np.where(valid, (np.nan_to_num(e0) - np.nan_to_num(e1)) / sigma, 0.0))
        du_list.append(np.where(valid, du, 0.0))
        snr_list.append(np.where(valid, snr, 0.0))
        cos_list.append(np.where(valid, cos_align, -1.0))
        e0_list.append(np.where(valid, e0, np.nan))
        ray = world - poses[i, :3, 3]
        directions.append(ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-6))

    support = np.stack(support)
    gains = np.stack(gains)
    du_arr = np.stack(du_list)
    snr_arr = np.stack(snr_list)
    cos_arr = np.stack(cos_list)
    e0_arr = np.stack(e0_list)
    directions = np.stack(directions)

    parallax = np.zeros(len(nodes))
    for i in range(len(poses)):
        for j in range(i):
            cosine = (directions[i] * directions[j]).sum(-1)
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
            parallax = np.maximum(parallax, np.where(support[i] & support[j], angle, 0.0))

    # MDS observability: at least min_views views where the projected shift is truly detectable
    detectable_view = support & (du_arr >= min_du_px) & (snr_arr >= min_snr)
    mds_observable = proposed & test & (detectable_view.sum(axis=0) >= min_views) & (parallax >= min_parallax_deg)

    # Directional + residual corroboration across supported views
    good_view = detectable_view & (cos_arr >= min_cos) & (gains >= min_norm_gain)
    no_regression = np.where(support, gains, 0.0).min(axis=0) >= -0.015
    mean_gain = np.sum(gains, axis=0) / np.maximum(support.sum(0), 1)

    passed = mds_observable & (good_view.sum(axis=0) >= min_views) & no_regression & (mean_gain >= min_norm_gain)
    weights = np.where(passed, np.clip(mean_gain / 0.12, 0.0, 1.0), 0.0).astype(np.float32)

    obs_mask = support & mds_observable[None, :]
    info = dict(
        proposed=int(proposed.sum()),
        mds_observable=int(mds_observable.sum()),
        accepted=int(passed.sum()),
        median_du_px=float(np.median(du_arr[obs_mask])) if obs_mask.any() else None,
        median_e0_px=float(np.median(e0_arr[support & proposed[None, :] & test[None, :]]))
        if np.any(support & proposed[None, :] & test[None, :])
        else None,
    )
    return weights, info


def benchmark_b2():
    """Evaluate Anchor-PnP check-camera localization + MDS directional gate on 6 EndoEgoSim clips."""
    OUT.mkdir(parents=True, exist_ok=True)
    per_clip = {}
    totals = {k: {"acc": 0, "h": 0, "b": 0, "net": 0.0, "obs": 0} for k in ("phase_a", "pnp_only_old_gate", "b2_pnp_mds")}
    pose_rmse_before, pose_rmse_after = [], []
    rot_deg_before, rot_deg_after = [], []

    for seq in CLIPS:
        prior = STUDY / seq
        ref = ARCHIVE / seq
        report = json.loads((prior / "summary.json").read_text())
        fit, checks = map(np.array, (report["fit"], report["checks"][0]))
        units = float(report["scale_mm"])
        with np.load(Path("runs/endo4_comparison") / seq / "train.npz") as cache:
            rgb, depth, mask, K, camera, scale = [cache[k] for k in ("rgb", "depth", "mask", "K", "camera", "scale")]
        with np.load(Path("runs/dynamic_motion_oracle") / seq / "motion_inputs.npz") as inputs:
            xy, nodes = inputs["xy"], inputs["nodes"]
        with np.load(prior / "displacement.npz") as disp:
            motion = np.concatenate((np.zeros_like(disp["track"][:1]), disp["track"] / units))
        with np.load(CANDIDATES / seq / "audit.npz") as audit:
            delta = audit["delta"]
            proposed = audit["candidate"]
            labeled = audit["labeled"]
            helpful = audit["helpful"]
            harmful = audit["harmful"]
            gain_mm = audit["gain_mm"]

        shape = depth.shape[1:]
        surface = Surface(rgb, depth, mask, K, camera, nodes, motion, float(scale), 16000, reference_seed=True)
        saved = InverseSurfels.load(prior / "track_surfels.npz", K, shape)
        with torch.no_grad():
            for key, value in saved.params.items():
                surface.model.params[key].copy_(value)
        del saved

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
        _, est_noise = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, camera, anchors, float(scale))

        check_camera, check_field = interpolate_motion(fit, checks, camera, motion)
        _, check_noise = interpolate_motion(fit, checks, camera, est_noise)
        frames = np.stack([image(ref / "color" / f"{i:06}.png", shape) for i in checks]).astype(np.float32) / 255.0
        tracked, cycle = reference_tracks(np.concatenate((rgb[:1], frames)), xy, RAFT)

        # Ground-truth check poses strictly for pose-error evaluation
        gt_all = normalize_poses(np.loadtxt(ref / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])
        gt_checks = gt_all[checks]

        pnp_camera, pnp_diag = localize_check_poses(
            check_camera, nodes, xy, anchors, check_field, tracked[1:], cycle[1:], K, shape, float(scale)
        )

        def pose_err(est_p):
            t_err = np.sqrt(np.mean(np.sum((est_p[:, :3, 3] * units - gt_checks[:, :3, 3]) ** 2, axis=-1)))
            r_err = np.median(
                np.rad2deg(Rotation.from_matrix(est_p[:, :3, :3] @ gt_checks[:, :3, :3].transpose(0, 2, 1)).magnitude())
            )
            return float(t_err), float(r_err)

        t0_mm, r0_deg = pose_err(check_camera)
        t1_mm, r1_deg = pose_err(pnp_camera)
        pose_rmse_before.append(t0_mm)
        pose_rmse_after.append(t1_mm)
        rot_deg_before.append(r0_deg)
        rot_deg_after.append(r1_deg)

        vis0 = np.stack([surface.capture(p, f)[1] for p, f in zip(check_camera, check_field)])
        vis1 = np.stack([surface.capture(p, f)[1] for p, f in zip(pnp_camera, check_field)])

        w_a, info_a = verify_updates(
            nodes, xy, delta, proposed, tracked[1:], cycle[1:], check_camera, check_field, check_noise, vis0, K, agreement=True
        )
        w_pnp_old, info_po = verify_updates(
            nodes, xy, delta, proposed, tracked[1:], cycle[1:], pnp_camera, check_field, check_noise, vis1, K, agreement=True
        )
        w_b2, info_b2 = verify_b2(
            nodes, xy, delta, proposed, tracked[1:], cycle[1:], pnp_camera, check_field, check_noise, vis1, K
        )

        clip_rec = dict(
            sequence=seq,
            pose_rmse_mm=dict(interp=t0_mm, pnp=t1_mm),
            rot_deg=dict(interp=r0_deg, pnp=r1_deg),
            pnp_frames_accepted=sum(int(d["accepted"]) for d in pnp_diag),
            pnp_diag=pnp_diag,
            arms={},
        )
        for name, w, obs_n in (
            ("phase_a", w_a, info_a["checkable"]),
            ("pnp_only_old_gate", w_pnp_old, info_po["checkable"]),
            ("b2_pnp_mds", w_b2, info_b2["mds_observable"]),
        ):
            acc = (w > 0) & labeled
            h = int((acc & helpful).sum())
            b = int((acc & harmful).sum())
            net = float(gain_mm[acc].sum()) if acc.any() else 0.0
            clip_rec["arms"][name] = dict(obs=int(obs_n), acc=int((w > 0).sum()), helpful=h, harmful=b, net_mm=net)
            totals[name]["obs"] += int(obs_n)
            totals[name]["acc"] += int((w > 0).sum())
            totals[name]["h"] += h
            totals[name]["b"] += b
            totals[name]["net"] += net
        per_clip[seq] = clip_rec
        print(
            f"B2 {seq}: pose RMSE {t0_mm:.2f}->{t1_mm:.2f}mm (rot {r0_deg:.2f}->{r1_deg:.2f}deg, pnp={clip_rec['pnp_frames_accepted']}/3) | "
            f"PhaseA={clip_rec['arms']['phase_a']['acc']}(+{clip_rec['arms']['phase_a']['helpful']}/-{clip_rec['arms']['phase_a']['harmful']}) "
            f"PnP+Old={clip_rec['arms']['pnp_only_old_gate']['acc']}(+{clip_rec['arms']['pnp_only_old_gate']['helpful']}/-{clip_rec['arms']['pnp_only_old_gate']['harmful']}) "
            f"B2(PnP+MDS)={clip_rec['arms']['b2_pnp_mds']['acc']}(+{clip_rec['arms']['b2_pnp_mds']['helpful']}/-{clip_rec['arms']['b2_pnp_mds']['harmful']})",
            flush=True,
        )

    pooled = dict(
        median_pose_rmse_mm=dict(interp=float(np.median(pose_rmse_before)), pnp=float(np.median(pose_rmse_after))),
        median_rot_deg=dict(interp=float(np.median(rot_deg_before)), pnp=float(np.median(rot_deg_after))),
        arms=totals,
    )
    (OUT / "summary.json").write_text(json.dumps({"clips": per_clip, "pooled": pooled}, indent=2) + "\n")
    print("\n=== B2 POOLED (6 CLIPS) ===")
    print(f"Median check-pose RMSE: {pooled['median_pose_rmse_mm']['interp']:.2f} -> {pooled['median_pose_rmse_mm']['pnp']:.2f} mm")
    for k, v in totals.items():
        prec = "n/a" if (v["h"] + v["b"]) == 0 else f"{100*v['h']/(v['h']+v['b']):.1f}%"
        print(f"  {k:<20} obs={v['obs']:>4} acc={v['acc']:>3} (+{v['h']:>2}/-{v['b']:>2} prec={prec:>5} net={v['net']:>+6.1f}mm)")
    return pooled


if __name__ == "__main__":
    cv2.setNumThreads(2)
    benchmark_b2()
