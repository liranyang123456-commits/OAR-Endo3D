"""B5: Dynamic fit-frame joint static-anchor Pose-Depth BA with pure-rotation degeneracy selection."""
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
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from dynamic_motion import ego_sequence, interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, normalize_poses
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, RAFT, STUDY
from geometry import project, sample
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

EGO = Path("/mnt/d/ego_motiion_Camera")
OUT = Path("runs/phase_b/b5_joint_ba")
CLIPS = (
    "seq_00900141",
    "seq_00900179",
    "seq_00900187",
    "seq_00900346",
    "seq_00900528",
    "seq_00900669",
)


def rotation_warp_canonical_depths(depth0, rot_poses, K):
    """
    Exact projective transfer of canonical frame-0 depth to rotated frames (t = 0).
    Eliminates per-frame monocular depth scale drift while preserving full multi-frame
    depth regularization across all fit views under pure rotation.
    """
    h, w = depth0.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    inv_K = np.linalg.inv(K.astype(np.float64))
    rays_t = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3) @ inv_K.T
    out = [depth0.astype(np.float32)]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    for i in range(1, len(rot_poses)):
        # Frame i ray mapped back to frame 0 via c2w rotation R_c2w = rot_poses[i][:3, :3]
        R_c2w = rot_poses[i, :3, :3].astype(np.float64)
        rays_0 = rays_t @ R_c2w.T
        z0_ray = rays_0[:, 2]
        valid = z0_ray > 1e-4
        u0 = np.where(valid, fx * rays_0[:, 0] / np.maximum(z0_ray, 1e-4) + cx, -1.0).reshape(h, w).astype(np.float32)
        v0 = np.where(valid, fy * rays_0[:, 1] / np.maximum(z0_ray, 1e-4) + cy, -1.0).reshape(h, w).astype(np.float32)
        z0_samp = cv2.remap(
            depth0.astype(np.float32), u0, v0, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        # Convert frame-0 z-coordinate to frame-i z-coordinate: X_0 = (z0 / z0_ray) * rays_0 -> z_i = (R_w2c @ X_0)_z = z0 / z0_ray
        z_i = np.where((z0_samp > 0) & valid.reshape(h, w), z0_samp / np.maximum(z0_ray.reshape(h, w), 1e-4), 0.0)
        out.append(z_i.astype(np.float32))
    return np.stack(out)


def scale_align_rotated_depths(depths, rot_poses, K):
    """
    Variance-minimizing projective depth fusion under pure rotation (t = 0):
    (1) Projectively transfers canonical depth[0] into rotated view i (z_warp);
    (2) Aligns frame i's monocular depth map to z_warp via a single robust median ratio s_i;
    (3) Averages the two unbiased estimators (0.5 * z_warp + 0.5 * s_i * depth[i]) on overlap
        and falls back to s_i * depth[i] at newly exposed borders (zero holes, half drift, half variance).
    """
    z_warp = rotation_warp_canonical_depths(depths[0], rot_poses, K)
    out = [depths[0].astype(np.float32)]
    for i in range(1, len(depths)):
        ok = (z_warp[i] > 0) & (depths[i] > 0) & np.isfinite(z_warp[i]) & np.isfinite(depths[i])
        if ok.sum() >= 50:
            s_i = float(np.clip(np.median(z_warp[i][ok] / depths[i][ok]), 0.5, 2.0))
        else:
            s_i = 1.0
        d_al = depths[i] * s_i
        out.append(np.where(ok, 0.5 * z_warp[i] + 0.5 * d_al, d_al).astype(np.float32))
    return np.stack(out)


def fit_pure_rotation_poses(nodes, fit_tracks, fit_cycles, anchors, init_poses, K):
    """Fit pure 3-DoF camera rotations (t = 0) per fit frame via Huber IRLS on anchor tracks."""
    n_frames = len(init_poses)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    rays = nodes.astype(np.float64) / np.maximum(np.linalg.norm(nodes, axis=-1, keepdims=True), 1e-6)
    rot_poses = [np.eye(4, dtype=np.float64)]
    frame_err = []

    for i in range(1, n_frames):
        obs = fit_tracks[i].astype(np.float64)
        fb = fit_cycles[i].astype(np.float64)
        ok = np.isfinite(obs).all(-1) & (fb < 2.5)
        if ok.sum() < 12:
            ok = np.isfinite(obs).all(-1)
        if ok.sum() < 6:
            p = np.eye(4, dtype=np.float64)
            p[:3, :3] = init_poses[i, :3, :3]
            rot_poses.append(p)
            frame_err.append(np.nan)
            continue

        r_ok, o_ok = rays[ok], obs[ok]
        w_ok = np.sqrt((0.25 + anchors[ok]) / (0.6**2 + np.minimum(fb[ok], 5.0) ** 2))
        w_ok = w_ok / np.maximum(np.median(w_ok), 1e-6)
        # Initialize rotation from EgoLite's w2c rotation
        R_init = np.linalg.inv(init_poses[i])[:3, :3]
        rv0 = Rotation.from_matrix(R_init).as_rotvec()

        def res(rv):
            R = Rotation.from_rotvec(rv).as_matrix()
            p_cam = r_ok @ R.T
            z = np.maximum(p_cam[:, 2], 1e-4)
            ru = w_ok * (fx * p_cam[:, 0] / z + cx - o_ok[:, 0])
            rv_ = w_ok * (fy * p_cam[:, 1] / z + cy - o_ok[:, 1])
            return np.concatenate([ru, rv_])

        sol = least_squares(res, rv0, loss="huber", f_scale=1.5, max_nfev=35)
        R_w2c = Rotation.from_rotvec(sol.x).as_matrix()
        p_cam = r_ok @ R_w2c.T
        uv = np.c_[fx * p_cam[:, 0] / np.maximum(p_cam[:, 2], 1e-4) + cx, fy * p_cam[:, 1] / np.maximum(p_cam[:, 2], 1e-4) + cy]
        frame_err.append(float(np.median(np.linalg.norm(uv - o_ok, axis=-1))))
        p_c2w = np.eye(4, dtype=np.float64)
        p_c2w[:3, :3] = R_w2c.T
        rot_poses.append(p_c2w)

    return np.stack(rot_poses).astype(np.float32), frame_err


def joint_pose_depth_ba(
    nodes,
    fit_tracks,
    fit_cycles,
    anchors,
    motion,
    init_poses,
    K,
    scale,
    *,
    max_landmarks=320,
):
    """
    Joint sparse static-anchor Pose + 1-DOF Canonical Ray-Depth Bundle Adjustment over fit frames.
    Frame 0 pose is fixed at I; global depth gauge is anchored via a soft log-depth prior on z0.
    """
    n_frames = len(init_poses)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    z0_all = np.linalg.norm(nodes, axis=-1).astype(np.float64)
    rays_all = nodes.astype(np.float64) / np.maximum(z0_all[:, None], 1e-6)

    # Select well-tracked high-anchor landmarks visible in >= 2 non-zero fit frames
    obs_valid = np.zeros((n_frames - 1, len(nodes)), dtype=bool)
    for k_i in range(n_frames - 1):
        f_i = k_i + 1
        obs_valid[k_i] = np.isfinite(fit_tracks[f_i]).all(-1) & (fit_cycles[f_i] < 2.0)
    vis_count = obs_valid.sum(axis=0)
    cand = np.flatnonzero((vis_count >= 2) & (z0_all > 0.1 * scale))
    if len(cand) < 15:
        return init_poses.copy(), [], dict(converged=False, reason="too_few_landmarks")

    # Prioritize static anchors with high multi-frame visibility
    score = vis_count[cand] * (0.3 + anchors[cand])
    chosen = cand[np.argsort(-score)[:max_landmarks]]
    n_lm = len(chosen)

    # Collect sparse observations (frame_k, lm_idx, u, v, weight, d3_motion)
    obs_f, obs_l, obs_u, obs_v, obs_w, obs_d = [], [], [], [], [], []
    for k_i in range(n_frames - 1):
        f_i = k_i + 1
        for l_idx, node_id in enumerate(chosen):
            if not obs_valid[k_i, node_id]:
                continue
            uv = fit_tracks[f_i, node_id]
            fb = float(fit_cycles[f_i, node_id])
            w = float(np.sqrt((0.25 + anchors[node_id]) / (0.6**2 + fb * fb)))
            obs_f.append(k_i)
            obs_l.append(l_idx)
            obs_u.append(float(uv[0]))
            obs_v.append(float(uv[1]))
            obs_w.append(w)
            obs_d.append(motion[f_i, node_id].astype(np.float64))

    obs_f = np.asarray(obs_f, dtype=int)
    obs_l = np.asarray(obs_l, dtype=int)
    obs_u = np.asarray(obs_u, dtype=np.float64)
    obs_v = np.asarray(obs_v, dtype=np.float64)
    obs_w = np.asarray(obs_w, dtype=np.float64)
    obs_w = obs_w / np.maximum(np.median(obs_w), 1e-6)
    obs_d = np.asarray(obs_d, dtype=np.float64)
    n_obs = len(obs_f)

    rays_c = rays_all[chosen]
    z0_c = z0_all[chosen]
    n_pose_params = 6 * (n_frames - 1)
    n_params = n_pose_params + n_lm

    # Parameter vector: [6*(T-1) w2c pose updates (rotvec, t), n_lm log-depth deltas]
    x0 = np.zeros(n_params, dtype=np.float64)
    R0_list, t0_list = [], []
    for k_i in range(n_frames - 1):
        w2c = np.linalg.inv(init_poses[k_i + 1].astype(np.float64))
        R0_list.append(w2c[:3, :3])
        t0_list.append(w2c[:3, 3])
        x0[6 * k_i : 6 * k_i + 3] = Rotation.from_matrix(w2c[:3, :3]).as_rotvec()
        x0[6 * k_i + 3 : 6 * k_i + 6] = w2c[:3, 3]

    # Sparsity pattern for fast Trust-Region Reflective sparse Jacobian
    n_res = 2 * n_obs + n_lm + n_pose_params
    J = lil_matrix((n_res, n_params), dtype=int)
    for m in range(n_obs):
        pf = 6 * obs_f[m]
        pl = n_pose_params + obs_l[m]
        J[2 * m, pf : pf + 6] = 1
        J[2 * m, pl] = 1
        J[2 * m + 1, pf : pf + 6] = 1
        J[2 * m + 1, pl] = 1
    for l_idx in range(n_lm):
        J[2 * n_obs + l_idx, n_pose_params + l_idx] = 1
    for p_idx in range(n_pose_params):
        J[2 * n_obs + n_lm + p_idx, p_idx] = 1

    # Soft priors: keep depth log-ratios bounded/scale-anchored and poses regularized around EgoLite
    w_depth_prior = 2.0
    w_rot_prior = 1.5
    w_trans_prior = 4.5 / max(scale, 1e-4)

    def residuals(x):
        Rs = [Rotation.from_rotvec(x[6 * k : 6 * k + 3]).as_matrix() for k in range(n_frames - 1)]
        ts = [x[6 * k + 3 : 6 * k + 6] for k in range(n_frames - 1)]
        log_dz = x[n_pose_params:]
        zs = z0_c * np.exp(np.clip(log_dz, -0.45, 0.45))

        out = np.empty(n_res, dtype=np.float64)
        for k in range(n_frames - 1):
            sel = obs_f == k
            if not sel.any():
                continue
            li = obs_l[sel]
            pts = zs[li, None] * rays_c[li] + obs_d[sel]
            pc = pts @ Rs[k].T + ts[k]
            zc = np.maximum(pc[:, 2], 1e-4)
            u_p = fx * pc[:, 0] / zc + cx
            v_p = fy * pc[:, 1] / zc + cy
            idx_m = np.flatnonzero(sel)
            out[2 * idx_m] = obs_w[sel] * (u_p - obs_u[sel])
            out[2 * idx_m + 1] = obs_w[sel] * (v_p - obs_v[sel])

        out[2 * n_obs : 2 * n_obs + n_lm] = w_depth_prior * log_dz
        p_diff = x[:n_pose_params] - x0[:n_pose_params]
        for k in range(n_frames - 1):
            out[2 * n_obs + n_lm + 6 * k : 2 * n_obs + n_lm + 6 * k + 3] = w_rot_prior * p_diff[6 * k : 6 * k + 3]
            out[2 * n_obs + n_lm + 6 * k + 3 : 2 * n_obs + n_lm + 6 * k + 6] = w_trans_prior * p_diff[6 * k + 3 : 6 * k + 6]
        return out

    lb = np.full(n_params, -np.inf)
    ub = np.full(n_params, np.inf)
    lb[n_pose_params:] = -0.35
    ub[n_pose_params:] = 0.35

    sol = least_squares(
        residuals,
        x0,
        jac_sparsity=J,
        bounds=(lb, ub),
        loss="huber",
        f_scale=1.5,
        max_nfev=35,
    )

    # Reconstruct c2w poses and gauge-anchored median residual per frame
    ba_poses = [np.eye(4, dtype=np.float64)]
    frame_err = []
    zs_opt = z0_c * np.exp(np.clip(sol.x[n_pose_params:], -0.35, 0.35))
    # Preserve canonical median depth gauge
    s_med = float(np.median(zs_opt / z0_c))
    for k in range(n_frames - 1):
        R_w2c = Rotation.from_rotvec(sol.x[6 * k : 6 * k + 3]).as_matrix()
        t_w2c = sol.x[6 * k + 3 : 6 * k + 6] / s_med
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        c2w = np.linalg.inv(w2c)
        ba_poses.append(c2w)

        sel = obs_f == k
        if sel.any():
            li = obs_l[sel]
            pts = (zs_opt[li] / s_med)[:, None] * rays_c[li] + obs_d[sel]
            pc = pts @ R_w2c.T + t_w2c
            zc = np.maximum(pc[:, 2], 1e-4)
            uv = np.c_[fx * pc[:, 0] / zc + cx, fy * pc[:, 1] / zc + cy]
            err = np.linalg.norm(uv - np.c_[obs_u[sel], obs_v[sel]], axis=-1)
            frame_err.append(float(np.median(err)))
        else:
            frame_err.append(np.nan)

    return np.stack(ba_poses).astype(np.float32), frame_err, dict(converged=True, n_landmarks=n_lm, n_obs=n_obs, s_med=s_med)


def fit_pose6_fixed_depth(nodes, fit_tracks, fit_cycles, anchors, motion, init_poses, K, scale):
    """Fit 6-DoF camera poses on FIXED depths z0 (36 DoF) for apples-to-apples comparison vs 3-DoF rotation (18 DoF)."""
    n_frames = len(init_poses)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    poses6 = [np.eye(4, dtype=np.float64)]
    frame_err = []
    for i in range(1, n_frames):
        obs = fit_tracks[i].astype(np.float64)
        fb = fit_cycles[i].astype(np.float64)
        ok = np.isfinite(obs).all(-1) & (fb < 2.5)
        if ok.sum() < 12:
            ok = np.isfinite(obs).all(-1)
        if ok.sum() < 6:
            poses6.append(init_poses[i].astype(np.float64))
            frame_err.append(np.nan)
            continue
        pts = (nodes[ok] + motion[i, ok]).astype(np.float64)
        o_ok = obs[ok]
        w_ok = np.sqrt((0.25 + anchors[ok]) / (0.6**2 + np.minimum(fb[ok], 5.0) ** 2))
        w_ok = w_ok / np.maximum(np.median(w_ok), 1e-6)
        w2c0 = np.linalg.inv(init_poses[i].astype(np.float64))
        rv0 = Rotation.from_matrix(w2c0[:3, :3]).as_rotvec()
        t0 = w2c0[:3, 3]
        x0 = np.concatenate([rv0, t0])

        def res(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix()
            pc = pts @ R.T + x[3:6]
            z = np.maximum(pc[:, 2], 1e-4)
            ru = w_ok * (fx * pc[:, 0] / z + cx - o_ok[:, 0])
            rv_ = w_ok * (fy * pc[:, 1] / z + cy - o_ok[:, 1])
            prior = np.concatenate([1.2 * (x[:3] - rv0), (3.0 / max(scale, 1e-4)) * (x[3:6] - t0)])
            return np.concatenate([ru, rv_, prior])

        sol = least_squares(res, x0, loss="huber", f_scale=1.5, max_nfev=35)
        R = Rotation.from_rotvec(sol.x[:3]).as_matrix()
        t = sol.x[3:6]
        pc = pts @ R.T + t
        uv = np.c_[fx * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + cx, fy * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + cy]
        frame_err.append(float(np.median(np.linalg.norm(uv - o_ok, axis=-1))))
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3], w2c[:3, 3] = R, t
        poses6.append(np.linalg.inv(w2c))
    return np.stack(poses6).astype(np.float32), frame_err


def select_and_refine_fit_poses(nodes, fit_tracks, fit_cycles, anchors, motion, init_poses, K, scale):
    """
    Apples-to-apples fixed-depth model selection (18-DoF pure rotation vs 36-DoF rigid 6-DoF poses)
    followed by Joint Pose-Depth BA only when genuine translational parallax is verified (100% unsupervised).
    """
    rot_poses, rot_errs = fit_pure_rotation_poses(nodes, fit_tracks, fit_cycles, anchors, init_poses, K)
    pose6_poses, pose6_errs = fit_pose6_fixed_depth(nodes, fit_tracks, fit_cycles, anchors, motion, init_poses, K, scale)

    # Measure EgoLite init reprojection on the exact same frames
    ego_errs = []
    for i in range(1, len(init_poses)):
        obs = fit_tracks[i]
        fb = fit_cycles[i]
        ok = np.isfinite(obs).all(-1) & (fb < 2.5)
        if ok.sum() < 6:
            ego_errs.append(np.nan)
            continue
        uv, z = project(nodes[ok] + motion[i, ok], K, init_poses[i])
        good = (z > 0) & np.isfinite(uv).all(-1)
        ego_errs.append(float(np.median(np.linalg.norm(uv[good] - obs[ok][good], axis=-1))) if good.any() else np.nan)

    med_rot = float(np.nanmedian(rot_errs)) if np.any(np.isfinite(rot_errs)) else np.inf
    med_ego = float(np.nanmedian(ego_errs)) if np.any(np.isfinite(ego_errs)) else np.inf
    med_pose6 = float(np.nanmedian(pose6_errs)) if np.any(np.isfinite(pose6_errs)) else np.inf

    # Apples-to-apples pure-rotation degeneracy test (both on FIXED depth z0!):
    # Adding 18 translation parameters must reduce median fit reprojection by >= 18% AND >= 0.30 px.
    # Pure rotation is accepted ONLY when pure 3-DoF rotation actually explains the flow well (med_rot <= 2.6 px);
    # otherwise (both models have high residual) we safely abstain and keep initial poses without triangulation.
    best_fixed_6dof = min(med_ego, med_pose6)
    has_translation = (best_fixed_6dof < 0.82 * med_rot) and ((med_rot - best_fixed_6dof) > 0.30)

    if (not has_translation) and (med_rot <= 2.6):
        mode = "pure_rotation"
        chosen_poses = rot_poses
        poses_changed = True
        med_ba = med_rot
        ba_meta = dict(skipped="pure_rotation")
    elif not has_translation:
        mode = "abstain_high_res"
        chosen_poses = init_poses.copy()
        poses_changed = False
        med_ba = med_ego
        ba_meta = dict(skipped="high_residual_both_models")
    else:
        mode = "joint_ba_6dof"
        ba_poses, ba_errs, ba_meta = joint_pose_depth_ba(
            nodes, fit_tracks, fit_cycles, anchors, motion, init_poses, K, scale
        )
        med_ba = float(np.nanmedian(ba_errs)) if np.any(np.isfinite(ba_errs)) else np.inf
        # Adopt BA poses only if fixed-depth 6-DoF refinement genuinely beats EgoLite (>0.15 px)
        if med_pose6 < med_ego - 0.15:
            chosen_poses = ba_poses
            poses_changed = True
        else:
            chosen_poses = init_poses.copy()
            poses_changed = False

    diag = dict(
        mode=mode,
        poses_changed=bool(poses_changed),
        med_rot_px=med_rot,
        med_ego_px=med_ego,
        med_pose6_px=med_pose6,
        med_ba_px=med_ba,
        ratio_6dof_over_rot=float(best_fixed_6dof / max(med_rot, 1e-6)),
        ba_meta=ba_meta,
    )
    return chosen_poses, diag


def benchmark_b5():
    """Run full B5 (Joint Fit-Frame Pose-Depth BA + Pure-Rotation Selection + B3 + B1) across all 6 clips."""
    OUT.mkdir(parents=True, exist_ok=True)
    per_clip = {}
    b3_old = json.loads(Path("runs/phase_b/b3_proposals/summary.json").read_text())["clips"]

    for seq in CLIPS:
        prior = STUDY / seq
        ref = ARCHIVE / seq
        report = json.loads((prior / "summary.json").read_text())
        fit, tests = map(np.array, (report["fit"], report["test"]))
        units = float(report["scale_mm"])

        base, fixed, seed_xy, xy, nodes, motion_orig, labels, _, test_fields_orig, test_cameras = load_base(seq)
        rgb, depth, mask, cam_orig = fixed["rgb"], fixed["depths"], fixed["masks"], fixed["poses"]
        K = base.model.K[0].cpu().numpy()
        scale = float(base.model.depth_scale)
        shape = depth.shape[1:]
        with np.load(CANDIDATES / seq / "depths.npz") as deps:
            truth = deps["reference"]

        # Exact fit-frame RAFT tracks + EgoLite anchors (zero check/test/GT data!)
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

        # B5: Unsupervised Pure-Rotation Degeneracy Selection + Joint Pose-Depth BA on fit frames
        cam_b5, b5_diag = select_and_refine_fit_poses(
            nodes, fit_tracks, fit_cycles, anchors, motion_orig, cam_orig, K, scale
        )

        # Ground-truth fit poses strictly for pose-error reporting
        gt_fit = normalize_poses(np.loadtxt(ref / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])[fit]

        def pose_metrics(poses_est):
            t_err = np.sqrt(np.mean(np.sum((poses_est[:, :3, 3] * units - gt_fit[:, :3, 3]) ** 2, axis=-1)))
            r_err = np.median(
                np.rad2deg(Rotation.from_matrix(poses_est[:, :3, :3] @ gt_fit[:, :3, :3].transpose(0, 2, 1)).magnitude())
            )
            return float(t_err), float(r_err)

        t_orig, r_orig = pose_metrics(cam_orig)
        t_b5, r_b5 = pose_metrics(cam_b5)

        if b5_diag["poses_changed"]:
            # Re-estimate regularized tissue displacement field coherently under the B5 refined fit poses!
            motion_b5, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_b5, anchors, scale)
            _, test_fields_b5 = interpolate_motion(fit, tests, cam_b5, motion_b5)
            # In pure-rotation mode (t=0), later frames add no stereo parallax while per-frame monocular
            # depth priors drift across rotations; project canonical depth[0] exactly via R_t to eliminate
            # cross-frame scale drift while preserving full multi-frame depth regularization.
            depths_b5 = (
                scale_align_rotated_depths(depth, cam_b5, K)
                if b5_diag["mode"] == "pure_rotation"
                else depth.copy()
            )
            # Train B5 base surface (identical 36-step budget, seed 14, same seed surfels!) on B5 poses + motion
            surf_b5 = Surface(rgb, depths_b5, mask, K, cam_b5, nodes, motion_b5, scale, 16000, reference_seed=True)
            fixed_b5 = dict(rgb=rgb, depths=depths_b5, masks=mask, poses=cam_b5, anchor=anchors, steps=36, seed=15, freeze_field=True)
            surf_b5.fit(rgb, depths_b5, mask, cam_b5, anchors, 36, 14, freeze_field=True)
        else:
            motion_b5 = motion_orig
            test_fields_b5 = test_fields_orig
            surf_b5 = copy.deepcopy(base)
            fixed_b5 = fixed

        # Build B1 bilateral graph on surf_b5
        means_b5 = surf_b5.model.params["means"].detach().cpu().numpy()
        quats_b5 = surf_b5.model.params["quats"].detach().cpu().numpy()
        uv_b5, _ = project(means_b5, K, cam_b5[0])
        seed_xy_b5 = np.rint(uv_b5).astype(int).clip([0, 0], [shape[1] - 1, shape[0] - 1])
        L_b5, edges_b5, ew_b5 = bilateral_surfel_graph(means_b5, quats_b5, depth[0], seed_xy_b5, scale)

        # Run B3 ray triangulation ONLY when B5 confirms genuine translational parallax (NOT pure-rotation!)
        if b5_diag["mode"] == "joint_ba_6dof":
            delta_b3, prop_b3, conf_b3, b3_stats = propose_multiframe_ray_triangulation(
                nodes, xy, fit_tracks, fit_cycles, cam_b5, motion_b5, anchors, K, scale
            )
            sel_b3 = np.flatnonzero(prop_b3)
        else:
            delta_b3 = np.zeros_like(nodes)
            prop_b3 = np.zeros(len(nodes), dtype=bool)
            sel_b3 = np.array([], dtype=int)
            b3_stats = dict(proposed=0, skipped_reason="pure_rotation_degeneracy")

        # 36-step continuation (total 72 steps matching Phase A zero-update continuation!)
        if len(sel_b3):
            c_ids, c_sh = map_nodes_to_surfels(surf_b5, sel_b3, delta_b3, nodes)
            df_b5, cf_b5 = solve_bilateral_field(L_b5, c_ids, c_sh, lam_anchor=0.50)
            act_b5 = np.flatnonzero(cf_b5 >= 0.05)
            kw_b5 = confidence_prior_weights(surf_b5, act_b5, cf_b5[act_b5], cam_b5, motion_b5, K, shape)
            m_b5_full = fit_b1(surf_b5, fixed_b5, df_b5, cf_b5, edges_b5, ew_b5, prior_keep_w=kw_b5)
        else:
            m_b5_full = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)

        # Also evaluate B5 pose-only (without B3 updates) for clean ablation
        m_b5_pose_only = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)

        # Matched Phase A zero-update continuation baseline (exact same 72 total steps!)
        means_a = base.model.params["means"].detach().cpu().numpy()
        quats_a = base.model.params["quats"].detach().cpu().numpy()
        _, edges_a, ew_a = bilateral_surfel_graph(means_a, quats_a, depth[0], seed_xy, scale)
        m_phase_a_zero = fit_b1(base, fixed, np.zeros_like(means_a), np.zeros(len(means_a), np.float32), edges_a, ew_a)

        def render_with(m, tf):
            return np.stack([m.capture(p, f)[1] * units for p, f in zip(test_cameras, tf)])

        z_base = render_with(m_phase_a_zero, test_fields_orig)
        z_b5_pose = render_with(m_b5_pose_only, test_fields_b5)
        z_b5_full = render_with(m_b5_full, test_fields_b5)

        common = (truth > 0) & (z_base > 0) & (z_b5_pose > 0) & (z_b5_full > 0)
        e_base = np.abs(z_base - truth)
        e_pose = np.abs(z_b5_pose - truth)
        e_full = np.abs(z_b5_full - truth)

        mae_base = float(e_base[common].mean())
        mae_pose = float(e_pose[common].mean())
        mae_full = float(e_full[common].mean())
        gain_pose = mae_base - mae_pose
        gain_full = mae_base - mae_full
        cov2_base = float(100.0 * ((truth > 0) & (z_base > 0) & (e_base <= 2.0)).sum() / (truth > 0).sum())
        cov2_full = float(100.0 * ((truth > 0) & (z_b5_full > 0) & (e_full <= 2.0)).sum() / (truth > 0).sum())

        per_clip[seq] = dict(
            b5_diag=b5_diag,
            b3_stats=b3_stats,
            fit_pose_rmse_mm=dict(orig=t_orig, b5=t_b5),
            fit_rot_deg=dict(orig=r_orig, b5=r_b5),
            surface_mae_mm=dict(
                phase_a_zero=mae_base,
                b5_pose_only=mae_pose,
                b5_b3_b1_full=mae_full,
                gain_pose_only=gain_pose,
                gain_full=gain_full,
                old_b3_b1_gain=b3_old[seq]["surface_mae_mm"]["gain_b3_b1"],
            ),
            correct_2mm_pct=dict(phase_a_zero=cov2_base, b5_b3_b1_full=cov2_full),
        )
        print(
            f"B5 {seq} [{b5_diag['mode']:<13} 6d/rot={b5_diag['ratio_6dof_over_rot']:.2f} chg={int(b5_diag['poses_changed'])}]: "
            f"pose {t_orig:.2f}->{t_b5:.2f}mm ({r_orig:.2f}->{r_b5:.2f}deg) | "
            f"B3_prop={len(sel_b3):>3} | "
            f"MAE {mae_base:.3f}->{mae_full:.3f}mm "
            f"(pose_gain={gain_pose:+.4f}, full_gain={gain_full:+.4f}, old_B3B1={b3_old[seq]['surface_mae_mm']['gain_b3_b1']:+.4f}) "
            f"2mm {cov2_base:.1f}%->{cov2_full:.1f}%",
            flush=True,
        )

    gains_pose = [per_clip[s]["surface_mae_mm"]["gain_pose_only"] for s in CLIPS]
    gains_full = [per_clip[s]["surface_mae_mm"]["gain_full"] for s in CLIPS]
    gains_old = [per_clip[s]["surface_mae_mm"]["old_b3_b1_gain"] for s in CLIPS]
    t_before = [per_clip[s]["fit_pose_rmse_mm"]["orig"] for s in CLIPS]
    t_after = [per_clip[s]["fit_pose_rmse_mm"]["b5"] for s in CLIPS]
    r_before = [per_clip[s]["fit_rot_deg"]["orig"] for s in CLIPS]
    r_after = [per_clip[s]["fit_rot_deg"]["b5"] for s in CLIPS]

    pooled = dict(
        fit_pose_rmse_median_mm=dict(orig=float(np.median(t_before)), b5=float(np.median(t_after))),
        fit_pose_rmse_mean_mm=dict(orig=float(np.mean(t_before)), b5=float(np.mean(t_after))),
        fit_rot_median_deg=dict(orig=float(np.median(r_before)), b5=float(np.median(r_after))),
        surface_gain_pose_only_mm=dict(median=float(np.median(gains_pose)), mean=float(np.mean(gains_pose))),
        surface_gain_full_mm=dict(
            median=float(np.median(gains_full)),
            mean=float(np.mean(gains_full)),
            wins=int(sum(g > 0 for g in gains_full)),
            non_negative=int(sum(g >= -0.01 for g in gains_full)),
        ),
        old_b3_b1_gain_mm=dict(median=float(np.median(gains_old)), mean=float(np.mean(gains_old))),
    )
    (OUT / "summary.json").write_text(json.dumps({"clips": per_clip, "pooled": pooled}, indent=2) + "\n")
    print("\n=== B5 POOLED (6 CLIPS) ===")
    print(f"Fit pose RMSE: median {pooled['fit_pose_rmse_median_mm']['orig']:.2f} -> {pooled['fit_pose_rmse_median_mm']['b5']:.2f} mm "
          f"(mean {pooled['fit_pose_rmse_mean_mm']['orig']:.2f} -> {pooled['fit_pose_rmse_mean_mm']['b5']:.2f} mm)")
    print(f"Fit rot err:   median {pooled['fit_rot_median_deg']['orig']:.2f} -> {pooled['fit_rot_median_deg']['b5']:.2f} deg")
    print(f"Old B3+B1 gain:     median {pooled['old_b3_b1_gain_mm']['median']:+.4f} mm | mean {pooled['old_b3_b1_gain_mm']['mean']:+.4f} mm")
    print(f"B5 Pose-only gain:  median {pooled['surface_gain_pose_only_mm']['median']:+.4f} mm | mean {pooled['surface_gain_pose_only_mm']['mean']:+.4f} mm")
    print(f"B5+B3+B1 Full gain: median {pooled['surface_gain_full_mm']['median']:+.4f} mm | mean {pooled['surface_gain_full_mm']['mean']:+.4f} mm "
          f"(positive on {pooled['surface_gain_full_mm']['wins']}/6 clips)")
    return pooled


if __name__ == "__main__":
    cv2.setNumThreads(2)
    benchmark_b5()
