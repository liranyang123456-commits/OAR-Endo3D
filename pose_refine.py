"""Refine calibrated cameras and dense depth using only original training RGB."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from geometry import project, sample


def real_flows(rgb, checkpoint, pairs=None):
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    weights = Raft_Small_Weights.DEFAULT if checkpoint is None else None
    model = raft_small(weights=weights, progress=False)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    images = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    h, w = rgb.shape[1:3]
    images = F.pad(images, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
    flows = []
    with torch.inference_mode():
        pairs = zip(range(len(rgb) - 1), range(1, len(rgb))) if pairs is None else pairs
        for i, j in pairs:
            pair = images[[i, j]]
            flow = model(pair, pair.flip(0), num_flow_updates=16)[-1]
            flows.append(flow[:, :, :h, :w].permute(0, 2, 3, 1).float().cpu().numpy())
    return flows


def rgb_tracks(rgb, valid, flows):
    tracks = []
    n = len(rgb)
    for i in range(n - 1):
        gray = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=220, qualityLevel=0.008, minDistance=6,
            mask=np.ascontiguousarray(valid[i].astype(np.uint8) * 255),
        )
        yy, xx = np.mgrid[7:gray.shape[0] - 7:11, 7:gray.shape[1] - 7:11]
        image = gray.astype(np.float32)
        mean = cv2.GaussianBlur(image, (9, 9), 0)
        variance = cv2.GaussianBlur(image**2, (9, 9), 0) - mean**2
        grid_ok = valid[i, yy, xx] & (variance[yy, xx] > 2.5)
        grid = np.column_stack([xx[grid_ok], yy[grid_ok]]).astype(np.float32)
        xy = np.concatenate([corners[:, 0], grid]) if corners is not None else grid
        if not len(xy):
            continue
        track = np.full((len(xy), n, 2), np.nan, dtype=np.float32)
        track[:, i] = xy
        alive = np.ones(len(xy), dtype=bool)
        for j in range(i, n - 1):
            fwd, rev = flows[j]
            step = sample(fwd, xy)
            new_xy = xy + step
            fb_error = np.linalg.norm(step + sample(rev, new_xy), axis=-1)
            inside = sample(valid[j + 1].astype(np.uint8), new_xy, cv2.INTER_NEAREST) > 0
            alive &= inside & (fb_error < 1.35 + 0.02 * np.linalg.norm(step, axis=-1))
            track[alive, j + 1] = new_xy[alive]
            xy = new_xy
            if not alive.any():
                break
        tracks.append(track[np.isfinite(track[..., 0]).sum(-1) >= 2])
    if not tracks:
        raise ValueError("No repeatable three-frame tracks in the training RGB")
    tracks = np.concatenate(tracks)
    count = np.isfinite(tracks[..., 0]).sum(-1)
    per_frame = np.isfinite(tracks[..., 0]).sum(0)
    if (count >= 3).sum() < 40 or np.any(per_frame < 15):
        raise ValueError(f"Insufficient RGB tracks: {(count >= 3).sum()} long tracks, per-frame {per_frame.tolist()}")
    if len(tracks) > 1600:
        # Keep tracks across the timeline, with deterministic sampling.
        likelihood = np.sqrt(count)
        idx = np.random.default_rng(24).choice(len(tracks), 1600, replace=False, p=likelihood / likelihood.sum())
        tracks = tracks[np.sort(idx)]
    return tracks


def rgb_pose_seed(tracks, depth, K, fallback):
    poses = [np.eye(4)]
    inv_K = np.linalg.inv(K)
    usable = 0
    for i in range(len(depth) - 1):
        both = np.isfinite(tracks[:, i:i + 2, 0]).all(axis=1)
        uv1, uv2 = tracks[both, i], tracks[both, i + 1]
        z = sample(depth[i], uv1, cv2.INTER_NEAREST)
        good = z > 0
        uv1, uv2, z = uv1[good], uv2[good], z[good]
        rel = np.linalg.inv(fallback[i + 1]) @ fallback[i]
        if len(z) >= 20:
            xyz = (np.column_stack([uv1, np.ones(len(uv1))]) @ inv_K.T) * z[:, None]
            ok, r, t, inlier = cv2.solvePnPRansac(
                np.ascontiguousarray(xyz), np.ascontiguousarray(uv2), K, None,
                iterationsCount=250, reprojectionError=1.75, flags=cv2.SOLVEPNP_EPNP,
            )
            if ok and inlier is not None and len(inlier) >= max(16, 0.25 * len(z)):
                used = inlier.ravel()
                r, t = cv2.solvePnPRefineLM(xyz[used], uv2[used], K, None, r, t)
                rel[:3, :3] = cv2.Rodrigues(r)[0]
                rel[:3, 3] = t.ravel()
                usable += 1
        poses.append(poses[-1] @ np.linalg.inv(rel))
    return np.stack(poses), usable


def initial_landmarks(tracks, K, poses, depth):
    inv_K = np.linalg.inv(K)
    w2c = np.linalg.inv(poses)
    visible = np.isfinite(tracks[..., 0])
    fallback_z = float(np.median(depth[depth > 0]))
    points = []
    for track, good in zip(tracks, visible):
        ids = np.flatnonzero(good)
        rays = np.column_stack([track[ids], np.ones(len(ids))]) @ inv_K.T
        world_rays = np.einsum("nij,nj->ni", poses[ids, :3, :3], rays)
        unit = world_rays / np.linalg.norm(world_rays, axis=1, keepdims=True)
        a, b = np.unravel_index(np.argmin(unit @ unit.T), (len(ids), len(ids)))
        z = float(sample(depth[ids[0]], track[ids[0], None], cv2.INTER_NEAREST)[0])
        base = z * world_rays[0] + poses[ids[0], :3, 3]
        if z <= 0:
            valid_z = depth[ids[0]][depth[ids[0]] > 0]
            z = float(np.median(valid_z)) if len(valid_z) else fallback_z
            base = z * world_rays[0] + poses[ids[0], :3, 3]
        if unit[a] @ unit[b] < np.cos(np.deg2rad(0.6)):
            q = cv2.triangulatePoints(K @ w2c[ids[a], :3], K @ w2c[ids[b], :3],
                                      track[ids[a], :, None].astype(float), track[ids[b], :, None].astype(float))[:, 0]
            if abs(q[3]) > 1e-9:
                point = q[:3] / q[3]
                depths = np.einsum("ij,ij->i", w2c[ids, 2, :3], point - poses[ids, :3, 3])
                if np.all(depths > 0.13 * z) and np.median(depths) < 5 * z:
                    base = point
        points.append(base)
    return np.stack(points)


def bundle_adjust(tracks, poses, depth, K):
    """Joint robust calibrated BA with the first pose and a translation norm fixing gauge."""
    poses = np.linalg.inv(poses[0]) @ poses
    w2c = np.linalg.inv(poses)
    n_camera = len(poses)
    n_params = (n_camera - 1) * 6
    obs = np.isfinite(tracks[..., 0])
    landmark_id, camera_id = np.nonzero(obs)
    xy = tracks[obs]
    points = initial_landmarks(tracks, K, poses, depth)
    cameras = np.column_stack([Rotation.from_matrix(w2c[1:, :3, :3]).as_rotvec(), w2c[1:, :3, 3]])
    gauge_index = int(np.argmax(np.linalg.norm(cameras[:, 3:], axis=-1)))
    gauge = float(np.linalg.norm(cameras[gauge_index, 3:]))
    if gauge < 1e-4:
        raise ValueError("Insufficient translational baseline for bundle adjustment")
    x0 = np.r_[cameras.ravel(), points.ravel()]
    z_floor = 0.06 * np.median(depth[depth > 0])

    def unpack(x):
        camera = np.concatenate([np.zeros((1, 6)), x[:n_params].reshape(-1, 6)])
        return camera, Rotation.from_rotvec(camera[:, :3]), x[n_params:].reshape(-1, 3)

    def residual(x):
        camera, rotation, world = unpack(x)
        p = rotation[camera_id].apply(world[landmark_id]) + camera[camera_id, 3:]
        z = p[:, 2]
        uv = (p @ K.T)[:, :2] / np.maximum(z[:, None], z_floor)
        cheirality = np.minimum(z / z_floor - 1, 0) * 12
        scale_constraint = 80 * (np.linalg.norm(camera[gauge_index + 1, 3:]) / gauge - 1)
        return np.r_[np.column_stack([uv - xy, cheirality]).ravel(), scale_constraint]

    sparsity = lil_matrix((len(xy) * 3 + 1, len(x0)), dtype=np.int8)
    for i, (cam, pid) in enumerate(zip(camera_id, landmark_id)):
        if cam:
            sparsity[3*i:3*i + 3, 6*(cam - 1):6*cam] = 1
        sparsity[3*i:3*i + 3, n_params + 3*pid:n_params + 3*pid + 3] = 1
    sparsity[-1, 6*gauge_index + 3:6*gauge_index + 6] = 1
    solver = least_squares(
        residual, x0, jac_sparsity=sparsity.tocsr(), x_scale="jac",
        loss="soft_l1", f_scale=1.5, max_nfev=85, ftol=1e-5,
    )
    initial_residual = np.linalg.norm(residual(x0)[:-1].reshape(-1, 3), axis=1)
    final_residual = np.linalg.norm(residual(solver.x)[:-1].reshape(-1, 3), axis=1)
    score = float(np.mean(np.minimum(final_residual, 8)))
    cameras, rotations, points = unpack(solver.x)
    w2c[:, :3, :3] = rotations.as_matrix()
    w2c[:, :3, 3] = cameras[:, 3:]
    stats = {
        "initial_median_error_px": float(np.median(initial_residual)),
        "final_median_error_px": float(np.median(final_residual)),
        "clipped_mean_error_px": score, "observations": int(len(xy)), "nfev": int(solver.nfev),
    }
    return np.linalg.inv(w2c), points, stats


def fixed_camera_landmarks(tracks, poses, depth, K):
    """Fit landmark positions with the original cameras held fixed."""
    points = initial_landmarks(tracks, K, poses, depth)
    landmark_id, camera_id = np.nonzero(np.isfinite(tracks[..., 0]))
    xy = tracks[landmark_id, camera_id]
    w2c = np.linalg.inv(poses)[camera_id, :3]
    z_floor = 0.06 * np.median(depth[depth > 0])

    def residual(x):
        p = np.einsum("nij,nj->ni", w2c[:, :, :3], x.reshape(-1, 3)[landmark_id]) + w2c[:, :, 3]
        z = p[:, 2]
        uv = (p @ K.T)[:, :2] / np.maximum(z[:, None], z_floor)
        return np.column_stack([uv - xy, 12 * np.minimum(z / z_floor - 1, 0)]).ravel()

    sparsity = lil_matrix((3 * len(xy), points.size), dtype=np.int8)
    for i, pid in enumerate(landmark_id):
        sparsity[3*i:3*i + 3, 3*pid:3*pid + 3] = 1
    solver = least_squares(
        residual, points.ravel(), jac_sparsity=sparsity.tocsr(), x_scale="jac",
        loss="soft_l1", f_scale=1.5, max_nfev=85, ftol=1e-5,
    )
    return solver.x.reshape(-1, 3), {
        "observations": len(xy), "nfev": int(solver.nfev),
        "initial_median_error_px": float(np.median(np.linalg.norm(residual(points.ravel()).reshape(-1, 3), axis=1))),
        "final_median_error_px": float(np.median(np.linalg.norm(solver.fun.reshape(-1, 3), axis=1))),
    }


def depth_supports(tracks, poses, points, depth, K):
    projections = [project(points, K, pose) for pose in poses]
    errors = [np.linalg.norm(uv - tracks[:, i], axis=-1) for i, (uv, _) in enumerate(projections)]
    agreements = [np.isfinite(err) & (err < 2.4) & (z > 0) for err, (_, z) in zip(errors, projections)]
    supports = []
    ratios = []
    for i, pose in enumerate(poses):
        _, z = projections[i]
        observed = tracks[:, i]
        err = errors[i]
        own_ray = points - pose[:3, 3]
        own_ray /= np.maximum(np.linalg.norm(own_ray, axis=-1, keepdims=True), 1e-8)
        parallax = np.zeros(len(points))
        for j, other in enumerate(poses):
            if i == j:
                continue
            ray = points - other[:3, 3]
            ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-8)
            angle = np.rad2deg(np.arccos((own_ray * ray).sum(-1).clip(-1, 1)))
            parallax = np.maximum(parallax, np.where(agreements[j], angle, 0))
        good = agreements[i] & (parallax > 0.9)
        prior = sample(depth[i], observed[good], cv2.INTER_NEAREST)
        ratio = z[good] / np.maximum(prior, 1e-8)
        support = prior > 0
        ratios.extend(ratio[support])
        supports.append((observed[good][support], ratio[support], err[good][support], parallax[good][support]))
    if len(ratios) < 50:
        raise ValueError("Not enough stable triangulated depths with real multiview parallax")
    return supports, float(np.median(ratios))


def update_depths(supports, gauge, depth, confidence, valid):
    h, w = depth.shape[1:]
    yy, xx = np.indices((h, w), dtype=np.float32)
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    out, updated_conf, counts = [], [], []
    for i, (xy, ratio, err, angle) in enumerate(supports):
        relative = np.log(ratio / gauge)
        keep = np.isfinite(relative) & (np.abs(relative) < np.log(4))
        initial = depth[i] * gauge
        if keep.sum() < 8:
            out.append(initial)
            updated_conf.append(confidence[i])
            counts.append({"tracks": int(keep.sum()), "influenced_pixels": 0})
            continue
        relative, xy = relative[keep], xy[keep]
        quality = np.clip(angle[keep] / 4, 0.15, 1) / (1 + err[keep])
        distance, idx = cKDTree(xy).query(pixels, k=min(len(xy), 12))
        radius = min(h, w) * 0.17
        weights = quality[idx] * np.exp(-0.5 * (distance / (radius * 0.52))**2)
        weights[distance > radius] = 0
        total = weights.sum(-1)
        influence = np.clip(total / 1.7, 0, 1).reshape(h, w)
        correction = (weights * relative[idx]).sum(-1) / np.maximum(total, 1e-9)
        z = initial * np.exp(correction.reshape(h, w) * influence)
        out.append(np.where(valid[i], z, 0))
        updated_conf.append(confidence[i] * (1 + 0.20 * influence))
        counts.append({"tracks": int(keep.sum()), "influenced_pixels": int(((influence > 0.2) & valid[i]).sum())})
    return np.stack(out).astype(np.float32), np.stack(updated_conf).astype(np.float32), {
        "relative_depth_scale": gauge, "frame_depth_support": counts,
    }


def refine_training_geometry(rgb, valid, K, poses, depth, confidence, raft_checkpoint, mode="joint"):
    cv2.setRNGSeed(24)
    tracks = rgb_tracks(rgb, valid, real_flows(rgb, raft_checkpoint))
    print(f"Real RGB tracks: {len(tracks)}, {np.isfinite(tracks[..., 0]).sum()} observations", flush=True)
    if mode == "depth":
        landmarks, stats = fixed_camera_landmarks(tracks, poses, depth, K)
        supports, gauge = depth_supports(tracks, poses, landmarks, depth, K)
        dense, conf, depth_stats = update_depths(supports, gauge, depth, confidence, valid)
        return poses, dense, conf, {"tracks": len(tracks), "fixed_camera_fit": stats, **depth_stats}

    rgb_seed, pnp_cameras = rgb_pose_seed(tracks, depth, K, poses)
    candidates, scores = {}, {}
    for name, seed in (("vggt", poses), ("rgb-pnp", rgb_seed)):
        cameras, world, stats = bundle_adjust(tracks, seed, depth, K)
        candidates[name] = (cameras, world)
        scores[name] = stats
        print(f"BA {name}: {stats}", flush=True)
    selected = min(scores, key=lambda name: scores[name]["clipped_mean_error_px"])
    refined, points = candidates[selected]
    diagnostics = {
        "tracks": len(tracks), "rgb_pnp_edges": pnp_cameras,
        "selected_ba_seed": selected, "bundle_adjustment": scores,
    }
    supports, gauge = depth_supports(tracks, refined, points, depth, K)
    if mode == "pose":
        # Express the BA translation in the original depth units without changing any depth pixels.
        refined[:, :3, 3] /= gauge
        return refined.astype(np.float32), depth, confidence, {**diagnostics, "ba_to_raw_depth_scale": 1 / gauge}
    dense, conf, depth_stats = update_depths(supports, gauge, depth, confidence, valid)
    return refined.astype(np.float32), dense, conf, {**diagnostics, **depth_stats}
