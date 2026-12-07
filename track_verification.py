"""Verify virtual depth proposals with out-of-fit images and spatially reserved tracks."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from geometry import grid_rays, project, sample
from pose_refine import real_flows
from real_mvs import triangulate_depth
from refine import appearance_features

TRACK_THRESHOLD = 0.08


def track_update(original, proposal, score, *, continuous=False):
    """Reuse the same proposal with hard acceptance or a positive-evidence ramp."""
    valid = np.isfinite(score) & np.isfinite(proposal) & np.isfinite(original) & (proposal > 0) & (original > 0)
    if continuous:
        strength = np.clip(score[valid] / (2 * TRACK_THRESHOLD), 0, 1).astype(original.dtype)
    else:
        valid &= score >= TRACK_THRESHOLD
        strength = 1.0
    updated = original.copy()
    updated[valid] += (0.70 * strength) * (proposal[valid] - original[valid])
    return updated


def pixel_roles(shape):
    yy, xx = np.indices(shape)
    rx, ry = xx % 24, yy % 24
    interior = (rx >= 2) & (rx < 22) & (ry >= 2) & (ry < 22)
    registration = (xx // 24 + yy // 24) % 2 == 0
    return interior & registration, interior & ~registration


def registration_matches(depth, pose, flow, backward, pixels, rays, source_mask, target_mask):
    target = pixels + flow
    roundtrip = np.linalg.norm(flow + sample(backward, target), axis=-1)
    valid = source_mask & (depth > 0) & (roundtrip < 1.5)
    valid &= sample(target_mask.astype(np.uint8), target, cv2.INTER_NEAREST) > 0
    sparse = np.zeros_like(valid)
    sparse[1::4, 1::4] = True
    return (rays * depth[..., None])[valid & sparse] @ pose[:3, :3].T + pose[:3, 3], target[valid & sparse]


def camera_projection(points, rvec, tvec, K):
    coordinates, jacobian = cv2.projectPoints(np.ascontiguousarray(points, dtype=np.float64), rvec, tvec, K, None)
    return coordinates[:, 0], jacobian[:, :6].reshape(-1, 2, 6)


def localize_camera(groups, K, scale):
    available = [(x, u) for x, u in groups if len(x) >= 8]
    if not available:
        return None
    points, pixels = (np.concatenate(items) for items in zip(*available))
    estimates = []
    for x, u in [*available, (points, pixels)]:
        ok, r, t, inliers = cv2.solvePnPRansac(x, u, K, None, iterationsCount=180,
                                               reprojectionError=3.0, flags=cv2.SOLVEPNP_EPNP)
        if ok and inliers is not None and len(inliers) >= 20:
            estimates.append(np.r_[r.ravel(), t.ravel()])
    if not estimates:
        return None

    def fit_error(parameters):
        r, t = parameters[:3], parameters[3:]
        projection, _ = camera_projection(points, r, t, K)
        return np.linalg.norm(projection - pixels, axis=1)

    initial = min(estimates, key=lambda q: np.mean(np.minimum(fit_error(q), 12)))
    inliers = fit_error(initial) < 3.5
    if inliers.sum() < 20:
        return None
    r, t = cv2.solvePnPRefineLM(np.ascontiguousarray(points[inliers]), np.ascontiguousarray(pixels[inliers]),
                              K, None, initial[:3].copy(), initial[3:].copy())
    r, t = r.ravel(), t.ravel()
    projection, jacobian = camera_projection(points[inliers], r, t, K)
    residual = projection - pixels[inliers]
    noise = max(0.8, float(np.median(np.linalg.norm(residual, axis=-1))))
    jacobian = jacobian.reshape(-1, 6)
    covariance = noise**2 * np.linalg.pinv(jacobian.T @ jacobian, rcond=1e-10)
    covariance += np.diag([0.003**2] * 3 + [(0.004 * scale)**2] * 3)
    if len(estimates) > 1:
        # Disagreement between anchors approximates systematic localization error.
        offsets = np.asarray(estimates) - np.r_[r, t]
        nearby = np.linalg.norm(offsets[:, :3], axis=-1) < 0.30
        if nearby.any():
            offsets = offsets[nearby]
            covariance += offsets.T @ offsets / len(offsets)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(r)[0].T
    pose[:3, 3] = -pose[:3, :3] @ t
    return pose, r, t, covariance, int(inliers.sum()), noise


def build_tracks(train_rgb, verify_rgb, train_ids, verify_ids, valid, K, state, checkpoint):
    cv2.setRNGSeed(42)
    shape = valid.shape
    n = len(train_ids)
    register, validate = pixel_roles(shape)
    rgb = np.concatenate([train_rgb, verify_rgb])
    masks = [appearance_features(im.astype(np.float32) / 255, valid)[1] for im in rgb]
    localization = []
    for j, fid in enumerate(verify_ids):
        closest = np.argsort(np.abs(np.asarray(train_ids) - fid), kind="stable")[:2]
        localization.extend([(int(i), n + j) for i in closest])
    validation = [(i, j) for i in range(len(verify_ids)) for j in range(i + 1, min(i + 3, len(verify_ids)))]
    flows = real_flows(rgb, checkpoint, localization + [(n + i, n + j) for i, j in validation])
    yy, xx = np.indices(shape, dtype=np.float32)
    pixels = np.stack([xx, yy], axis=-1)
    rays = grid_rays(K, shape)
    scale = float(state["depth_scale"])
    groups = [[] for _ in verify_ids]
    for (i, j), (flow, backward) in zip(localization, flows):
        groups[j - n].append(registration_matches(state["depth"][i], state["c2w"][i],
                                                  flow, backward, pixels, rays, masks[i], masks[j] & register))
    cameras = [localize_camera(group, K, scale) for group in groups]
    tracks = []
    sparse = np.zeros(shape, dtype=bool)
    sparse[1::3, 1::3] = True
    for (i, j), (flow, backward) in zip(validation, flows[len(localization):]):
        a, b = cameras[i], cameras[j]
        if a is None or b is None:
            continue
        a_mask, b_mask = masks[n + i] & validate, masks[n + j] & validate
        z = triangulate_depth(flow, backward, a[0], b[0], rays, pixels, (a_mask, b_mask), K, scale)
        good = (z > 0) & sparse
        if not good.any():
            continue
        x = (rays[good] * z[good, None]) @ a[0][:3, :3].T + a[0][:3, 3]
        u, v = pixels[good], (pixels + flow)[good]
        roundtrip = np.linalg.norm(flow[good] + sample(backward, v), axis=-1)
        tracks.append((x, u, v, roundtrip, a, b))
    return tracks, cameras, {
        "verification_ids": list(verify_ids),
        "localized": [camera is not None for camera in cameras],
        "pnp_inliers": [camera[4] if camera is not None else 0 for camera in cameras],
        "pnp_median_error_px": [camera[5] if camera is not None else None for camera in cameras],
        "verification_pairs": len(tracks),
        "verification_tracks": sum(len(t[0]) for t in tracks),
    }


def residuals(before, after, world, observed, flow_error, camera, K):
    pose, r, t, covariance, _, _ = camera
    old, z_old = project(before, K, pose)
    new, z_new = project(after, K, pose)
    _, jacobian = camera_projection(world, r, t, K)
    variance = np.einsum("nai,ij,naj->n", jacobian, covariance, jacobian) / 2
    sigma = np.sqrt(0.8**2 + flow_error**2 + np.maximum(variance, 0))
    e0 = np.linalg.norm(old - observed, axis=-1) / sigma
    e1 = np.linalg.norm(new - observed, axis=-1) / sigma
    valid = (z_old > 0) & (z_new > 0) & (sigma < 12)
    return e0, e1, valid


def score_proposals(original, candidate, pose, K, tracks, scale):
    """Score both hypotheses on the same visible real track observations."""
    h, w = original.shape
    inverse_K = np.linalg.inv(K)
    locations, track_scores, local_depths = [], [], []
    raw = (original > 0) & (candidate > 0)
    scores = np.full((h, w), np.nan, dtype=np.float32)
    if not tracks or not raw.any():
        return scores

    projected = [project(t[0], K, pose) for t in tracks]
    width_bins = (w + 3) // 4
    front = np.full(((h + 3) // 4) * width_bins, np.inf)
    observations = []
    for uv, z in projected:
        good = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
        good &= (uv[:, 1] >= 0) & (uv[:, 1] < h) & (z > 0)
        cells = (uv[good, 1] // 4).astype(int) * width_bins + (uv[good, 0] // 4).astype(int)
        np.minimum.at(front, cells, z[good])
        observations.append((good, cells))

    for (world, u, v, flow_error, a, b), (uv, z), (good, cells) in zip(tracks, projected, observations):
        indices = np.flatnonzero(good)[z[good] <= front[cells] + 0.025 * scale + 0.03 * z[good]]
        xy = uv[indices]
        old_z = sample(original, xy, cv2.INTER_NEAREST)
        target = sample(candidate, xy, cv2.INTER_NEAREST)
        enabled = (old_z > 0) & (target > 0)
        indices, xy = indices[enabled], xy[enabled]
        if not len(indices):
            continue
        old_z, target = old_z[enabled], target[enabled]
        ray = np.column_stack([xy, np.ones(len(xy))]) @ inverse_K.T @ pose[:3, :3].T
        before = ray * old_z[:, None] + pose[:3, 3]
        after = ray * (0.30 * old_z + 0.70 * target)[:, None] + pose[:3, 3]
        a0, a1, av = residuals(before, after, world[indices], u[indices], flow_error[indices], a, K)
        b0, b1, bv = residuals(before, after, world[indices], v[indices], flow_error[indices], b, K)
        good = av & bv & (np.minimum(np.maximum(a0, b0), np.maximum(a1, b1)) < 3)
        loss0 = np.hypot(1, a0) + np.hypot(1, b0)
        loss1 = np.hypot(1, a1) + np.hypot(1, b1)
        locations.append(xy[good])
        track_scores.append((loss0 - loss1)[good])
        local_depths.append(old_z[good])

    if not locations or not any(len(p) for p in locations):
        return scores
    supports = np.concatenate(locations)
    source_score = np.concatenate(track_scores)
    source_depth = np.concatenate(local_depths)
    y, x = np.nonzero(raw)
    distance, index = cKDTree(supports).query(np.column_stack([x, y]), k=min(len(supports), 10))
    if distance.ndim == 1:
        return scores
    close = (distance <= 9) & (np.abs(source_depth[index] - original[y, x, None]) < 0.035 * scale)
    weight = np.where(close, np.exp(-0.5 * (distance / 4)**2), 0)
    enough = close.sum(axis=-1) >= 3
    aggregate = (weight * source_score[index]).sum(axis=-1) / np.maximum(weight.sum(axis=-1), 1e-12)
    scores[y[enough], x[enough]] = aggregate[enough]
    return scores
