"""EgoLite sequence priors and a low-dimensional material displacement field."""

import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
import torch

from geometry import project, sample
from pose_refine import real_flows


def ego_sequence(paths, intrinsics, root, checkpoint):
    # Pair inference uses RGB only. The upstream evaluation entry point reads pose labels.
    sys.path.insert(0, str(root))
    from endosim.lite.data import load_frames, scaled_K
    from endosim.lite.egolite import build_from_args, chain
    from endosim.lite.infer import _run_pairs, chained_rho
    from endosim.geometry.pose_graph import optimize_pose_graph

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_from_args(ckpt["args"])
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()
    rgb, ph, _ = load_frames([str(path) for path in paths])
    K = scaled_K(intrinsics, intrinsics["width"], intrinsics["height"])
    imgs = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2)
    height = torch.as_tensor(ph, device="cuda")[:, None]
    intr = torch.as_tensor(K, device="cuda")
    n = len(paths)
    with torch.inference_mode():
        starts = torch.arange(n - 1, device="cuda")
        adjacent = _run_pairs(model, imgs, height, intr, starts, starts + 1, 4)
        rho = chained_rho(adjacent, "one" if model.abs_depth else "pixel")
        poses = chain(adjacent["R"], adjacent["t"], rho).cpu().numpy().astype(float)
        gauge = np.r_[1., np.cumprod(rho.cpu().numpy())] * 50
        first = torch.arange(n - 2, device="cuda")
        skip = _run_pairs(model, imgs, height, intr, first, first + 2, 4)
        edges = {}
        for gap, priors in ((1, adjacent), (2, skip)):
            for i, (r, t) in enumerate(zip(priors["R"].cpu().numpy(), priors["t"].cpu().numpy())):
                relative = np.eye(4)
                relative[:3, :3], relative[:3, 3] = r, t * gauge[i] / 50
                edges[i, i + gap] = np.linalg.inv(relative)
        poses, _ = optimize_pose_graph(n, edges, init=poses, iters=12)
        poses[:, :3, 3] *= 50
        # EgoLite needs a target context for the last source depth.
        repeated = _run_pairs(model, imgs, height, intr, starts[-1:] + 1, starts[-1:], 1)
        depth = np.concatenate([adjacent["Z"].cpu().numpy(), repeated["Z"].cpu().numpy()])
        logits = torch.cat([adjacent["logits"], repeated["logits"]]).softmax(1).cpu().numpy()
        sigma = torch.cat([adjacent["logvar"], repeated["logvar"]]).exp().cpu().numpy()
    size = rgb.shape[2], rgb.shape[1]
    # Network outputs are centered on stride-8 cells. OpenCV linear resize preserves that convention.
    upsample = lambda maps: np.stack([cv2.resize(x, size, interpolation=cv2.INTER_LINEAR) for x in maps])
    return rgb, K, poses, upsample(depth) * gauge[:, None, None], upsample(logits[:, 0]), upsample(logits[:, 2]), upsample(sigma)


def reference_tracks(rgb, xy, checkpoint):
    pairs = [(0, i) for i in range(1, len(rgb))]
    flows = real_flows(np.clip(rgb * 255, 0, 255).astype(np.uint8), checkpoint, pairs=pairs)
    return match_reference(xy, flows, rgb.shape[1:3])


def match_reference(xy, flows, shape):
    xy = np.asarray(xy, np.float32)
    locations, error = [xy], [np.zeros(len(xy), np.float32)]
    for forward, backward in flows:
        delta = sample(forward, xy)
        target = xy + delta
        cycle = np.linalg.norm(delta + sample(backward, target), axis=-1)
        inside = ((target >= 2) & (target < np.asarray(shape[::-1]) - 2)).all(axis=-1)
        good = inside & (cycle < 1.4 + 0.02 * np.linalg.norm(delta, axis=-1))
        locations.append(np.where(good[:, None], target, np.nan))
        error.append(np.where(good, cycle, np.inf))
    return np.stack(locations), np.stack(error)


def xyz_from_pixels(uv, depth, K, pose):
    z = sample(depth, uv, cv2.INTER_NEAREST)
    camera = (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T) * z[:, None]
    return camera @ pose[:3, :3].T + pose[:3, 3]


def refine_cameras(poses, K, xyz, tracks, weights, observed, max_translation):
    """Weighted pose updates against the same material anchors over the whole window."""
    from scipy.optimize import least_squares

    result = poses.copy()
    for i in range(1, len(poses)):
        good = np.isfinite(tracks[i]).all(axis=-1) & (weights > 0.12)
        if good.sum() < 24:
            continue
        lookup = observed[i, good] + xyz[good]
        target = tracks[i, good]
        reliability = weights[good] ** 0.5
        base = poses[i]

        def residual(change):
            update = base.copy()
            update[:3, :3] = Rotation.from_rotvec(change[:3]).as_matrix() @ base[:3, :3]
            update[:3, 3] += change[3:]
            uv, _ = project(lookup, K, update)
            prior = change / np.r_[np.full(3, 0.05), np.full(3, max_translation)]
            return np.r_[((uv - target) * reliability[:, None]).ravel(), prior * 5]

        bounds = np.r_[np.full(3, 0.08), np.full(3, max_translation)]
        fit = least_squares(residual, np.zeros(6), bounds=(-bounds, bounds), loss="soft_l1", f_scale=1.5, max_nfev=16)
        result[i, :3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ base[:3, :3]
        result[i, :3, 3] += fit.x[3:]
    return result


def neighbors(nodes, points, count=8):
    distance, indices = cKDTree(nodes).query(points, k=min(count, len(nodes)))
    weights = 1 / (distance**2 + 3.0**2)
    weights /= weights.sum(axis=-1, keepdims=True)
    return indices, weights.astype(np.float32)


def warp_values(values, links):
    idx, weight = links
    return (values[idx] * weight[..., None]).sum(axis=-2)


def estimate_field(nodes, xy, tracks, errors, depth, K, poses, anchor, scale):
    n, count = tracks.shape[:2]
    observed = np.zeros((n, count, 3), np.float32)
    uncertainty = np.full((n, count), 0.07 * scale, np.float32)
    graph = neighbors(nodes, nodes, 12)
    for frame in range(1, n):
        uv = tracks[frame]
        observed_xyz = xyz_from_pixels(uv, depth[frame], K, poses[frame])
        displacement = observed_xyz - nodes
        view = observed_xyz - poses[frame, :3, 3]
        view /= np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-6)
        # Axial motion is weakly supported by image correspondence. Shrink its noisy depth component.
        axial = (np.sum(view * displacement, axis=1, keepdims=True)) * view
        displacement -= 0.65 * axial
        valid = np.isfinite(displacement).all(axis=1) & (np.linalg.norm(displacement, axis=1) < 0.32 * scale)
        good = np.where(valid, 1 / (0.6 + errors[frame]), 0)
        idx, weight = graph
        local = weight * good[idx]
        denom = np.maximum(local.sum(1), 0.005)
        clean = np.where(valid[:, None], displacement, 0)
        smoothed = (clean[idx] * local[..., None]).sum(1) / denom[:, None]
        observed[frame] = smoothed * (1 - anchor[:, None] ** 1.5)
        residual = np.linalg.norm(clean[idx] - smoothed[:, None], axis=-1)
        spread = (residual * local).sum(1) / denom
        uncertainty[frame] = np.where(denom > 0.05, scale * 0.012 + spread, scale * 0.10)
    observed = gaussian_filter1d(observed, 0.65, axis=0, mode="nearest")
    observed -= observed[0].copy()
    return observed, uncertainty


def interpolate_motion(source, targets, poses, field):
    rotation = Slerp(source, Rotation.from_matrix(poses[:, :3, :3]))(targets).as_matrix()
    right = np.searchsorted(source, targets, side="right").clip(1, len(source) - 1)
    left = right - 1
    a = (targets - source[left]) / (source[right] - source[left])
    output = np.tile(np.eye(4), (len(targets), 1, 1))
    output[:, :3, :3] = rotation
    output[:, :3, 3] = (1 - a[:, None]) * poses[left, :3, 3] + a[:, None] * poses[right, :3, 3]
    shape = (-1,) + (1,) * (field.ndim - 1)
    return output, (1 - a.reshape(shape)) * field[left] + a.reshape(shape) * field[right]
