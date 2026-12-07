"""Dense multi-view triangulation from original, calibrated training RGB."""

import cv2
import numpy as np

from geometry import backproject, grid_rays, project, sample
from pose_refine import real_flows


def triangulate_depth(flow, reverse, first, second, rays, pixels, rgb_masks, K, scale):
    xy = pixels + flow
    reverse_error = np.linalg.norm(flow + sample(reverse, xy), axis=-1)
    valid = rgb_masks[0] & (sample(rgb_masks[1].astype(np.uint8), xy, cv2.INTER_NEAREST) > 0)
    valid &= reverse_error < 1.35 + 0.02 * np.linalg.norm(flow, axis=-1)

    origin = first[:3, 3]
    target = second[:3, 3]
    v = rays @ first[:3, :3].T
    u = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1) @ np.linalg.inv(K).T @ second[:3, :3].T
    vv, uu, vu = (v * v).sum(-1), (u * u).sum(-1), (u * v).sum(-1)
    denom = np.maximum(vv * uu - vu**2, 1e-10)
    valid &= denom > np.sin(np.deg2rad(0.9))**2 * vv * uu
    delta = target - origin
    z = ((v @ delta) * uu - (u @ delta) * vu) / denom
    xy_second, z_second = project(v * z[..., None] + origin, K, second)
    valid &= (z > 0.05 * scale) & (z < 4 * scale) & (z_second > 0)
    valid &= np.linalg.norm(xy_second - xy, axis=-1) < 1.6
    return np.where(valid, z, 0).astype(np.float32)


def depth_consensus(candidates, scale):
    depth = np.stack(candidates)
    # Choose the largest agreeing set across distinct source cameras.
    delta = np.abs(depth[:, None] - depth[None, :])
    tolerance = 0.07 * (depth[:, None] + depth[None, :]) / 2 + 0.008 * scale
    agrees = (depth[:, None] > 0) & (depth[None, :] > 0) & (delta <= tolerance)
    count = agrees.sum(axis=1)
    winner = np.argmax(count, axis=0)
    support = np.take_along_axis(agrees, winner[None, None], axis=0)[0]
    count = support.sum(axis=0)
    return np.where(count >= 2, (support * depth).sum(axis=0) / np.maximum(count, 1), 0).astype(np.float32)


def fuse_real_observations(rgb, valid, poses, K, scale, checkpoint):
    n = len(poses)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 3))]
    flows = real_flows(rgb, checkpoint, pairs)
    h, w = rgb.shape[1:3]
    yy, xx = np.indices((h, w), dtype=np.float32)
    pixels = np.stack([xx, yy], axis=-1)
    rays = grid_rays(K, (h, w))
    candidates = [[] for _ in poses]
    for (i, j), (flow, reverse) in zip(pairs, flows):
        candidates[i].append(triangulate_depth(flow, reverse, poses[i], poses[j], rays, pixels, (valid[i], valid[j]), K, scale))
        candidates[j].append(triangulate_depth(reverse, flow, poses[j], poses[i], rays, pixels, (valid[j], valid[i]), K, scale))
    depths = [depth_consensus(frame, scale) for frame in candidates]
    views = [(image.astype(np.float32) / 255, z, pose) for image, z, pose in zip(rgb, depths, poses)]
    return views, {"real_pairs": len(pairs), "real_depth_pixels": [int(np.count_nonzero(z)) for z in depths]}
