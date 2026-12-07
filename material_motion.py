"""Estimate tissue displacement from RGB tracks in the first camera gauge."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from dynamic_motion import neighbors
from geometry import project, sample


def estimate_track_motion(nodes, tracks, cycles, depth, K, poses, anchor, scale):
    """Filter camera-compensated track residuals before lifting them into 3D."""
    idx, spatial = neighbors(nodes, nodes, 16)
    field = np.zeros((len(poses), len(nodes), 3), np.float32)
    variance = np.full(field.shape[:2], (0.05 * scale) ** 2, np.float32)
    for frame in range(1, len(poses)):
        pose, uv = poses[frame], tracks[frame]
        stationary_xy, stationary_depth = project(nodes, K, pose)
        innovation = uv - stationary_xy
        z = sample(depth[frame], uv, cv2.INTER_LINEAR)
        valid = np.isfinite(innovation).all(axis=-1) & (stationary_depth > 0) & (z > 0)
        innovation = np.where(valid[:, None], innovation, 0)
        support = valid * np.exp(-0.5 * (cycles[frame] / 1.2) ** 2)
        # Anchor residuals estimate the common image-space drift and frame-depth bias.
        anchors = valid & (anchor > 0.35) & (cycles[frame] < 1.)
        depth_change = np.log(np.maximum(z, 1e-5) / np.maximum(stationary_depth, 1e-5))
        if anchors.sum() >= 24:
            innovation -= np.median(innovation[anchors], axis=0)
            depth_change -= np.median(depth_change[anchors])
        else:
            # A frame-wide scale change is weakly observable without stable tissue.
            depth_change[:] = 0
        weights = spatial * support[idx]
        support_mass = weights.sum(1)
        weights /= np.maximum(support_mass[:, None], 1e-6)
        motion = (weights[..., None] * innovation[idx]).sum(1)
        spread = np.sqrt((weights * ((innovation[idx] - motion[:, None]) ** 2).sum(-1)).sum(-1))
        pixels = np.linalg.norm(motion, axis=-1)
        shrink = np.maximum(0, 1 - (0.85 + 0.6 * spread) / np.maximum(pixels, 1e-5))
        confidence = np.clip(support_mass / 0.65, 0, 1) * (1 - 0.8 * anchor)
        tangent_xy = motion * (0.60 * confidence * shrink)[:, None] * stationary_depth[:, None] / np.diag(K)[:2]
        tangent = np.c_[tangent_xy, np.zeros(len(nodes))]
        local_depth = (weights * np.clip(depth_change[idx], -0.08, 0.08)).sum(1)
        world_ray = nodes - pose[:3, 3]
        # Depth provides a weak axial cue, downweighted where the track is close to stationary.
        axial = 0.18 * (confidence * shrink * local_depth)[:, None] * world_ray
        field[frame] = tangent @ pose[:3, :3].T + axial
        pixel_noise = (0.8 + spread) * np.maximum(stationary_depth, 0) / K[0, 0]
        variance[frame] = (0.012 * scale) ** 2 + pixel_noise**2 + ((1 - confidence) * 0.035 * scale) ** 2
    field = gaussian_filter1d(field, 0.75, axis=0, mode="nearest")
    field -= field[0].copy()
    return field, np.sqrt(variance)
