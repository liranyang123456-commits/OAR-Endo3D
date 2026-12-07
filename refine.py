"""GS2Mesh-style virtual stereo, extended to multiple centers and baselines."""

from argparse import Namespace
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from geometry import backproject, project, sample


class DLNRMatcher:
    def __init__(self, root, checkpoint, iters):
        import torch

        sys.path.insert(0, str((root / "third_party" / "DLNR").resolve()))
        from core.dlnr import DLNR
        from core.utils.utils import InputPadder

        args = Namespace(
            corr_implementation="reg", corr_levels=4, corr_radius=4, dataset="things",
            hidden_dims=[128, 128, 128], mixed_precision=True, n_downsample=2,
            n_gru_layers=3, shared_backbone=False, slow_fast_gru=False, valid_iters=iters,
        )
        self.torch = torch
        self.padder = InputPadder
        self.iters = iters
        self.model = DLNR(args)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model.cuda().eval()

    def __call__(self, left, right):
        torch = self.torch
        with torch.inference_mode():
            a, b = [
                torch.as_tensor(rgb, dtype=torch.float32, device="cuda").permute(2, 0, 1)[None] * 255
                for rgb in (left, right)
            ]
            padder = self.padder(a.shape, divis_by=32)
            a, b = padder.pad(a, b)
            _, flow = self.model(a, b, iters=self.iters, test_mode=True)
            return -padder.unpad(flow.float()).reshape(left.shape[:2]).cpu().numpy()


class SGBMMatcher:
    """CPU stereo backend useful for smoke tests and a classical comparison."""

    def __call__(self, left, right):
        disparities = 16 * max(1, min(6, (left.shape[1] - 16) // 16))
        matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=disparities, blockSize=5,
            P1=8 * 25, P2=32 * 25, uniquenessRatio=8,
            speckleWindowSize=32, speckleRange=2, disp12MaxDiff=1,
        )
        gray = [cv2.cvtColor((image.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for image in (left, right)]
        return matcher.compute(*gray).astype(np.float32) / 16.0


def virtual_centers(poses, count):
    # Interpolate within the real trajectory, maintaining valid rotations.
    indices = np.arange(len(poses))
    query = np.linspace(0.25, len(poses) - 1.25, count)
    rotations = Slerp(indices, Rotation.from_matrix(poses[:, :3, :3]))(query).as_matrix()
    centers = np.stack([np.interp(query, indices, poses[:, axis, 3]) for axis in range(3)], axis=-1)
    result = np.repeat(np.eye(4, dtype=np.float32)[None], count, axis=0)
    result[:, :3, :3] = rotations
    result[:, :3, 3] = centers
    return result


def disparity_depth(disparity, focal, baseline, scene_depth, left_depth, right_depth):
    z = focal * baseline / np.maximum(disparity, 0.01)
    y, x = np.indices(disparity.shape, dtype=np.float32)
    right_xy = np.stack([x - disparity, y], axis=-1)
    right_covered = sample(right_depth, right_xy, cv2.INTER_NEAREST) > 0
    ok = (
        np.isfinite(z) & (disparity > 0.75) & right_covered & (left_depth > 0)
        & (z > 0.05 * scene_depth) & (z < 4 * scene_depth)
        & (np.abs(z - left_depth) < 0.28 * left_depth + 0.025 * scene_depth)
    )
    return np.where(ok, z, 0)


def appearance_features(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    local_mean = cv2.GaussianBlur(gray, (9, 9), 0)
    residual = gray - local_mean
    texture = np.sqrt(cv2.GaussianBlur(residual**2, (9, 9), 0))
    normalized = np.clip(residual / (texture + 0.02), -3, 3)
    stable = mask & (image.max(-1) < 0.985) & (gray > 0.04) & (texture > 0.008)
    return normalized, stable


def training_support(points, K, real, scene_depth):
    """Project candidates into original RGB frames and compare normalized texture."""
    count = np.zeros(points.shape[:-1], np.int16)
    total = np.zeros(points.shape[:-1], np.float32)
    square = np.zeros_like(total)
    for pose, depth, feature, mask in real:
        xy, z = project(points, K, pose)
        ref_depth = sample(depth, xy, cv2.INTER_NEAREST)
        supported = (
            (z > 0) & (ref_depth > 0)
            & (np.abs(z - ref_depth) <= 0.10 * z + 0.025 * scene_depth)
            & (sample(mask.astype(np.uint8), xy, cv2.INTER_NEAREST) > 0)
        )
        gray = np.where(supported, sample(feature, xy), 0)
        count += supported
        total += gray
        square += gray**2
    mean = total / np.maximum(count, 1)
    deviation = np.sqrt(np.maximum(square / np.maximum(count, 1) - mean**2, 0))
    return count, deviation


def coverage_checked_depth(pred, original, K, pose, real, scene_depth):
    observed, residual = training_support(backproject(pred, K, pose), K, real, scene_depth)
    base_observed, base_residual = training_support(backproject(original, K, pose), K, real, scene_depth)
    return (pred > 0) & (observed >= 2) & (residual < 0.40) & (
        (base_observed < 2) | (residual <= base_residual + 0.025)
    )


def training_views(model, poses, rgb, valid):
    views = []
    for image, pose, mask in zip(rgb, poses, valid):
        _, depth = model.capture(pose)
        views.append((image, np.where(mask, depth, 0), pose))
    return views


def render_and_propose(model, K, poses, rgb, valid, matcher, count, out_dir, *, shared_light=False):
    out_dir = Path(out_dir)
    virtual_dir = out_dir / "virtual"
    virtual_dir.mkdir(exist_ok=True)
    scale = model.depth_scale
    real_views, real = training_views(model, poses, rgb, valid), []
    for (image, depth, pose), mask in zip(real_views, valid):
        feature, textured = appearance_features(image, mask)
        real.append((pose, depth, feature, textured))

    all_poses, baseline_views, raw_views, checked_views, diagnostics = [], [], [], [], []
    for i, pose in enumerate(virtual_centers(poses, count)):
        left, original = model.capture(pose)
        all_poses.append(pose)
        proposals = []
        for j, ratio in enumerate((0.042, 0.080)):
            baseline = ratio * scale
            right_pose = pose.copy()
            right_pose[:3, 3] += pose[:3, 0] * baseline
            all_poses.append(right_pose)
            right, right_depth = model.capture(right_pose, light_pose=pose) if shared_light else model.capture(right_pose)
            disparity = matcher(left, right)
            proposals.append(disparity_depth(disparity, K[0, 0], baseline, scale, original, right_depth))
            cv2.imwrite(str(virtual_dir / f"{i:02d}_right{j + 1}.png"), cv2.cvtColor((right.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        a, b = proposals
        agree = (a > 0) & (b > 0) & (np.abs(a - b) <= 0.09 * original + 0.016 * scale)
        candidate = np.where(agree, (a + b) / 2, 0)
        accepted = coverage_checked_depth(candidate, original, K, pose, real, scale)
        baseline_views.append((left, original, pose))
        raw_views.append((left, np.where(agree, 0.70 * candidate + 0.30 * original, original), pose))
        checked_views.append((left, np.where(accepted, 0.70 * candidate + 0.30 * original, original), pose))
        cv2.imwrite(str(virtual_dir / f"{i:02d}_center.png"), cv2.cvtColor((left.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        np.savez_compressed(virtual_dir / f"{i:02d}_depth.npz", original=original, stereo=candidate, accepted=accepted)
        record = {
            "center": i, "renderer_depth_pixels": int((original > 0).sum()),
            "consensus_pixels": int(agree.sum()), "accepted_pixels": int(accepted.sum()),
        }
        diagnostics.append(record)
        print(f"Virtual center {i + 1}/{count}: {record['consensus_pixels']} candidates, {record['accepted_pixels']} accepted", flush=True)

    np.save(virtual_dir / "c2w.npy", np.stack(all_poses))
    return {
        "baseline": real_views,
        "render_only": real_views + baseline_views,
        "virtual_unchecked": real_views + raw_views,
        "virtual_checked": real_views + checked_views,
    }, diagnostics
