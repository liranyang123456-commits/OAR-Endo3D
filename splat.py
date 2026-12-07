"""VGGT initialization and a small fixed-camera gsplat 2DGS fit."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from geometry import backproject


@torch.inference_mode()
def initialize(rgb, checkpoint):
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if checkpoint:
        from safetensors.torch import load_file

        model = VGGT(enable_point=False, enable_track=False)
        result = model.load_state_dict(load_file(str(checkpoint)), strict=False)
        if result.missing_keys or any(
            not key.startswith(("point_head.", "track_head.")) for key in result.unexpected_keys
        ):
            raise ValueError(f"Unexpected VGGT checkpoint keys: {result}")
    else:
        model = VGGT.from_pretrained("facebook/VGGT-1B")
        model.point_head = model.track_head = None
    model = model.eval().cuda()
    images = torch.from_numpy(rgb).cuda().float().permute(0, 3, 1, 2) / 255.0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(images)
        w2c, predicted_K = pose_encoding_to_extri_intri(output["pose_enc"], rgb.shape[1:3])
    w2c = w2c[0].float().cpu().numpy()
    homogeneous = np.broadcast_to(np.eye(4, dtype=np.float32), (len(rgb), 4, 4)).copy()
    homogeneous[:, :3, :] = w2c
    c2w = np.linalg.inv(homogeneous)
    if not np.isfinite(c2w).all():
        raise ValueError("VGGT returned invalid camera matrices")
    return (
        c2w,
        output["depth"][0, ..., 0].float().cpu().numpy(),
        output["depth_conf"][0].float().cpu().numpy(),
        predicted_K[0].float().cpu().numpy(),
    )


def seed_surfels(rgb, depths, conf, K, c2w, max_points):
    chunks = []
    for image, depth, confidence, pose in zip(rgb, depths, conf, c2w):
        world = backproject(depth, K, pose)
        dx = world[1:-1, 2:] - world[1:-1, :-2]
        dy = world[2:, 1:-1] - world[:-2, 1:-1]
        normals = np.cross(dx, dy)
        magnitude = np.linalg.norm(normals, axis=-1)
        good = (
            (depth[1:-1, 1:-1] > 0)
            & (depth[1:-1, 2:] > 0) & (depth[1:-1, :-2] > 0)
            & (depth[2:, 1:-1] > 0) & (depth[:-2, 1:-1] > 0)
            & (magnitude > 1e-10) & np.isfinite(magnitude)
        )
        score = confidence[1:-1, 1:-1]
        if good.any():
            good &= score >= np.quantile(score[good], 0.18)
        chunks.append((
            world[1:-1, 1:-1][good], normals[good] / magnitude[good, None],
            image[1:-1, 1:-1][good], depth[1:-1, 1:-1][good],
        ))
    xyz, normal, color, z = [np.concatenate(group) for group in zip(*chunks)]
    if len(xyz) < 100:
        raise ValueError("VGGT depth could not initialize enough valid surfels")
    count = min(max_points, len(xyz))
    chosen = np.random.default_rng(12).choice(len(xyz), count, replace=False)
    xyz, normal, color, z = xyz[chosen], normal[chosen], color[chosen], z[chosen]
    # A two-sided disk has the same geometry with its normal flipped.
    normal *= np.where(normal[:, 2] < 0, -1, 1)[:, None]
    axis = np.stack([-normal[:, 1], normal[:, 0], np.zeros(len(normal))], axis=-1)
    quat = np.concatenate([1 + normal[:, 2:3], axis], axis=-1)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    scale = np.clip(z / K[0, 0] * 2.8, np.median(z) * 0.001, np.median(z) * 0.03)
    return {
        "means": xyz, "quats": quat, "log_scales": np.log(np.repeat(scale[:, None], 3, axis=1)),
        "opacity_logits": np.full(count, 0.65), "color_logits": np.log(color.clip(0.005, 0.995) / (1 - color.clip(0.005, 0.995))),
    }


class Surfels:
    def __init__(self, state, depth_scale, K, image_shape, training=False):
        self.params = {
            name: torch.tensor(value, dtype=torch.float32, device="cuda", requires_grad=training)
            for name, value in state.items()
        }
        self.depth_scale = depth_scale
        self.K = torch.as_tensor(K[None], device="cuda", dtype=torch.float32)
        self.height, self.width = image_shape

    def appearance(self, quats, camera_pose, light_pose, means):
        return self.params["color_logits"].sigmoid()

    def render(self, c2w, light_pose=None, offsets=None):
        from gsplat import rasterization_2dgs

        p = self.params
        means = p["means"] if offsets is None else p["means"] + offsets
        quats = torch.nn.functional.normalize(p["quats"], dim=-1)
        view = torch.as_tensor(np.linalg.inv(c2w)[None], device="cuda", dtype=torch.float32)
        rendered, alpha, normals, depth_normals, distortion, median, _ = rasterization_2dgs(
            means, quats,
            p["log_scales"].clamp(np.log(self.depth_scale * 0.0005), np.log(self.depth_scale * 0.065)).exp(),
            p["opacity_logits"].sigmoid(), self.appearance(quats, c2w, light_pose, means)[None],
            view, self.K, self.width, self.height,
            near_plane=self.depth_scale * 0.015, far_plane=self.depth_scale * 8,
            render_mode="RGB+ED", distloss=True, depth_mode="expected",
        )
        return rendered[0, ..., :3], rendered[0, ..., 3], alpha[0, ..., 0], normals, depth_normals, distortion, median

    @torch.no_grad()
    def capture(self, pose, light_pose=None, offsets=None):
        rgb, expected, alpha, _, _, _, median = self.render(pose, light_pose, offsets)
        z = torch.where((median[0, ..., 0] > 0) & (alpha > 0.55), median[0, ..., 0], expected)
        valid = (alpha > 0.4) & torch.isfinite(z) & (z > self.depth_scale * 0.03) & (z < self.depth_scale * 4)
        return rgb.cpu().numpy(), torch.where(valid, z, 0).cpu().numpy()

    def save(self, path):
        np.savez_compressed(path, **{name: value.detach().cpu().numpy() for name, value in self.params.items()})


def optimize(rgb, depth, confidence, poses, K, valid, steps, max_points):
    model = Surfels(seed_surfels(rgb, depth, confidence, K, poses, max_points),
                    float(np.median(depth[depth > 0])), K, depth.shape[1:], training=True)
    rate = {
        "means": 0.0018 * model.depth_scale, "quats": 0.001, "log_scales": 0.006,
        "opacity_logits": 0.035, "color_logits": 0.025,
    }
    optimizer = torch.optim.Adam([{"params": [value], "lr": rate[name]} for name, value in model.params.items()])
    images = torch.from_numpy(rgb).cuda()
    targets = torch.from_numpy(depth).cuda()
    masks = torch.from_numpy(valid).cuda()
    rng = np.random.default_rng(21)
    ids = np.concatenate([rng.permutation(len(rgb)) for _ in range((steps + len(rgb) - 1) // len(rgb))])
    for step, fid in enumerate(ids[:steps]):
        color, z, alpha, normal, depth_normal, _, _ = model.render(poses[fid])
        mask = masks[fid]
        rgb_loss = (color - images[fid]).abs()[mask].mean()
        good = mask & (targets[fid] > 0) & (alpha.detach() > 0.15)
        depth_error = (z - targets[fid]).abs() / targets[fid].clamp_min(model.depth_scale * 0.1)
        depth_loss = torch.where(good, depth_error.clamp(max=1), 0).sum() / good.sum().clamp_min(1)
        alpha_loss = (1 - alpha[mask]).mean()
        normals = torch.nn.functional.normalize(normal, dim=-1)
        angle = 1 - (normals * depth_normal).sum(-1).abs().clamp(max=1)
        supported = mask & (alpha.detach() > 0.55)
        normal_loss = torch.where(supported, angle[0], 0).sum() / supported.sum().clamp_min(1)
        loss = rgb_loss + 0.12 * depth_loss + 0.045 * alpha_loss + 0.015 * normal_loss
        if not torch.isfinite(loss):
            raise ValueError(f"2DGS produced a non-finite loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.params.values()), 2)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"2DGS {step + 1}/{steps} loss={loss.item():.4f}", flush=True)
    return model
