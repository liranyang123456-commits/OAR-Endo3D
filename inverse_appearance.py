"""Differentiable camera-mounted lighting and per-surfel reflectance for 2DGS."""

import numpy as np
import torch
from torch.nn.functional import normalize

from splat import Surfels


def logit(value):
    value = np.clip(value, 0.003, 0.997)
    return np.log(value / (1 - value))


def linear_to_srgb(value):
    return torch.where(value > 0.0031308, 1.055 * value.clamp_min(0.0031308).pow(1 / 2.4) - 0.055, 12.92 * value)


class InverseSurfels(Surfels):
    def __init__(self, state, scale, K, shape):
        geometry = {name: state[name] for name in ("means", "quats", "log_scales", "opacity_logits")}
        count = len(geometry["means"])
        cells = np.floor(geometry["means"] / (scale * 0.06)).astype(np.int32)
        _, groups = np.unique(cells, axis=0, return_inverse=True)
        color = 1 / (1 + np.exp(-state["color_logits"]))
        linear = np.where(color > 0.04045, ((color + 0.055) / 1.055)**2.4, color / 12.92)
        logits = logit(linear / 0.75)
        base = np.stack([np.bincount(groups, weights=channel) for channel in logits.T], axis=1)
        base /= np.bincount(groups)[:, None]
        super().__init__({
            **geometry, "albedo_logits": base, "texture_logits": logits - base[groups],
            "specular_logits": np.full(count, logit(0.06)), "roughness_logits": np.full(count, logit(0.55)),
            "light_logits": np.array([logit(0.48), logit(0.62)], np.float32),
        }, scale, K, shape, training=True)
        self.bind_albedo_groups(groups)
        self.initial = {name: value.detach().clone() for name, value in self.params.items()}

    def bind_albedo_groups(self, groups):
        self.groups = torch.as_tensor(groups, dtype=torch.int64, device="cuda").flatten()
        self.group_sizes = torch.bincount(self.groups).float()[:, None]

    @classmethod
    def load(cls, path, K, shape):
        with np.load(path) as arrays:
            if arrays["model_version"].item() != "camera_point_light_v1":
                raise ValueError("Unrecognized inverse appearance checkpoint")
            params = {key: arrays[key] for key in arrays if key not in {"model_version", "depth_scale", "albedo_group"}}
            model = cls.__new__(cls)
            Surfels.__init__(model, params, float(arrays["depth_scale"]), K, shape)
            model.bind_albedo_groups(arrays["albedo_group"])
        return model

    def texture(self):
        raw = self.params["texture_logits"]
        group_mean = torch.zeros_like(self.params["albedo_logits"]).index_add(0, self.groups, raw) / self.group_sizes
        return raw - group_mean[self.groups]

    def appearance(self, quats, camera_pose, light_pose, means):
        p = self.params
        camera = torch.as_tensor(camera_pose[:3, 3], device="cuda", dtype=torch.float32)
        mount = camera_pose if light_pose is None else light_pose
        light = torch.as_tensor(mount[:3, 3] + 0.025 * self.depth_scale * mount[:3, 0],
                                device="cuda", dtype=torch.float32)
        w, x, y, z = quats.unbind(-1)
        normal = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x**2 + y**2)), dim=-1)
        view_dir = normalize(camera - means, dim=-1)
        light_vector = light - means
        light_dir = normalize(light_vector, dim=-1)
        normal = normal * torch.where((normal * view_dir).sum(-1, keepdim=True) >= 0, 1, -1)
        cosine = (normal * light_dir).sum(-1).clamp(0, 1)
        halfway = normalize(light_dir + view_dir, dim=-1)
        roughness = 0.18 + 0.72 * p["roughness_logits"].sigmoid()
        exponent = 2 / roughness.square() - 2
        highlight = (normal * halfway).sum(-1).clamp(1e-5, 1).pow(exponent)
        distance2 = light_vector.square().sum(-1) / self.depth_scale**2
        attenuation = 1.5 / (0.5 + distance2)
        ambient, direct = p["light_logits"].sigmoid().unbind()
        albedo = (p["albedo_logits"][self.groups] + self.texture()).sigmoid()
        irradiance = direct * cosine * attenuation
        specular = 0.7 * p["specular_logits"].sigmoid() * highlight
        return albedo * (ambient + irradiance[:, None]) + (irradiance * specular)[:, None]

    def render(self, c2w, light_pose=None, offsets=None):
        rgb, *geometry = super().render(c2w, light_pose, offsets)
        return linear_to_srgb(rgb.clamp(0, 1)), *geometry

    def save(self, path):
        np.savez_compressed(path, **{name: value.detach().cpu().numpy() for name, value in self.params.items()},
                            albedo_group=self.groups.cpu().numpy(),
                            depth_scale=self.depth_scale, model_version="camera_point_light_v1")
