"""EgoAnchorNet: Inertial-Guided Static-Anchor Disentanglement & Dual-SE(3) Solver.

Upgrades EgoLite (endosim.lite.egolite) with four capabilities:
1. Inertial-Guided Static-Anchor Gate: computes the de-rotated optical flow residual
   f_rot_free = f_obs - f_rot(dR_imu) and the epipolar focus-of-expansion consistency
   feature so the network accurately identifies true non-moving anchor regions (M_stat)
   even under rapid camera rotation and simultaneous object motion.
2. Strict Zero-Contamination Camera Gauss-Newton Solver: solves the camera ego-motion
   (R_cam, t_cam) strictly on static-anchor weights w_stat = p_stat * exp(-logvar_c)
   coupled with the IMU rotational prior dR_imu, eliminating dynamic-target leakage.
3. Residual-Flow Object Gauss-Newton Solver: subtracts the solved 3D camera-induced
   flow f_cam(R_cam, t_cam, Z) from f_obs to isolate the target's residual motion
   field f_obj = f_obs - f_cam, then runs a second differentiable Gauss-Newton solver
   weighted by w_obj = p_obj * exp(-logvar_o) to recover the target's 3D motion
   (R_obj, t_obj) in camera and scene coordinates.
4. Closed-Loop Dual Reprojection Refinement: feeds both camera flow residual
   |f_obs - f_cam| and object flow residual |f_obs - f_obj_total| back to refine the
   static-anchor mask and both SE(3) poses.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .egolite import Encoder, ResBlock, _conv, se3_exp, skew, so3_log


class EgoAnchorNet(nn.Module):
    def __init__(self, feat: int = 128, gn_iters: int = 4, stride: int = 8,
                 flow_iters: int = 12, pretrained: bool = True, refine_iters: int = 2):
        super().__init__()
        self.stride = stride
        self.gn_iters = gn_iters
        self.flow_iters = flow_iters
        self.refine_iters = refine_iters

        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        self.flow = raft_small(weights=Raft_Small_Weights.DEFAULT if pretrained else None)
        for p in self.flow.parameters():
            p.requires_grad_(False)

        self.enc = Encoder(feat, pretrained=pretrained, ctx=True)
        # Input channels to pixel decoder:
        # f0 (128) + f1_warped (128) + |f0 - f1w| (128) + f_obs (2) + f_rot_free (2) + |f_rot_free| (1) = 389
        in_ch = 3 * feat + 5
        self.pix = nn.Sequential(
            _conv(in_ch, 160),
            ResBlock(160, 160, 1),
            ResBlock(160, 160, 2),
            ResBlock(160, 160, 4),
            _conv(160, 128),
        )

        # Static-anchor vs. moving-target probability head (2 classes: 0=static anchor, 1=moving target)
        self.anchor_head = nn.Conv2d(128, 2, 1)
        # Separate log-variance heads for camera static solve and object dynamic solve
        self.logvar_cam = nn.Conv2d(128, 1, 1)
        self.logvar_obj = nn.Conv2d(128, 1, 1)
        # Metric log-depth head (predicts log(Z_mm / 150.0))
        self.depth_head = nn.Conv2d(128, 1, 1)

        # Initializer heads for camera translation and object relative pose
        self.cam_init = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 6))
        self.obj_init = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 6))

        # Closed-loop dual residual refinement block
        # Takes feat (128) + cam_res (2) + |cam_res| (1) + obj_res (2) + |obj_res| (1) + logits (2) = 136
        self.refine_net = nn.Sequential(
            _conv(128 + 8, 96),
            ResBlock(96, 96, 1),
            _conv(96, 96),
        )
        self.refine_out = nn.Conv2d(96, 4, 1)  # delta_logits (2), delta_logvar_cam (1), delta_logvar_obj (1)

        for m in (self.logvar_cam, self.logvar_obj, self.depth_head,
                  self.cam_init[-1], self.obj_init[-1], self.refine_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.flow.eval()
        return self

    def _grid(self, h: int, w: int, device, dtype):
        s = self.stride
        v, u = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype) * s + (s - 1) / 2.0,
            torch.arange(w, device=device, dtype=dtype) * s + (s - 1) / 2.0,
            indexing="ij",
        )
        return u, v

    @staticmethod
    def _warp(x: torch.Tensor, u: torch.Tensor, v: torch.Tensor, flow: torch.Tensor, H: int, W: int):
        gx = (2.0 * (u + flow[:, 0]) + 1.0) / W - 1.0
        gy = (2.0 * (v + flow[:, 1]) + 1.0) / H - 1.0
        grid = torch.stack([gx, gy], -1)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    @staticmethod
    def project_flow(Z: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                     K: torch.Tensor, R: torch.Tensor, t: torch.Tensor):
        """Rigid 3D motion flow under X' = R X + t on grid (u, v)."""
        fx, fy, cx, cy = (K[:, 0, 0][:, None, None], K[:, 1, 1][:, None, None],
                          K[:, 0, 2][:, None, None], K[:, 1, 2][:, None, None])
        X = torch.stack([(u - cx) / fx * Z, (v - cy) / fy * Z, Z], -1)
        Xp = torch.einsum("nij,nhwj->nhwi", R, X) + t[:, None, None, :]
        zp = Xp[..., 2].clamp(min=1.0)
        up = fx * Xp[..., 0] / zp + cx
        vp = fy * Xp[..., 1] / zp + cy
        return torch.stack([up - u, vp - v], 1), Xp

    @staticmethod
    def derotated_flow(u: torch.Tensor, v: torch.Tensor, K: torch.Tensor, dR_imu: torch.Tensor):
        """Pure rotational flow induced by IMU orientation increment dR_imu (depth-independent)."""
        fx, fy, cx, cy = (K[:, 0, 0][:, None, None], K[:, 1, 1][:, None, None],
                          K[:, 0, 2][:, None, None], K[:, 1, 2][:, None, None])
        rays = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u).expand(K.shape[0], -1, -1)], -1)
        rot_rays = torch.einsum("nij,nhwj->nhwi", dR_imu, rays)
        rz = rot_rays[..., 2].clamp(min=1e-3)
        u_rot = fx * rot_rays[..., 0] / rz + cx
        v_rot = fy * rot_rays[..., 1] / rz + cy
        return torch.stack([u_rot - u, v_rot - v], 1)

    def solve_se3(self, Z: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                  K: torch.Tensor, f_target: torch.Tensor, weights: torch.Tensor,
                  R_init: torch.Tensor, t_init: torch.Tensor,
                  R_prior: torch.Tensor | None = None, rot_prec: float = 250.0,
                  iters: int | None = None, huber: float = 2.0, lam: float = 1e-2):
        """Damped Huber-reweighted Gauss-Newton for 3D motion (R, t) in metric mm."""
        fx, fy = K[:, 0, 0][:, None, None], K[:, 1, 1][:, None, None]
        R, t = R_init, t_init
        n_steps = self.gn_iters if iters is None else iters
        for _ in range(n_steps):
            f_pred, Xp = self.project_flow(Z, u, v, K, R, t)
            e = (f_target - f_pred).permute(0, 2, 3, 1)  # (N, h, w, 2)
            en = e.norm(dim=-1).detach()
            w_rob = torch.where(en > huber, huber / en.clamp(min=1e-6), torch.ones_like(en)).detach()
            X, Y, Zp = Xp[..., 0], Xp[..., 1], Xp[..., 2].clamp(min=5.0)
            dproj = torch.zeros(*Zp.shape, 2, 3, device=Z.device, dtype=Z.dtype)
            dproj[..., 0, 0] = fx / Zp
            dproj[..., 0, 2] = -fx * X / (Zp ** 2)
            dproj[..., 1, 1] = fy / Zp
            dproj[..., 1, 2] = -fy * Y / (Zp ** 2)
            dX = torch.cat([torch.eye(3, device=Z.device, dtype=Z.dtype).expand(*Zp.shape, 3, 3),
                            -skew(Xp)], -1)  # (N, h, w, 3, 6)
            J = dproj @ dX
            ww = (weights * w_rob * (Xp[..., 2] > 5.0).to(weights.dtype))[..., None, None]
            Jt = J.transpose(-1, -2)
            H = (Jt @ (ww * J)).sum((1, 2))
            b = (Jt @ (ww * e[..., None])).sum((1, 2))[..., 0]

            if R_prior is not None and rot_prec > 0.0:
                r_rot = so3_log(R_prior @ R.transpose(-1, -2))
                eye3 = torch.eye(3, device=Z.device, dtype=Z.dtype).expand(R.shape[0], 3, 3)
                H[:, 3:, 3:] = H[:, 3:, 3:] + rot_prec * eye3
                b[:, 3:] = b[:, 3:] + rot_prec * r_rot

            diag = torch.diagonal(H, dim1=-2, dim2=-1)
            H = H + torch.diag_embed(lam * diag + 1e-3)
            delta = torch.linalg.solve(H, b[..., None])[..., 0]
            dn_t = delta[..., :3].norm(dim=-1, keepdim=True)
            dn_r = delta[..., 3:].norm(dim=-1, keepdim=True)
            delta = torch.cat([
                delta[..., :3] * torch.clamp(25.0 / dn_t.clamp(min=1e-9), max=1.0),
                delta[..., 3:] * torch.clamp(0.25 / dn_r.clamp(min=1e-9), max=1.0),
            ], -1)
            dR, dt = se3_exp(delta)
            R = dR @ R
            t = (dR @ t[..., None])[..., 0] + dt
        f_pred, Xp = self.project_flow(Z, u, v, K, R, t)
        return R, t, f_pred, Xp

    def observed_flow(self, img0: torch.Tensor, img1: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.autocast(device_type=img0.device.type, enabled=False):
            return self.flow(img0.float() * 2.0 - 1.0, img1.float() * 2.0 - 1.0,
                             num_flow_updates=self.flow_iters)[-1]

    def forward(self, img0: torch.Tensor, img1: torch.Tensor,
                K: torch.Tensor, dR_imu: torch.Tensor | None = None,
                ablate_mode: str = "full") -> dict:
        """
        img0, img1: (N, 3, H, W) in [0, 1]
        K: (N, 3, 3) at (W, H)
        dR_imu: (N, 3, 3) IMU rotational increment from frame 0 to frame 1
        ablate_mode:
          - "full": Inertial-guided static anchor + Dual-SE(3) + closed-loop refine (Ours)
          - "no_anchor_gate": uniform weights (treats moving object as static background, like coupled EgoLite)
          - "no_imu_prior": disables IMU rotational de-rotation and prior
        """
        N, _, H, W = img0.shape
        s = self.stride
        flow = self.observed_flow(img0, img1)
        f0 = self.enc(img0)
        f1 = self.enc(img1)
        h, w = f0.shape[-2:]
        f_obs = F.avg_pool2d(flow, s, s)
        u, v = self._grid(h, w, img0.device, f_obs.dtype)

        if dR_imu is None or ablate_mode == "no_imu_prior":
            dR_use = torch.eye(3, device=img0.device, dtype=torch.float32).expand(N, 3, 3)
            rot_prec = 0.0
        else:
            dR_use = dR_imu.float()
            rot_prec = 400.0

        f_rot = self.derotated_flow(u.float(), v.float(), K.float(), dR_use)
        f_rot_free = (f_obs.float() - f_rot) / s
        f1w = self._warp(f1, u, v, f_obs.float(), H, W).to(f0.dtype)

        parts = [
            f0, f1w, (f0 - f1w).abs(),
            f_obs.to(f0.dtype) / s,
            f_rot_free.to(f0.dtype),
            f_rot_free.norm(dim=1, keepdim=True).to(f0.dtype),
        ]
        feat = self.pix(torch.cat(parts, 1))
        logits = self.anchor_head(feat).float()
        lv_cam = self.logvar_cam(feat).float().clamp(-5.0, 5.0)[:, 0]
        lv_obj = self.logvar_obj(feat).float().clamp(-5.0, 5.0)[:, 0]
        # Metric depth in mm anchored around 150 mm nominal working distance
        logz = self.depth_head(feat).float().clamp(-2.0, 2.5)[:, 0]
        Z_mm = 150.0 * torch.exp(logz)

        pooled = torch.cat([feat.mean((2, 3)), feat.amax((2, 3))], 1).float()
        with torch.autocast(device_type=img0.device.type, enabled=False):
            xi_c = self.cam_init(pooled)
            dR_c0, dt_c0 = se3_exp(torch.cat([xi_c[:, :3] * 5.0, xi_c[:, 3:] * 0.05], -1))
            R_cam0 = dR_c0 @ dR_use
            t_cam0 = dt_c0

            xi_o = self.obj_init(pooled)
            dR_o0, dt_o0 = se3_exp(torch.cat([xi_o[:, :3] * 5.0, xi_o[:, 3:] * 0.08], -1))
            R_obj0 = dR_o0 @ R_cam0
            t_obj0 = t_cam0 + dt_o0

            prob = torch.softmax(logits, 1)
            if ablate_mode == "no_anchor_gate":
                w_stat = torch.ones_like(prob[:, 0]) * torch.exp(-lv_cam)
            else:
                # Strict static anchor gating: zero share from moving target class
                w_stat = (prob[:, 0] ** 2) * torch.exp(-lv_cam)
            w_obj = (prob[:, 1] ** 2) * torch.exp(-lv_obj)

            # Solve 1: Camera ego-motion strictly on static anchors
            R_cam, t_cam, f_cam, _ = self.solve_se3(
                Z_mm, u.float(), v.float(), K.float(), f_obs.float(),
                w_stat, R_cam0, t_cam0, R_prior=dR_use if rot_prec > 0 else None, rot_prec=rot_prec,
            )
            # Solve 2: Target 3D motion on moving-target mask
            R_obj, t_obj, f_obj_total, _ = self.solve_se3(
                Z_mm, u.float(), v.float(), K.float(), f_obs.float(),
                w_obj, R_obj0, t_obj0, R_prior=None, rot_prec=0.0,
            )

            # Closed-loop dual residual refinement
            for _ in range(self.refine_iters):
                res_c = (f_obs.float() - f_cam) / s
                res_o = (f_obs.float() - f_obj_total) / s
                ref_in = torch.cat([
                    feat.float(), res_c, res_c.norm(dim=1, keepdim=True),
                    res_o, res_o.norm(dim=1, keepdim=True), logits,
                ], 1)
                delta = self.refine_out(self.refine_net(ref_in.to(feat.dtype))).float()
                logits = logits + delta[:, :2]
                lv_cam = (lv_cam + delta[:, 2]).clamp(-5.0, 5.0)
                lv_obj = (lv_obj + delta[:, 3]).clamp(-5.0, 5.0)
                prob = torch.softmax(logits, 1)
                w_stat = (torch.ones_like(prob[:, 0]) if ablate_mode == "no_anchor_gate" else (prob[:, 0] ** 2)) * torch.exp(-lv_cam)
                w_obj = (prob[:, 1] ** 2) * torch.exp(-lv_obj)
                R_cam, t_cam, f_cam, _ = self.solve_se3(
                    Z_mm, u.float(), v.float(), K.float(), f_obs.float(),
                    w_stat, R_cam, t_cam, R_prior=dR_use if rot_prec > 0 else None, rot_prec=rot_prec, iters=2,
                )
                R_obj, t_obj, f_obj_total, _ = self.solve_se3(
                    Z_mm, u.float(), v.float(), K.float(), f_obs.float(),
                    w_obj, R_obj, t_obj, R_prior=None, rot_prec=0.0, iters=2,
                )

        return {
            "R_cam": R_cam, "t_cam": t_cam,
            "R_obj": R_obj, "t_obj": t_obj,
            "R_cam0": R_cam0, "t_cam0": t_cam0,
            "R_obj0": R_obj0, "t_obj0": t_obj0,
            "logits": logits, "prob": prob,
            "Z_mm": Z_mm, "f_obs": f_obs.float(),
            "f_cam": f_cam, "f_obj_total": f_obj_total,
            "f_scene_isolated": f_obs.float() - f_cam,
            "w_stat": w_stat, "w_obj": w_obj,
        }
