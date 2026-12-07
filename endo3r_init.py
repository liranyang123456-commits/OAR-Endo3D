"""Bridge the official Endo3R pointmaps into the shared pinhole pipeline."""

from argparse import Namespace
import os
import sys
from unittest.mock import patch

import cv2
import numpy as np


def initialize_endo3r(rgb, root, checkpoint):
    import torch

    root, checkpoint = root.resolve(), checkpoint.resolve()
    companion = checkpoint.parent / "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
    if not (root / "dust3r" / "model.py").is_file():
        raise ValueError("An official Endo3R checkout is required")
    if checkpoint.parent.name != "checkpoints" or not all(
        path.is_file() for path in (companion, checkpoint, checkpoint.parent / "raft-things.pth")
    ):
        raise ValueError("Put the three official Endo3R, DUSt3R, and RAFT weights in one checkpoints directory")

    sys.path.insert(0, str(root))
    previous = os.getcwd()
    try:
        # The upstream memory module resolves its RAFT file relative to cwd.
        os.chdir(checkpoint.parent.parent)
        from dust3r import model as endo
        from dust3r.post_process import estimate_focal_knowing_depth

        # Official DUSt3R and Endo3R bundles store argparse metadata.
        with torch.serialization.safe_globals([Namespace]):
            model = endo.Endo3R(dus3r_name=str(companion), use_feat=False)
            bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(bundle["model"], strict=False)
        if incompatible.missing_keys:
            raise ValueError(f"Endo3R weights are missing {incompatible.missing_keys[:6]}")
        del bundle
        model = model.eval().cuda()
        h, w = rgb.shape[1:3]
        pad_h, pad_w = (-h) % 16, (-w) % 16
        images = np.pad(rgb, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        tensor = torch.from_numpy(images).cuda()
        batch = [
            {"img": image.permute(2, 0, 1)[None].float() / 127.5 - 1, "origin_img": image[None]}
            for image in tensor
        ]
        class InferenceMemory(endo.SpatialTempralMemory):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                # This upstream helper is created during forward and is not a child of the model.
                self.sf_model.cuda().eval()

        with torch.no_grad(), patch.object(endo, "SpatialTempralMemory", InferenceMemory):
            predicted, _ = model(batch, eval=True, uncertainty_check=True)
            center = torch.tensor([(w + pad_w) / 2, (h + pad_h) / 2])
            focal = float(estimate_focal_knowing_depth(predicted[0]["pts3d"].float().cpu(), center, focal_mode="weiszfeld")[0])
        if not np.isfinite(focal) or focal <= 0 or len(predicted) != len(rgb):
            raise ValueError("Invalid Endo3R focal length or frame count")
        K = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]], np.float32)
        yy, xx = np.indices((h, w), dtype=np.float32)
        pixels = np.stack([xx, yy], -1)
        poses, depths, confidences, pnp_stats = [], [], [], []
        cv2.setRNGSeed(26)
        for i, (image, prediction) in enumerate(zip(rgb, predicted)):
            key = "pts3d" if i == 0 else "pts3d_in_other_view"
            points = prediction[key][0, :h, :w].float().cpu().numpy()
            conf = prediction["conf"][0, :h, :w].float().cpu().numpy()
            valid = np.isfinite(points).all(-1) & np.isfinite(conf) & (image.max(-1) > 10) & (image.max(-1) < 254)
            if valid.sum() < 30:
                raise ValueError(f"Endo3R produced too few confident points in frame {i}")
            valid &= conf >= np.quantile(conf[valid], 0.25)
            sample = np.flatnonzero(valid)[::4]
            xyz = np.ascontiguousarray(points.reshape(-1, 3)[sample])
            uv = np.ascontiguousarray(pixels.reshape(-1, 2)[sample])
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                xyz, uv, K, None, flags=cv2.SOLVEPNP_EPNP, iterationsCount=300, reprojectionError=2.5
            )
            if not ok or inliers is None or len(inliers) < 12:
                raise ValueError(f"Endo3R pointmap PnP failed in frame {i}")
            used = inliers.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(xyz[used], uv[used], K, None, rvec, tvec)
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            z = points @ w2c[2, :3] + w2c[2, 3]
            poses.append(np.linalg.inv(w2c))
            depths.append(z)
            confidences.append(conf)
            pnp_stats.append(int(len(used)))
        print(f"Endo3R PnP inliers per frame: {pnp_stats}", flush=True)
        return (
            np.stack(poses).astype(np.float32), np.stack(depths).astype(np.float32),
            np.stack(confidences).astype(np.float32), np.repeat(K[None], len(rgb), axis=0),
            {"pnp_inliers": pnp_stats, "predicted_focal_px": focal},
        )
    finally:
        os.chdir(previous)
        sys.path.remove(str(root))
