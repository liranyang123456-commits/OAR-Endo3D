"""Fair sparse-view control for Endo-4DGS: disable densification/pruning at high update counts."""
import argparse
import json
import random
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dynamic_scene_study import normalize_poses
from splat import seed_surfels

STUDY = Path("runs/persistent_material_study")
ARCHIVE = Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test")
UPSTREAM = Path(".local/Endo-4DGS")
OUT = Path("runs/endo4_comparison")
CLIPS = ("seq_00900141", "seq_00900346")


def fit_no_densify(clip_row, coarse, fine, seed=14):
    seq = clip_row["sequence"]
    output = OUT / seq
    commit = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    assert commit == "39c6ce22d4f53b86cf8455f985ebaf65959c0462"
    if str(UPSTREAM.resolve()) not in sys.path:
        sys.path.insert(0, str(UPSTREAM.resolve()))
    from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
    from gaussian_renderer import render
    from scene import GaussianModel
    from scene.cameras import Camera
    from train import scene_reconstruction
    from utils.graphics_utils import BasicPointCloud
    from utils.timer import Timer

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    parser = argparse.ArgumentParser()
    groups = [ModelParams(parser), ModelHiddenParams(parser), OptimizationParams(parser), PipelineParams(parser)]
    config = parser.parse_args([])
    settings = runpy.run_path(str(UPSTREAM / "arguments/stereomis.py"))
    for group in groups:
        vars(config).update(settings[type(group).__name__])
    mp, hyper, opt, pipe = [group.extract(config) for group in groups]
    mp.render_process = False
    opt.render_process = False
    opt.iterations = fine + 1
    # Sparse-view control: disable densification and pruning on the 7-frame window
    opt.densify_from_iter = 10**9
    opt.densify_until_iter = 0
    opt.pruning_from_iter = 10**9

    with np.load(output / "train.npz") as train:
        rgb, depth, mask, fit, poses, K, scale = [train[k] for k in ("rgb", "depth", "mask", "fit", "camera", "K", "scale")]
    height, width = depth.shape[1:]
    times = np.arange(int(fit[-1]) + 1)

    def cam(index, pose, im, z, tissue):
        w2c = np.linalg.inv(pose)
        candidate = Camera(
            index, w2c[:3, :3].T, w2c[:3, 3],
            2 * np.arctan(width / (2 * K[0, 0])), 2 * np.arctan(height / (2 * K[1, 1])),
            torch.from_numpy(im).permute(2, 0, 1), torch.from_numpy(z)[None],
            torch.from_numpy(tissue.astype(bool)), None, str(index), index,
            time=float((times[index] - times[fit[0]]) / (times[fit[-1]] - times[fit[0]])),
            Znear=0.01, Zfar=float(8 * scale),
        )
        proj = candidate.projection_matrix
        proj[2, 0] = (2 * K[0, 2] + 1) / width - 1
        proj[2, 1] = (2 * K[1, 2] + 1) / height - 1
        candidate.full_proj_transform = candidate.world_view_transform @ proj
        return candidate

    cameras = [cam(int(i), p, im, z, m) for i, p, im, z, m in zip(fit, poses, rgb, depth, mask)]
    masked = np.where(mask[:1], depth[:1], 0)
    seeds = seed_surfels(rgb[:1], masked, np.ones_like(masked), K, poses[:1], clip_row["protocol"]["points"])
    xyz = seeds["means"]
    color = 1.0 / (1.0 + np.exp(-seeds["color_logits"]))
    model = GaussianModel(mp.sh_degree, hyper)
    model._deformation.deformation_net.grid.set_aabb(xyz.max(0), xyz.min(0))
    model.create_from_pcd(BasicPointCloud(xyz, color, np.zeros_like(xyz)), mp.camera_extent, int(fit[-1]) + 1)
    scene = SimpleNamespace(
        getTrainCameras=lambda: cameras, getTestCameras=lambda: [],
        dataset_type="EndoEgoSim", cameras_extent=mp.camera_extent, model_path=str(output),
    )
    timer = Timer()
    timer.start()
    for stage, n in (("coarse", coarse), ("fine", fine)):
        scene_reconstruction(mp, opt, hyper, pipe, [], [], [], None, -1, model, scene, stage, None, n, timer)

    units = clip_row["scale_mm"]
    actual = normalize_poses(np.loadtxt(ARCHIVE / seq / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])
    actual[:, :3, 3] /= units
    renders = []
    with torch.no_grad():
        for i in clip_row["test"]:
            c = cam(i, actual[i], np.zeros_like(rgb[0]), np.zeros_like(depth[0]), np.zeros_like(mask[0]))
            pkg = render(c, model, pipe, torch.zeros(3, device="cuda"), stage="fine", mode="train")
            z = pkg["depth"].squeeze().cpu().numpy()
            alpha = pkg["confidence"].squeeze().cpu().numpy() - 1e-6
            valid = (alpha > 0.4) & np.isfinite(z) & (z > 0.03 * scale) & (z < 4 * scale)
            renders.append(np.where(valid, z * units, 0.0))
    tag = f"endo4_nodens_{coarse}_{fine}.npz"
    np.savez_compressed(output / tag, depth_mm=np.stack(renders), test=clip_row["test"], fit=fit, scale_mm=units)
    return np.stack(renders)


def main():
    records = {r["sequence"]: r for r in json.loads((STUDY / "summary.json").read_text())["sequences"]}
    out = []
    for seq in CLIPS:
        row = records[seq]
        with np.load(STUDY / seq / "evaluation_rays.npz") as rays:
            ref = rays["reference"]
            track = rays["track"]
        preds = {"track": track}
        for label, fname in (
            ("endo36", "endo4_9_27.npz"),
            ("endo360", "endo4_90_270.npz"),
            ("endo2000", "endo4_250_1750.npz"),
            ("endo4000", "endo4_500_3500.npz"),
        ):
            preds[label] = np.load(OUT / seq / fname)["depth_mm"]
        for label, c, f in (("nodens2000", 250, 1750), ("nodens4000", 500, 3500)):
            p = OUT / seq / f"endo4_nodens_{c}_{f}.npz"
            preds[label] = np.load(p)["depth_mm"] if p.exists() else fit_no_densify(row, c, f)
        valid = ref > 0
        common = valid & np.logical_and.reduce([z > 0 for z in preds.values()])
        res = {"sequence": seq, "common_rays": int(common.sum()), "tissue_rays": int(valid.sum()), "methods": {}}
        for name, z in preds.items():
            err = np.abs(z - ref)
            res["methods"][name] = dict(
                mae_mm=float(err[common].mean()),
                coverage_pct=float(100.0 * (valid & (z > 0)).sum() / valid.sum()),
                correct_2mm_pct=float(100.0 * (valid & (z > 0) & (err <= 2.0)).sum() / valid.sum()),
            )
        out.append(res)
        print(seq, {k: round(v["mae_mm"], 2) for k, v in res["methods"].items()}, flush=True)
    (OUT / "highstep_nodens.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
