"""Replay the EndoEgoSim split with the released Endo-4DGS model and training loop."""

import argparse
import json
import random
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def prepare(args, clip, output):
    from dynamic_motion import ego_sequence

    root = args.archive / clip["sequence"]
    fit = np.asarray(clip["fit"])
    assert not set(fit).intersection(clip["test"]) and not set(fit).intersection(sum(clip["checks"], []))
    rgb, K, _, depth, _, tools, _ = ego_sequence(
        [root / "color" / f"{i:06d}.png" for i in fit],
        json.loads((root / "intrinsics.json").read_text()), args.ego,
        args.ego / "results/egolite/r_v2/best.pth")
    scale = np.median(depth[depth > 0])
    depth = np.where((depth > .1 * scale) & (depth < 4 * scale), depth, 0)
    mask = (rgb.max(-1) > .039) & (rgb.max(-1) < .996) & (tools < .55)
    with np.load(args.factorial / clip["sequence"] / "evaluation.npz") as inputs:
        np.testing.assert_array_equal(inputs["fit"], fit)
        np.testing.assert_allclose(depth[0], inputs["first_prior"], atol=2e-3, rtol=1e-4)
        camera = inputs["camera"]
    np.savez_compressed(output / "train.npz", fit=fit, rgb=rgb, mask=mask, K=K,
                        camera=camera, depth=depth, scale=scale)


def fit_and_render(args, clip, output, *, seed=14, checkpoints=(), on_checkpoint=None, times=None, evaluation_poses=None):
    import torch
    from dynamic_scene_study import normalize_poses
    from splat import seed_surfels

    commit = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != "39c6ce22d4f53b86cf8455f985ebaf65959c0462":
        raise ValueError(f"Unverified Endo-4DGS revision {commit}")
    sys.path.insert(0, str(args.upstream.resolve()))
    from arguments import ModelParams, ModelHiddenParams, OptimizationParams, PipelineParams
    from scene import GaussianModel
    from scene.cameras import Camera
    from train import scene_reconstruction
    from gaussian_renderer import render
    from utils.graphics_utils import BasicPointCloud
    from utils.timer import Timer

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    parser = argparse.ArgumentParser()
    groups = [ModelParams(parser), ModelHiddenParams(parser), OptimizationParams(parser), PipelineParams(parser)]
    config = parser.parse_args([])
    settings = runpy.run_path(str(args.upstream / "arguments/stereomis.py"))
    for group in groups:
        vars(config).update(settings[type(group).__name__])
    mp, hyper, opt, pipe = [group.extract(config) for group in groups]
    mp.render_process = False
    opt.render_process = False
    # Keep the update on the last iteration of each matched-budget stage.
    opt.iterations = args.fine + 1
    with np.load(output / "train.npz") as train:
        rgb, depth, mask, fit, poses, K, scale = [train[k] for k in ("rgb", "depth", "mask", "fit", "camera", "K", "scale")]
    height, width = depth.shape[1:]
    times=np.arange(int(fit[-1])+1) if times is None else np.asarray(times)
    def cam(index, pose, im, z, tissue):
        w2c = np.linalg.inv(pose)
        candidate = Camera(index, w2c[:3,:3].T, w2c[:3,3],
                           2*np.arctan(width/(2*K[0,0])), 2*np.arctan(height/(2*K[1,1])),
                           torch.from_numpy(im).permute(2,0,1), torch.from_numpy(z)[None],
                           torch.from_numpy(tissue.astype(bool)), None,
                           str(index), index, time=float((times[index]-times[fit[0]])/(times[fit[-1]]-times[fit[0]])),
                           Znear=.01, Zfar=float(8*scale))
        # Rasterizer converts normalized coordinates via ((ndc+1)*size-1)/2.
        proj = candidate.projection_matrix
        proj[2,0] = (2*K[0,2]+1)/width-1
        proj[2,1] = (2*K[1,2]+1)/height-1
        candidate.full_proj_transform = candidate.world_view_transform @ proj
        return candidate

    cameras = [cam(int(i), p, im, z, m) for i,p,im,z,m in zip(fit,poses,rgb,depth,mask)]
    masked = np.where(mask[:1],depth[:1],0)
    seeds = seed_surfels(rgb[:1],masked,np.ones_like(masked),K,poses[:1],clip["protocol"]["points"])
    xyz = seeds["means"]
    color = 1 / (1 + np.exp(-seeds["color_logits"]))
    model = GaussianModel(mp.sh_degree,hyper)
    model._deformation.deformation_net.grid.set_aabb(xyz.max(0),xyz.min(0))
    model.create_from_pcd(BasicPointCloud(xyz,color,np.zeros_like(xyz)),mp.camera_extent,int(fit[-1])+1)
    scene = SimpleNamespace(getTrainCameras=lambda: cameras, getTestCameras=lambda: [],
                            dataset_type="EndoEgoSim", cameras_extent=mp.camera_extent, model_path=str(output))
    timer = Timer()
    timer.start()
    # Reference poses and the archived metric conversion are used only at readout.
    units = clip["scale_mm"]
    if evaluation_poses is None:
        root = args.archive / clip["sequence"]
        actual = normalize_poses(np.loadtxt(root/"pose_c2w.txt").reshape(-1,4,4),fit[0])
        actual[:,:3,3] /= units
    else:
        actual=evaluation_poses
    def readout():
        renders = []
        with torch.no_grad():
            for i in clip["test"]:
                camera = cam(i, actual[i], np.zeros_like(rgb[0]), np.zeros_like(depth[0]), np.zeros_like(mask[0]))
                pkg = render(camera,model,pipe,torch.zeros(3,device="cuda"),stage="fine",mode="train")
                z = pkg["depth"].squeeze().cpu().numpy()
                alpha = pkg["confidence"].squeeze().cpu().numpy()-1e-6
                valid = (alpha>.4) & np.isfinite(z) & (z>.03*scale) & (z<4*scale)
                renders.append(np.where(valid,z*units,0))
        return np.stack(renders)

    if checkpoints:
        updates = 0
        def capture_step(optimizer, inputs, kwargs):
            nonlocal updates
            updates += 1
            if updates in checkpoints:
                on_checkpoint(updates, readout())
        original_setup = model.training_setup
        def setup_with_capture(options):
            original_setup(options)
            model.optimizer.register_step_post_hook(capture_step)
        model.training_setup = setup_with_capture
    for stage, n in (("coarse",args.coarse),("fine",args.fine)):
        scene_reconstruction(mp,opt,hyper,pipe,[],[],[],None,-1,model,scene,stage,None,n,timer)

    if checkpoints:
        if updates != args.coarse + args.fine:
            raise RuntimeError("Unexpected update count")
        return
    tag = f"endo4_{args.coarse}_{args.fine}.npz"
    np.savez_compressed(output/tag, depth_mm=readout(), test=clip["test"],
                        fit=fit, scale_mm=units, revision=commit, initialization="shared_seed_surfels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["prepare","fit"])
    parser.add_argument("--study",type=Path,default=Path("runs/persistent_material_study"))
    parser.add_argument("--factorial",type=Path,default=Path("runs/rgb_depth_factorial"))
    parser.add_argument("--archive",type=Path,default=Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test"))
    parser.add_argument("--ego",type=Path,default=Path("/mnt/d/ego_motiion_Camera"))
    parser.add_argument("--upstream",type=Path,default=Path(".local/Endo-4DGS"))
    parser.add_argument("--output",type=Path,default=Path("runs/endo4_comparison"))
    parser.add_argument("--clip")
    parser.add_argument("--coarse",type=int,default=9)
    parser.add_argument("--fine",type=int,default=27)
    args=parser.parse_args()
    records=json.loads((args.study/"summary.json").read_text())["sequences"]
    for row in records:
        if args.clip and args.clip!=row["sequence"]:
            continue
        out=args.output/row["sequence"]
        out.mkdir(exist_ok=True,parents=True)
        print(args.mode,row["sequence"],flush=True)
        (prepare if args.mode=="prepare" else fit_and_render)(args,row,out)


if __name__ == "__main__":
    main()
