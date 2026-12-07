"""Run frozen-pose inverse appearance fitting and multi-round geometry feedback on C3VD."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

from c3vd import Rectification, ground_truth, grouped_frames
from geometry import align_poses, anchor_depth_scale, depth_metrics, fuse, fusion_grid, raycast_depth, raycaster, visible
from inverse_appearance import InverseSurfels
from prototype import geometry_metrics, ground_truth_mesh
from refine import DLNRMatcher, SGBMMatcher, render_and_propose, training_views
from splat import Surfels
from track_verification import build_tracks, score_proposals, track_update


BRANCHES = ("real_only", "frozen_proposals", "iterative")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_mesh(path, mesh):
    if not o3d.io.write_triangle_mesh(str(path), mesh):
        raise OSError(f"Could not write {path}")


def save_relighting(output, model, pose, image):
    moved = pose.copy()
    moved[:3, 3] += pose[:3, 0] * model.depth_scale * 0.35
    original, depth = model.capture(pose)
    relit, relit_depth = model.capture(pose, light_pose=moved)
    np.testing.assert_allclose(depth, relit_depth, atol=model.depth_scale * 1e-6)
    valid = depth > 0
    montage = np.concatenate([image, original, relit], axis=1)
    bgr = cv2.cvtColor((montage.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output / "relighting.png"), bgr):
        raise OSError("Could not write the relighting preview")
    return {"mean_rgb_change": float(np.abs(original[valid] - relit[valid]).mean()),
            "supported_pixels": int(valid.sum()), "lamp_shift_model_units": model.depth_scale * 0.35}


def evaluate_appearance(output, state, surfels, rect, frames, reference_cameras, matrix, rounds):
    """Measure RGB on held-out images only after every optimization branch has finished."""
    scale = float(state["depth_scale"])
    K = state["rendering_K"]
    rotation_scale = matrix[:3, :3]
    rotation = rotation_scale / np.linalg.norm(rotation_scale[:, 0])
    camera_poses = reference_cameras.copy()
    camera_poses[:, :3, :3] = rotation.T @ reference_cameras[:, :3, :3]
    camera_poses[:, :3, 3] = (reference_cameras[:, :3, 3] - matrix[:3, 3]) @ np.linalg.inv(rotation_scale).T
    reference = np.stack([rect.rgb(path) for path in frames]).astype(np.float32) / 255
    valid = rect.valid & (reference.max(-1) > 10 / 255) & (reference.max(-1) < 254 / 255)
    prediction = {}
    for branch in ("initial", *BRANCHES):
        if branch == "initial":
            model = Surfels(surfels, scale, K, rect.valid.shape)
        else:
            path = output / f"{branch}_{rounds:02d}" / "surfels.npz"
            model = InverseSurfels.load(path, K, rect.valid.shape)
        colors, depths = zip(*(model.capture(pose) for pose in camera_poses))
        prediction[branch] = np.stack(colors)
        valid &= np.stack(depths) > 0
        del model
    if not valid.any():
        return {"common_pixels": 0, "scores": {}}
    appearance = {}
    for name, colors in prediction.items():
        residual = colors[valid] - reference[valid]
        appearance[name] = {"rgb_mae": float(np.abs(residual).mean()),
                            "psnr_db": float(-10 * np.log10(max(float(np.mean(residual**2)), 1e-12)))}
    montage = np.concatenate([reference[0], prediction["initial"][0], prediction["iterative"][0]], axis=1)
    bgr = cv2.cvtColor((montage.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output / "heldout_rgb.png"), bgr):
        raise OSError("Could not write held-out RGB preview")
    return {"common_pixels": int(valid.sum()), "scores": appearance}


def cuda(array):
    return torch.as_tensor(array, device="cuda")


def virtual_targets(model, K, poses, rgb, masks, matcher, tracks, count, folder, grid, voxel):
    folder.mkdir(parents=True, exist_ok=True)
    views, diagnostics = render_and_propose(model, K, poses, rgb, masks, matcher, count, folder, shared_light=True)
    real = views["baseline"]
    virtual_views, support = [], []
    for i, (image, original, pose) in enumerate(views["render_only"][len(real):]):
        with np.load(folder / "virtual" / f"{i:02d}_depth.npz") as data:
            stereo = data["stereo"]
        scores = score_proposals(original, stereo, pose, K, tracks, model.depth_scale)
        update = track_update(original, stereo, scores, continuous=True)
        changed = (original > 0) & (np.abs(update - original) > model.depth_scale * 1e-5)
        support.append(changed)
        # Only evidence-backed virtual rays add votes to the provisional surface.
        virtual_views.append((image, np.where(changed, update, 0), pose))
        np.savez_compressed(folder / f"{i:02d}_verified.npz", score=scores, support=changed, update=update)

    mesh = fuse(K, real + virtual_views, grid, voxel, 4.1 * model.depth_scale)
    write_mesh(folder / "provisional_model_units.ply", mesh)
    scene = raycaster(mesh)
    targets = []
    for (_, update, pose), changed in zip(virtual_views, support):
        fused = raycast_depth(scene, K, pose, masks.shape[1:])
        consistent = changed & (fused > 0) & (np.abs(fused - update) < 0.12 * update + 2 * voxel)
        depth = np.where(consistent, (fused + update) * 0.5, 0)
        if consistent.any():
            targets.append((pose, cuda(depth)))
    write_json(folder / "proposals.json", {
        "centers": diagnostics, "verified_pixels": [int(mask.sum()) for mask in support],
        "feedback_pixels": [int((depth > 0).sum().item()) for _, depth in targets],
    })
    return targets


def depth_loss(depth, alpha, target, scale):
    valid = (target > 0) & (alpha.detach() > 0.15)
    relative = (depth - target).abs() / target.clamp_min(scale * 0.1)
    return torch.where(valid, relative.clamp(max=1), 0).sum() / valid.sum().clamp_min(1)


def make_optimizer(model):
    rates = {
        "means": 0.0006 * model.depth_scale, "quats": 0.0008, "log_scales": 0.002,
        "opacity_logits": 0.008, "albedo_logits": 0.009, "texture_logits": 0.006,
        "specular_logits": 0.008, "roughness_logits": 0.006, "light_logits": 0.006,
    }
    return torch.optim.Adam([{"params": [p], "lr": rates[name]} for name, p in model.params.items()])


def fit_round(model, optimizer, poses, rgb, masks, anchors, virtual, steps, number):
    rng = np.random.default_rng(131 + number)
    order = np.concatenate([rng.permutation(len(poses)) for _ in range((steps + len(poses) - 1) // len(poses))])
    params = model.params
    totals = np.zeros(3)
    for step, index in enumerate(order[:steps]):
        prediction, depth, alpha, *_ = model.render(poses[index])
        mask = masks[index]
        rgb_error = torch.sqrt((prediction[mask] - rgb[index][mask]).square() + 1e-4).mean()
        real_depth = depth_loss(depth, alpha, anchors[index], model.depth_scale)
        feedback = depth.new_zeros(())
        if virtual:
            pose, target = virtual[step % len(virtual)]
            _, replay_depth, replay_alpha, *_ = model.render(pose)
            feedback = depth_loss(replay_depth, replay_alpha, target, model.depth_scale)
        regularizer = (
            0.008 * model.texture().square().mean()
            + 0.008 * (params["light_logits"] - model.initial["light_logits"]).square().mean()
            + 0.008 * (params["roughness_logits"] - model.initial["roughness_logits"]).square().mean()
            + 0.005 * (params["specular_logits"] - model.initial["specular_logits"]).square().mean()
            + 0.04 * ((params["means"] - model.initial["means"]) / model.depth_scale).abs().mean()
        )
        loss = rgb_error + 0.12 * real_depth + 0.18 * feedback + 0.035 * (1 - alpha[mask]).mean() + regularizer
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite joint inverse-rendering loss in round {number}, step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 2)
        optimizer.step()
        totals += [rgb_error.item(), real_depth.item(), feedback.item()]
    return dict(zip(("rgb", "real_depth", "virtual_depth"), (totals / steps).tolist()))


@torch.no_grad()
def summarize_parameters(model):
    params = model.params
    weights = params["light_logits"].sigmoid().tolist()
    return {
        "ambient": weights[0], "point_light": weights[1],
        "mean_specular": (0.7 * params["specular_logits"].sigmoid()).mean().item(),
        "mean_roughness": (0.18 + 0.72 * params["roughness_logits"].sigmoid()).mean().item(),
        "mean_abs_parameter_update": {name: (value - model.initial[name]).abs().mean().item()
                                      for name, value in params.items()},
    }


def score_results(output, report, state, surfels, rect, frames, checkpoints, rounds):
    train, test = report["train_ids"], report["test_ids"]
    poses, labels, ref_mesh_path = ground_truth(Path(report["sequence"]), frames, rect, train + test)
    unit, rotation, translation, ate = align_poses(
        state["c2w"], poses[train], anchor_depth_scale(state["depth"], labels[:len(train)]))
    if report["alignment_protocol"] != "train-depth" or not np.isclose(unit, report["alignment_scale_mm_per_unit"]):
        raise ValueError("The existing C3VD evaluation scale could not be reproduced")
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = unit * rotation, translation
    ref_depth = labels[-len(test):]
    valid = rect.valid & (ref_depth > 0)
    K = state["rendering_K"]
    reference = ground_truth_mesh(ref_mesh_path)
    reference_scene = raycaster(reference)
    o3d.utility.random.seed(2026)
    reference_points = np.asarray(reference.sample_points_uniformly(450000).points)
    scoped_ref = visible(reference_points, K, poses[test], ref_depth, tolerance=1.5)
    if scoped_ref.sum() < 100:
        raise ValueError("Too few reference samples in the original held-out frusta")
    measured, predictions = {}, {}
    for name, path in checkpoints.items():
        mesh = o3d.io.read_triangle_mesh(str(path))
        if name != "prior_equal_frame_fusion":
            mesh.transform(matrix)
        scene = raycaster(mesh)
        predictions[name] = np.stack([raycast_depth(scene, K, pose, rect.valid.shape) for pose in poses[test]])
        measured[name] = {
            "own_rays": depth_metrics(predictions[name], ref_depth, valid),
            "surface_mm": geometry_metrics(mesh, scene, reference_scene, reference_points[scoped_ref], K, poses[test], ref_depth, 2026),
        }
    common = valid & np.logical_and.reduce([depth > 0 for depth in predictions.values()])
    if not common.any():
        raise ValueError("No held-out rays are visible in every saved round and control")
    for name, depth in predictions.items():
        measured[name]["common_rays"] = depth_metrics(depth, ref_depth, common)
    np.savez_compressed(output / "heldout_depths.npz", reference=ref_depth, valid=valid, common=common, **predictions)
    appearance = evaluate_appearance(output, state, surfels, rect, [frames[index] for index in test], poses[test], matrix, rounds)
    return {"train_alignment_ate_mm": ate, "scale_mm_per_unit": unit, "model_to_reference": matrix.tolist(),
            "common_coverage": float(common.sum() / valid.sum()), "scores": measured, "heldout_appearance": appearance}


def run(args):
    report = read_json(args.source / "metrics.json")
    manifest = read_json(args.verification / "study_source.json")
    train, test, verify = report["train_ids"], report["test_ids"], manifest["verification_ids"]
    if (manifest["train_ids"] != train or manifest["test_ids"] != test or len(set(verify)) != len(verify)
            or len(verify) < 2 or set(verify) & set(train + test)):
        raise ValueError("Training, verification and test splits must be disjoint and match the saved C3VD study")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.source / report["initial_state"]) as data:
        state = dict(data)
    with np.load(args.source / "surfels.npz") as data:
        surfels = dict(data)
    scale, K, poses = float(state["depth_scale"]), state["rendering_K"], state["c2w"]
    rect = Rectification(report["calibration"], *report["image_size"], report["focal_ratio"])
    frames = grouped_frames(Path(report["sequence"]))
    images = np.stack([rect.rgb(frames[index]) for index in train])
    diagnostics = args.output / "track_diagnostics.json"
    if args.score_only and diagnostics.is_file():
        tracks, track_report = None, read_json(diagnostics)
    else:
        checks = np.stack([rect.rgb(args.verification / f"{index:04d}_color.png") for index in verify])
        tracks, _, track_report = build_tracks(images, checks, train, verify, rect.valid, K, state, args.raft_checkpoint)
        write_json(diagnostics, track_report)
    masks = rect.valid & (images.max(-1) > 10) & (images.max(-1) < 254)
    rgb = images.astype(np.float32) / 255
    anchor = np.where(masks & np.isfinite(state["depth"]), state["depth"], 0)
    tensors = cuda(rgb), cuda(masks), cuda(anchor)
    voxel = scale * report["refinement"]["voxel_ratio"]
    baseline = Surfels(surfels, scale, K, rect.valid.shape)
    real = training_views(baseline, poses, rgb, masks)
    del baseline
    grid = fusion_grid(K, real, voxel)
    checkpoints = {"initial": args.output / "initial.ply"}
    if not args.score_only:
        write_mesh(checkpoints["initial"], fuse(K, real, grid, voxel, 4.1 * scale))
    if args.real_control:
        checkpoints["prior_equal_frame_fusion"] = args.real_control

    history = {}
    if args.score_only:
        for branch in BRANCHES:
            for number in range(1, args.rounds + 1):
                name = f"{branch}_{number:02d}"
                folder = args.output / name
                history[name] = read_json(folder / "fit.json")
                checkpoints[name] = folder / "surface.ply"
    else:
        fit_branches(args, surfels, scale, K, poses, rgb, masks, tracks, tensors, grid, voxel, checkpoints, history)

    last = args.output / f"iterative_{args.rounds:02d}" / "surfels.npz"
    relighting = save_relighting(args.output, InverseSurfels.load(last, K, rect.valid.shape), poses[0], rgb[0])
    result = score_results(args.output, report, state, surfels, rect, frames, checkpoints, args.rounds)
    write_json(args.output / "summary.json", {
        "sequence": args.source.parent.name, "train": train, "verification": verify, "test": test,
        "protocol": {"rounds": args.rounds, "steps_per_round": args.steps, "centers": args.centers,
                     "matcher": args.matcher, "voxel_model_units": voxel},
        "tracks": track_report, "history": history, "relighting": relighting, **result,
    })


def fit_branches(args, surfels, scale, K, poses, rgb, masks, tracks, tensors, grid, voxel, checkpoints, history):
    matcher = DLNRMatcher(args.stereo_root, args.stereo_checkpoint, 10) if args.matcher == "dlnr" else SGBMMatcher()
    frozen = None
    for branch in BRANCHES:
        model = InverseSurfels(surfels, scale, K, masks.shape[1:])
        optimizer = make_optimizer(model)
        for number in range(1, args.rounds + 1):
            name = f"{branch}_{number:02d}"
            folder = args.output / name
            folder.mkdir(exist_ok=True)
            feedback = []
            if branch == "frozen_proposals" and number == 1:
                frozen = virtual_targets(model, K, poses, rgb, masks, matcher, tracks, args.centers, folder, grid, voxel)
                if not frozen:
                    raise ValueError("No independently verified virtual rays survived the initial fusion")
            if branch == "frozen_proposals" or (branch == "iterative" and number == 1):
                feedback = frozen
            elif branch == "iterative":
                feedback = virtual_targets(model, K, poses, rgb, masks, matcher, tracks, args.centers, folder, grid, voxel)
            history[name] = {
                "loss": fit_round(model, optimizer, poses, *tensors, feedback, args.steps, number),
                "physical_parameters": summarize_parameters(model),
                "feedback_pixels": sum(int((target > 0).sum().item()) for _, target in feedback),
                "candidate_source": ("frozen_proposals_01" if feedback is frozen else name) if branch != "real_only" else None,
            }
            model.save(folder / "surfels.npz")
            fitted = training_views(model, poses, rgb, masks)
            checkpoints[name] = folder / "surface.ply"
            write_mesh(checkpoints[name], fuse(K, fitted, grid, voxel, 4.1 * scale))
            write_json(folder / "fit.json", history[name])
            print(name, history[name]["loss"], "feedback pixels", history[name]["feedback_pixels"], flush=True)
        del model, optimizer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing C3VD vggt-ba arm directory")
    parser.add_argument("verification", type=Path, help="Additional acquired images and frozen split manifest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--raft-checkpoint", type=Path)
    parser.add_argument("--real-control", type=Path, help="Archived aligned same-frame acquired-image fusion mesh")
    parser.add_argument("--stereo-root", type=Path, default=Path(".local/vendor/gs2mesh"))
    parser.add_argument("--stereo-checkpoint", type=Path, default=Path(".local/checkpoints/DLNR_Middlebury.pth"))
    parser.add_argument("--matcher", choices=("dlnr", "sgbm"), default="dlnr")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--centers", type=int, default=6)
    parser.add_argument("--score-only", action="store_true", help="Rescore saved rounds with the original options")
    args = parser.parse_args()
    if min(args.steps, args.centers) < 1 or args.rounds < 2:
        parser.error("Use at least two rounds, one step per round, and one virtual camera center")
    if not args.score_only and args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be a new or empty directory")
    cv2.setNumThreads(2)
    run(args)


if __name__ == "__main__":
    main()
