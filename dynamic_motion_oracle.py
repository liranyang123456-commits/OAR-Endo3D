"""Controlled simulator intervention on camera and tissue motion for dynamic 2DGS."""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dynamic_motion import interpolate_motion, reference_tracks, xyz_from_pixels
from dynamic_scene_study import (Surface, geometry_targets, image, normalize_poses, prepare_window,
                                 propose, read_depth, scene_arguments, verify_updates)
from geometry import depth_metrics, sample
from inverse_scene_study import write_json
from refine import DLNRMatcher, SGBMMatcher


def reference_displacements(sequence, fit, xy, shape, original_poses):
    """Transport reference pixels along full-resolution flow; accumulate block-mean 3D labels."""
    intrinsics = json.loads((sequence / "intrinsics.json").read_text())
    size = np.array([intrinsics["width"], intrinsics["height"]])
    points = (xy.astype(np.float32) + 0.5) * (size / shape[::-1]) - 0.5
    tissue = np.zeros((len(fit), len(xy)), bool)
    displacement = np.zeros((len(fit), len(xy), 3), np.float32)
    rotation = original_poses[fit[0], :3, :3]

    def on_tissue(frame):
        path = sequence / "object_mask" / f"{frame:06d}.png"
        instance = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if instance is None:
            raise FileNotFoundError(path)
        return sample(instance, points, cv2.INTER_NEAREST) == 1

    valid = on_tissue(fit[0])
    tissue[0] = valid
    total = np.zeros_like(displacement[0])
    slots = {frame: i for i, frame in enumerate(fit)}
    for frame in range(fit[0], fit[-1]):
        with np.load(sequence / "flow" / f"{frame:06d}.npz") as record:
            motion_2d = sample(record["flow"].astype(np.float32), points, cv2.INTER_NEAREST)
        with np.load(sequence / "abs_motion" / f"{frame:06d}.npz") as record:
            stride = int(record["stride"])
            motion_3d = sample(record["world_disp"].astype(np.float32),
                               (points + 0.5) / stride - 0.5, cv2.INTER_NEAREST)
        valid &= np.isfinite(motion_2d).all(-1) & np.isfinite(motion_3d).all(-1)
        points += np.where(valid[:, None], motion_2d, 0)
        valid &= ((points >= 0) & (points < size - 1)).all(-1) & on_tissue(frame + 1)
        total += np.where(valid[:, None], motion_3d, 0) @ rotation
        if frame + 1 in slots:
            at = slots[frame + 1]
            tissue[at] = valid
            displacement[at] = np.where(valid[:, None], total, 0)
    return displacement, tissue


def evaluate(forecasts, truth):
    if len(forecasts) < 2:
        raise ValueError("A shared-ray comparison needs at least two arms")
    valid = np.isfinite(truth) & (truth > 0)
    shared = valid & np.logical_and.reduce([np.isfinite(z) & (z > 0) for z in forecasts.values()])
    if not shared.any():
        raise ValueError("No reference rays are visible in all arms")
    results = {}
    for name, z in forecasts.items():
        covered = valid & np.isfinite(z) & (z > 0)
        results[name] = {"common": depth_metrics(z, truth, shared), "own": depth_metrics(z, truth, valid),
                         "within_2mm_coverage": float((covered & (abs(z - truth) <= 2)).sum() / valid.sum())}
    return shared, results


def compare_arms(forecasts, truth):
    groups = {"factorial": [f"motion_{i}{j}" for i in (0, 1) for j in (0, 1)]}
    stages = ("unchecked_1", "rgb_1", "verified_1")
    for baseline in ("motion_00", "motion_11"):
        groups[baseline] = [name for name in forecasts if name.startswith(f"{baseline}_")]
        if not all(f"{baseline}_{stage}" in groups[baseline] for stage in stages):
            raise ValueError(f"Incomplete feedback controls for {baseline}")
    metrics, ray_masks = {}, {}
    for comparison, names in groups.items():
        shared, result = evaluate({name: forecasts[name] for name in names}, truth)
        ray_masks[f"common_{comparison}"] = shared
        metrics[comparison] = {"shared_rays": int(shared.sum()), "shared_coverage": float(shared.sum() / (truth > 0).sum()),
                               "arms": result}
    return metrics, ray_masks


def run(args):
    (paths, fit, checks, tests, rgb, K, depth, scale, masks, xy, nodes, _, _, _,
     anchor, _, estimated_camera, estimated_field, noise) = prepare_window(args)
    if not np.allclose(estimated_camera[0], np.eye(4), atol=1e-5):
        raise ValueError("Estimated poses must be expressed in the first fitting camera")
    reference = args.reference
    raw_poses = np.loadtxt(reference / "pose_c2w.txt").reshape(-1, 4, 4)
    if len(raw_poses) <= fit[-1]:
        raise ValueError("Reference poses do not cover the fixed window")
    reference_camera = normalize_poses(raw_poses, fit[0])
    first = read_depth(reference, [fit[0]], depth.shape[1:])[0]
    valid = (first > 0) & (depth[0] > 0)
    if valid.sum() < 100:
        raise ValueError("Too few reference depths to establish the shared unit conversion")
    mm_per_unit = float(np.median(first[valid] / depth[0][valid]))
    reference_camera[:, :3, 3] /= mm_per_unit
    labels, tracked = reference_displacements(reference, fit, xy, depth.shape[1:], raw_poses)
    if not tracked[1:].any():
        raise ValueError("No labeled tissue tracks in fitting frames")
    oracle_field = np.where(tracked[..., None], labels / mm_per_unit, estimated_field)
    oracle_field[0] = 0
    labeled = tracked[1:]
    epe = np.linalg.norm(estimated_field[1:] * mm_per_unit - labels[1:], axis=-1)[labeled]
    motion = np.linalg.norm(labels[1:], axis=-1)[labeled]
    errors = (estimated_camera[:, :3, 3] - reference_camera[fit, :3, 3]) * mm_per_unit
    rotation = estimated_camera[:, :3, :3] @ reference_camera[fit, :3, :3].transpose(0, 2, 1)
    diagnostics = {"labeled_nodes_by_fit_frame": tracked.sum(1).tolist(),
                   "labeled_nonreference_fraction": float(labeled.mean()),
                   "zero_field_median_epe_mm": float(np.median(motion)),
                   "estimated_field_median_epe_mm": float(np.median(epe)),
                   "estimated_camera_rmse_mm": float(np.sqrt(np.mean(np.sum(errors**2, axis=-1)))),
                   "estimated_camera_median_rotation_deg": float(np.median(np.rad2deg(Rotation.from_matrix(rotation).magnitude()))),
                   "reference_camera_path_mm": float(np.linalg.norm(np.diff(raw_poses[fit, :3, 3], axis=0), axis=-1).sum())}
    forecast, losses, audits = {}, {}, {}

    def save(name, surface, poses, displacement):
        surface.save(args.output, name)
        _, states = interpolate_motion(fit, tests, poses, displacement)
        forecast[name] = np.stack([surface.capture(pose, state)[1] * mm_per_unit
                                   for pose, state in zip(reference_camera[tests], states)])

    inputs = dict(rgb=rgb, depths=depth, masks=masks, anchor=anchor, steps=args.steps, freeze_field=True)
    extremes = {}
    for camera_oracle in (0, 1):
        camera = reference_camera[fit] if camera_oracle else estimated_camera
        for field_oracle in (0, 1):
            field = oracle_field if field_oracle else estimated_field
            name = f"motion_{camera_oracle}{field_oracle}"
            surface = Surface(rgb, depth, masks, K, camera, nodes, field, scale, args.points, reference_seed=True)
            losses[name] = surface.fit(poses=camera, seed=14, **inputs)
            save(name, surface, camera, field)
            if camera_oracle == field_oracle:
                extremes[name] = surface, camera, field
            print(name, losses[name], flush=True)
    np.savez_compressed(args.output / "motion_inputs.npz", fit=fit, K=K, nodes=nodes, xy=xy,
                        estimated_camera=estimated_camera, reference_camera=reference_camera[fit], estimated_field=estimated_field,
                        substituted_field=oracle_field, label_mm=labels, label_support=tracked)
    check_images = np.stack([image(paths[i], depth.shape[1:]) for i in checks]).astype(np.float32) / 255
    held, cycle = reference_tracks(np.concatenate([rgb[:1], check_images]), xy, args.raft_checkpoint)
    verify_splits = [np.arange(i, len(checks), args.rounds) for i in range(args.rounds)]
    matcher = DLNRMatcher(args.stereo_root, args.stereo_checkpoint, 10) if args.matcher == "dlnr" else SGBMMatcher()
    true_nodes = xyz_from_pixels(xy, first, K, np.eye(4))
    for name, (surface, camera, field) in extremes.items():
        continuation = copy.deepcopy(surface)
        held_cameras, held_field = interpolate_motion(fit, checks, camera, field)
        _, held_noise = interpolate_motion(fit, checks, camera, noise)
        for round_id, use in enumerate(verify_splits, 1):
            middle = len(fit) // 2
            delta, candidates = propose(surface, nodes, K, camera[middle], field[middle], matcher)
            held_depth = np.stack([surface.capture(held_cameras[i], held_field[i])[1] for i in use])
            weights, audit = verify_updates(nodes, xy, delta, candidates, held[1:][use], cycle[1:][use],
                                            held_cameras[use], held_field[use], held_noise[use], held_depth, K)
            error0 = np.linalg.norm(mm_per_unit * nodes - true_nodes, axis=-1)
            error1 = np.linalg.norm(mm_per_unit * (nodes + delta) - true_nodes, axis=-1)
            helpful = tracked[0] & candidates & (error0 - error1 > 0.5)
            harmful = tracked[0] & candidates & (error1 - error0 > 0.5)
            final = f"{name}_verified_{round_id}"
            acquired = f"{name}_rgb_{round_id}"
            targets = geometry_targets(surface, nodes, delta, weights)
            audits[final] = {**audit, "target_surfels": 0 if targets is None else len(targets[0]),
                             "helpful": int(helpful.sum()), "harmful": int(harmful.sum()),
                             "accepted_helpful": int((helpful & (weights > 0)).sum()),
                             "accepted_harmful": int((harmful & (weights > 0)).sum())}
            if round_id == 1:
                no_gate = copy.deepcopy(surface)
                unchecked = f"{name}_unchecked_1"
                losses[unchecked] = no_gate.fit(poses=camera, seed=14 + round_id,
                                                targets=geometry_targets(no_gate, nodes, delta, candidates.astype(float)), **inputs)
                save(unchecked, no_gate, camera, field)
                del no_gate
            losses[acquired] = continuation.fit(poses=camera, seed=14 + round_id, **inputs)
            losses[final] = surface.fit(poses=camera, seed=14 + round_id, targets=targets, **inputs)
            save(acquired, continuation, camera, field)
            save(final, surface, camera, field)
            np.savez_compressed(args.output / f"{final}_audit.npz", delta=delta, candidates=candidates,
                                weights=weights, helpful=helpful, harmful=harmful)
            print(final, audits[final], flush=True)

    truth = read_depth(reference, tests, depth.shape[1:])
    metrics, ray_masks = compare_arms(forecast, truth)
    np.savez_compressed(args.output / "evaluation_rays.npz", reference=truth, **ray_masks, **forecast)
    write_json(args.output / "summary.json", {"sequence": args.sequence.name, "fit": fit.tolist(), "test": tests.tolist(),
               "verification_by_round": [checks[i].tolist() for i in verify_splits], "evaluation_scale_mm_per_unit": mm_per_unit,
               "diagnostics": diagnostics, "losses": losses, "audits": audits, "comparisons": metrics,
               "protocol": {"points": args.points, "steps_per_stage": args.steps, "rounds": args.rounds,
                            "matcher": args.matcher, "checkpoint": str(args.egolite_checkpoint), "reference": str(reference)}})


def main():
    parser = scene_arguments(argparse.ArgumentParser(description=__doc__), motion_diagnostic=True)
    args = parser.parse_args()
    if min(args.steps, args.stride, args.rounds) < 1 or args.window < 16 or args.points < 2000:
        parser.error("Window >=16, steps/stride/rounds >=1, and at least 2000 points are required")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Output folder must be empty")
    cv2.setNumThreads(2)
    run(args)


if __name__ == "__main__":
    main()
