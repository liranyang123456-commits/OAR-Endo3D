"""Compare RGB-only tissue estimators with persistent simulator material identities."""

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np

from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_motion_oracle import evaluate
from dynamic_scene_study import (Surface, geometry_targets, image, normalize_poses, prepare_window,
                                 propose, read_depth, scene_arguments, verify_updates)
from inverse_scene_study import write_json
from material_motion import estimate_track_motion
from refine import DLNRMatcher, SGBMMatcher


def material_subset(path, xy, shape, frames):
    with np.load(path) as export:
        if tuple(export["reference_shape"]) != shape or not np.array_equal(export["frames"], frames):
            raise ValueError("The exported material window must match the reconstruction window")
        pix = export["reference_xy"]
        lookup = np.full(shape, -1, int)
        lookup[pix[:, 1], pix[:, 0]] = np.arange(len(pix))
        mapping = lookup[xy[:, 1].astype(int), xy[:, 0].astype(int)]
        good = mapping >= 0
        idx = mapping.clip(0)
        return (export["xyz_mm"][0, idx], export["displacement_mm"][:, idx], export["visible"][:, idx] & good,
                export["parallax_deg"][:, idx], float(np.nanmin(export["replay_depth_agreement"])))


def summarize_motion(predictions, truth, visible, parallax):
    motion = np.linalg.norm(truth, axis=-1)
    errors = {name: np.linalg.norm(values - truth, axis=-1) for name, values in predictions.items()}
    strata = {"overall": visible}
    for low, high, label in ((0, 0.5, "lt_0.5mm"), (0.5, 1.5, "0.5_to_1.5mm"), (1.5, np.inf, "ge_1.5mm")):
        moving = visible & (motion >= low) & (motion < high)
        strata[label] = moving
        strata[label + "_low_parallax"] = moving & (parallax < 1)
        strata[label + "_high_parallax"] = moving & (parallax >= 1)
    return {group: {"samples": int(mask.sum()),
                    "median_epe_mm": {name: float(np.median(error[mask])) if mask.any() else None
                                      for name, error in errors.items()}}
            for group, mask in strata.items()}


def run(args):
    (paths, fit, checks, tests, rgb, K, depths, scale, masks, xy, nodes, tracks, cycles, _, anchors, _,
     camera, legacy, _) = prepare_window(args)
    improved, noise = estimate_track_motion(nodes, tracks, cycles, depths, K, camera, anchors, scale)
    fields = {"zero": np.zeros_like(legacy), "egolite": legacy, "track": improved}
    losses, snapshots, proposals = {}, {}, {}
    fixed = dict(rgb=rgb, depths=depths, masks=masks, poses=camera, anchor=anchors,
                 steps=args.steps, freeze_field=True)
    for name, field in fields.items():
        surface = Surface(rgb, depths, masks, K, camera, nodes, field, scale, args.points, reference_seed=True)
        losses[name] = surface.fit(seed=14, **fixed)
        snapshots[name] = surface
        print(name, losses[name], flush=True)
    verify_images = np.stack([image(paths[i], depths.shape[1:]) for i in checks]).astype(np.float32) / 255
    held, cycle = reference_tracks(np.concatenate([rgb[:1], verify_images]), xy, args.raft_checkpoint)
    check_pose, check_field = interpolate_motion(fit, checks, camera, improved)
    _, check_noise = interpolate_motion(fit, checks, camera, noise)
    verify_splits = [np.arange(i, len(checks), args.rounds) for i in range(args.rounds)]
    matcher = DLNRMatcher(args.stereo_root, args.stereo_checkpoint, 10) if args.matcher == "dlnr" else SGBMMatcher()
    branches = {name: copy.deepcopy(snapshots["track"]) for name in ("rgb", "legacy_gate", "agreement_gate")}
    middle = len(fit) // 2
    for number, use in enumerate(verify_splits, 1):
        for name in ("legacy_gate", "agreement_gate"):
            surface = branches[name]
            # The first round starts from identical models and shares exactly one set of proposals.
            if number == 1 and name == "agreement_gate":
                delta, candidates = proposals["legacy_gate_1"][:2]
            else:
                delta, candidates = propose(surface, nodes, K, camera[middle], improved[middle], matcher)
            visibility = np.stack([surface.capture(check_pose[i], check_field[i])[1] for i in use])
            weight, counts = verify_updates(nodes, xy, delta, candidates, held[1:][use], cycle[1:][use], check_pose[use],
                                            check_field[use], check_noise[use], visibility, K, agreement=name == "agreement_gate")
            key = f"{name}_{number}"
            proposals[key] = (delta, candidates, weight, counts)
            targets = geometry_targets(surface, nodes, delta, weight)
            losses[key] = surface.fit(seed=14 + number, targets=targets, **fixed)
            print(key, counts, flush=True)
        control = f"rgb_{number}"
        losses[control] = branches["rgb"].fit(seed=14 + number, **fixed)
        if number == 1:
            unchecked = copy.deepcopy(snapshots["track"])
            delta, candidates = proposals["legacy_gate_1"][:2]
            target = geometry_targets(unchecked, nodes, delta, candidates.astype(float))
            losses["unchecked_1"] = unchecked.fit(seed=15, targets=target, **fixed)
            snapshots["unchecked_1"] = unchecked

    # Open the simulation references only after all fitting and gate decisions are complete.
    reference = args.reference
    first = read_depth(reference, [fit[0]], depths.shape[1:])[0]
    valid = (first > 0) & (depths[0] > 0)
    if valid.sum() < 100:
        raise ValueError("Too few labeled depths for the shared scale conversion")
    units = float(np.median(first[valid] / depths[0][valid]))
    actual = normalize_poses(np.loadtxt(reference / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])
    actual[:, :3, 3] /= units
    true_nodes, truth, visible, parallax, replay_audit = material_subset(
        args.material_labels, xy, depths.shape[1:], np.arange(args.start, args.start + args.window))
    test_i, fit_i = tests - args.start, fit - args.start
    forecast, interpolated = {}, {}

    def render(name, surface, field):
        _, state = interpolate_motion(fit, tests, camera, field)
        forecast[name] = np.stack([surface.capture(cam, f)[1] * units for cam, f in zip(actual[tests], state)])
        return state * units

    for name, field in fields.items():
        interpolated[name] = render(name, snapshots[name], field)
        snapshots[name].save(args.output, name)
    names = {"rgb": "rgb_final", "legacy_gate": "legacy_gate_final", "agreement_gate": "agreement_gate_final"}
    for branch, key in names.items():
        render(key, branches[branch], improved)
    render("unchecked_1", snapshots["unchecked_1"], improved)
    truth_depth = read_depth(reference, tests, depths.shape[1:])
    shared_motion, geometry = evaluate({name: forecast[name] for name in fields}, truth_depth)
    shared_gate, geometry_gate = evaluate({name: forecast[name] for name in names.values()}, truth_depth)
    np.savez_compressed(args.output / "evaluation_rays.npz", reference=truth_depth, common_motion=shared_motion,
                        common_gate=shared_gate, **forecast)
    fit_pred = {name: values[1:] * units for name, values in fields.items()}
    epe_fit = summarize_motion(fit_pred, truth[fit_i[1:]], visible[fit_i[1:]], parallax[fit_i[1:]])
    epe_test = summarize_motion(interpolated, truth[test_i], visible[test_i], parallax[test_i])
    np.savez_compressed(args.output / "displacement.npz", reference=truth, visible=visible, xy=xy, parallax_deg=parallax,
                        test=test_i, fit=fit_i, **{f"test_{k}": v for k, v in interpolated.items()}, **fit_pred)
    audit = {}
    before = np.linalg.norm(units * nodes - true_nodes, axis=-1)
    for key, (delta, candidates, weight, counts) in proposals.items():
        after = np.linalg.norm(units * (nodes + delta) - true_nodes, axis=-1)
        labeled = candidates & visible[0]
        beneficial = labeled & (before - after > 0.5)
        harmful = labeled & (after - before > 0.5)
        accepted = weight > 0
        audit[key] = {**counts, "labeled": int(labeled.sum()), "helpful": int(beneficial.sum()),
                      "harmful": int(harmful.sum()), "helpful_retained": int((beneficial & accepted).sum()),
                      "harmful_retained": int((harmful & accepted).sum())}
        np.savez_compressed(args.output / f"{key}_audit.npz", delta=delta, proposed=candidates, labeled=labeled,
                            helpful=beneficial, harmful=harmful, weight=weight)
    write_json(args.output / "summary.json", dict(sequence=args.sequence.name, epe_fit=epe_fit, epe_test=epe_test,
               geometry=geometry, geometry_gate=geometry_gate, shared_motion=int(shared_motion.sum()),
               shared_gate=int(shared_gate.sum()), tissue_rays=int((truth_depth > 0).sum()), scale_mm=units,
               replay_min_depth_agreement=replay_audit, fit=fit.tolist(), test=tests.tolist(),
               checks=[checks[i].tolist() for i in verify_splits], losses=losses, audit=audit,
               protocol=dict(steps=args.steps, rounds=args.rounds, points=args.points, matcher=args.matcher)))


def main():
    parser = scene_arguments(argparse.ArgumentParser(description=__doc__), motion_diagnostic=True)
    parser.add_argument("--material-labels", type=Path, required=True)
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
