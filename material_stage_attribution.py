"""Locate changes in shared-ray depth error from motion compensation through verification."""

import argparse
from itertools import product
import json
from math import factorial
from pathlib import Path

import cv2
import numpy as np
import torch

from dynamic_motion import ego_sequence
from dynamic_scene_study import Surface, gpu, normalize_poses, read_depth
from geometry import project, sample
from inverse_appearance import InverseSurfels
from inverse_scene_study import write_json


SEQUENCES = ("00900141", "00900346", "00900179", "00900187", "00900528", "00900669")
FACTORS = ("motion", "centers", "footprint", "opacity")
PARAMETERS = (("means",), ("quats", "log_scales"), ("opacity_logits",))


def contributions(mae):
    result = {}
    for i, name in enumerate(FACTORS):
        gain = 0.
        for bits in product((0, 1), repeat=4):
            if bits[i]:
                continue
            k = sum(bits)
            weight = factorial(k) * factorial(3 - k) / factorial(4)
            switched = list(bits)
            switched[i] = 1
            gain += weight * (mae[key(bits)] - mae[key(switched)])
        result[name] = gain
    np.testing.assert_allclose(sum(result.values()), mae["mix_0000"] - mae["mix_1111"], atol=1e-9)
    return result


def key(bits):
    return "mix_" + "".join(str(i) for i in bits)


def run(args, sid):
    name = "seq_" + sid
    prior = args.study / name
    oracle = args.oracle / name
    ref = args.sequence_root / name
    report = json.loads((prior / "summary.json").read_text())
    control = json.loads((oracle / "summary.json").read_text())
    fit, test = (np.array(report[name]) for name in ("fit", "test"))
    np.testing.assert_array_equal(control["fit"], fit)
    np.testing.assert_array_equal(control["test"], test)
    assert control["verification_by_round"] == report["checks"]
    units = report["scale_mm"]
    np.testing.assert_allclose(units, control["evaluation_scale_mm_per_unit"], rtol=1e-5)
    assert (report["protocol"]["steps"], report["protocol"]["rounds"], report["protocol"]["points"]) == (36, 2, 16000)
    assert control["protocol"]["steps_per_stage"] == 36 and control["protocol"]["rounds"] == 2

    files = sorted((ref / "color").glob("*.png"))
    rgb, K, _, depth, _, tools, _ = ego_sequence([files[i] for i in fit],
        json.loads((ref / "intrinsics.json").read_text()), args.egolite_root, args.checkpoint)
    scale = float(np.median(depth[depth > 0]))
    depth = np.where((depth > .1 * scale) & (depth < 4 * scale), depth, 0).astype(np.float32)
    masks = (rgb.max(-1) > .039) & (rgb.max(-1) < .996) & (tools < .55)
    with np.load(oracle / "motion_inputs.npz") as pose, np.load(prior / "displacement.npz") as displacement:
        nodes, cameras = pose["nodes"], pose["estimated_camera"]
        np.testing.assert_allclose(K, pose["K"])
        np.testing.assert_array_equal(pose["xy"], displacement["xy"])
        np.testing.assert_allclose(pose["estimated_field"][1:] * units, displacement["egolite"], atol=1e-3)
        methods = ("egolite", "track")
        train_motion = [np.concatenate([np.zeros_like(displacement[m][:1]), displacement[m] / units]) for m in methods]
        motions = [displacement["test_" + method] / units for method in methods]
        test_i = displacement["test"]
        actual_disp = displacement["reference"][test_i]
        visible = displacement["visible"][test_i]
        gauge_field = np.zeros_like(pose["estimated_field"])
    actual = normalize_poses(np.loadtxt(ref / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])[test]
    axes = actual[:, :3, 2].copy()
    actual[:, :3, 3] /= units
    shape = depth.shape[1:]
    surface = Surface(rgb, depth, masks, K, cameras, nodes, gauge_field, scale, report["protocol"]["points"], reference_seed=True)

    def render(field):
        return np.stack([surface.capture(pose, f)[1] * units for pose, f in zip(actual, field)])

    renders = {"seed_zero": render(np.zeros_like(motions[0])),
               "seed_ego": render(motions[0]), "seed_track": render(motions[1])}
    # Evaluation-only tests on the identical unoptimized disks and material associations.
    # Move each labeled center along its first-camera ray; keep disk size, normal, opacity and support IDs.
    @torch.no_grad()
    def expected_only(field):
        out = []
        for pose, f in zip(actual, field):
            _, z, alpha, *_ = surface.model.render(pose, offsets=surface.offsets(gpu(f)))
            supported = (alpha > 0.4) & (z > 0.03 * scale) & (z < 4 * scale)
            out.append(torch.where(supported, z, 0).cpu().numpy() * units)
        return np.stack(out)

    first_depth = read_depth(ref, [int(fit[0])], shape)[0]
    means = surface.model.params["means"]
    xyz = means.detach().cpu().numpy()
    uv, z = project(xyz, K, cameras[0])
    labeled_z = sample(first_depth, uv, cv2.INTER_NEAREST)
    labeled = (labeled_z > 0) & (z > 0)
    fixed_xyz = xyz.copy()
    center = cameras[0, :3, 3]
    fixed_xyz[labeled] = center + (xyz[labeled] - center) * (labeled_z[labeled] / (units * z[labeled]))[:, None]
    sensitivity = {}
    for method, field in zip(("ego", "track"), motions):
        sensitivity["expected_" + method] = expected_only(field)
    surface.model.params["means"] = gpu(fixed_xyz)
    for method, field in zip(("ego", "track"), motions):
        sensitivity["refdepth_" + method] = render(field)
    surface.model.params["means"] = means
    models = [InverseSurfels.load(prior / f"{name}_surfels.npz", K, shape) for name in ("egolite", "track")]
    np.testing.assert_array_equal(models[0].groups.cpu().numpy(), models[1].groups.cpu().numpy())
    # Primitive IDs are preserved by the fixed-reference initialization; no densification or pruning.
    np.testing.assert_array_equal(surface.model.groups.cpu().numpy(), models[0].groups.cpu().numpy())
    for bits in product((0, 1), repeat=4):
        for index, params in zip(bits[1:], PARAMETERS):
            for param in params:
                surface.model.params[param] = models[index].params[param]
        renders[key(bits)] = render(motions[bits[0]])

    # Paired intervention: change center depths at initialization only. Keep original RGB/depth losses,
    # disk geometry, frozen node associations, cameras, optimizer schedule and seeds.
    for method, training_field, test_field in zip(("ego", "track"), train_motion, motions):
        for corrected in (False, True):
            surface = Surface(rgb, depth, masks, K, cameras, nodes, training_field, scale,
                              report["protocol"]["points"], reference_seed=True)
            if corrected:
                with torch.no_grad():
                    surface.model.params["means"].copy_(gpu(fixed_xyz))
            surface.fit(rgb, depth, masks, cameras, np.zeros(len(nodes)), 36, 14, freeze_field=True)
            prefix = "refdepth_fit_" if corrected else "replay_fit_"
            sensitivity[prefix + method] = render(test_field)
    with np.load(prior / "evaluation_rays.npz") as last, np.load(oracle / "evaluation_rays.npz") as old:
        truth = last["reference"]
        np.testing.assert_array_equal(truth, old["reference"])
        renders.update({"fit_zero": last["zero"], "fit_ego": last["egolite"], "fit_track": last["track"],
                        "rgb_ego": old["motion_00_rgb_2"], "rgb_track": last["rgb_final"],
                        "gate_ego": old["motion_00_verified_2"], "gate_track": last["legacy_gate_final"],
                        "agreement_track": last["agreement_gate_final"]})
        anchor = old["motion_00"]
        original_mask = last["common_motion"]
    valid = (truth > 0) & np.isfinite(truth)
    shared = valid & np.logical_and.reduce([np.isfinite(z) & (z > 0) for z in renders.values()])
    if not shared.any():
        raise ValueError(f"No common rays for {name}")
    errors = {k: np.abs(v.astype(float) - truth) for k, v in renders.items()}
    mae = {k: float(v[shared].mean()) for k, v in errors.items()}
    # Validate reconstructed offsets, camera, seed associations and camera-scale conventions against archived renders.
    replay = {key: float(np.abs(renders[key][shared] - renders[archived][shared]).mean())
              for key, archived in (("mix_0000", "fit_ego"), ("mix_1111", "fit_track"))}
    overlap = shared & (anchor > 0)
    if not overlap.any():
        raise ValueError("Missing duplicate EgoLite baseline")
    replay["independent_fit_ego"] = float(np.abs(anchor[overlap] - renders["fit_ego"][overlap]).mean())
    components = contributions(mae)
    gain = {s: mae[s + "_ego"] - mae[s + "_track"] for s in ("seed", "fit", "rgb", "gate")}
    transitions = {s: gain[s] - gain[prev] for prev, s in (("seed", "fit"), ("fit", "rgb"), ("rgb", "gate"))}
    # Use the same material node-times for the vector EPE and its camera-axis component.
    nodescores = {}
    for label, predicted in zip(("ego", "track"), motions):
        difference = predicted * units - actual_disp
        axial = np.einsum("tnc,tc->tn", difference, axes)
        nodescores[label] = {"epe_median": float(np.median(np.linalg.norm(difference[visible], axis=-1))),
                             "abs_axial_median": float(np.median(np.abs(axial[visible]))),
                             "tangential_median": float(np.median(np.linalg.norm((difference - axial[..., None] * axes[:, None])[visible], axis=-1)))}
    frame_results = [{"frame": int(t), "rays": int(mask.sum()),
                      "mae": {k: float(e[i][mask].mean()) for k, e in errors.items()} if mask.any() else {}}
                     for i, (t, mask) in enumerate(zip(test, shared))]
    secondary_mask = shared & np.logical_and.reduce([np.isfinite(z) & (z > 0) for z in sensitivity.values()])
    if not secondary_mask.any():
        raise ValueError("No overlapping rays in initial-depth intervention")
    probes = dict(sensitivity, **{k: renders[k] for k in ("seed_ego", "seed_track", "fit_ego", "fit_track", "gate_ego", "gate_track", "rgb_ego", "rgb_track")})
    probe_mae = {k: float(np.mean(abs(d[secondary_mask].astype(float) - truth[secondary_mask]))) for k, d in probes.items()}
    seed_tests = {s: probe_mae[s + "_ego"] - probe_mae[s + "_track"] for s in ("seed", "expected", "refdepth", "fit", "replay_fit", "refdepth_fit", "rgb", "gate")}
    fitted_difference = errors["fit_ego"] - errors["fit_track"]
    original_only = original_mask & ~shared
    archived_gain = float(fitted_difference[original_mask].mean())
    np.testing.assert_allclose(archived_gain, report["geometry"]["egolite"]["common"]["mae_mm"] -
                               report["geometry"]["track"]["common"]["mae_mm"], atol=1e-5)
    result = dict(sequence=name, fit=fit.tolist(), test=test.tolist(), shared_rays=int(shared.sum()),
                  valid_rays=int(valid.sum()), coverage=float(shared.sum()/valid.sum()), mae_mm=mae,
                  gains_mm=gain, change_in_gain_mm=transitions, gate_over_equal_budget_mm=mae["rgb_track"] - mae["agreement_track"],
                  fitted_factor_contributions_mm=components, replay_mean_abs_depth_difference_mm=replay, node_errors_mm=nodescores,
                  gate_ego_over_rgb_mm=mae["rgb_ego"]-mae["gate_ego"], gate_track_over_rgb_mm=mae["rgb_track"]-mae["gate_track"],
                  sensitivity_gain_mm=seed_tests, secondary_common_rays=int(secondary_mask.sum()),
                  sensitivity_mae_mm=probe_mae, labeled_seed_fraction=float(labeled.mean()), labeled_seed_depth_mae_mm=float(np.abs(z[labeled]*units-labeled_z[labeled]).mean()),
                  original_fit_gain_mm=archived_gain, original_only_rays=int(original_only.sum()),
                  original_only_gain_mm=float(fitted_difference[original_only].mean()) if original_only.any() else None,
                  per_frame=frame_results)
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "stage_depths.npz", reference=truth, common=shared, sensitivity_common=secondary_mask, **renders, **sensitivity)
    write_json(out / "summary.json", result)
    print(name, "stage gains", gain, "contributions", components, "replay", replay, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence_root", type=Path)
    parser.add_argument("--egolite-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--study", type=Path, default=Path("runs/persistent_material_study"))
    parser.add_argument("--oracle", type=Path, default=Path("runs/dynamic_motion_oracle"))
    parser.add_argument("--output", type=Path, default=Path("runs/material_stage_attribution"))
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=SEQUENCES)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for sequence in args.sequences:
        run(args, sequence)


if __name__ == "__main__":
    main()
