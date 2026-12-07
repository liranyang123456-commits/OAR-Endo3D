"""Compare registered runs on their common held-out depth pixels."""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry import depth_metrics


RUNS = ("vggt", "vggt-ba", "endo3r")
FACTORIAL = ("vggt", "vggt-pose", "vggt-depth", "vggt-ba")
ABLATION_RUNS = (*FACTORIAL, "vggt-official-ba")
METHODS = ("baseline", "render_only", "virtual_unchecked", "virtual_checked")
PROTOCOL = ("sequence", "train_ids", "test_ids", "image_size", "calibration",
            "focal_ratio", "steps", "max_points", "alignment_protocol")
REFINEMENT = ("stereo_backend", "virtual_centers", "virtual_stereo_pairs", "voxel_ratio")


def factorial_effects(runs, methods):
    effects = {}
    for method in methods:
        raw, pose, depth, both = (
            runs[arm]["methods"][method]["heldout_common_to_all_runs"]["mae_mm"] for arm in FACTORIAL
        )
        effects[method] = {
            "joint_gain_mm": raw - both,
            "pose_gain_at_raw_depth_mm": raw - pose,
            "pose_gain_at_refined_depth_mm": depth - both,
            "depth_gain_at_raw_pose_mm": raw - depth,
            "depth_gain_at_refined_pose_mm": pose - both,
            "average_pose_gain_mm": ((raw - pose) + (depth - both)) / 2,
            "average_depth_gain_mm": ((raw - depth) + (pose - both)) / 2,
            "interaction_gain_mm": pose + depth - raw - both,
        }
    return effects


def compare(root, runs=RUNS, *, baseline_only=False):
    methods = ("baseline",) if baseline_only else METHODS
    suffix = "_baseline" if baseline_only else ""
    settings = ("voxel_ratio",) if baseline_only else (*REFINEMENT, "stereo_iters")
    reports, predictions = {}, {}
    reference = valid = None
    for name in runs:
        directory = root / name
        report = json.loads((directory / f"metrics{suffix}.json").read_text())
        if report.get("initializer", "vggt") != name:
            raise ValueError(f"Expected initializer {name} in {directory}")
        if reports:
            first = reports[runs[0]]
            if any(first[key] != report[key] for key in PROTOCOL) or any(
                first["refinement"].get(key) != report["refinement"].get(key) for key in settings
            ):
                raise ValueError(f"Different evaluation or reconstruction settings in {directory}")
        reports[name] = report
        with np.load(directory / f"heldout_depths{suffix}.npz") as data:
            if reference is None:
                reference, valid = data["reference"], data["valid"]
            elif not np.array_equal(reference, data["reference"]) or not np.array_equal(valid, data["valid"]):
                raise ValueError(f"Different held-out ground truth in {directory}")
            predictions[name] = {method: data[method] for method in methods}

    all_visible = np.logical_and.reduce([depth > 0 for layers in predictions.values() for depth in layers.values()])
    shared = all_visible & valid & (reference > 0)
    if not shared.any():
        raise ValueError("No valid held-out pixels are covered by every compared mesh")
    common_fraction = float(shared.sum() / ((reference > 0) & valid).sum())
    output = {
        "protocol": {key: reports[runs[0]][key] for key in PROTOCOL},
        "refinement": {key: reports[runs[0]]["refinement"].get(key) for key in settings},
        "common_coverage_fraction": common_fraction,
        "common_coverage_pixels": int(shared.sum()),
        "runs": {},
    }
    for name, report in reports.items():
        run = {
            "alignment_scale_mm_per_unit": report["alignment_scale_mm_per_unit"],
            "train_ate_mm": report["alignment_training_ate_mm"],
            "initial": report["initial_geometry_diagnostics"],
            "methods": {},
        }
        for method in methods:
            metrics = report["methods"][method]
            run["methods"][method] = {
                "heldout": metrics["heldout_depth"],
                "heldout_common_to_all_runs": depth_metrics(predictions[name][method], reference, shared),
                "reference_mesh": metrics["reference_mesh"],
            }
        output["runs"][name] = run
    if all(arm in runs for arm in FACTORIAL):
        output["factorial_effects"] = factorial_effects(output["runs"], methods)
    (root / f"comparison{suffix}.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"Common depth coverage across all variants: {100 * common_fraction:.2f}%")
    for name, run in output["runs"].items():
        for method in methods:
            result = run["methods"][method]
            print(name, method, "ATE", run["train_ate_mm"], "held-out", result["heldout"],
                  "common", result["heldout_common_to_all_runs"], "mesh", result["reference_mesh"])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pose-depth-ablation", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    compare(args.root, ABLATION_RUNS if args.pose_depth_ablation else RUNS, baseline_only=args.baseline_only)
