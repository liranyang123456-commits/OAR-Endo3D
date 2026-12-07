"""Compute paired geometry comparisons on identical held-out rays."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from c3vd import grouped_frames, reference_poses
from compare_runs import FACTORIAL, PROTOCOL
from fetch_c3vd_study import SEQUENCES


PAIRS = (
    ("baseline", "real_mvs"),
    ("baseline", "real_mvs_fused"),
    ("baseline", "virtual_unchecked"),
    ("baseline", "virtual_checked"),
    ("render_only", "virtual_unchecked"),
    ("real_mvs_fused", "virtual_unchecked"),
    ("real_mvs_fused", "virtual_checked"),
    ("virtual_unchecked", "virtual_checked"),
)


def motion(root, ids):
    cameras = reference_poses(root, grouped_frames(root))[ids]
    displacement = np.diff(cameras[:, :3, 3], axis=0)
    speed = np.linalg.norm(displacement, axis=1)
    path = speed.sum()
    steps = cameras[:-1, :3, :3].transpose(0, 2, 1) @ cameras[1:, :3, :3]
    axial_distance = np.abs(np.sum(displacement * cameras[:-1, :3, 2], axis=-1)).sum()
    return {
        "sampled_train_path_mm": float(path),
        "axial_translation_fraction": float(axial_distance / path) if path > 0 else None,
        "cumulative_rotation_deg": float(np.rad2deg(Rotation.from_matrix(steps).magnitude()).sum()),
    }


def paired_error(reference, valid, before, after):
    before_ok, after_ok = (before > 0) & valid, (after > 0) & valid
    common = before_ok & after_ok

    def mean_error(prediction, mask):
        return float(np.abs(prediction[mask] - reference[mask]).mean()) if mask.any() else None

    before_mae, after_mae = mean_error(before, common), mean_error(after, common)
    added, removed = after_ok & ~before_ok, before_ok & ~after_ok
    return {
        "common_pixels": int(common.sum()),
        "common_coverage": float(common.sum() / valid.sum()),
        "before_mae_mm": before_mae, "after_mae_mm": after_mae,
        "gain_mm": before_mae - after_mae if common.any() else None,
        "new_pixel_fraction": float(added.sum() / valid.sum()),
        "new_pixel_mae_mm": mean_error(after, added),
        "lost_pixel_fraction": float(removed.sum() / valid.sum()),
        "lost_pixel_mae_mm": mean_error(before, removed),
    }


def load_arm(folder):
    suffix = "" if (folder / "metrics.json").is_file() else "_baseline"
    report = json.loads((folder / f"metrics{suffix}.json").read_text())
    with np.load(folder / f"heldout_depths{suffix}.npz") as data:
        return report, dict(data)


def sequence_summary(folder):
    reports, outputs = zip(*(load_arm(folder / arm) for arm in FACTORIAL))
    proto = reports[0]
    reference, valid = outputs[0]["reference"], outputs[0]["valid"]
    for name, report, arrays in zip(FACTORIAL, reports, outputs):
        if (
            report["initializer"] != name
            or any(report[key] != proto[key] for key in PROTOCOL)
            or report["refinement"]["voxel_ratio"] != proto["refinement"]["voxel_ratio"]
            or not np.array_equal(arrays["reference"], reference)
            or not np.array_equal(arrays["valid"], valid)
        ):
            raise ValueError(f"{folder.name}: protocol mismatch for {name}")
    valid = valid & (reference > 0)
    shared = valid & np.logical_and.reduce([arrays["baseline"] > 0 for arrays in outputs])
    errors = [float(np.abs(arrays["baseline"][shared] - reference[shared]).mean()) for arrays in outputs] if shared.any() else [None] * len(FACTORIAL)
    raw, pose, depth, joint = errors
    factorial = {
        "joint_gain_mm": raw - joint,
        "pose_gain_raw_depth_mm": raw - pose,
        "depth_gain_raw_pose_mm": raw - depth,
        "interaction_mm": pose + depth - raw - joint,
    } if shared.any() else None
    last, last_output = reports[-1], outputs[-1]
    if last["refinement"].get("real_mvs") is None:
        raise ValueError(f"{folder.name}: joint arm lacks the real-RGB fusion stage")
    return {
        "cohort": "development" if folder.name == "cecum_t1_a" else "replication",
        "motion": motion(Path(proto["sequence"]), proto["train_ids"]),
        "train_ids": proto["train_ids"],
        "test_ids": proto["test_ids"],
        "factorial_common_coverage": float(shared.sum() / valid.sum()),
        "factorial_baseline": dict(zip(FACTORIAL, errors)),
        "factorial_effects": factorial,
        "initial_geometry": {name: {
            "train_ate_mm": report["alignment_training_ate_mm"],
            "supported_depth_observations": sum(
                x["tracks"] for x in report["initialization_diagnostics"].get("frame_depth_support", [])
            ),
            "camera_only_scale_available": report["alignment_camera_only_scale_mm_per_unit"] is not None,
        } for name, report in zip(FACTORIAL, reports)},
        "factorial_mesh": {name: report["methods"]["baseline"] for name, report in zip(FACTORIAL, reports)},
        "joint_arm": last["methods"],
        "paired": {f"{a}_vs_{b}": paired_error(reference, valid, last_output[a], last_output[b])
                   for a, b in PAIRS if a in last_output and b in last_output},
        "real_mvs": last["refinement"]["real_mvs"],
        "candidate_audit": last["candidate_audit"],
    }


def group_statistics(values):
    values = [x for x in values if x is not None]
    if not values:
        return {"count": 0}
    return {"count": len(values), "wins": int(np.sum(np.asarray(values) > 0)),
            "median_mm": float(np.median(values)), "range_mm": [float(min(values)), float(max(values))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summaries, incomplete = {}, {}
    for name in SEQUENCES:
        try:
            summaries[name] = sequence_summary(args.output / name)
        except FileNotFoundError as error:
            incomplete[name] = str(error.filename)
    replication = [row for row in summaries.values() if row["cohort"] == "replication"]
    aggregate = {
        key: group_statistics(row["factorial_effects"][key] for row in replication if row["factorial_effects"])
        for key in ("joint_gain_mm", "interaction_mm")
    }
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        aggregate[key] = group_statistics(row["paired"][key]["gain_mm"] for row in replication if key in row["paired"])
    report = {"sequences": summaries, "incomplete": incomplete, "replication_only": aggregate}
    (args.output / "study_summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps({"completed": list(summaries), "incomplete": incomplete, "replication_only": aggregate}, indent=2))


if __name__ == "__main__":
    main()
