"""Replay fixed C3VD proposals and summarize continuous fusion across datasets."""

import argparse
import json
from pathlib import Path
import re
import tarfile

import cv2
import numpy as np

from c3vd import Rectification, grouped_frames, ground_truth
from geometry import align_poses, anchor_depth_scale, depth_metrics, fuse, fusion_grid, raycast_depth, raycaster
from track_verification import TRACK_THRESHOLD, track_update


METHODS = ("virtual_continuous", "virtual_verified", "real_mvs_same_frame_budget")


def read_json(path):
    return json.loads(path.read_text())


def c3vd_replay(study, verified, output):
    import open3d as o3d
    from refine import training_views
    from splat import Surfels

    metadata = read_json(study / "metrics.json")
    root = Path(metadata["sequence"])
    rect = Rectification(metadata["calibration"], *metadata["image_size"], metadata["focal_ratio"])
    frames = grouped_frames(root)
    train, test = metadata["train_ids"], metadata["test_ids"]
    with np.load(study / metadata["initial_state"]) as arrays:
        state = dict(arrays)
    unit = float(state["depth_scale"])
    K, poses = state["rendering_K"], state["c2w"]
    rgb = np.stack([rect.rgb(frames[i]) for i in train])
    valid = rect.valid & (rgb.max(-1) > 10) & (rgb.max(-1) < 254)
    with np.load(study / "surfels.npz") as arrays:
        model = Surfels(dict(arrays), unit, K, rect.valid.shape)
    real = training_views(model, poses, rgb.astype(np.float32) / 255, valid)
    weighted = list(real)
    virtual = study / "virtual"
    for i, pose in enumerate(np.load(virtual / "c2w.npy")[::3]):
        with np.load(virtual / f"{i:02d}_depth.npz") as a, np.load(verified / f"{i:02d}_verification.npz") as b:
            depth = track_update(a["original"], a["stereo"], b["score"], continuous=True)
        image = cv2.cvtColor(cv2.imread(str(virtual / f"{i:02d}_center.png")), cv2.COLOR_BGR2RGB)
        weighted.append((image.astype(np.float32) / 255, depth, pose))
    voxel = unit * metadata["refinement"]["voxel_ratio"]
    mesh = fuse(K, weighted, fusion_grid(K, real, voxel), voxel, unit * 4.1)

    cam, labels, _ = ground_truth(root, frames, rect, train + test)
    scale, R, t, _ = align_poses(poses, cam[train], anchor_depth_scale(state["depth"], labels[:len(train)]))
    if metadata["alignment_protocol"] != "train-depth" or not np.isclose(scale, metadata["alignment_scale_mm_per_unit"]):
        raise ValueError("Evaluation transform differs from frozen C3VD fit")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = scale * R, t
    mesh.transform(transform)
    scene = raycaster(mesh)
    predictions = {"virtual_continuous": np.stack([raycast_depth(scene, K, cam[i], rect.valid.shape) for i in test])}
    for name in METHODS[1:]:
        baseline = o3d.io.read_triangle_mesh(str(verified / f"{name}_aligned_mm.ply"))
        scene = raycaster(baseline)
        predictions[name] = np.stack([raycast_depth(scene, K, cam[i], rect.valid.shape) for i in test])
    with np.load(verified / "depth.npz") as saved:
        if not np.array_equal(saved["depth"], predictions["virtual_verified"]):
            raise ValueError("Replayed hard-gate rays differ from frozen evaluation")
    gt = labels[-len(test):]
    mask = rect.valid & (gt > 0)
    result = ray_summary(gt, mask, predictions)
    if not o3d.io.write_triangle_mesh(str(output / "virtual_continuous_aligned_mm.ply"), mesh):
        raise IOError("Could not write the continuous-fusion C3VD mesh")
    np.savez_compressed(output / "heldout_depths.npz", reference=gt, valid=mask, **predictions)
    return result


def ray_summary(gt, valid, predictions):
    common = valid & np.logical_and.reduce([predictions[name] > 0 for name in METHODS])
    return {
        "common_pixels": int(common.sum()),
        "common_coverage": float(common.sum() / valid.sum()),
        "coverage": {name: depth_metrics(predictions[name], gt, valid)["coverage"] for name in METHODS},
        "common_mae_mm": {name: depth_metrics(predictions[name], gt, common)["mae_mm"] for name in METHODS},
        "exclusive_vs_real": exclusive_support(gt, valid, predictions),
    }


def exclusive_support(gt, valid, predictions):
    soft, _, real = METHODS
    result = {}
    for arm, comparator in ((soft, real), (real, soft)):
        only = valid & (predictions[arm] > 0) & (predictions[comparator] <= 0)
        result[arm] = {"coverage": float(only.sum() / valid.sum()),
                       **{k: v for k, v in depth_metrics(predictions[arm], gt, only).items() if k != "coverage"}}
    return result


def load_replay_metrics(path):
    row = read_json(path)
    if "exclusive_vs_real" not in row:
        with np.load(path.with_name("heldout_depths.npz")) as rays:
            row["exclusive_vs_real"] = exclusive_support(rays["reference"], rays["valid"], {m: rays[m] for m in METHODS})
    return row


def proposal_summary(virtual, verified):
    candidates = supported = hard = continuous = 0
    for path in sorted(verified.glob("*_verification.npz")):
        prefix = path.name.split("_", 1)[0]
        with np.load(virtual / f"{prefix}_depth.npz") as depths, np.load(path) as verification:
            valid = (depths["original"] > 0) & (depths["stereo"] > 0)
            score = verification["score"]
            candidates += int(valid.sum())
            supported += int(np.count_nonzero(valid & np.isfinite(score)))
            hard += int(np.count_nonzero(valid & np.isfinite(score) & (score >= TRACK_THRESHOLD)))
            continuous += int(np.count_nonzero(valid & np.isfinite(score) & (score > 0)))
    return {"candidates": candidates, "supported": supported, "hard_positive": hard,
            "continuous_positive": continuous}


def trajectory_diagnostics(poses, ref):
    scale, R, _, ate = align_poses(poses, ref)
    x, y = poses[:, :3, 3] @ R.T, ref[:, :3, 3]
    a, b = x - x.mean(0), y - y.mean(0)
    spread_x, spread_y = np.linalg.norm(a), np.linalg.norm(b)
    cosine = float((a * b).sum() / (spread_x * spread_y))
    i, j = np.triu_indices(len(x), 1)
    estimated_dist = np.linalg.norm(x[i] - x[j], axis=-1)
    reference_dist = np.linalg.norm(y[i] - y[j], axis=-1)
    usable = (estimated_dist > 1e-6) & (reference_dist > 0.2)
    jackknife = []
    for omit in range(len(x)):
        keep = np.arange(len(x)) != omit
        try:
            jackknife.append(align_poses(poses[keep], ref[keep])[0])
        except ValueError:
            continue
    return {
        "camera_scale": scale, "camera_alignment_ate_mm": ate, "centered_translation_correlation": cosine,
        "reference_position_rms_mm": float(spread_y / np.sqrt(len(x))),
        "reference_path_length_mm": float(np.linalg.norm(np.diff(y, axis=0), axis=1).sum()),
        "rotation_free_spread_ratio": float(spread_y / spread_x),
        "median_nonzero_pair_distance_ratio": float(np.median(reference_dist[usable] / estimated_dist[usable])) if usable.any() else None,
        "leave_one_camera_out_scale_range": [min(jackknife), max(jackknife)] if jackknife else None,
    }


def load_pose_records(path):
    records = {}
    with tarfile.open(path) as archive:
        for member in archive:
            match = re.fullmatch(r"frame_data(\d+)\.json", Path(member.name).name)
            if match:
                with archive.extractfile(member) as stream:
                    records[int(match[1])] = json.load(stream)
    return records


def scale_diagnostics(folder, report, corrected=None):
    with np.load(folder / "alignment_inputs.npz") as archive:
        poses, ref = archive["estimated"], archive["kinematics"]
    result = trajectory_diagnostics(poses, ref)
    with np.load(folder / "keyframe_depths.npz") as archive:
        z, gt, valid = archive["virtual_verified"], archive["reference"], archive["valid"]
        ok = valid & (z > 0)
        if ok.any():
            ratio = float(np.median(gt[ok] / z[ok]))
            result.update({
                "keyframe_ref_and_pred_median_mm": [float(np.median(array[ok])) for array in (gt, z)],
                "keyframe_depth_ratio_posthoc": ratio,
                "keyframe_mae_as_scored_mm": float(np.abs(gt[ok] - z[ok]).mean()),
                "keyframe_mae_with_posthoc_depth_rescale_mm": float(np.abs(gt[ok] - z[ok] * ratio).mean()),
            })
    if corrected is not None:
        clip = Path(report["source"])
        original = load_pose_records(clip / "data/frame_data.tar.gz")
        corrected_records = load_pose_records(corrected)
        by_time = {x["timestamp"]: x["camera-pose"] for x in corrected_records.values()}
        matched = [by_time.get(original[i]["timestamp"]) for i in report["train"]]
        result["corrected_pose_comparison"] = {
            "matched_training_cameras": sum(item is not None for item in matched),
            "has_exact_keyframe_timestamp": original[0]["timestamp"] in by_time,
            "keyframe_depth_calibrated": True,
        }
        if all(item is not None for item in matched):
            result["corrected_pose_comparison"].update(trajectory_diagnostics(poses, np.linalg.inv(np.asarray(matched))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("c3vd", "summarize"))
    parser.add_argument("--c3vd", type=Path, default=Path("runs/c3vd_tmi_study"))
    parser.add_argument("--verified", type=Path, default=Path("runs/c3vd_track_verification"))
    parser.add_argument("--c3vd-extension", type=Path, help="Include a separate directory of additional C3VD replay metrics")
    parser.add_argument("--scared", type=Path, default=Path("runs/scared_continuous"))
    parser.add_argument("--output", type=Path, default=Path("runs/fusion_weight_study"))
    parser.add_argument("--corrected-case", type=Path, help="SCARED-C frame-data archive for dataset 3/keyframe 1, diagnostic only")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "c3vd":
        for verified in sorted(args.verified.iterdir()):
            if not (verified / "metrics.json").is_file():
                continue
            output = args.output / verified.name
            output.mkdir(exist_ok=True)
            row = c3vd_replay(args.c3vd / verified.name / "vggt-ba", verified, output)
            row["proposal_scores"] = proposal_summary(args.c3vd / verified.name / "vggt-ba/virtual", verified)
            (output / "metrics.json").write_text(json.dumps(row, indent=2, allow_nan=False))
            print(verified.name, row, flush=True)
        return

    c3vd = {f.parent.name: load_replay_metrics(f) for f in sorted(args.output.glob("*/metrics.json"))}
    for name, row in c3vd.items():
        if "proposal_scores" not in row:
            row["proposal_scores"] = proposal_summary(args.c3vd / name / "vggt-ba/virtual", args.verified / name)
    extension = {}
    if args.c3vd_extension:
        extension = {f.parent.name: load_replay_metrics(f) for f in sorted(args.c3vd_extension.glob("*/metrics.json"))}
        if not extension or c3vd.keys() & extension.keys():
            raise ValueError("Expected distinct supplementary C3VD replay results")
    scared, diagnostics = {}, {}
    for f in sorted(args.scared.rglob("dataset_*/metrics.json")):
        row = read_json(f)
        name = f.parent.name
        if "failed" in row:
            scared[name] = row
            continue
        with np.load(f.parent / "keyframe_depths.npz") as a:
            scared[name] = ray_summary(a["reference"], a["valid"], {m: a[m] for m in METHODS}) if all(m in a for m in METHODS) else {"failed": "Missing matched real branch"}
        scared[name]["proposal_scores"] = proposal_summary(f.parent / "virtual", f.parent)
        corrected = args.corrected_case if name == "dataset_3_keyframe_1" else None
        diagnostics[name] = scale_diagnostics(f.parent, row, corrected)
    results = {"C3VD": c3vd, "C3VD_extension": extension, "SCARED": scared, "scale_diagnostics": diagnostics}
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
