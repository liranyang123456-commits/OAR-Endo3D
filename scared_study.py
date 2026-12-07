"""Evaluate monocular surface fusion against directly measured SCARED keyframes."""

import argparse
import json
from pathlib import Path
import re
import tarfile

import cv2
import numpy as np

from geometry import align_poses, depth_metrics, fuse, fusion_grid, raycast_depth, raycaster
from summarize_c3vd_study import paired_error


DEFAULT_CLIPS = ((1, 1), (3, 1), (6, 1), (7, 1))
LOCAL_COHORT = ((1, 1), (1, 2), (2, 2), (2, 3), (3, 1), (3, 2), (6, 1), (6, 2), (7, 1), (7, 2))
WIDTH, HEIGHT = 280, 224


def rectification(clip):
    size = (WIDTH, HEIGHT)
    with_path = str(clip / "endoscope_calibration.yaml")
    calibration = cv2.FileStorage(with_path, cv2.FILE_STORAGE_READ)
    if not calibration.isOpened():
        raise ValueError(f"Unable to open {with_path}")
    native = calibration.getNode("M1").mat()
    distortion = calibration.getNode("D1").mat()
    calibration.release()
    K = native.copy()
    K[:2] *= np.array([WIDTH / 1280, HEIGHT / 1024])[:, None]
    mapping = cv2.initUndistortRectifyMap(native, distortion, None, K, size, cv2.CV_32FC1)
    return native, distortion, K.astype(np.float32), mapping


def read_left_video(clip, ids, mapping):
    capture = cv2.VideoCapture(str(clip / "data/rgb.mp4"))
    if not capture.isOpened():
        raise ValueError(f"Missing video in {clip}")
    images = {}
    try:
        for fid in range(max(ids) + 1):
            ok, rgb = capture.read()
            if not ok or rgb.shape != (2048, 1280, 3):
                raise ValueError(f"Missing or malformed stereo frame {fid}")
            if fid in ids:
                left = cv2.remap(rgb[:1024], *mapping, cv2.INTER_LINEAR)
                images[fid] = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return images


def measurements(clip, train_ids, native_K, distortion, mapping):
    """Read labels in the scoring stage only. The volume is anchored to camera 0."""
    poses = {}
    requested = set(train_ids) | {0}
    with tarfile.open(clip / "data/frame_data.tar.gz") as archive:
        for member in archive:
            match = re.fullmatch(r"frame_data(\d+)\.json", Path(member.name).name)
            if match and int(match[1]) in requested:
                with archive.extractfile(member) as stream:
                    poses[int(match[1])] = np.asarray(json.load(stream)["camera-pose"])
            if requested == poses.keys():
                break
    if requested != poses.keys():
        raise ValueError("Missing kinematics for one or more preselected frames")
    c2w = np.stack([poses[0] @ np.linalg.inv(poses[i]) for i in train_ids])

    # The TIFF is an XYZ point map. OpenCV loads it in BGR channel order.
    xyz = cv2.imread(str(clip / "left_depth_map.tiff"), cv2.IMREAD_UNCHANGED)
    if xyz is None or xyz.shape != (1024, 1280, 3) or xyz.dtype != np.float32:
        raise ValueError("Missing structured-light XYZ point map")
    xyz = xyz[..., ::-1]
    good = np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0) & (xyz[..., 2] < 300)
    y, x = np.nonzero(good)
    if len(x) < 1000:
        raise ValueError("Insufficient measured keyframe points")
    sampled = np.column_stack([x[::64], y[::64]])
    points = np.ascontiguousarray(xyz[y[::64], x[::64]], dtype=float)
    projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), native_K, distortion)
    median_px = float(np.median(np.linalg.norm(projected[:, 0] - sampled, axis=-1)))
    if median_px > 3:
        raise ValueError(f"Structured-light map and calibration disagree by {median_px:.2f} pixels")
    depth = cv2.remap(np.where(good, xyz[..., 2], 0), *mapping, cv2.INTER_NEAREST)
    return c2w, depth, median_px


def run_clip(clip, output, args):
    from pose_refine import refine_training_geometry
    from real_mvs import fuse_real_observations
    from refine import DLNRMatcher, render_and_propose
    from splat import initialize, optimize
    from track_verification import build_tracks, score_proposals, track_update, TRACK_THRESHOLD

    native, distortion, K, mapping = rectification(clip)
    # Fixed 120-frame window immediately after the held-out frame 0.
    train = np.linspace(2, 120, 12).round().astype(int).tolist()
    gaps = [(a + b) // 2 for a, b in zip(train, train[1:])]
    verify = [gaps[(2*i + 1)*len(gaps)//16] for i in range(8)]
    images = read_left_video(clip, set(train + verify), mapping)
    rgb = np.stack([images[i] for i in train])
    checks = np.stack([images[i] for i in verify])
    valid = (rgb.max(-1) > 10) & (rgb.max(-1) < 254)
    frame_mask = (mapping[0] >= 0) & (mapping[0] < 1279) & (mapping[1] >= 0) & (mapping[1] < 1023)
    valid &= frame_mask
    poses, depth, confidence, _ = initialize(rgb, args.vggt_checkpoint)
    depth = np.where(valid & np.isfinite(depth) & (depth > 0), depth, 0)
    depth[depth > np.quantile(depth[depth > 0], 0.995) * 1.5] = 0
    poses, depth, confidence, ba = refine_training_geometry(rgb, valid, K, poses, depth, confidence, args.raft_checkpoint)
    scale = float(np.median(depth[depth > 0]))
    model = optimize(rgb.astype(np.float32) / 255, depth, confidence, poses, K, valid, 450, 38000)
    matcher = DLNRMatcher(args.stereo_root, args.stereo_checkpoint, 10)
    branches, _ = render_and_propose(model, K, poses, rgb.astype(np.float32) / 255, valid, matcher, 6, output)
    tracks, cameras, diagnostics = build_tracks(
        rgb, checks, train, verify, frame_mask, K, {"c2w": poses, "depth": depth, "depth_scale": scale}, args.raft_checkpoint
    )
    branches["virtual_verified"] = list(branches["baseline"])
    branches["virtual_continuous"] = list(branches["baseline"])
    for i, (image, original, pose) in enumerate(branches["render_only"][len(train):]):
        with np.load(output / "virtual" / f"{i:02d}_depth.npz") as archive:
            stereo = archive["stereo"]
        score = score_proposals(original, stereo, pose, K, tracks, scale)
        accepted = np.isfinite(score) & (score >= TRACK_THRESHOLD)
        branches["virtual_verified"].append((image, track_update(original, stereo, score), pose))
        branches["virtual_continuous"].append((image, track_update(original, stereo, score, continuous=True), pose))
        np.savez_compressed(output / f"{i:02d}_verification.npz", score=score, accepted=accepted)
    usable = [(i, fid) for i, fid in enumerate(verify) if cameras[i] is not None]
    if usable:
        order = np.argsort(train + [fid for _, fid in usable])
        real_rgb = np.concatenate([rgb, np.stack([checks[i] for i, _ in usable])])[order]
        real_poses = np.concatenate([poses, np.stack([cameras[i][0] for i, _ in usable])])[order]
        mask = frame_mask & (real_rgb.max(-1) > 10) & (real_rgb.max(-1) < 254)
        real_views, real_info = fuse_real_observations(real_rgb, mask, real_poses, K, scale, args.raft_checkpoint)
        if any(real_info["real_depth_pixels"]):
            branches["real_mvs_same_frame_budget"] = branches["baseline"] + real_views

    voxel = scale * 0.009
    grid = fusion_grid(K, branches["baseline"], voxel)
    meshes = {name: fuse(K, views, grid, voxel, scale * 4.1) for name, views in branches.items()}
    return score_clip(clip, output, native, distortion, mapping, K, frame_mask, train, poses, meshes, ba, diagnostics)


def score_clip(clip, output, native, distortion, mapping, K, mask, train, poses, meshes, ba, diagnostics):
    import open3d as o3d

    reference, key_depth, label_px = measurements(clip, train, native, distortion, mapping)
    scale, R, t, ate = align_poses(poses, reference)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = scale * R, t
    predictions = {}
    for name, mesh in meshes.items():
        mesh.transform(matrix)
        predictions[name] = raycast_depth(raycaster(mesh), K, np.eye(4), key_depth.shape)
        if not o3d.io.write_triangle_mesh(str(output / f"{name}_aligned_mm.ply"), mesh):
            raise IOError(f"Could not write {name} mesh")
    valid = mask & (key_depth > 0)
    verified = predictions["virtual_verified"]
    np.savez_compressed(output / "alignment_inputs.npz", estimated=poses, kinematics=reference, transform=matrix)
    names = ("virtual_continuous", "virtual_verified", "real_mvs_same_frame_budget")
    shared = valid & np.logical_and.reduce([predictions[name] > 0 for name in names]) if all(
        name in predictions for name in names
    ) else np.zeros_like(valid)
    summary = {
        "source": str(clip), "train": train, "test": [0],
        "reference": "original left structured-light keyframe XYZ; train-camera-only similarity",
        "keyframe_valid_pixels": int(valid.sum()), "label_pixel_registration_median_px": label_px,
        "alignment_scale_mm_per_unit": scale, "training_kinematics_alignment_ate_mm": ate,
        "ba": ba, "verifier": diagnostics,
        "methods": {name: depth_metrics(z, key_depth, valid) for name, z in predictions.items()},
        "paired": {name: paired_error(key_depth, valid, z, verified) for name, z in predictions.items()
                   if name != "virtual_verified"},
        "continuous_common": {
            "pixels": int(shared.sum()), "coverage": float(shared.sum() / valid.sum()),
            "mae_mm": {name: depth_metrics(predictions[name], key_depth, shared)["mae_mm"]
                       for name in names if name in predictions},
        },
    }
    np.savez_compressed(output / "keyframe_depths.npz", reference=key_depth, valid=valid, **predictions)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip", action="append", nargs=2, type=int, metavar=("DATASET", "KEYFRAME"))
    parser.add_argument("--local-cohort", action="store_true", help="Use the fixed ten-clip cohort across five dataset groups")
    parser.add_argument("--resume", action="store_true", help="Reuse completed metrics under the same output and settings")
    parser.add_argument("--vggt-checkpoint", required=True, type=Path)
    parser.add_argument("--raft-checkpoint", type=Path)
    parser.add_argument("--stereo-root", type=Path, default=Path(".local/vendor/gs2mesh"))
    parser.add_argument("--stereo-checkpoint", type=Path, default=Path(".local/checkpoints/DLNR_Middlebury.pth"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for dataset, key in args.clip or (LOCAL_COHORT if args.local_cohort else DEFAULT_CLIPS):
        name = f"dataset_{dataset}_keyframe_{key}"
        directories = list((args.root / f"dataset_{dataset}").rglob(f"keyframe_{key}"))
        output = args.output / name
        output.mkdir(exist_ok=True)
        metrics = output / "metrics.json"
        if args.resume and metrics.is_file():
            results[name] = json.loads(metrics.read_text())
            continue
        try:
            if len(directories) != 1:
                raise ValueError(f"Expected one matching keyframe folder, found {len(directories)}")
            results[name] = run_clip(directories[0], output, args)
        except ValueError as error:
            results[name] = {"failed": str(error)}
        metrics.write_text(json.dumps(results[name], indent=2, allow_nan=False) + "\n")
        print(name, {key: val for key, val in results[name].items() if key in ("methods", "failed")}, flush=True)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
