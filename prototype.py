"""C3VD prototype: VGGT -> 2DGS -> multi-view surface refinement -> held-out scoring."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from c3vd import Rectification, ground_truth, grouped_frames, observed_mesh, split_frames
from geometry import anchor_depth_scale, align_poses, depth_metrics, fuse, fusion_grid, raycast_depth, raycaster, visible


METHODS = ("baseline", "render_only", "virtual_unchecked", "virtual_checked")
REAL_METHODS = ("real_mvs", "real_mvs_fused")


def data_for(args):
    frames = grouped_frames(args.sequence)
    train_ids, test_ids = split_frames(frames, args.frames, args.start, args.end)
    rect = Rectification(args.calibration, args.width, args.height, args.focal_ratio)
    return frames, train_ids, test_ids, rect


def fit(args):
    import open3d as o3d
    import torch

    from geometry import backproject
    from splat import initialize, optimize

    if not torch.cuda.is_available():
        raise RuntimeError("The geometry initializer and gsplat 2DGS backend require CUDA")
    frames, train_ids, test_ids, rect = data_for(args)
    print(f"Training RGB IDs {train_ids}; held out {test_ids}", flush=True)
    rgb = np.stack([rect.rgb(frames[fid]) for fid in train_ids])
    rgb_float = rgb.astype(np.float32) / 255
    valid = rect.valid[None] & (rgb.max(-1) > 10) & (rgb.max(-1) < 254)
    print(f"Estimating camera poses and depth with {args.initializer}", flush=True)
    diagnostics = {}
    if args.initializer == "endo3r":
        from endo3r_init import initialize_endo3r

        poses, depth, conf, raw_K, diagnostics = initialize_endo3r(rgb, args.endo3r_root, args.endo3r_checkpoint)
    elif args.seed_run:
        seed, seed_metadata = fit_metadata(args, train_ids, test_ids, rect, args.seed_run)
        if seed_metadata.get("initializer", "vggt") != "vggt":
            raise ValueError("--seed-run must refer to an original VGGT fit")
        poses, depth, conf, raw_K = (seed[key] for key in ("c2w", "depth", "confidence", "predicted_K"))
    else:
        poses, depth, conf, raw_K = initialize(rgb, args.vggt_checkpoint)
    if args.seed_run is None:
        depth = np.where(valid & np.isfinite(depth) & (depth > 0), depth, 0)
        positive = depth[depth > 0]
        if not len(positive):
            raise ValueError("Initializer predicted no valid positive depth under the RGB mask")
        depth = np.where(depth <= np.quantile(positive, 0.995) * 1.5, depth, 0).astype(np.float32)
    modes = {"vggt-ba": "joint", "vggt-pose": "pose", "vggt-depth": "depth"}
    if args.initializer in modes:
        from pose_refine import refine_training_geometry

        poses, depth, conf, diagnostics = refine_training_geometry(
            rgb, valid, rect.K, poses, depth, conf, args.raft_checkpoint, modes[args.initializer]
        )
    elif args.initializer == "vggt-official-ba":
        from official_ba import refine_official_poses

        poses, diagnostics = refine_official_poses(rgb, valid, rect.K, poses, depth, conf)
    depth_scale = float(np.median(depth[depth > 0]))
    state_name = "vggt.npz" if args.initializer == "vggt" else "initial.npz"
    point_name = "vggt_points.ply" if args.initializer == "vggt" else "initial_points.ply"
    np.savez_compressed(args.out / state_name, c2w=poses, depth=depth, confidence=conf, predicted_K=raw_K,
                        rendering_K=rect.K, train_ids=train_ids, test_ids=test_ids, depth_scale=depth_scale)
    torch.cuda.empty_cache()

    # Lift depth with calibrated pinhole rays, keeping the initializer's scale.
    xyz, colors = [], []
    for image, z, pose, confidence in zip(rgb_float, depth, poses, conf):
        valid_points = z > 0
        if valid_points.any():
            valid_points &= confidence >= np.quantile(confidence[valid_points], 0.15)
        keep = np.flatnonzero(valid_points.ravel())[::4]
        xyz.append(backproject(z, rect.K, pose).reshape(-1, 3)[keep])
        colors.append(image.reshape(-1, 3)[keep])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(xyz).astype(float)))
    cloud.colors = o3d.utility.Vector3dVector(np.concatenate(colors).astype(float))
    if not o3d.io.write_point_cloud(str(args.out / point_name), cloud):
        raise IOError("Could not write the initialized point cloud")

    model = optimize(rgb_float, depth, conf, poses, rect.K, valid, args.steps, args.max_points)
    model.save(args.out / "surfels.npz")
    run = {
        "sequence": str(args.sequence.resolve()), "train_ids": train_ids, "test_ids": test_ids,
        "image_size": [args.width, args.height], "focal_ratio": args.focal_ratio,
        "calibration": str(args.calibration.resolve()), "steps": args.steps, "max_points": args.max_points,
        "coordinate_units": "relative reconstruction units", "renderer_intrinsics": "rectified device calibration",
        "initializer": args.initializer, "initial_state": state_name, "initialization_diagnostics": diagnostics,
    }
    (args.out / "split.json").write_text(json.dumps(run, indent=2) + "\n")


def fit_metadata(args, train_ids, test_ids, rect, root=None):
    run_root = root if root is not None else args.out
    metadata = json.loads((run_root / "split.json").read_text())
    with np.load(run_root / metadata.get("initial_state", "vggt.npz")) as archive:
        state = dict(archive)
    if (
        metadata["sequence"] != str(args.sequence.resolve())
        or metadata["calibration"] != str(args.calibration.resolve())
        or not np.array_equal(train_ids, state["train_ids"])
        or not np.array_equal(test_ids, state["test_ids"])
        or not np.allclose(state["rendering_K"], rect.K)
        or state["depth"].shape[1:] != (args.height, args.width)
    ):
        raise ValueError("Saved fit does not match the current sequence, split, or rectification settings")
    return state, metadata


def refine(args, baseline_only=False):
    import open3d as o3d

    from refine import DLNRMatcher, SGBMMatcher, render_and_propose, training_views
    from splat import Surfels

    frames, train_ids, test_ids, rect = data_for(args)
    state, _ = fit_metadata(args, train_ids, test_ids, rect)
    rgb = np.stack([rect.rgb(frames[fid]) for fid in train_ids])
    valid = rect.valid[None] & (rgb.max(-1) > 10) & (rgb.max(-1) < 254)
    with np.load(args.out / "surfels.npz") as archive:
        model = Surfels(dict(archive), float(state["depth_scale"]), rect.K, (args.height, args.width))
    rgb_float = rgb.astype(np.float32) / 255
    if baseline_only:
        views = {"baseline": training_views(model, state["c2w"], rgb_float, valid)}
    else:
        matcher = (
            DLNRMatcher(args.stereo_root, args.stereo_checkpoint, args.stereo_iters)
            if args.stereo == "dlnr" else SGBMMatcher()
        )
        views, diagnostics = render_and_propose(
            model, rect.K, state["c2w"], rgb_float, valid, matcher, args.virtual_centers, args.out
        )
    voxel = model.depth_scale * args.voxel_ratio
    grid = fusion_grid(rect.K, views["baseline"], voxel)
    real_info = {}
    if not baseline_only and args.real_mvs:
        from real_mvs import fuse_real_observations

        real_views, real_info = fuse_real_observations(
            rgb, valid, state["c2w"], rect.K, model.depth_scale, args.raft_checkpoint
        )
        if any(real_info["real_depth_pixels"]):
            views["real_mvs"] = real_views
            views["real_mvs_fused"] = views["baseline"] + real_views
        else:
            real_info["failed_methods"] = {name: "No depth with two real source cameras" for name in REAL_METHODS}
    for name, group in views.items():
        try:
            group_grid = fusion_grid(rect.K, group, voxel) if name == "real_mvs" else grid
            mesh = fuse(rect.K, group, group_grid, voxel, model.depth_scale * 4.1)
        except ValueError as error:
            if name not in REAL_METHODS:
                raise
            real_info.setdefault("failed_methods", {})[name] = str(error)
            print(f"{name}: {error}", flush=True)
            continue
        if not o3d.io.write_triangle_mesh(str(args.out / f"{name}.ply"), mesh):
            raise IOError(f"Could not write {name}.ply")
        print(f"{name}: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles", flush=True)
    if baseline_only:
        return
    info = {
        "stereo_backend": args.stereo, "virtual_centers": args.virtual_centers,
        "stereo_iters": args.stereo_iters,
        "virtual_camera_count": args.virtual_centers * 3,
        "virtual_stereo_pairs": args.virtual_centers * 2, "voxel_ratio": args.voxel_ratio,
        "frames": diagnostics, "proposed_pixels": sum(item["consensus_pixels"] for item in diagnostics),
        "accepted_pixels": sum(item["accepted_pixels"] for item in diagnostics),
    }
    if args.real_mvs:
        info["real_mvs"] = real_info
    info["rejected_pixels"] = info["proposed_pixels"] - info["accepted_pixels"]
    (args.out / "refinement.json").write_text(json.dumps(info, indent=2) + "\n")


def surface_distances(scene, points):
    import open3d as o3d

    return scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()


def ground_truth_mesh(path):
    import open3d as o3d

    vertices, faces = observed_mesh(path)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(float)),
                                    o3d.utility.Vector3iVector(faces))
    mesh.remove_unreferenced_vertices()
    return mesh


def geometry_metrics(mesh, scene, ref_scene, ref_points, K, poses, truth, seed):
    import open3d as o3d

    o3d.utility.random.seed(seed)
    samples = np.asarray(mesh.sample_points_uniformly(80000).points)
    # Restrict accuracy to the held-out frusta and reference line of sight.
    # Distance errors are still counted if the predicted surface is far in front of the reference.
    in_scope = np.zeros(len(samples), dtype=bool)
    from geometry import project, sample

    for pose, z_ref in zip(poses, truth):
        xy, z = project(samples, K, pose)
        nearest = sample(z_ref, xy, cv2.INTER_NEAREST)
        in_scope |= (z > 0) & (nearest > 0) & (z <= nearest + 5.0)
    samples = samples[in_scope]
    acc = surface_distances(ref_scene, samples) if len(samples) else np.empty(0)
    comp = surface_distances(scene, ref_points)
    return {
        "accuracy_mean_mm": float(acc.mean()) if len(acc) else None,
        "completeness_mean_mm": float(comp.mean()),
        "precision_at_2mm": float((acc < 2).mean()) if len(acc) else None,
        "recall_at_2mm": float((comp < 2).mean()),
        "predicted_samples_in_scope": len(samples),
        "reference_samples_in_scope": len(ref_points),
    }


def save_comparison(args, frames, test_ids, rect, gt_depth, predictions):
    rows = []
    labels = ["RGB holdout", "Reference Z"] + list(predictions)
    max_z = float(np.percentile(gt_depth[gt_depth > 0], 98))
    for i, fid in enumerate(test_ids):
        image = cv2.cvtColor(rect.rgb(frames[fid]), cv2.COLOR_RGB2BGR)
        panes = [image]
        for depth in [gt_depth[i]] + [z[i] for z in predictions.values()]:
            heat = cv2.applyColorMap(np.uint8(255 * np.clip(depth / max_z, 0, 1)), cv2.COLORMAP_TURBO)
            heat[depth <= 0] = 0
            panes.append(heat)
        for j, (pane, label) in enumerate(zip(panes, labels)):
            cv2.rectangle(pane, (0, 0), (pane.shape[1], 23), (18, 18, 18), -1)
            cv2.putText(pane, f"{fid} {label}" if j == 0 else label, (6, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate(panes, axis=1))
    cv2.imwrite(str(args.out / "heldout_depth.png"), np.concatenate(rows))


def audit_virtual_candidates(out, ref_scene, K, shape, scale, rotation, shift):
    directory = out / "virtual"
    centers = np.load(directory / "c2w.npy")[::3]
    totals = {
        "reference_supported_candidates": 0, "accepted_harmful": 0,
        "rejected_harmful": 0, "accepted_helpful": 0, "rejected_helpful": 0,
    }
    for i, center in enumerate(centers):
        pose = center.copy()
        pose[:3, :3] = rotation @ center[:3, :3]
        pose[:3, 3] = scale * (rotation @ center[:3, 3]) + shift
        reference = raycast_depth(ref_scene, K, pose, shape)
        with np.load(directory / f"{i:02d}_depth.npz") as depth:
            original = scale * depth["original"]
            candidate = 0.70 * scale * depth["stereo"] + 0.30 * original
            accepted = depth["accepted"]
            valid = (reference > 0) & (depth["stereo"] > 0)
        delta = np.abs(candidate - reference) - np.abs(original - reference)
        harmful = valid & (delta > 0.5)
        helpful = valid & (delta < -0.5)
        totals["reference_supported_candidates"] += int(valid.sum())
        for name, mask in (("harmful", harmful), ("helpful", helpful)):
            totals[f"accepted_{name}"] += int((accepted & mask).sum())
            totals[f"rejected_{name}"] += int((~accepted & mask).sum())
    return {"difference_threshold_mm": 0.5, **totals}


def evaluate(args, baseline_only=False):
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    frames, train_ids, test_ids, rect = data_for(args)
    state, metadata = fit_metadata(args, train_ids, test_ids, rect)
    evaluation_ids = train_ids + test_ids if args.alignment == "train-depth" else test_ids
    all_gt, reference_depth, ref_path = ground_truth(args.sequence, frames, rect, evaluation_ids)
    anchor = (
        anchor_depth_scale(state["depth"], reference_depth[:len(train_ids)])
        if args.alignment == "train-depth" else None
    )
    gt_depth = reference_depth[-len(test_ids):]
    scale, rotation, shift, ate = align_poses(state["c2w"], all_gt[train_ids], anchor)
    try:
        camera_only_scale, _, _, _ = align_poses(state["c2w"], all_gt[train_ids])
    except ValueError:
        camera_only_scale = None
    estimated_rotations = rotation @ state["c2w"][:, :3, :3]
    angular_error = Rotation.from_matrix(
        np.swapaxes(all_gt[train_ids, :3, :3], 1, 2) @ estimated_rotations
    ).magnitude()
    initial_metrics = {
        "train_rotation_mean_deg": float(np.rad2deg(angular_error).mean()),
        "train_rotation_median_deg": float(np.rad2deg(np.median(angular_error))),
    }
    if args.alignment == "train-depth":
        initial_metrics["train_depth_after_scaling"] = depth_metrics(
            state["depth"] * scale, reference_depth[:len(train_ids)], rect.valid
        )
    test_poses = all_gt[test_ids]
    ref = ground_truth_mesh(ref_path)
    ref_scene = raycaster(ref)
    ref_renders = np.stack([raycast_depth(ref_scene, rect.K, pose, rect.valid.shape) for pose in test_poses])
    ref_check = depth_metrics(ref_renders, gt_depth, rect.valid)
    if ref_check["coverage"] < 0.50 or (ref_check["mae_mm"] or 0) > 5.0:
        raise ValueError(f"C3VD reference mesh, pose, and rectification do not agree: {ref_check}")

    o3d.utility.random.seed(2026)
    ref_points = np.asarray(ref.sample_points_uniformly(450000).points)
    ref_points = ref_points[visible(ref_points, rect.K, test_poses, gt_depth, tolerance=1.5)]
    if len(ref_points) < 100:
        raise ValueError("Too few reference mesh samples are visible in the held-out region")

    predictions, metrics = {}, {}
    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = shift
    refinement = {"voxel_ratio": args.voxel_ratio} if baseline_only else json.loads(
        (args.out / "refinement.json").read_text()
    )
    methods = ("baseline",) if baseline_only else METHODS
    if "real_mvs" in refinement:
        failed = refinement["real_mvs"].get("failed_methods", {})
        methods += tuple(name for name in REAL_METHODS if name not in failed)
    for name in methods:
        mesh = o3d.io.read_triangle_mesh(str(args.out / f"{name}.ply"))
        if not len(mesh.triangles):
            raise ValueError(f"Missing or empty mesh for {name}")
        mesh.transform(matrix)
        mesh.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(args.out / f"{name}_aligned_mm.ply"), mesh):
            raise IOError(f"Could not write the aligned mesh for {name}")
        scene = raycaster(mesh)
        z = np.stack([raycast_depth(scene, rect.K, pose, rect.valid.shape) for pose in test_poses])
        predictions[name] = z
        metrics[name] = {
            "heldout_depth": depth_metrics(z, gt_depth, rect.valid),
            "reference_mesh": geometry_metrics(mesh, scene, ref_scene, ref_points, rect.K, test_poses, gt_depth, 2026),
            "per_frame": {str(fid): depth_metrics(z_i, gt_i, rect.valid) for fid, z_i, gt_i in zip(test_ids, z, gt_depth)},
        }

    common = np.logical_and.reduce([z > 0 for z in predictions.values()])
    for name, z in predictions.items():
        metrics[name]["common_coverage_depth"] = depth_metrics(z, gt_depth, common & rect.valid)

    report = {
        **metadata, "alignment_scale_mm_per_unit": scale, "alignment_training_ate_mm": ate,
        "alignment_uses_training_labels_only": True, "alignment_protocol": args.alignment,
        "alignment_camera_only_scale_mm_per_unit": camera_only_scale,
        "initial_geometry_diagnostics": initial_metrics,
        "heldout_reference_mesh_check": ref_check,
        "candidate_audit": None if baseline_only else audit_virtual_candidates(
            args.out, ref_scene, rect.K, rect.valid.shape, scale, rotation, shift
        ),
        "refinement": refinement, "methods": metrics,
    }
    suffix = "_baseline" if baseline_only else ""
    (args.out / f"metrics{suffix}.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    np.savez_compressed(args.out / f"heldout_depths{suffix}.npz", reference=gt_depth, valid=rect.valid, **predictions)
    if not baseline_only:
        save_comparison(args, frames, test_ids, rect, gt_depth, predictions)
    print(f"Evaluation-only scale: {scale:.3f} mm/unit; training alignment ATE {ate:.3f} mm")
    for name, result in metrics.items():
        print(name, result["heldout_depth"], result["reference_mesh"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "baseline", "refine", "evaluate", "run"))
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vggt-checkpoint", type=Path)
    parser.add_argument("--initializer", choices=(
        "vggt", "vggt-pose", "vggt-depth", "vggt-ba", "vggt-official-ba", "endo3r"
    ), default="vggt")
    parser.add_argument("--seed-run", type=Path, help="Reuse original VGGT predictions from a matching split")
    parser.add_argument("--raft-checkpoint", type=Path, help="Optional local torchvision RAFT-Small weight file")
    parser.add_argument("--endo3r-root", type=Path)
    parser.add_argument("--endo3r-checkpoint", type=Path)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=2**31 - 1)
    parser.add_argument("--width", type=int, default=280)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--focal-ratio", type=float, default=0.72)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--max-points", type=int, default=38000)
    parser.add_argument("--virtual-centers", type=int, default=6)
    parser.add_argument("--voxel-ratio", type=float, default=0.009)
    parser.add_argument("--stereo", choices=("dlnr", "sgbm"), default="dlnr")
    parser.add_argument("--stereo-root", type=Path)
    parser.add_argument("--stereo-checkpoint", type=Path)
    parser.add_argument("--stereo-iters", type=int, default=10)
    parser.add_argument("--real-mvs", action="store_true", help="Add dense real-RGB triangulation controls")
    parser.add_argument("--alignment", choices=("train-depth", "train-camera"), default="train-depth")
    args = parser.parse_args()
    if (
        min(args.width, args.height) < 64 or args.width % 14 or args.height % 14
        or args.frames < 6 or args.steps < 1 or args.max_points < 100
        or args.virtual_centers < 2 or args.stereo_iters < 1
        or not 0 < args.voxel_ratio < 0.1 or not 0.3 < args.focal_ratio < 2
    ):
        parser.error("Use image dimensions >=64 and divisible by 14, and positive finite sampling/fit settings.")
    if args.stage in ("refine", "run") and args.stereo != "sgbm" and not (
        args.stereo_root and args.stereo_checkpoint
    ):
        parser.error("Learned stereo backends require --stereo-root and --stereo-checkpoint.")
    if args.stage in ("fit", "run") and args.initializer == "endo3r" and not (
        args.endo3r_root and args.endo3r_checkpoint
    ):
        parser.error("Endo3R requires --endo3r-root and --endo3r-checkpoint.")
    if args.stage in ("fit", "run") and args.seed_run and (
        args.initializer == "endo3r" or args.seed_run.resolve() == args.out.resolve()
    ):
        parser.error("--seed-run requires a separate original VGGT output directory.")

    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("fit", "run"):
        fit(args)
    if args.stage == "baseline":
        refine(args, baseline_only=True)
        evaluate(args, baseline_only=True)
    if args.stage in ("refine", "run"):
        refine(args)
    if args.stage in ("evaluate", "run"):
        evaluate(args)


if __name__ == "__main__":
    main()
