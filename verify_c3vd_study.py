"""Replay frozen C3VD candidates with independent real-image verification."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from c3vd import Rectification, ground_truth, grouped_frames
from geometry import align_poses, anchor_depth_scale, depth_metrics, fuse, fusion_grid, raycast_depth, raycaster, visible
from prototype import geometry_metrics, ground_truth_mesh
from summarize_c3vd_study import paired_error
from track_verification import build_tracks, score_proposals


CONTROLS = ("baseline", "real_mvs_fused", "virtual_unchecked", "virtual_checked")
THRESHOLD = 0.08
EXTRA_REAL = "real_mvs_same_frame_budget"


def load_json(path):
    return json.loads(path.read_text())


def verify_candidates(source, data, output, checkpoint):
    import open3d as o3d
    from refine import training_views
    from splat import Surfels

    report = load_json(source / "metrics.json")
    state = dict(np.load(source / report["initial_state"]))
    frames = grouped_frames(Path(report["sequence"]))
    K = state["rendering_K"]
    rect = Rectification(report["calibration"], *report["image_size"], report["focal_ratio"])
    train_ids, test_ids = report["train_ids"], report["test_ids"]
    manifest = load_json(data / "study_source.json")
    verify_ids = manifest["verification_ids"]
    if (
        train_ids != manifest["train_ids"] or test_ids != manifest["test_ids"]
        or len(set(verify_ids)) != len(verify_ids) or len(verify_ids) < 2
        or set(verify_ids) & set(train_ids + test_ids)
    ):
        raise ValueError("Verification RGB must use an additional, disjoint frame split")
    train_rgb = np.stack([rect.rgb(frames[i]) for i in train_ids])
    verify_rgb = np.stack([rect.rgb(data / f"{i:04d}_color.png") for i in verify_ids])
    tracks, cameras, diagnostics = build_tracks(train_rgb, verify_rgb, train_ids, verify_ids, rect.valid, K, state, checkpoint)
    print(f"{source.parent.name}: {diagnostics['verification_tracks']} valid verification tracks", flush=True)
    scale = float(state["depth_scale"])
    shape = rect.valid.shape
    model = Surfels(dict(np.load(source / "surfels.npz")), scale, K, shape)
    mask = rect.valid[None] & (train_rgb.max(-1) > 10) & (train_rgb.max(-1) < 254)
    real = training_views(model, state["c2w"], train_rgb.astype(np.float32) / 255, mask)
    virtual = source / "virtual"
    centers = np.load(virtual / "c2w.npy")[::3]
    views = list(real)
    for i, pose in enumerate(centers):
        with np.load(virtual / f"{i:02d}_depth.npz") as arrays:
            original, stereo = arrays["original"], arrays["stereo"]
        scores = score_proposals(original, stereo, pose, K, tracks, scale)
        accepted = np.isfinite(scores) & (scores >= THRESHOLD)
        update = np.where(accepted, 0.30 * original + 0.70 * stereo, original)
        rgb = cv2.cvtColor(cv2.imread(str(virtual / f"{i:02d}_center.png")), cv2.COLOR_BGR2RGB)
        views.append((rgb.astype(np.float32) / 255, update, pose))
        np.savez_compressed(output / f"{i:02d}_verification.npz", score=scores, accepted=accepted)
        print(f"  view {i}: {accepted.sum()} accepted, {np.isfinite(scores).sum()} scored", flush=True)
    voxel = scale * report["refinement"]["voxel_ratio"]
    grid = fusion_grid(K, real, voxel)
    mesh = fuse(K, views, grid, voxel, scale * 4.1)
    if not o3d.io.write_triangle_mesh(str(output / "virtual_verified.ply"), mesh):
        raise IOError("Could not write verification mesh")

    from real_mvs import fuse_real_observations

    # Give the acquired-image augmentation the same additional localized RGB
    # frames. Keep the original scene and truncation grid fixed.
    usable = [(i, fid) for i, fid in enumerate(verify_ids) if cameras[i] is not None]
    diagnostics["same_frame_budget_real"] = None
    if usable:
        order = np.argsort(train_ids + [fid for _, fid in usable], kind="stable")
        all_rgb = np.concatenate([train_rgb, np.stack([verify_rgb[i] for i, _ in usable])])[order]
        all_poses = np.concatenate([state["c2w"], np.stack([cameras[i][0] for i, _ in usable])])[order]
        all_masks = rect.valid[None] & (all_rgb.max(-1) > 10) & (all_rgb.max(-1) < 254)
        observed_views, real_info = fuse_real_observations(all_rgb, all_masks, all_poses, K, scale, checkpoint)
        if any(real_info["real_depth_pixels"]):
            mesh = fuse(K, real + observed_views, grid, voxel, scale * 4.1)
            if not o3d.io.write_triangle_mesh(str(output / f"{EXTRA_REAL}.ply"), mesh):
                raise IOError("Could not write matched real-frame mesh")
            diagnostics["same_frame_budget_real"] = real_info
    (output / "diagnostics.json").write_text(json.dumps({**diagnostics, "acceptance_threshold": THRESHOLD}, indent=2))


def decision_statistics(decisions, harmful, helpful, valid):
    accepted = decisions & valid
    return {
        "accepted_labeled": int(accepted.sum()),
        "accepted_harmful": int((accepted & harmful).sum()),
        "accepted_helpful": int((accepted & helpful).sum()),
        "rejected_harmful": int((~accepted & harmful).sum()),
        "rejected_helpful": int((~accepted & helpful).sum()),
    }


def audit(source, output, ref_scene, K, shape, scale, rotation, shift):
    virtual = source / "virtual"
    accepted, legacy, supported, harmful, helpful, valid = ([] for _ in range(6))
    for i, pose in enumerate(np.load(virtual / "c2w.npy")[::3]):
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = scale * (rotation @ pose[:3, 3]) + shift
        reference = raycast_depth(ref_scene, K, pose, shape)
        with np.load(virtual / f"{i:02d}_depth.npz") as arrays:
            before = arrays["original"] * scale
            proposal = arrays["stereo"] * scale
            legacy.append(arrays["accepted"].ravel())
        with np.load(output / f"{i:02d}_verification.npz") as evaluated:
            accepted.append(evaluated["accepted"].ravel())
            supported.append(np.isfinite(evaluated["score"]).ravel())
        labeled = (before > 0) & (proposal > 0) & (reference > 0)
        difference = np.abs(0.30 * before + 0.70 * proposal - reference) - np.abs(before - reference)
        valid.append(labeled.ravel())
        harmful.append((labeled & (difference > 0.5)).ravel())
        helpful.append((labeled & (difference < -0.5)).ravel())
    accepted, legacy, supported, harmful, helpful, valid = map(np.concatenate, (accepted, legacy, supported, harmful, helpful, valid))
    records = {
        "labeled_candidates": int(valid.sum()),
        "harmful": int(harmful.sum()),
        "helpful": int(helpful.sum()),
        "scored_labeled": int((supported & valid).sum()),
        "verified": decision_statistics(accepted, harmful, helpful, valid),
        "legacy": decision_statistics(legacy, harmful, helpful, valid),
        "unchecked": decision_statistics(valid, harmful, helpful, valid),
    }
    count = records["verified"]["accepted_labeled"]
    # Annotated budget normalization is evaluation only. It is the expectation
    # of uniformly thinning the existing decisions, without using the labels to select them.
    records["same_budget_expected"] = {
        name: {key: record[key] * count / record["accepted_labeled"] if record["accepted_labeled"] >= count > 0 else None
               for key in ("accepted_harmful", "accepted_helpful")}
        for name in ("legacy", "unchecked") for record in (records[name],)
    }
    records["scored_region"] = {
        name: decision_statistics(decision, harmful & supported, helpful & supported, valid & supported)
        for name, decision in (("verified", accepted), ("legacy", legacy), ("unchecked", valid))
    }
    return records


def evaluate_verification(source, output):
    import open3d as o3d

    report = load_json(source / "metrics.json")
    root = Path(report["sequence"])
    rect = Rectification(report["calibration"], *report["image_size"], report["focal_ratio"])
    train, test = report["train_ids"], report["test_ids"]
    cameras, depths, mesh_path = ground_truth(root, grouped_frames(root), rect, train + test)
    state = dict(np.load(source / report["initial_state"]))
    scale, rotation, shift, _ = align_poses(state["c2w"], cameras[train], anchor_depth_scale(state["depth"], depths[:len(train)]))
    if report["alignment_protocol"] != "train-depth" or not np.isclose(scale, report["alignment_scale_mm_per_unit"]):
        raise ValueError("Independent verification must reuse the frozen evaluation transform")
    reference = ground_truth_mesh(mesh_path)
    ref_scene = raycaster(reference)
    o3d.utility.random.seed(2026)
    ref_points = np.asarray(reference.sample_points_uniformly(450000).points)
    ref_points = ref_points[visible(ref_points, rect.K, cameras[test], depths[-len(test):], tolerance=1.5)]
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = scale * rotation, shift
    diagnostics = load_json(output / "diagnostics.json")

    def evaluate_mesh(name):
        mesh = o3d.io.read_triangle_mesh(str(output / f"{name}.ply"))
        mesh.transform(transform)
        mesh.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(output / f"{name}_aligned_mm.ply"), mesh):
            raise IOError(f"Could not write the aligned mesh for {name}")
        scene = raycaster(mesh)
        predicted = np.stack([raycast_depth(scene, rect.K, camera, rect.valid.shape) for camera in cameras[test]])
        mesh_metrics = geometry_metrics(mesh, scene, ref_scene, ref_points, rect.K, cameras[test], depths[-len(test):], 2026)
        return predicted, mesh_metrics

    predicted, mesh_metrics = evaluate_mesh("virtual_verified")
    with np.load(source / "heldout_depths.npz") as frozen:
        gt, valid = frozen["reference"], frozen["valid"] & (frozen["reference"] > 0)
        if not np.array_equal(gt, depths[-len(test):]):
            raise ValueError("Frozen control depth labels differ from the verification evaluation split")
        controls = {name: frozen[name] for name in CONTROLS}
    matched_metrics = None
    if diagnostics["same_frame_budget_real"] is not None:
        controls[EXTRA_REAL], matched_metrics = evaluate_mesh(EXTRA_REAL)
    shared = valid & (predicted > 0)
    for before in controls.values():
        shared &= before > 0
    paired = {name: paired_error(gt, valid, before, predicted) for name, before in controls.items()}
    report = {
        "diagnostics": diagnostics,
        "verified": depth_metrics(predicted, gt, valid),
        "mesh": mesh_metrics,
        "same_frame_budget_real": depth_metrics(controls[EXTRA_REAL], gt, valid) if matched_metrics is not None else None,
        "same_frame_budget_real_mesh": matched_metrics,
        "paired": paired,
        "common_coverage": float(shared.sum() / valid.sum()),
        "all_shared_mae_mm": {name: depth_metrics(z, gt, shared)["mae_mm"]
                              for name, z in {**controls, "virtual_verified": predicted}.items()},
        "candidate_audit": audit(source, output, ref_scene, rect.K, rect.valid.shape, scale, rotation, shift),
    }
    (output / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    np.savez_compressed(output / "depth.npz", depth=predicted)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("verification_data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raft-checkpoint", type=Path)
    parser.add_argument("--sequence", action="append", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for name in args.sequence:
        source = args.source / name / "vggt-ba"
        output = args.output / name
        output.mkdir(parents=True, exist_ok=True)
        verify_candidates(source, args.verification_data / name, output, args.raft_checkpoint)
        result = evaluate_verification(source, output)
        print(name, result["all_shared_mae_mm"], result["candidate_audit"]["verified"], flush=True)


if __name__ == "__main__":
    main()
