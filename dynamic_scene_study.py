"""Reconstruct a canonical endoscopic surface and its motion from one RGB sequence."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dynamic_motion import (ego_sequence, estimate_field, interpolate_motion, match_reference, neighbors,
                            reference_tracks, refine_cameras, warp_values, xyz_from_pixels)
from geometry import depth_metrics, fuse, fusion_grid, project, sample
from inverse_appearance import InverseSurfels
from inverse_scene_study import depth_loss, make_optimizer, write_json, write_mesh
from pose_refine import real_flows
from refine import DLNRMatcher, SGBMMatcher, disparity_depth
from splat import seed_surfels
from track_verification import pixel_roles


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def image(path, shape):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(cv2.resize(bgr, shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def split_frames(args, paths):
    if not 0 <= args.start or args.start + args.window > len(paths):
        raise ValueError("Requested window lies outside the RGB sequence")
    times = np.arange(args.start, args.start + args.window)
    test = times[3:-1:8]
    verify = times[1:-1:4]
    fit = np.setdiff1d(times[::args.stride], np.r_[test, verify])
    fit = np.union1d(fit, times[[-1]])
    if len(test) < 2 or len(verify) < 2 * args.rounds or len(fit) < 5:
        raise ValueError("Choose a window and stride with at least 5 fit, 2 check frames per round, and 2 test frames")
    return fit, verify, test


def material_nodes(rgb, depth, tool, K, pose, step=7):
    h, w = depth.shape
    y, x = np.mgrid[6:h - 6:step, 6:w - 6:step]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mean = cv2.blur(gray, (7, 7))
    var = cv2.blur(gray**2, (7, 7)) - mean**2
    use = (tool[y, x] < 0.55) & (depth[y, x] > 0) & (var[y, x] > 1e-5)
    xy = np.c_[x[use], y[use]].astype(np.float32)
    if len(xy) < 100:
        raise ValueError(f"Insufficient textured reference support for material tracks ({len(xy)} nodes)")
    return xy, xyz_from_pixels(xy, depth, K, pose).astype(np.float32)


class Surface:
    def __init__(self, rgb, depth, masks, K, poses, nodes, field, scale, max_points, *, reference_seed=False):
        # The motion diagnostic shares first-frame seeds across all interventions.
        initial = slice(1) if reference_seed else slice(None)
        masked = np.where(masks, depth, 0)[initial]
        seed = seed_surfels(rgb[initial], masked, np.ones_like(masked), K, poses[initial], max_points)
        # Unwarp other training views in the RGB-only dynamic reconstruction.
        if not reference_seed and np.any(field):
            samples = []
            for i in range(len(rgb)):
                state = seed_surfels(rgb[i:i+1], np.where(masks[i:i+1], depth[i:i+1], 0),
                                     np.ones_like(depth[i:i+1]), K, poses[i:i+1], max(100, max_points // len(rgb)))
                world = state["means"]
                reference = world.copy()
                for _ in range(3):
                    reference = world - warp_values(field[i], neighbors(nodes, reference))
                state["means"] = reference
                samples.append(state)
            seed = {key: np.concatenate([item[key] for item in samples]) for key in seed}
        self.model = InverseSurfels(seed, scale, K, depth.shape[1:])
        ids, weights = neighbors(nodes, seed["means"])
        self.indices = torch.as_tensor(ids, device="cuda")
        self.weights = gpu(weights)
        self.edges = torch.as_tensor(neighbors(nodes, nodes, 8)[0], device="cuda")
        self.field = torch.nn.Parameter(gpu(field))
        self.optimizer = make_optimizer(self.model)
        self.optimizer.add_param_group({"params": [self.field], "lr": 0.0005 * scale})

    def offsets(self, field):
        return (field[self.indices] * self.weights[..., None]).sum(-2)

    def capture(self, pose, field, light=None):
        return self.model.capture(pose, light_pose=light, offsets=self.offsets(gpu(field)))

    def fit(self, rgb, depths, masks, poses, anchor, steps, seed, dynamic=True, targets=None, *, freeze_field=False, after_step=None, target_updates=None):
        rng = np.random.default_rng(seed)
        order = np.concatenate([rng.permutation(len(rgb)) for _ in range((steps + len(rgb) - 1) // len(rgb))])
        image_t, depth_t = gpu(rgb), gpu(depths)
        mask_t = torch.as_tensor(masks, device="cuda")
        anchor_t = gpu(anchor)
        prior = self.field.detach().clone()
        scale = self.model.depth_scale
        total = 0.
        for step, frame in enumerate(order[:steps], 1):
            if target_updates and step in target_updates:
                targets = target_updates[step]()
            update_field = dynamic and frame != 0 and not freeze_field
            field = self.field[frame] if update_field else prior[frame if freeze_field else 0]
            color, depth, alpha, *_ = self.model.render(poses[frame], offsets=self.offsets(field))
            valid = mask_t[frame]
            photo = torch.sqrt((color[valid] - image_t[frame][valid]).square() + 1e-4).mean()
            loss = photo + 0.12 * depth_loss(depth, alpha, depth_t[frame], scale) + 0.05 * (1 - alpha[valid]).mean()
            if update_field:
                spatial = (field[:, None] - field[self.edges]).square().mean()
                stability = ((field - prior[frame]).square().sum(-1) + anchor_t * field.square().sum(-1)).mean()
                temporal = (field - (self.field[frame - 1] + self.field[min(frame + 1, len(rgb) - 1)]) / 2).square().mean()
                loss += (0.4 * spatial + 0.6 * stability + 0.2 * temporal) / scale**2
            if targets is not None:
                ids, expected = targets
                loss += 0.3 * (self.model.params["means"][ids] - expected).abs().mean() / scale
            loss += 0.005 * self.model.texture().square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite dynamic inverse-rendering loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*self.model.params.values(), self.field], 2.)
            self.optimizer.step()
            with torch.no_grad():
                self.field[0].zero_()
            if after_step is not None:
                after_step(step)
            total += loss.item()
        return total / steps

    def save(self, folder, name):
        self.model.save(folder / f"{name}_surfels.npz")
        return self.field.detach().cpu().numpy().copy()


def propose(surface, nodes, K, pose, field, matcher):
    """Propose displacements in the canonical frame with time and lamp fixed."""
    scale = surface.model.depth_scale
    world = nodes + field
    shifts = np.full((3, len(nodes), 3), np.nan, dtype=np.float32)
    for i, center_shift in enumerate((-0.03, 0., 0.03)):
        center = pose.copy()
        center[:3, 3] += center_shift * scale * center[:3, 0]
        left, original = surface.capture(center, field, light=pose)
        candidates = []
        for ratio in (0.045, 0.075):
            baseline = ratio * scale
            other = center.copy()
            other[:3, 3] += baseline * center[:3, 0]
            right, right_depth = surface.capture(other, field, light=pose)
            candidates.append(disparity_depth(matcher(left, right), K[0, 0], baseline, scale, original, right_depth))
        a, b = candidates
        uv, z = project(world, K, center)
        a, b, rendered = (sample(depth, uv, cv2.INTER_NEAREST) for depth in (a, b, original))
        consistent = ((a > 0) & (b > 0) & (z > 0) & (abs(a - b) < 0.08 * z)
                      & (abs(rendered - z) < 0.07 * z))
        direction = (world - center[:3, 3]) / np.maximum(z[:, None], 1e-5)
        dz = np.clip((0.5 * (a + b) - rendered) * 0.55, -0.055 * scale, 0.055 * scale)
        shifts[i, consistent] = (direction * dz[:, None])[consistent]
    visible = np.isfinite(shifts[..., 0])
    count = visible.sum(axis=0)
    delta = np.nansum(shifts, axis=0) / np.maximum(count[:, None], 1)
    disagreement = np.where(visible, np.linalg.norm(shifts - delta, axis=-1), 0).max(axis=0)
    valid = (count >= 2) & (disagreement < 0.035 * scale) & (np.linalg.norm(delta, axis=-1) > 0.001 * scale)
    return delta, valid


def verify_updates(nodes, xy, delta, proposed, held_xy, fb, poses, fields, noise, model_depths, K, *, agreement=False, diagnostics=None):
    registration, scoring = pixel_roles(model_depths.shape[1:])
    reg = registration[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    test = scoring[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    support, improvement, directions = [], [], []
    raw_gains = []
    for i in range(len(poses)):
        world = nodes + fields[i]
        before, z = project(world, K, poses[i])
        after, new_z = project(world + delta, K, poses[i])
        observed = held_xy[i]
        e0 = np.linalg.norm(before - observed, axis=-1)
        e1 = np.linalg.norm(after - observed, axis=-1)
        camera_noise = float(np.clip(np.median(e0[reg & np.isfinite(e0)]), 0.7, 12)) if np.any(reg & np.isfinite(e0)) else 12.
        front = sample(model_depths[i], before, cv2.INTER_NEAREST)
        sigma = np.sqrt(0.8**2 + fb[i]**2 + camera_noise**2 + (K[0, 0] * noise[i] / np.maximum(z, 1))**2)
        valid = (np.isfinite(e0) & np.isfinite(e1) & (z > 0) & (new_z > 0) & (front > 0)
                 & (np.abs(front - z) < 0.09 * z) & (e0 < 2.5 * camera_noise + 4))
        support.append(valid)
        if diagnostics is not None:
            raw_gains.append(np.where(valid, e0 - e1, 0))
        improvement.append(np.where(valid, (np.nan_to_num(e0) - np.nan_to_num(e1)) / sigma, 0))
        ray = world - poses[i, :3, 3]
        directions.append(ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-6))
    support, directions = np.stack(support), np.stack(directions)
    parallax = np.zeros(len(nodes))
    for i in range(len(poses)):
        for j in range(i):
            cosine = (directions[i] * directions[j]).sum(-1)
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
            parallax = np.maximum(parallax, np.where(support[i] & support[j], angle, 0))
    evidence = np.sum(improvement, axis=0) / np.maximum(support.sum(0), 1)
    checkable = proposed & test & (support.sum(0) >= 2) & (parallax >= 0.8)
    if diagnostics is not None:
        diagnostics.update(support=support.sum(0), parallax=parallax, checkable=checkable,
                           raw=np.sum(raw_gains, axis=0) / np.maximum(support.sum(0), 1))
    if agreement:
        gains = np.stack(improvement)
        corroborated = (np.sum(support & (gains > 0.008), axis=0) >= 2) & (gains.min(axis=0) >= -0.02)
        weights = np.where(checkable & corroborated & (evidence >= 0.012), np.clip(evidence / 0.10, 0, 1), 0)
    else:
        weights = np.where(checkable & (evidence >= 0.045), np.clip(evidence / 0.18, 0, 1), 0)
    return weights, {"proposed": int(proposed.sum()), "checkable": int(checkable.sum()),
                     "accepted": int((weights > 0).sum()), "max_parallax_deg": float(parallax[proposed].max(initial=0)),
                     "median_score": float(np.median(evidence[checkable])) if checkable.any() else None}


def geometry_targets(surface, nodes, delta, weights):
    means = surface.model.params["means"].detach().cpu().numpy()
    distance, indices = cKDTree(means).query(nodes)
    candidates = np.flatnonzero((weights > 0) & (distance < 0.065 * surface.model.depth_scale))
    if not len(candidates):
        return None
    chosen = candidates[np.argsort(-weights[candidates], kind="stable")]
    ids, first = np.unique(indices[chosen], return_index=True)
    selected = chosen[first]
    return torch.as_tensor(ids, device="cuda"), gpu(means[ids] + delta[selected] * weights[selected, None])


def read_depth(seq, ids, shape):
    files = sorted(path for path in (seq / "depth").iterdir() if path.suffix.lower() in (".png", ".tif", ".tiff"))
    instance = sorted((seq / "object_mask").glob("*.png"))
    result = []
    for i in ids:
        z = cv2.resize(cv2.imread(str(files[i]), -1), shape[::-1], interpolation=cv2.INTER_NEAREST)
        if instance:
            mask = cv2.resize(cv2.imread(str(instance[i]), -1), shape[::-1], interpolation=cv2.INTER_NEAREST)
            z = np.where(mask == 1, z, 0)
        result.append(z)
    return np.asarray(result, np.float32)


def normalize_poses(poses, first):
    return np.linalg.inv(poses[first]) @ poses


def score_real(args, paths, fit, tests, K, snapshots, shape):
    from geometry import align_poses

    observed = np.stack([image(paths[i], shape) for i in tests]).astype(np.float32) / 255
    valid = (observed.max(-1) > 0.039) & (observed.max(-1) < 0.996)
    common = valid.copy()
    measurements = {}
    if args.pose_reference:
        gt = normalize_poses(np.loadtxt(args.pose_reference).reshape(-1, 4, 4), fit[0])
        if max(fit[-1], tests[-1]) >= len(gt):
            raise ValueError("The selected RGB window extends beyond its synchronized camera reference")
    predictions = {}
    for name, (checkpoint, cameras, field, links) in snapshots.items():
        poses, displacement = interpolate_motion(fit, tests, cameras, field)
        model = InverseSurfels.load(checkpoint, K, shape)
        colors, depth = zip(*(model.capture(p, offsets=gpu(warp_values(f, links))) for p, f in zip(poses, displacement)))
        predictions[name] = np.stack(colors)
        supported = np.stack(depth) > 0
        measurements[name] = {"rgb_coverage": float((valid & supported).sum() / max(valid.sum(), 1))}
        common &= supported
        if args.pose_reference:
            try:
                scale, rotation, shift, ate = align_poses(cameras, gt[fit])
            except ValueError:
                measurements[name]["trajectory_ate_sim3_mm"] = None
            else:
                centers = scale * poses[:, :3, 3] @ rotation.T + shift
                measurements[name]["trajectory_ate_sim3_mm"] = ate
                measurements[name]["heldout_trajectory_rmse_mm"] = float(np.sqrt(np.mean(((centers - gt[tests, :3, 3])**2).sum(-1))))
    if common.any():
        for name, color in predictions.items():
            measurements[name]["heldout_rgb_mae"] = float(np.abs(color[common] - observed[common]).mean())
    return {"shared_rgb_pixels": int(common.sum()), "image_metrics": measurements}


def score_sim(args, sim_reference, fit, tests, K, initial_depth, snapshots, xy, shape):
    """Read label files only after all fitting and verification are complete."""
    raw_poses = np.loadtxt(sim_reference / "pose_c2w.txt").reshape(-1, 4, 4)
    gt = normalize_poses(raw_poses, fit[0])
    truth = read_depth(sim_reference, tests, shape)
    first = read_depth(sim_reference, [fit[0]], shape)[0]
    valid = (first > 0) & (initial_depth > 0)
    if valid.sum() < 100:
        raise ValueError("Too few simulation depth labels for the evaluation alignment")
    ratio = float(np.median(first[valid] / initial_depth[valid]))
    forecasts, camera_metrics = {}, {}
    for name, (params, poses, field, links) in snapshots.items():
        model = InverseSurfels.load(params, K, shape)
        actual = gt[tests].copy()
        actual[:, :3, 3] /= ratio
        _, expected = interpolate_motion(fit, tests, poses, field)
        forecasts[name] = np.stack([model.capture(pose, offsets=gpu(warp_values(displacement, links)))[1] * ratio
                                    for pose, displacement in zip(actual, expected)])
        delta = ratio * poses[:, :3, 3] - gt[fit, :3, 3]
        angle = Rotation.from_matrix(poses[:, :3, :3] @ gt[fit, :3, :3].transpose(0, 2, 1)).magnitude()
        camera_metrics[name] = {"translation_rmse_mm": float(np.sqrt(np.mean((delta**2).sum(-1)))),
                                "rotation_median_deg": float(np.median(np.rad2deg(angle)))}
    shared = (truth > 0) & np.logical_and.reduce([z > 0 for z in forecasts.values()])
    metrics = {name: {"common": depth_metrics(z, truth, shared), "own": depth_metrics(z, truth, truth > 0),
                      "within_2mm_coverage": float(((truth > 0) & (z > 0) & (abs(z - truth) <= 2)).sum() / (truth > 0).sum()),
                      "camera": camera_metrics[name]} for name, z in forecasts.items()}
    np.savez_compressed(args.output / "evaluation_rays.npz", reference=truth, common=shared, **forecasts)
    epe = scene_flow_error(sim_reference, fit, xy, ratio, snapshots, shape, raw_poses[fit[0], :3, :3])
    audits = {}
    material_depth = sample(first, xy, cv2.INTER_NEAREST)
    reference_nodes = xyz_from_pixels(xy, first, K, np.eye(4))
    for path in sorted(args.output.glob("verified_*_audit.npz")):
        with np.load(path) as a:
            error0 = np.linalg.norm(a["nodes"] * ratio - reference_nodes, axis=1)
            error1 = np.linalg.norm((a["nodes"] + a["delta"]) * ratio - reference_nodes, axis=1)
            labeled = a["proposed"] & (material_depth > 0)
            accepted = a["weights"] > 0
            harm = labeled & (error1 - error0 > 0.5)
            benefit = labeled & (error0 - error1 > 0.5)
            audits[path.name.removesuffix("_audit.npz")] = {"labeled": int(labeled.sum()), "harmful": int(harm.sum()),
                "helpful": int(benefit.sum()), "harmful_rejected": int((harm & ~accepted).sum()),
                "helpful_rejected": int((benefit & ~accepted).sum())}
    return {"evaluation_scale_mm_per_unit": ratio, "shared_rays": int(shared.sum()),
            "shared_coverage": float(shared.sum() / max((truth > 0).sum(), 1)), "metrics": metrics, "scene_flow": epe,
            "candidate_reference_audit": audits}


def scene_flow_error(seq, fit, xy, ratio, states, shape, reference_rotation):
    """Compose simulator material tracks for independently measured 3D displacement error."""
    flow_files = {int(path.stem): path for path in (seq / "flow").glob("*.npz") if path.stem.isdigit()}
    disp_files = {int(path.stem): path for path in (seq / "abs_motion").glob("*.npz") if path.stem.isdigit()}
    times = range(fit[0], fit[-1])
    if not all(frame in flow_files and frame in disp_files for frame in times):
        return {"status": "missing dense flow or displacement for the fixed window"}
    intr = json.loads((seq / "intrinsics.json").read_text())
    points = xy * np.array([intr["width"] / shape[1], intr["height"] / shape[0]])
    expected = np.zeros((len(xy), 3), dtype=np.float32)
    valid = read_depth(seq, [fit[0]], shape)[0][xy[:, 1].astype(int), xy[:, 0].astype(int)] > 0
    errors = {name: [] for name in states}
    for frame in times:
        with np.load(flow_files[frame]) as file:
            displacement_2d = sample(file["flow"].astype(np.float32), points, cv2.INTER_NEAREST)
        with np.load(disp_files[frame]) as file:
            world = file["world_disp"].astype(np.float32)
            stride = int(file["stride"])
            displacement_3d = sample(world, (points + 0.5) / stride - 0.5, cv2.INTER_NEAREST)
        valid &= (np.isfinite(displacement_2d).all(-1) & np.isfinite(displacement_3d).all(-1)
                  & (points >= 1).all(-1) & (points < [intr["width"] - 1, intr["height"] - 1]).all(-1))
        expected += np.where(valid[:, None], displacement_3d, 0) @ reference_rotation
        points += np.where(valid[:, None], displacement_2d, 0)
        at = np.flatnonzero(fit == frame + 1)
        if len(at) and valid.any():
            for name, (_, _, estimates, _) in states.items():
                errors[name].extend(np.linalg.norm(estimates[at[0], valid] * ratio - expected[valid], axis=-1).tolist())
    return {name: {"samples": len(values), "median_epe_mm": float(np.median(values)) if values else None}
            for name, values in errors.items()}


def prepare_window(args):
    paths = sorted(path for path in (args.sequence / "color").iterdir() if path.suffix.lower() in (".png", ".jpg"))
    fit, checks, tests = split_frames(args, paths)
    intr = json.loads((args.sequence / "intrinsics.json").read_text())
    rgb, K, ego_poses, depth, anchor_maps, tools, sigma = ego_sequence([paths[i] for i in fit], intr, args.egolite_root, args.egolite_checkpoint)
    scale = float(np.median(depth[depth > 0]))
    depth = np.where((depth > 0.1 * scale) & (depth < 4 * scale), depth, 0).astype(np.float32)
    masks = (rgb.max(-1) > 0.039) & (rgb.max(-1) < 0.996) & (tools < 0.55)
    xy, nodes = material_nodes(rgb[0], depth[0], tools[0], K, ego_poses[0], getattr(args, "material_step", 7))
    tracks, fb = reference_tracks(rgb, xy, args.raft_checkpoint)
    registration, _ = pixel_roles(depth.shape[1:])
    # Check-only material observations never enter the fit or camera adjustment.
    # The fit still uses RGB at all valid training rays from the disjoint fitting frames.
    anchor = []
    for frame in range(len(rgb)):
        at = tracks[frame]
        reliable = sample(anchor_maps[frame] / (1 + sigma[frame]), at)
        anchor.append(np.where(np.isfinite(at[:, 0]), reliable, np.nan))
    anchor = np.nanmedian(np.stack(anchor), axis=0).clip(0, 1)
    roles = registration[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    still = (anchor * roles).astype(np.float32)
    zero = np.zeros((len(rgb), len(nodes), 3), np.float32)
    poses = refine_cameras(ego_poses, K, nodes, tracks, still, zero, 0.035 * scale)
    field, noise = estimate_field(nodes, xy, tracks, fb, depth, K, poses, anchor, scale)
    return paths, fit, checks, tests, rgb, K, depth, scale, masks, xy, nodes, tracks, fb, still, anchor, ego_poses, poses, field, noise


def run(args):
    import copy

    (paths, fit, checks, tests, rgb, K, depth, scale, masks, xy, nodes, tracks, _, still,
     anchor, ego_poses, poses, field, noise) = prepare_window(args)
    zero = np.zeros_like(field)
    snapshots, records = {}, {}

    def save(name, surface, camera):
        displacement = surface.save(args.output, name)
        links = (surface.indices.cpu().numpy(), surface.weights.cpu().numpy())
        snapshots[name] = (args.output / f"{name}_surfels.npz", camera.copy(), displacement, links)
        np.savez_compressed(args.output / f"{name}_motion.npz", poses=camera, field=displacement, nodes=nodes,
                            xy=xy, indices=links[0], weights=links[1], K=K, fit=fit)

    for name, displacement, camera in (("rigid", zero, poses), ("deformation", field, poses)):
        surface = Surface(rgb, depth, masks, K, camera, nodes, displacement, scale, args.points)
        records[name] = {"loss": surface.fit(rgb, depth, masks, camera, anchor, args.steps, 14, dynamic=name != "rigid")}
        save(name, surface, camera)
        print(name, records[name], flush=True)

    matcher = DLNRMatcher(args.stereo_root, args.stereo_checkpoint, 10) if args.matcher == "dlnr" else SGBMMatcher()
    acquired_control = copy.deepcopy(surface)
    verify_splits = []
    for round_id in range(args.rounds):
        cur = surface.field.detach().cpu().numpy()
        poses = refine_cameras(ego_poses, K, nodes, tracks, still, cur, 0.035 * scale)
        key = len(poses) // 2
        delta, proposed = propose(surface, nodes, K, poses[key], cur[key], matcher)
        round_checks = checks[round_id::args.rounds]
        verify_splits.append(round_checks.tolist())
        held_images = np.stack([image(paths[i], depth.shape[1:]) for i in round_checks])
        source = np.concatenate([(rgb[:1] * 255).astype(np.uint8), held_images])
        flows = real_flows(source, args.raft_checkpoint, pairs=[(0, i) for i in range(1, len(source))])
        held, flow_error = match_reference(xy, flows, depth.shape[1:])
        verify_poses, verify_field = interpolate_motion(fit, round_checks, poses, cur)
        _, verify_noise = interpolate_motion(fit, round_checks, poses, noise)
        rendered_depth = np.stack([surface.capture(p, f)[1] for p, f in zip(verify_poses, verify_field)])
        weights, audit = verify_updates(nodes, xy, delta, proposed, held[1:], flow_error[1:], verify_poses,
                                        verify_field, verify_noise, rendered_depth, K)
        if round_id == 0:
            # Both branches start from the same learned state and candidate map.
            control = copy.deepcopy(surface)
            unverified = geometry_targets(control, nodes, delta, proposed.astype(float))
            records["unchecked"] = {"loss": control.fit(rgb, depth, masks, poses, anchor, args.steps, 15, targets=unverified),
                                    "target_surfels": 0 if unverified is None else len(unverified[0])}
            save("unchecked", control, poses)
            del control
        feedback = geometry_targets(surface, nodes, delta, weights)
        name = f"verified_{round_id + 1}"
        real_name = f"acquired_{round_id + 1}"
        real_poses = refine_cameras(ego_poses, K, nodes, tracks, still, acquired_control.field.detach().cpu().numpy(), 0.035 * scale)
        records[real_name] = {"loss": acquired_control.fit(rgb, depth, masks, real_poses, anchor, args.steps, 15 + round_id)}
        save(real_name, acquired_control, real_poses)
        records[name] = {**audit, "target_surfels": 0 if feedback is None else len(feedback[0]),
                         "loss": surface.fit(rgb, depth, masks, poses, anchor, args.steps, 15 + round_id, targets=feedback)}
        save(name, surface, poses)
        np.savez_compressed(args.output / f"{name}_audit.npz", nodes=nodes, proposed=proposed, delta=delta, weights=weights)
        print(name, records[name], flush=True)

    reference = args.reference
    if reference is None:
        result = score_real(args, paths, fit, tests, K, snapshots, depth.shape[1:])
    else:
        result = score_sim(args, reference, fit, tests, K, depth[0], snapshots, xy, depth.shape[1:])
    # Show independent view and tissue-time controls on the final dynamic scene.
    final = surface.field.detach().cpu().numpy()
    middle = len(poses) // 2
    novel = poses[middle].copy()
    novel[:3, 3] += novel[:3, 0] * 0.045 * scale
    images = [surface.capture(poses[middle], final[middle])[0], surface.capture(novel, final[middle], light=poses[middle])[0],
              surface.capture(poses[middle], final[-1])[0]]
    montage = np.concatenate(images, axis=1)
    if not cv2.imwrite(str(args.output / "view_and_time.png"), cv2.cvtColor((montage * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)):
        raise OSError("Could not write view/time preview")
    canonical = []
    for move in (-0.05, 0, 0.05):
        pose = poses[0].copy()
        pose[:3, 3] += move * scale * pose[:3, 0]
        color, z = surface.capture(pose, final[0], light=poses[0])
        canonical.append((color, z, pose))
    voxel = scale * 0.018
    write_mesh(args.output / "canonical.ply", fuse(K, canonical, fusion_grid(K, canonical, voxel), voxel, scale * 4.1))
    write_json(args.output / "summary.json", {"sequence": args.sequence.name, "fit": fit.tolist(), "verification": checks.tolist(),
               "verification_by_round": verify_splits, "test": tests.tolist(), "reference": str(reference) if reference else None, "checkpoint": str(args.egolite_checkpoint),
               "protocol": {"steps_per_stage": args.steps, "rounds": args.rounds, "matcher": args.matcher},
               "nodes": len(nodes), "anchor_nodes": int((still > 0.12).sum()), "records": records,
               "view_time_rgb_change": [float(np.abs(i - images[0]).mean()) for i in images[1:]], **result})


def scene_arguments(parser, *, motion_diagnostic=False):
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    if motion_diagnostic:
        parser.add_argument("--reference", type=Path, required=True, help="Simulator labels for controlled motion substitution")
    else:
        parser.add_argument("--reference", type=Path, help="Simulator labels for evaluation only")
        parser.add_argument("--pose-reference", type=Path, help="Optional real camera trajectory for evaluation only")
    parser.add_argument("--egolite-root", type=Path, required=True)
    parser.add_argument("--egolite-checkpoint", type=Path, required=True)
    parser.add_argument("--raft-checkpoint", type=Path, required=True)
    parser.add_argument("--stereo-root", type=Path, default=Path(".local/vendor/gs2mesh"))
    parser.add_argument("--stereo-checkpoint", type=Path, default=Path(".local/checkpoints/DLNR_Middlebury.pth"))
    parser.add_argument("--matcher", choices=("dlnr", "sgbm"), default="dlnr")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--window", type=int, default=26)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--points", type=int, default=16000)
    return parser


def main():
    parser = scene_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    if min(args.stride, args.steps, args.rounds) < 1 or args.window < 16 or args.points < 2000:
        parser.error("Window >=16, steps/stride/rounds >=1, and at least 2000 points are required")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Output folder must be empty")
    cv2.setNumThreads(2)
    run(args)


if __name__ == "__main__":
    main()
