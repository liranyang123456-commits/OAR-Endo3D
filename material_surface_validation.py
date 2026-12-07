"""RGB-only depth proposals, independent image checks and fixed-ray scoring."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from dynamic_motion import interpolate_motion, neighbors, reference_tracks
from dynamic_scene_study import image
from geometry import grid_rays, project, sample
from inverse_scene_study import write_json
from material_motion_study import material_subset
from material_surface_transfer import fit_surface, ray_scores, Reference
from rgb_depth_factorial import first_frame_depth


def supported_corrections(w, cameras, field, tracks, cycles, masks, second_depth):
    """Retain triangulations stable to individual view removal and a separate RGB prior."""
    z, ok, agree, _, _ = w.tri(cameras, field, cycles, tracks, masks)
    loo = np.ones_like(ok)
    for i in range(1, len(cameras)):
        keep = np.arange(len(cameras)) != i
        zj, oj, *_ = w.tri(cameras[keep], field[keep], cycles[keep], tracks[keep], masks[keep])
        loo &= ~agree[i - 1] | (oj & (abs(zj - z) < 0.10 * z) & ((zj - w.z0) * (z - w.z0) > 0))
    second = sample(second_depth, w.xy, cv2.INTER_NEAREST)
    direction = z - w.z0
    support = ok & loo & ((second - w.z0) * direction > 0)
    # Bound corrections by both independent estimates and 10% of the original depth.
    dz = np.sign(direction) * np.minimum.reduce([abs(direction), abs(second - w.z0), 0.10 * w.z0])
    return support, dz, dict(triangulated=int(ok.sum()), stable=int((ok & loo).sum()), supported=int(support.sum()))


def localized_depth(w, cameras, field, tracks, cycles, masks, second_depth):
    support, dz, counts = supported_corrections(w, cameras, field, tracks, cycles, masks, second_depth)
    v = w.masks[0] & (w.depth[0] > 0)
    result = w.depth[0].copy()
    if support.any():
        yy, xx = np.nonzero(v)
        q = np.column_stack([xx, yy])
        ids0 = np.flatnonzero(support)
        dist, idx = cKDTree(w.xy[support]).query(q, k=[1, 2, 3, 4], distance_upper_bound=10.0)
        found = np.isfinite(dist)
        ids = ids0[idx.clip(0, len(ids0) - 1)]
        sx, sy = w.xy[ids].astype(int).transpose(2, 0, 1)
        diff = np.linalg.norm(w.rgb[0, sy, sx] - w.rgb[0, yy, xx][:, None], axis=-1)
        reference = w.depth[0, yy, xx, None]
        weights = found * np.exp(-0.5 * (dist / 5.0) ** 2 - 0.5 * (diff / 0.12) ** 2)
        weights *= abs(w.z0[ids] - reference) < 0.10 * reference
        ratio = np.where(found, dz[ids] / w.z0[ids], 0)
        confidence = weights.sum(1)
        correction = (weights * ratio).sum(1) / np.maximum(confidence, 1.0)
        result[yy, xx] *= 1 + correction
    return result, counts


def independent_check(w, args, surface, proposal, check_rgb, poses, fields):
    proposed = abs(proposal - w.depth[0]) > 1e-5 * w.scale
    yy, xx = np.nonzero(proposed)
    accepted = np.zeros_like(proposed)
    if not len(xx):
        return w.depth[0].copy(), accepted
    xy = np.column_stack([xx, yy]).astype(np.float32)
    observations, cycles = reference_tracks(np.concatenate([w.rgb[:1], check_rgb]), xy, args.raft_checkpoint)
    rays = grid_rays(w.K, w.depth.shape[1:])[yy, xx] @ w.camera[0, :3, :3].T
    original = w.camera[0, :3, 3] + rays * w.depth[0, yy, xx, None]
    corrected = w.camera[0, :3, 3] + rays * proposal[yy, xx, None]
    ids, weights = neighbors(w.nodes, original)
    _, noise = interpolate_motion(w.fit, w.check, w.camera, w.noise)
    # Difference between independently estimated pose seeds captures part of pose sensitivity.
    initial_poses, _ = interpolate_motion(w.fit, w.check, w.camera_seed, w.field)
    wins = np.zeros(len(xx), int)
    losses = np.zeros(len(xx), int)
    views = []
    directions = []
    for i, pose in enumerate(poses):
        motion = (weights[..., None] * fields[i][ids]).sum(1)
        uv0, z0 = project(original + motion, w.K, pose)
        uv1, z1 = project(corrected + motion, w.K, pose)
        alternative, _ = project(original + motion, w.K, initial_poses[i])
        pose_sigma = np.linalg.norm(alternative - uv0, axis=1)
        field_sigma = w.K[0, 0] * (noise[i][ids] * weights).sum(1) / np.maximum(z0, 1e-6)
        sigma = np.sqrt(0.8**2 + cycles[i + 1] ** 2 + pose_sigma**2 + field_sigma**2)
        front = surface.capture(pose, fields[i])[1]
        before_depth = sample(front, uv0, cv2.INTER_NEAREST)
        after_depth = sample(front, uv1, cv2.INTER_NEAREST)
        valid = (
            np.isfinite(observations[i + 1]).all(1)
            & (z0 > 0)
            & (z1 > 0)
            & (before_depth > 0)
            & (after_depth > 0)
            & (abs(before_depth - z0) < 0.09 * z0)
            & (z1 < after_depth + 0.09 * z1)
        )
        e0 = np.linalg.norm(uv0 - observations[i + 1], axis=1)
        e1 = np.linalg.norm(uv1 - observations[i + 1], axis=1)
        gain = (e0 - e1) / sigma
        valid &= e0 < 3 * sigma
        wins += valid & (gain > 0.025)
        losses += valid & (gain < -0.025)
        views.append(valid & (gain > 0.025))
        ray = original + motion - pose[:3, 3]
        directions.append(ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8))
    parallax = np.zeros(len(xx))
    for i in range(len(poses)):
        for j in range(i):
            dot = (directions[i] * directions[j]).sum(1)
            angle = np.rad2deg(np.arccos(dot.clip(-1, 1)))
            parallax = np.maximum(parallax, np.where(views[i] & views[j], angle, 0))
    accepted[yy, xx] = (wins >= 2) & (losses == 0) & (parallax >= 0.8)
    return np.where(accepted, proposal, w.depth[0]), accepted


def evaluate(w, args, out):
    sid = args.sequence.name[4:]
    with np.load(args.endo / (sid + ".npz")) as data:
        np.testing.assert_array_equal(data["fit"], w.fit)
        second = data["first"]
    assert second.shape == w.depth[0].shape
    valid = w.masks[0] & (w.depth[0] > 0) & np.isfinite(second) & (second > 0)
    if not valid.any():
        raise ValueError("No usable Endo3R prior")
    # Shared monocular gauge estimated from RGB priors only, including the baseline.
    second = np.where(valid, second * np.median(w.depth[0][valid] / second[valid]), w.depth[0])
    rigid, _ = first_frame_depth(w.xy, w.tracks, w.cycles, w.masks, w.depth[0], w.K, w.camera)
    u, counts = localized_depth(w, w.camera, w.field, w.tracks, w.cycles, w.masks, second)
    models = {}
    models["prior_track"] = fit_surface(w, w.depth[0], w.field)[0]
    check_rgb = np.stack([image(w.paths[i], w.depth.shape[1:]) for i in w.check]).astype(np.float32) / 255
    cp, cf = interpolate_motion(w.fit, w.check, w.camera, w.field)
    g, accepted = independent_check(w, args, models["prior_track"], u, check_rgb, cp, cf)
    # Equal-input real-frame fusion pools correspondences from the fitting and checking views.
    ct, cc = reference_tracks(np.concatenate([w.rgb[:1], check_rgb]), w.xy, args.raft_checkpoint)
    cm = (check_rgb.max(-1) > 0.039) & (check_rgb.max(-1) < 0.996)
    pooled, pooled_stats = localized_depth(
        w,
        np.concatenate([w.camera, cp]),
        np.concatenate([w.field, cf]),
        np.concatenate([w.tracks, ct[1:]]),
        np.concatenate([w.cycles, cc[1:]]),
        np.concatenate([w.masks, cm]),
        second,
    )
    depths = {
        "prior": w.depth[0],
        "rigid": rigid,
        "bounded": u,
        "checked": g,
        "pooled": pooled,
        "endo3r": second,
    }
    fields = {"track": w.field, "ego": w.legacy, "zero": 0 * w.field}
    for init, d in depths.items():
        for motion in fields if init in ("prior", "checked") else ("track",):
            key = init + "_" + motion
            if key not in models:
                models[key] = fit_surface(w, d, fields[motion])[0]
    # Simulator labels first enter this experiment after all candidate decisions and fits.
    ref = Reference(w, args.sequence)
    renders = {k: ref.render(w, s, fields[k.split("_")[-1]]) for k, s in models.items()}
    valid_test = (ref.truth > 0) & np.isfinite(ref.truth)
    shared = valid_test & np.logical_and.reduce([(z > 0) & np.isfinite(z) for z in renders.values()])
    if not all(m.any() for m in shared):
        out.mkdir(parents=True, exist_ok=True)
        failure = dict(
            sequence=sid,
            reason="Empty shared support in a test frame",
            grid=args.material_step,
            tests=w.test.tolist(),
            labeled_rays=valid_test.sum((1, 2)).tolist(),
            shared_rays=shared.sum((1, 2)).tolist(),
        )
        write_json(out / "failure.json", failure)
        np.savez_compressed(out / "rays.npz", truth=ref.truth, common=shared, **renders)
        print(failure, flush=True)
        return
    common, metrics = ray_scores(ref.truth, renders)
    valid_first = (ref.first > 0) & (w.depth[0] > 0) & w.masks[0]
    before = abs(w.depth[0] * ref.units - ref.first)
    delta = before - abs(u * ref.units - ref.first)
    proposed = (abs(u - w.depth[0]) > 1e-5 * w.scale) & valid_first
    audit = {}
    for k, selection in [("helpful", delta > 0.5), ("harmful", delta < -0.5), ("neutral", abs(delta) <= 0.5)]:
        selected = selection & proposed
        audit[k] = dict(proposed=int(selected.sum()), accepted=int((selected & accepted).sum()))
    _, disp, visible, _, _ = material_subset(
        args.labels / (args.sequence.name + ".npz"), w.xy, w.depth.shape[1:], np.arange(26)
    )
    epe = {}
    for k, f in fields.items():
        _, state = interpolate_motion(w.fit, w.test, w.camera, f)
        epe[k] = (
            float(np.median(np.linalg.norm(state * ref.units - disp[w.test], axis=-1)[visible[w.test]]))
            if visible[w.test].any()
            else None
        )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "rays.npz",
        truth=ref.truth,
        common=common,
        first=ref.first,
        prior=w.depth[0],
        bounded=u,
        checked=g,
        accepted=accepted,
        first_valid=valid_first,
        **renders,
    )
    r = dict(
        sequence=sid,
        fit=w.fit.tolist(),
        check=w.check.tolist(),
        test=w.test.tolist(),
        scale=ref.units,
        counts=counts,
        pooled_counts=pooled_stats,
        audit=audit,
        surface=metrics,
        epe=epe,
        steps=36,
        first_mm={
            k: float(abs(d[valid_first] * ref.units - ref.first[valid_first]).mean())
            for k, d in depths.items()
        },
    )
    write_json(out / "summary.json", r)
    print(sid, counts, audit, metrics["mae"], flush=True)
