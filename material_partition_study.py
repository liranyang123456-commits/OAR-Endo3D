"""Paired evaluation of material-point propagation on a partition of the first image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from dynamic_motion import interpolate_motion
from dynamic_scene_study import image
from geometry import sample
from inverse_scene_study import write_json
from material_motion_study import material_subset
from material_stage_attribution import SEQUENCES
from material_surface_transfer import EXTENSION, Reference, Window, fit_surface, ray_scores
from material_surface_validation import independent_check, localized_depth, supported_corrections
from pose_refine import update_depths

OUTPUT = Path("runs/partition_propagation")
PARAMS = dict(
    depth_jump=0.07,
    motion_jump=0.012,
    guard_radius=1,
    max_edge=21,
    depth_span=0.10,
    motion_span=0.02,
    harmful_mm=0.5,
)
ARMS = ("prior", "old", "pinned", "budget", "new")


def partition(depth, valid, xy, field, scale):
    """Mark discontinuities between four-neighbors, then label connected interiors."""
    yy, xx = np.indices(depth.shape)
    _, nearest = cKDTree(xy).query(np.c_[xx.ravel(), yy.ravel()])
    nearest = nearest.reshape(depth.shape)
    barrier = ~valid.copy()
    for left, right in [
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ]:
        a, b = depth[left], depth[right]
        cut = (abs(a - b) > PARAMS["depth_jump"] * np.minimum(a, b)) | (~valid[left]) | (~valid[right])
        for f in field[1:]:
            cut |= (
                np.linalg.norm(f[nearest[left]] - f[nearest[right]], axis=-1) > PARAMS["motion_jump"] * scale
            )
        barrier[left] |= cut
        barrier[right] |= cut
    size = 2 * PARAMS["guard_radius"] + 1
    guard = cv2.dilate(barrier.astype("uint8"), np.ones((size, size), "uint8")) > 0
    _, labels = cv2.connectedComponents((valid & ~guard).astype("uint8"), connectivity=4)
    return labels


def propagate(w, ok, dz, old, quality=None):
    depth = w.depth[0]
    valid = w.masks[0] & (depth > 0)
    labels = partition(depth, valid, w.xy, w.field, w.scale)
    idx = np.flatnonzero(ok)
    xy = w.xy[idx].astype(int)
    source = np.zeros(depth.shape, bool)
    source[xy[:, 1], xy[:, 0]] = True
    pinned = old.copy()
    pinned[source] = depth[source]  # indexing order below retains the material IDs
    pinned[xy[:, 1], xy[:, 0]] = w.z0[idx] + dz[idx]
    updated = depth.copy()
    updated[source] = pinned[source]
    votes = np.zeros(depth.shape, np.uint8)
    if len(xy) >= 3:
        try:
            simplices = Delaunay(xy).simplices
        except QhullError:  # Collinear samples enclose no area.
            simplices = []
        for tri in simplices:
            ids = idx[tri]
            pts = xy[tri]
            patch_ids = labels[pts[:, 1], pts[:, 0]]
            if not (patch_ids[0] > 0 and np.all(patch_ids == patch_ids[0])):
                continue
            edges = pts - np.roll(pts, 1, axis=0)
            if (edges**2).sum(1).max() > PARAMS["max_edge"] ** 2:
                continue
            z = w.z0[ids]
            shifts = w.field[:, ids]
            if (
                z.max() - z.min() > PARAMS["depth_span"] * z.min()
                or np.linalg.norm(shifts - np.roll(shifts, 1, axis=1), axis=-1).max()
                > PARAMS["motion_span"] * w.scale
                or not (np.all(dz[ids] > 0) or np.all(dz[ids] < 0))
            ):
                continue
            xmin, ymin = pts.min(0)
            xmax, ymax = pts.max(0)
            yy, xx = np.mgrid[ymin : ymax + 1, xmin : xmax + 1]
            q = np.stack([xx, yy], axis=-1)
            # Integer half-plane tests include edges; reject triangles spanning a hole/guard.
            rel = q[:, :, None, :] - pts
            line = np.roll(pts, -1, axis=0) - pts
            cross = line[:, 0] * rel[..., 1] - line[:, 1] * rel[..., 0]
            inside = np.all(cross >= 0, axis=-1) | np.all(cross <= 0, axis=-1)
            rows, cols = yy[inside], xx[inside]
            if not np.all(labels[rows, cols] == patch_ids[0]):
                continue
            distance2 = (rel[inside] ** 2).sum(-1)
            if quality is None:
                colors = w.rgb[0, pts[:, 1], pts[:, 0]]
                diff2 = ((w.rgb[0, rows, cols, None] - colors) ** 2).sum(-1)
                weights = np.exp(-0.5 * distance2 / 25.0 - 0.5 * diff2 / 0.12**2)
                eligible = (
                    (distance2 < 100) & (abs(z - depth[rows, cols, None]) < 0.10 * depth[rows, cols, None])
                ).all(1)
                corr = (weights * (dz[ids] / z)).sum(1) / np.maximum(weights.sum(1), 1.0)
                new_z = depth[rows, cols] * (1 + corr)
            else:
                radius = min(depth.shape) * 0.17
                weights = quality[ids] * np.exp(-0.5 * distance2 / (radius * 0.52) ** 2)
                total = weights.sum(1)
                log_ratio = np.log1p(dz[ids] / z)
                new_z = depth[rows, cols] * np.exp(
                    (weights * log_ratio).sum(1) / np.maximum(total, 1e-9) * np.clip(total / 1.7, 0, 1)
                )
                eligible = np.ones(len(rows), bool)
            eligible &= ~source[rows, cols] & (votes[rows, cols] == 0)
            rr, cc = rows[eligible], cols[eligible]
            updated[rr, cc] = new_z[eligible]
            votes[rr, cc] = 3

    # A second control spends the same off-node pixel budget with the legacy kernel.
    # Choose nearest old corrections, breaking distance ties by raster order (RGB only).
    threshold = 1e-5 * w.scale
    used = valid & ~source & (abs(updated - depth) > threshold)
    old_domain = valid & ~source & (abs(old - depth) > threshold)
    k = int(used.sum())
    if k > old_domain.sum():
        raise ValueError("Legacy budget cannot be matched")
    budget = depth.copy()
    budget[source] = pinned[source]
    if k:
        rr, cc = np.where(old_domain)
        distances = cKDTree(xy).query(np.c_[cc, rr])[0]
        take = np.argsort(distances, kind="stable")[:k]
        budget[rr[take], cc[take]] = old[rr[take], cc[take]]
    assert not np.any((votes > 0) & ((labels == 0) | source))
    return dict(prior=depth, old=old, pinned=pinned, budget=budget, new=updated), source, labels, votes


def strata(gts, masks, prior, images, units, scale):
    before = abs(prior * units - gts)
    result = {}
    for region, m in masks.items():
        result[region] = {}
        for k, z in images.items():
            diff = abs(z * units - gts)
            change = before - diff
            changed = m & (abs(z - prior) > 1e-5 * scale)
            result[region][k] = dict(
                n=int(m.sum()),
                mae=float(diff[m].astype(float).mean()) if m.any() else None,
                changed=int(changed.sum()),
                helpful=int((changed & (change > 0.5)).sum()),
                harmful=int((changed & (change < -0.5)).sum()),
                gain=float(change[m].astype(float).mean()) if m.any() else None,
            )
    return result


def run(args, sid):
    out = args.output / args.mode / ("seq_" + sid)
    out.mkdir(parents=True, exist_ok=True)
    try:
        w = Window(args, sid)
    except ValueError as exc:
        if "Insufficient textured reference support" not in str(exc):
            raise
        write_json(out / "failure.json", dict(sequence=sid, reason=str(exc)))
        return
    quality = None
    if args.mode == "reference":
        ref = Reference(w, args.sequence)
        _, dis, visible, _, _ = material_subset(
            args.labels / (args.sequence.name + ".npz"), w.xy, w.depth.shape[1:], np.arange(26)
        )
        cycles = np.where(visible[w.fit] & visible[0], w.cycles, np.inf)
        z, ok, agree, err, angle = w.tri(ref.camera[w.fit], dis[w.fit] / ref.units, cycles)
        error = np.where(agree, err, 0).sum(0) / agree.sum(0).clip(1)
        angles = np.where(agree, angle, 0).max(0)
        dz = z - w.z0
        quality = np.clip(angles / 4, 0.15, 1) / (1 + error)
        supports = (w.xy[ok], z[ok] / w.z0[ok], error[ok], angles[ok])
        valid = w.masks[0] & (w.depth[0] > 0)
        dense, _, _ = update_depths([supports], 1.0, w.depth[:1], np.ones_like(w.depth[:1]), valid[None])
        old = np.where(valid, dense[0], w.depth[0])
    else:
        with np.load(args.endo / (sid + ".npz")) as a:
            np.testing.assert_array_equal(a["fit"], w.fit)
            second = a["first"]
        valid = w.masks[0] & (w.depth[0] > 0) & np.isfinite(second) & (second > 0)
        second = np.where(valid, second * np.median(w.depth[0][valid] / second[valid]), w.depth[0])
        inputs = w, w.camera, w.field, w.tracks, w.cycles, w.masks, second
        ok, dz, _ = supported_corrections(*inputs)
        old, _ = localized_depth(*inputs)
    images, source, labels, votes = propagate(w, ok, dz, old, quality)
    base = fit_surface(w, w.depth[0], w.field)[0]
    if args.mode == "rgb":
        check_rgb = np.stack([image(w.paths[i], w.depth.shape[1:]) for i in w.check]).astype(np.float32) / 255
        poses, fields = interpolate_motion(w.fit, w.check, w.camera, w.field)
        for k in ("old", "new"):
            images[k + "_checked"] = independent_check(w, args, base, images[k], check_rgb, poses, fields)[0]
    models = {k: fit_surface(w, z, w.field)[0] for k, z in images.items() if k != "prior"}
    models["prior"] = base
    # The deployable branch first opens simulator references here.
    if args.mode == "rgb":
        ref = Reference(w, args.sequence)
    renders = {k: ref.render(w, s, w.field) for k, s in models.items()}
    common, scores = ray_scores(ref.truth, renders)
    tissue = (ref.first > 0) & (w.depth[0] > 0) & w.masks[0]
    masks = dict(
        source=tissue & source,
        interior=tissue & ~source & (labels > 0),
        boundary=tissue & ~source & (labels == 0),
        surroundings=tissue & ~source,
        all=tissue,
        overlap_updates=tissue
        & ~source
        & (abs(old - w.depth[0]) > 1e-5 * w.scale)
        & (abs(images["new"] - w.depth[0]) > 1e-5 * w.scale),
    )
    audit = strata(ref.first, masks, w.depth[0], images, ref.units, w.scale)
    np.savez_compressed(
        out / "maps.npz",
        rgb=w.rgb[0],
        first=ref.first,
        tissue=tissue,
        labels=labels,
        source=source,
        votes=votes,
        truth=ref.truth,
        common=common,
        **images,
        **{"test_" + k: z for k, z in renders.items()},
    )
    result = dict(
        sequence=sid,
        mode=args.mode,
        units=ref.units,
        scale=w.scale,
        fit=w.fit.tolist(),
        checks=w.check.tolist(),
        tests=w.test.tolist(),
        affected_budget=int(((abs(images["budget"] - w.depth[0]) > 1e-5 * w.scale) & ~source).sum()),
        regions=audit,
        surface=scores,
    )
    write_json(out / "summary.json", result)
    print(
        sid,
        args.mode,
        "source",
        audit["source"]["new"],
        "surroundings",
        audit["surroundings"]["new"],
        "held-out",
        scores["mae"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("reference", "rgb"))
    p.add_argument("--sequence-root", type=Path, default=Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test"))
    p.add_argument("--egolite-root", type=Path, default=Path("/mnt/d/ego_motiion_Camera"))
    p.add_argument(
        "--egolite-checkpoint",
        type=Path,
        default=Path("/mnt/d/ego_motiion_Camera/results/egolite/r_v2/best.pth"),
    )
    p.add_argument(
        "--raft-checkpoint",
        type=Path,
        default=Path("/root/.cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth"),
    )
    p.add_argument("--labels", type=Path, default=Path("runs/persistent_material_labels"))
    p.add_argument("--endo", type=Path, default=Path("runs/material_surface_transfer/endo3r"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.set_defaults(start=0, window=26, stride=3, rounds=2, material_step=7)
    args = p.parse_args()
    cv2.setNumThreads(2)
    protocol = dict(parameters=PARAMS, sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    lock = args.output / "protocol.json"
    if args.mode == "rgb" and json.loads(lock.read_text()) != protocol:
        raise ValueError("Frozen propagation protocol differs from diagnostic")
    if args.mode == "reference":
        run(args, "00900346")
        write_json(lock, protocol)
    else:
        for sid in (*SEQUENCES, *EXTENSION):
            run(args, sid)


if __name__ == "__main__":
    main()
