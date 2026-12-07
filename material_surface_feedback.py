"""Two equal-budget feedback rounds after the frozen real-frame initialization."""

import copy
import numpy as np
import cv2
from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import image, geometry_targets, propose, verify_updates
from geometry import sample
from inverse_scene_study import write_json
from material_surface_transfer import fit_surface, ray_scores, Reference
from material_surface_validation import localized_depth
from refine import DLNRMatcher
from pathlib import Path


def feedback(w, args, out):
    # Read only the RGB-derived initializer from the saved study. Test depths are
    # loaded below, after the fits. Check sets from the two stages are disjoint.
    source = args.output / "evaluate" / args.sequence.name
    with np.load(source / "rays.npz") as initial:
        depth = initial["checked"]
    with np.load(args.endo / (args.sequence.name[4:] + ".npz")) as priors:
        second = priors["first"]
    ok = w.masks[0] & (w.depth[0] > 0) & np.isfinite(second) & (second > 0)
    second = np.where(ok, second * np.median(w.depth[0][ok] / second[ok]), w.depth[0])
    base = fit_surface(w, depth, w.field)[0]
    surfaces = {k: copy.deepcopy(base) for k in ("rgb", "real", "unchecked", "verified")}
    snapshots = {"initial": copy.deepcopy(base)}
    origin = w.camera[0, :3, 3]
    direction = (w.nodes - origin) / w.z0[:, None]
    nodes = origin + direction * sample(depth, w.xy, cv2.INTER_NEAREST)[:, None]
    extra = np.array([2, 4, 7, 10, 14, 20])
    assert not set(extra) & set(np.r_[w.fit, w.check, w.test])
    rgb = np.stack([image(w.paths[i], depth.shape) for i in extra]).astype(np.float32) / 255
    tracks, cycles = reference_tracks(np.concatenate([w.rgb[:1], rgb]), w.xy, args.raft_checkpoint)
    cp, cf = interpolate_motion(w.fit, extra, w.camera, w.field)
    _, noise = interpolate_motion(w.fit, extra, w.camera, w.noise)
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
    mid = len(w.fit) // 2
    counts = []
    for rnd, use in enumerate((np.array([0, 2, 4]), np.array([1, 3, 5])), 1):
        mask = (rgb[use].max(-1) > 0.039) & (rgb[use].max(-1) < 0.996)
        direct, _ = localized_depth(
            w,
            np.concatenate([w.camera, cp[use]]),
            np.concatenate([w.field, cf[use]]),
            np.concatenate([w.tracks, tracks[1:][use]]),
            np.concatenate([w.cycles, cycles[1:][use]]),
            np.concatenate([w.masks, mask]),
            second,
        )
        first_proposal = None
        for key, s in surfaces.items():
            target = None
            if key == "real":
                base_z = sample(s.capture(w.camera[0], w.field[0])[1], w.xy, cv2.INTER_NEAREST)
                proposed_z = sample(direct, w.xy, cv2.INTER_NEAREST)
                supported = (base_z > 0) & (abs(proposed_z - w.z0) > 1e-5 * w.scale)
                delta = direction * np.clip(proposed_z - base_z, -0.055 * w.scale, 0.055 * w.scale)[:, None]
                target = geometry_targets(s, nodes, delta, supported.astype(float))
            if key in ("unchecked", "verified"):
                if rnd == 1 and first_proposal is not None:
                    delta, valid = first_proposal
                else:
                    delta, valid = propose(s, nodes, w.K, w.camera[mid], w.field[mid], matcher)
                    first_proposal = delta, valid
                weight = valid.astype(float)
                if key == "verified":
                    depths = np.stack([s.capture(cp[i], cf[i])[1] for i in use])
                    weight, stat = verify_updates(
                        nodes,
                        w.xy,
                        delta,
                        valid,
                        tracks[1:][use],
                        cycles[1:][use],
                        cp[use],
                        cf[use],
                        noise[use],
                        depths,
                        w.K,
                        agreement=True,
                    )
                    counts.append(stat)
                target = geometry_targets(s, nodes, delta, weight)
            s.fit(
                w.rgb, w.depth, w.masks, w.camera, w.anchor, 36, 14 + rnd, freeze_field=True, targets=target
            )
            snapshots[f"{key}_{rnd}"] = copy.deepcopy(s)
    ref = Reference(w, args.sequence)
    renders = {k: ref.render(w, s, w.field) for k, s in snapshots.items()}
    shared, scores = ray_scores(ref.truth, renders)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "rays.npz", truth=ref.truth, common=shared, **renders)
    write_json(
        out / "summary.json",
        dict(
            sequence=args.sequence.name,
            rounds=counts,
            surface=scores,
            extra_check=extra.tolist(),
            fit=w.fit.tolist(),
            test=w.test.tolist(),
            steps=[36, 72, 108],
        ),
    )
    print(args.sequence.name, scores["mae"], counts, flush=True)
