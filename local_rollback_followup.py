"""Complete the per-zone solo decomposition of the two development focus nodes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import neighborhood_check as direct
import trial_refit_study as trial
from checked_propagation_study import assigned
from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, image, normalize_poses, prepare_window, propose, read_depth, scene_arguments, verify_updates
from fixed_candidate_study import ARCHIVE, RAFT
from geometry import project
from material_motion import estimate_track_motion
from material_partition_study import partition
from oracle_propagation_study import DEV, load_base
from refine import DLNRMatcher

OUT = Path("runs/local_rollback")
FOCUS = {DEV: 428, "seq_00900382": 1106}


def extend(seq, base, fixed, ids, shift, owners, center_classes, arms, cameras, fields, units):
    """Fit the new solo arms and append them to the archived rays and metrics."""
    folder = OUT / seq
    metrics = json.loads((folder / "metrics.json").read_text())
    with np.load(folder / "rays.npz") as z:
        data = {k: z[k] for k in z.files}
    gt, zones = data["reference"], data["zones"]
    for arm, keep in arms.items():
        model = trial.fit_subset(base, fixed, ids, shift, keep)
        data[arm] = np.stack([model.capture(p, f)[1] * units for p, f in zip(cameras, fields)])
        err = np.abs(data[arm].astype(float) - gt)
        row = {"whole_mae": float(err[data["common"]].mean()),
               "coverage": float(((data[arm] > 0) & (gt > 0)).sum() / (gt > 0).sum())}
        for name, zone in (("interior", zones == 0), ("boundary", zones == 1), ("outside", zones == 2)):
            shared = data["common"] & zone
            row[name + "_n"] = int(shared.sum())
            row[name + "_mae"] = float(err[shared].mean()) if shared.any() else None
        metrics[arm] = row
        print(seq, arm, int(keep.sum()), flush=True)
    np.savez_compressed(folder / "rays.npz", **data)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


def case_346():
    base, fixed, pixels, xy, nodes, motion, labels, units, fields, cameras = load_base(DEV)
    with np.load(Path("runs/fixed_candidates") / DEV / "audit.npz") as a:
        real = np.flatnonzero(a["deployed_weight"] > 0)
        targets, _ = assigned(base, real, a["deployed_weight"], a["delta"],
                              (nodes, xy, pixels, labels, motion, fixed))
    ids, shift, owners = targets["region"]
    context = json.loads((OUT / DEV / "context.json").read_text())
    np.testing.assert_array_equal(owners, np.array(context["owners"]))
    center_classes = np.array(context["classes"])[np.array(context["ids"])]
    solo = owners == FOCUS[DEV]
    arms = {"interior_solo": solo & (center_classes != 1), "guard_solo": solo & (center_classes == 1)}
    extend(DEV, base, fixed, ids, shift, owners, center_classes, arms, cameras, fields, units)


def case_382(matcher):
    seq = "seq_00900382"
    folder = OUT / seq
    args = scene_arguments(argparse.ArgumentParser()).parse_args([
        str(ARCHIVE / seq), str(folder), "--egolite-root", str(ARCHIVE.parents[1]), "--egolite-checkpoint",
        str(ARCHIVE.parents[1] / "results/egolite/r_v2/best.pth"), "--raft-checkpoint", str(RAFT)])
    (paths, fit, checks, tests, rgb, K, depth, scale, masks, xy, nodes, tracks, cycles, _,
     anchors, _, camera, _, _) = prepare_window(args)
    motion, noise = estimate_track_motion(nodes, tracks, cycles, depth, K, camera, anchors, scale)
    blank = Surface(rgb, depth, masks, K, camera, nodes, motion, scale, args.points, reference_seed=True)
    uv, _ = project(blank.model.params["means"].detach().cpu().numpy(), K, camera[0])
    shape = depth.shape[1:]
    pixels = np.rint(uv).astype(int).clip([0, 0], [shape[1] - 1, shape[0] - 1])
    fixed = dict(rgb=rgb, depths=depth, masks=masks, poses=camera, anchor=anchors, steps=args.steps, freeze_field=True)
    initial = copy.deepcopy(blank)
    initial.fit(seed=14, **fixed)
    with torch.no_grad():
        for name, value in initial.model.params.items():
            blank.model.params[name].copy_(value)
    del initial
    first = checks[::2]
    check_rgb = np.stack([image(paths[i], shape) for i in checks]).astype(np.float32) / 255
    held, cycle = reference_tracks(np.concatenate((rgb[:1], check_rgb)), xy, RAFT)
    poses, fields = interpolate_motion(fit, first, camera, motion)
    _, sigma = interpolate_motion(fit, first, camera, noise)
    mid = len(fit) // 2
    delta, proposed = propose(blank, nodes, K, camera[mid], motion[mid], matcher)
    front = np.stack([blank.capture(p, f)[1] for p, f in zip(poses, fields)])
    weights, _ = verify_updates(nodes, xy, delta, proposed, held[1::2], cycle[1::2], poses, fields, sigma, front, K, agreement=True)
    selected = np.flatnonzero(weights > 0)
    labels = partition(depth[0], masks[0] & (depth[0] > 0), xy, motion, scale)
    fixed.update(anchor=np.zeros(len(nodes)), seed=15)
    targets, _ = assigned(blank, selected, weights, delta, (nodes, xy, pixels, labels, motion, fixed))
    ids, shift, owners = targets["region"]
    context = json.loads((folder / "context.json").read_text())
    if not np.array_equal(owners, np.array(context["owners"])):
        print("WARNING: ownership drift on rerun; new arms use the recomputed triple", flush=True)
    center_classes = np.array(context["classes"])[np.array(context["ids"])]
    solo = owners == FOCUS[seq]
    arms = {"interior_solo": solo & (center_classes != 1), "guard_solo": solo & (center_classes == 1)}
    # Finish every training-frame fit before opening reference depths or scoring cameras.
    ref0 = read_depth(args.sequence, [fit[0]], shape)[0]
    valid = (ref0 > 0) & (depth[0] > 0)
    units = float(np.median(ref0[valid] / depth[0][valid]))
    cameras = normalize_poses(np.loadtxt(args.sequence / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])[tests]
    cameras[:, :3, 3] /= units
    _, states = interpolate_motion(fit, tests, camera, motion)
    extend(seq, blank, fixed, ids, shift, owners, center_classes, arms, cameras, states, units)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    if "interior_solo" not in json.loads((OUT / DEV / "metrics.json").read_text()):
        case_346()
    case_382(DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10))
    print("sha256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
