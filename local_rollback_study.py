"""Zone-gated local rollback instead of whole-point veto on conflicting boundary votes."""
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
from dynamic_scene_study import Surface, gpu, image, normalize_poses, prepare_window, propose, read_depth, scene_arguments, verify_updates
from fixed_candidate_study import ARCHIVE, RAFT
from geometry import project
from independent_boundary_study import zone_map
from material_motion import estimate_track_motion
from material_partition_study import partition
from oracle_propagation_study import DEV, load_base
from refine import DLNRMatcher

OUT = Path("runs/local_rollback")
MESH = Path("/mnt/e/World_Agent_Enoscopy/datasets/C3VD/cecum_t1_a/cecum_t1_a/coverage_mesh.obj")
FOCUS = {DEV: 428, "seq_00900382": 1106}
# Frozen before any transfer scoring: each zone keeps its shift only on its own vote.
RULE = dict(vote_arms=("direct", "trial"), interior_keep="inside_pass keeps class-0 and class-2 shifts",
            guard_keep="edge_pass keeps class-1 shifts", neither="whole-point veto",
            final_steps=36, seed=15, endpoint="Clipwise final MAE difference from zero update on common "
            "guard-zone rays of the original gate's neighborhoods; whole surface secondary.",
            coverage="Valid and within 2 mm divided by all reference rays in each baseline zone.",
            evaluation="Simulator camera and first-frame tissue scale for evaluation only.")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zone_keep(rows, owners, center_classes, method):
    """Keep a center's shift where that center's own zone votes pass."""
    keep = np.zeros(len(owners), bool)
    for row in rows:
        votes = row[method]
        own = owners == row["node"]
        if votes["inside_pass"]:
            keep |= own & (center_classes != 1)
        if votes["edge_pass"]:
            keep |= own & (center_classes == 1)
    return keep


def development_arms(rows, choices, owners, center_classes, focus):
    solo = owners == focus
    gated = {m: zone_keep(rows, owners, center_classes, m) for m in RULE["vote_arms"]}
    return {"zero": np.zeros(len(owners), bool), "original": np.ones(len(owners), bool),
            "direct": np.isin(owners, choices["direct"]), "trial": np.isin(owners, choices["trial"]),
            "rollback": gated["trial"], "rollback_direct": gated["direct"],
            "solo": solo, "omit": ~solo, "rollback_solo": solo & gated["trial"]}


def transfer_arms(rows, choices, owners, center_classes):
    gated = {m: zone_keep(rows, owners, center_classes, m) for m in RULE["vote_arms"]}
    return {"zero": np.zeros(len(owners), bool), "original": np.ones(len(owners), bool),
            "direct": np.isin(owners, choices["direct"]), "trial": np.isin(owners, choices["trial"]),
            "rollback": gated["trial"], "rollback_direct": gated["direct"]}


def score_arms(base, fixed, ids, shift, arms, cameras, fields, units, gt, zones, folder):
    """Fit every arm at the shared budget and score depth on common rays."""
    images, cache = {}, {}
    for arm, keep in arms.items():
        key = keep.tobytes()
        if key not in cache:
            model = trial.fit_subset(base, fixed, ids, shift, keep)
            cache[key] = np.stack([model.capture(p, f)[1] * units for p, f in zip(cameras, fields)])
        images[arm] = cache[key]
        print(folder.name, arm, int(keep.sum()), flush=True)
    common = (gt > 0) & np.logical_and.reduce([np.isfinite(v) & (v > 0) for v in images.values()])
    assert common.any()
    metrics = {}
    for arm, z in images.items():
        err = np.abs(z.astype(float) - gt)
        row = {"whole_mae": float(err[common].mean()), "coverage": float(((z > 0) & (gt > 0)).sum() / (gt > 0).sum())}
        for name, zone in (("interior", zones == 0), ("boundary", zones == 1), ("outside", zones == 2)):
            shared = common & zone
            row[name + "_n"] = int(shared.sum())
            row[name + "_mae"] = float(err[shared].mean()) if shared.any() else None
        metrics[arm] = row
    np.savez_compressed(folder / "rays.npz", reference=gt, common=common, zones=zones, units=units, **images)
    dump(folder / "metrics.json", metrics)
    return metrics


def case_development_346():
    folder = OUT / DEV
    folder.mkdir(parents=True, exist_ok=True)
    base, fixed, pixels, xy, nodes, motion, labels, units, fields, cameras = load_base(DEV)
    with np.load(Path("runs/fixed_candidates") / DEV / "audit.npz") as a:
        real = np.flatnonzero(a["deployed_weight"] > 0)
        targets, classes = assigned(base, real, a["deployed_weight"], a["delta"],
                                    (nodes, xy, pixels, labels, motion, fixed))
    ids, shift, owners = targets["region"]
    with np.load(Path("runs/checked_propagation") / DEV / "targets.npz") as t:
        np.testing.assert_array_equal(ids, t["checked_region_centers"])
        np.testing.assert_allclose(shift, t["checked_region_shift"], atol=1e-7)
        np.testing.assert_array_equal(owners, t["checked_region_owners"])
    report = json.loads((Path("runs/trial_refit") / DEV / "decisions.json").read_text())
    rows, choices = report["rows"], report["choices"]
    np.testing.assert_array_equal(sorted({r["node"] for r in rows}), sorted(real.tolist()))
    shape = labels.shape
    gt = read_depth(ARCHIVE / DEV, json.loads((Path("runs/persistent_material_study") / DEV / "summary.json").read_text())["test"], shape)
    zones = zone_map(base, classes, cameras, fields)
    arms = development_arms(rows, choices, owners, classes[ids], FOCUS[DEV])
    metrics = score_arms(base, fixed, ids, shift, arms, cameras, fields, units, gt, zones, folder)
    dump(folder / "context.json", dict(focus=FOCUS[DEV], ids=ids.tolist(), owners=owners.tolist(),
                                       classes=classes.tolist(),
                                       keep={k: v.tolist() for k, v in (("trial", arms["rollback"]), ("direct", arms["rollback_direct"]))}))
    return metrics


def case_382(matcher):
    """Rebuild the frozen 382 pipeline, then add the rollback arms."""
    seq = "seq_00900382"
    folder = OUT / seq
    folder.mkdir(parents=True, exist_ok=True)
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
    dump(folder / "summary.json", dict(fit=fit.tolist(), checks=[first.tolist(), checks[1::2].tolist()], test=tests.tolist()))
    check_rgb = np.stack([image(paths[i], shape) for i in checks]).astype(np.float32) / 255
    held, cycle = reference_tracks(np.concatenate((rgb[:1], check_rgb)), xy, RAFT)
    poses, fields = interpolate_motion(fit, first, camera, motion)
    _, sigma = interpolate_motion(fit, first, camera, noise)
    mid = len(fit) // 2
    delta, proposed = propose(blank, nodes, K, camera[mid], motion[mid], matcher)
    front = np.stack([blank.capture(p, f)[1] for p, f in zip(poses, fields)])
    diag = {}
    weights, counts = verify_updates(nodes, xy, delta, proposed, held[1::2], cycle[1::2], poses, fields, sigma, front, K,
                                     agreement=True, diagnostics=diag)
    selected = np.flatnonzero(weights > 0)
    print(seq, counts, flush=True)
    labels = partition(depth[0], masks[0] & (depth[0] > 0), xy, motion, scale)
    fixed.update(anchor=np.zeros(len(nodes)), seed=RULE["seed"])
    targets, classes = assigned(blank, selected, weights, delta, (nodes, xy, pixels, labels, motion, fixed))
    ids, shift, owners = targets["region"]
    with patch.object(direct, "STUDY", OUT), patch.object(trial, "STUDY", OUT), patch.object(trial, "DIRECT", OUT):
        prior = direct.evidence(blank, fixed, xy, nodes, motion, labels, seq, selected, ids, shift, owners)
        dump(folder / "decisions.json", prior)
        rows = trial.score_candidates(seq, blank, fixed, nodes, xy, motion, labels, selected, ids, shift, owners)
    choices = {k: [r["node"] for r in rows if r[k]["accepted"]] for k in RULE["vote_arms"]}
    choices["zero"] = []
    choices["original"] = selected.tolist()
    dump(folder / "screen.json", dict(first_gate=counts, choices=choices, rows=rows))
    np.savez_compressed(folder / "proposals.npz", xy=xy, proposed=proposed, weights=weights, shift=delta, **diag)
    archived = json.loads((Path("runs/independent_boundary") / seq / "screen.json").read_text())
    if choices != {k: archived["choices"][k] for k in choices}:
        # GPU rasterization can drift below vote thresholds; this rerun stays self-consistent.
        print("WARNING: recomputed choices drift from the archived transfer run", flush=True)
    # Finish every training-frame fit before opening reference depths or scoring cameras.
    ref0 = read_depth(args.sequence, [fit[0]], shape)[0]
    valid = (ref0 > 0) & (depth[0] > 0)
    units = float(np.median(ref0[valid] / depth[0][valid]))
    cameras = normalize_poses(np.loadtxt(args.sequence / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])[tests]
    cameras[:, :3, 3] /= units
    _, states = interpolate_motion(fit, tests, camera, motion)
    gt = read_depth(args.sequence, tests, shape)
    zones = zone_map(blank, classes, cameras, states)
    arms = development_arms(rows, choices, owners, classes[ids], FOCUS[seq])
    metrics = score_arms(blank, fixed, ids, shift, arms, cameras, states, units, gt, zones, folder)
    dump(folder / "context.json", dict(focus=FOCUS[seq], ids=ids.tolist(), owners=owners.tolist(),
                                       classes=classes.tolist(),
                                       keep={k: v.tolist() for k, v in (("trial", arms["rollback"]), ("direct", arms["rollback_direct"]))}))
    return metrics


def protocol():
    previous = [p.stem for p in sorted(Path("runs/persistent_material_labels").glob("seq_*.npz"))]
    desc = {"seq_00900226", "seq_00900268", "seq_00900382", "seq_00900510", "seq_00900593"}
    meta = {p.parent.name: json.loads(p.read_text()) for p in sorted(ARCHIVE.glob("seq_*/meta.json"))}
    assert len(previous) == 14
    cohort = [k for k, m in meta.items() if m.get("organ") == "cecum_t1_a" and k not in previous]
    traces = {}
    for k in previous + sorted(desc) + cohort:
        poses = np.loadtxt(ARCHIVE / k / "pose_c2w.txt").reshape(-1, 4, 4)[:26]
        rel = normalize_poses(poses, 0)
        traces[k] = hashlib.sha256(np.rint(rel * 1e6).astype("<i8").tobytes()).hexdigest()
    # A trajectory rendered on another mold still counts as previously used.
    used = {traces[k] for k in previous + sorted(desc)}
    cohort = [k for k in cohort if traces[k] not in used]
    assert len(cohort) == 6 and not set(cohort) & desc
    assert len({traces[k] for k in cohort}) == len(cohort)
    assert not ({traces[k] for k in cohort} & used)
    return dict(cohort=cohort, mesh=str(MESH), mesh_sha256=digest(MESH), rule=RULE,
                previous_windows=previous, desc_mold_cohort=sorted(desc), trajectory_sha256=traces,
                arms="zero, original gate, direct veto, trial veto, zone-gated rollback on both vote sets; 36-step final fits",
                source_sha256={p: digest(p) for p in
                               ["local_rollback_study.py", "checked_propagation_study.py", "trial_refit_study.py",
                                "neighborhood_check.py", "dynamic_scene_study.py", "material_motion.py",
                                "material_partition_study.py", "oracle_propagation_study.py",
                                "independent_boundary_study.py"]})


def case_transfer(seq, matcher, spec):
    folder = OUT / seq
    folder.mkdir(parents=True, exist_ok=True)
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
    dump(folder / "summary.json", dict(fit=fit.tolist(), checks=[first.tolist(), checks[1::2].tolist()], test=tests.tolist()))
    check_rgb = np.stack([image(paths[i], shape) for i in checks]).astype(np.float32) / 255
    held, cycle = reference_tracks(np.concatenate((rgb[:1], check_rgb)), xy, RAFT)
    poses, fields = interpolate_motion(fit, first, camera, motion)
    _, sigma = interpolate_motion(fit, first, camera, noise)
    mid = len(fit) // 2
    delta, proposed = propose(blank, nodes, K, camera[mid], motion[mid], matcher)
    front = np.stack([blank.capture(p, f)[1] for p, f in zip(poses, fields)])
    diag = {}
    weights, counts = verify_updates(nodes, xy, delta, proposed, held[1::2], cycle[1::2], poses, fields, sigma, front, K,
                                     agreement=True, diagnostics=diag)
    selected = np.flatnonzero(weights > 0)
    print(seq, counts, flush=True)
    labels = partition(depth[0], masks[0] & (depth[0] > 0), xy, motion, scale)
    fixed.update(anchor=np.zeros(len(nodes)), seed=RULE["seed"])
    targets, classes = assigned(blank, selected, weights, delta, (nodes, xy, pixels, labels, motion, fixed))
    ids, shift, owners = targets["region"]
    rows = []
    choices = dict(direct=[], trial=[], zero=[], original=selected.tolist())
    if len(selected):
        with patch.object(direct, "STUDY", OUT), patch.object(trial, "STUDY", OUT), patch.object(trial, "DIRECT", OUT):
            prior = direct.evidence(blank, fixed, xy, nodes, motion, labels, seq, selected, ids, shift, owners)
            dump(folder / "decisions.json", prior)
            rows = trial.score_candidates(seq, blank, fixed, nodes, xy, motion, labels, selected, ids, shift, owners)
        choices = {k: [r["node"] for r in rows if r[k]["accepted"]] for k in RULE["vote_arms"]}
        choices["zero"] = []
        choices["original"] = selected.tolist()
    dump(folder / "screen.json", dict(first_gate=counts, choices=choices, rows=rows))
    # Finish every training-frame fit before opening reference depths or scoring cameras.
    ref0 = read_depth(args.sequence, [fit[0]], shape)[0]
    valid = (ref0 > 0) & (depth[0] > 0)
    if valid.sum() < 100:
        raise ValueError("Insufficient scale reference")
    units = float(np.median(ref0[valid] / depth[0][valid]))
    cameras = normalize_poses(np.loadtxt(args.sequence / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])[tests]
    cameras[:, :3, 3] /= units
    _, states = interpolate_motion(fit, tests, camera, motion)
    gt = read_depth(args.sequence, tests, shape)
    zones = zone_map(blank, classes, cameras, states)
    arms = transfer_arms(rows if len(selected) else [], choices, owners, classes[ids])
    metrics = score_arms(blank, fixed, ids, shift, arms, cameras, states, units, gt, zones, folder)
    dump(folder / "context.json", dict(ids=ids.tolist(), owners=owners.tolist(), classes=classes.tolist(),
                                       keep={k: v.tolist() for k, v in (("trial", arms["rollback"]), ("direct", arms["rollback_direct"]))}))
    print(seq, "complete", len(selected), len(choices["direct"]), len(choices["trial"]),
          int(metrics["zero"]["boundary_n"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["development", "transfer"])
    phase = parser.parse_args().phase
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    if phase == "development":
        case_development_346()
        case_382(DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10))
    else:
        lock = OUT / "protocol.json"
        spec = protocol()
        if lock.exists():
            assert spec == json.loads(lock.read_text())
        else:
            dump(lock, spec)  # Frozen before any cohort scoring begins.
        matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
        for clip in spec["cohort"]:
            if not (OUT / clip / "metrics.json").exists():
                case_transfer(clip, matcher, spec)
