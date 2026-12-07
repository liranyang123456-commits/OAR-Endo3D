"""Threshold sensitivity of the frozen DRENDS verification gate on fixed proposals."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import drends_metrology as metro
from drends_physical import EGO, H, OUT as PHYSICAL, RAFT, TEST, W
from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, geometry_targets, image, prepare_window, propose
from geometry import project, sample
from material_motion import estimate_track_motion
from refine import DLNRMatcher
from track_verification import pixel_roles

ROOT = Path("runs/drends_threshold_sweep")
# Tier t0 reproduces the frozen rule; t3 removes corroboration entirely.
TIERS = {
    "t0": dict(res=0.008, floor=-0.02, mean=0.012, views=2),
    "t1": dict(res=0.004, floor=-0.05, mean=0.006, views=2),
    "t2": dict(res=0.004, floor=-0.05, mean=0.006, views=1),
    "t3": dict(res=None, floor=None, mean=None, views=None),
}


def swept_gate(support, gains, evidence, checkable, tier):
    if tier["res"] is None:
        return np.where(checkable, np.clip(evidence / 0.10, 0, 1), 0)
    corroborated = ((np.sum(support & (gains > tier["res"]), axis=0) >= tier["views"])
                    & (gains.min(axis=0) >= tier["floor"]))
    return np.where(checkable & corroborated & (evidence >= tier["mean"]),
                    np.clip(evidence / 0.10, 0, 1), 0)


def gate_arrays(nodes, xy, delta, proposed, held_xy, fb, poses, fields, noise, model_depths, K):
    """The scoring loop of the frozen verifier, kept identical down to the gate inputs."""
    registration, scoring = pixel_roles(model_depths.shape[1:])
    reg = registration[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    test = scoring[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    support, improvement, directions = [], [], []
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
    gains = np.stack(improvement)
    evidence = np.sum(improvement, axis=0) / np.maximum(support.sum(0), 1)
    checkable = proposed & test & (support.sum(0) >= 2) & (parallax >= 0.8)
    return support, gains, evidence, checkable


def run(seq, matcher, annotations):
    dest = PHYSICAL / seq / "input"
    args = SimpleNamespace(start=0, window=26, stride=3, rounds=2, sequence=dest,
                           egolite_root=EGO, egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
                           raft_checkpoint=RAFT)
    (paths, train, checks, tests, rgb, K, depth, scale, masks, xy, nodes, tracks, cycles,
     _, anchor, _, poses, _, _) = prepare_window(args)
    field, noise = estimate_track_motion(nodes, tracks, cycles, depth, K, poses, anchor, scale)
    surf = Surface(rgb, depth, masks, K, poses, nodes, field, scale, 16000, reference_seed=True)
    fixed = dict(rgb=rgb, depths=depth, masks=masks, poses=poses, anchor=anchor,
                 steps=36, freeze_field=True)
    surf.fit(seed=14, **fixed)
    times = np.genfromtxt(Path(metro.ROOT) / seq / "timestamps.csv", delimiter=",", names=True)["left"]
    times = times - times[0]
    checkpose, checkfield = interpolate_motion(times[train], times[checks], poses, field)
    _, checknoise = interpolate_motion(times[train], times[checks], poses, noise)
    _, testfield = interpolate_motion(times[train], times[tests], poses, field)
    checkrgb = np.stack([image(paths[i], (H, W)) for i in checks]).astype("float32") / 255
    held, cycle = reference_tracks(np.concatenate([rgb[:1], checkrgb]), xy, RAFT)
    mid = len(train) // 2
    delta, proposed = propose(surf, nodes, K, poses[mid], field[mid], matcher)
    ix = np.arange(0, len(checks), 2)
    visibility = np.stack([surf.capture(checkpose[i], checkfield[i])[1] for i in ix])
    support, gains, evidence, checkable = gate_arrays(
        nodes, xy, delta, proposed, held[1:][ix], cycle[1:][ix], checkpose[ix],
        checkfield[ix], checknoise[ix], visibility, K)
    weights = {name: swept_gate(support, gains, evidence, checkable, tier)
               for name, tier in TIERS.items()}
    archived = json.loads((PHYSICAL / seq / "gate.json").read_text())
    assert int((weights["t0"] > 0).sum()) == archived["accepted"], "t0 must reproduce the frozen gate"
    folder = ROOT / seq
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    arms = dict(rgb=None, **weights)
    for name, w in arms.items():
        branch = copy.deepcopy(surf)
        targets = None if w is None else geometry_targets(branch, nodes, delta, w)
        branch.fit(seed=15, targets=targets, **fixed)
        records[name] = np.stack([branch.capture(np.eye(4), d)[1] for d in testfield])
        print(seq, name, "accepted", 0 if w is None else int((w > 0).sum()), flush=True)
    np.savez_compressed(folder / "predictions.npz", first_prior=depth[0], K=K, train=train,
                        check=checks[ix], test=tests, **records)
    counts = {name: dict(proposed=int(proposed.sum()), checkable=int(checkable.sum()),
                         accepted=int((w > 0).sum())) for name, w in weights.items()}
    (folder / "gate.json").write_text(json.dumps(counts, indent=2))
    return counts


def summarize(annotations):
    original_out, original_arms = metro.OUT, metro.ARMS
    metro.OUT, metro.ARMS = ROOT, ("static", "rgb", "t0", "t1", "t2", "t3")
    try:
        rows = {}
        for seq in sorted(p.name for p in ROOT.glob("Seq*")):
            result = metro.score(seq, annotations[seq])
            rows[seq] = dict(gate=json.loads((ROOT / seq / "gate.json").read_text()),
                             metrics=result["metrics"])
    finally:
        metro.OUT, metro.ARMS = original_out, original_arms
    (ROOT / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    for seq, r in rows.items():
        print(seq, r["gate"], flush=True)
        for arm, m in r["metrics"].items():
            print(f"  {arm:<8} MAE {m['mae_mm']:.3f} mm  cov {100*m['coverage']:.1f}%  "
                  f"2mm {100*m['correct2']:.1f}%  chord {m['chord_mae_mm'] if m['chord_mae_mm'] is None else round(m['chord_mae_mm'],3)}", flush=True)
    return rows


if __name__ == "__main__":
    cv2.setNumThreads(2)
    annotations = json.loads(Path("drends_landmarks.json").read_text())
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
    for seq in metro.SEQUENCES:
        if not (ROOT / seq / "predictions.npz").exists():
            run(seq, matcher, annotations)
    summarize(annotations)
