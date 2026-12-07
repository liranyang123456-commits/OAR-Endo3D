"""Frozen DRENDS startup geometry experiment. Development and held-out organs are disjoint."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from drends_physical import calibration, ROOT, H, W, EGO, RAFT

OUT = Path("runs/metric_initial")
PROTOCOL = Path("metric_initial_protocol.json")
P = json.loads(PROTOCOL.read_text())
LANDMARKS = json.loads(Path("drends_landmarks.json").read_text())
ARMS = ("mono", "shaft", "stereo_scale", "stereo_shape")


def rectifier(side):
    p = calibration()
    return cv2.initUndistortRectifyMap(
        p[side + "_K"],
        p[side + "_D"],
        p[side + "_R"],
        p[side + "_P"],
        tuple(p["img_size"]),
        cv2.CV_32FC1,
    )


def prepare(seq):
    folder = OUT / seq / "input"
    (folder / "color").mkdir(exist_ok=True, parents=True)
    maps = rectifier("left")
    cap = cv2.VideoCapture(str(ROOT / seq / "left.mp4"))
    timestamps = np.genfromtxt(ROOT / seq / "timestamps.csv", names=True, delimiter=",")
    if len(timestamps) < 50 or not np.array_equal(
        timestamps["frame_id"], np.arange(len(timestamps))
    ):
        raise ValueError(seq)
    for t in range(50):
        ok, img = cap.read()
        if not ok:
            raise ValueError(t)
        rect = cv2.remap(img, *maps, cv2.INTER_LINEAR)
        if not cv2.imwrite(
            str(folder / "color" / f"{t:06}.png"),
            cv2.resize(rect, (W, H), interpolation=cv2.INTER_AREA),
        ):
            raise IOError(t)
    cap.release()
    K = calibration()["left_P"][:, :3]
    (folder / "intrinsics.json").write_text(
        json.dumps(
            dict(
                width=W,
                height=H,
                fx=K[0, 0] * W / 1920,
                fy=K[1, 1] * H / 1080,
                cx=K[0, 2] * W / 1920,
                cy=K[1, 2] * H / 1080,
            )
        )
    )


def stereo(seq, start):
    """Only the first synchronized pair in each window supplies right-camera information."""
    p = calibration()
    images = []
    for side in ("left", "right"):
        cap = cv2.VideoCapture(str(ROOT / seq / (side + ".mp4")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise ValueError((seq, side, start))
        rect = cv2.remap(img, *rectifier(side), cv2.INTER_LINEAR)
        images.append(
            cv2.resize(
                cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY),
                (960, 540),
                interpolation=cv2.INTER_AREA,
            )
        )

    def disparity(l, r, minimum):
        m = cv2.StereoSGBM_create(
            minDisparity=minimum,
            numDisparities=128,
            blockSize=5,
            P1=200,
            P2=800,
            uniquenessRatio=10,
            speckleWindowSize=60,
            speckleRange=2,
            disp12MaxDiff=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        return m.compute(l, r).astype(np.float32) / 16

    left, right = images
    disp = disparity(left, right, 0)
    back = disparity(right, left, -128)
    yy, xx = np.indices(disp.shape)
    xr = np.rint(xx - disp).astype(int)
    valid = (
        (xr >= 0)
        & (xr < disp.shape[1])
        & (disp > 0)
        & (back[yy, np.clip(xr, 0, 959)] > -129)
        & (abs(disp + back[yy, np.clip(xr, 0, 959)]) <= 1)
    )
    baseline = -p["right_P"][0, 3] / p["right_P"][0, 0] * 1000
    z = baseline * p["left_P"][0, 0] * 0.5 / np.maximum(disp, 0.001)
    valid &= (z >= 20) & (z <= 300)
    density = cv2.resize(valid.astype("float32"), (W, H), interpolation=cv2.INTER_AREA)
    smooth = cv2.resize(
        np.where(valid, z, 0), (W, H), interpolation=cv2.INTER_AREA
    ) / np.maximum(density, 1e-6)
    return np.where(density >= 0.65, smooth, 0)


def shaft_width(shape, K, annotation):
    """Apparent width perpendicular to the shaft in normalized image coordinates."""
    if annotation is None:
        return None
    pair = np.array(annotation["rim"], float)
    center = pair.mean(axis=0)
    focal = np.array([K[0, 0], K[1, 1]])
    sep = (pair[1] - pair[0]) / focal
    along = np.asarray(annotation["axis"]) / focal
    along /= np.linalg.norm(along)
    width = np.linalg.norm(sep - (sep @ along) * along)
    y, x = np.indices(shape.shape)
    direction = np.array(annotation["axis"], float)
    direction /= np.linalg.norm(direction)
    dx, dy = x - center[0], y - center[1]
    mask = (abs(dx * direction[0] + dy * direction[1]) <= 32) & (
        abs(dy * direction[0] - dx * direction[1]) <= 7
    )
    values = shape[mask & np.isfinite(shape) & (shape > 0)]
    if len(values) < 10 or np.percentile(values, 90) - np.percentile(
        values, 10
    ) > 0.20 * np.median(values):
        return None
    return float(width * np.median(values))


def window(seq, start):
    from dynamic_scene_study import prepare_window

    args = SimpleNamespace(
        start=start,
        window=26,
        stride=3,
        rounds=2,
        sequence=OUT / seq / "input",
        egolite_root=EGO,
        egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
        raft_checkpoint=RAFT,
    )
    return prepare_window(args)


def infer(seq, start):
    from dynamic_scene_study import Surface
    from dynamic_motion import interpolate_motion
    from material_motion import estimate_track_motion

    dest = OUT / seq / str(start)
    dest.mkdir(exist_ok=True, parents=True)
    (
        _,
        train,
        _,
        test,
        rgb,
        K,
        depth,
        scale,
        masks,
        _,
        nodes,
        tracks,
        cycles,
        _,
        anchors,
        _,
        poses,
        _,
        _,
    ) = window(seq, start)
    field, _ = estimate_track_motion(
        nodes, tracks, cycles, depth, K, poses, anchors, scale
    )
    times = np.genfromtxt(ROOT / seq / "timestamps.csv", names=True, delimiter=",")[
        "left"
    ]
    _, held = interpolate_motion(times[train], times[test], poses, field)
    zs = stereo(seq, start)
    valid = (zs > 0) & (depth[0] > 0) & masks[0]
    if valid.sum() < 256:
        raise ValueError("Insufficient initial stereo tissue")
    gauge = float(np.median(zs[valid] / depth[0][valid]))
    logratio = np.zeros_like(zs)
    logratio[valid] = np.clip(
        np.log(zs[valid] / (gauge * depth[0][valid])), -np.log(1.5), np.log(1.5)
    )
    # Smooth only supported tissue. Neutral median removes a residual global scale change.
    support = cv2.GaussianBlur(valid.astype("float32"), (5, 5), 1)
    corr = cv2.GaussianBlur(logratio, (5, 5), 1) / np.maximum(support, 1e-6)
    corr = np.where(valid, corr - np.median(corr[valid]), 0.0)

    def fitted(priors):
        surf = Surface(
            rgb,
            priors,
            masks,
            K,
            poses,
            nodes,
            field,
            scale,
            16000,
            reference_seed=True,
        )
        for seed in (14, 15):
            surf.fit(rgb, priors, masks, poses, anchors, 36, seed, freeze_field=True)
        return np.stack([surf.capture(np.eye(4), d)[1] for d in held])

    initial = depth.copy()
    initial[0] *= np.exp(corr)
    base = fitted(depth)
    local = fitted(initial)
    shaft = P["shaft"][seq][str(start)]
    np.savez_compressed(
        dest / "geometry.npz",
        mono=base,
        local=local,
        first=depth[0],
        corrected=initial[0],
        stereo=zs,
        stereo_mask=valid,
        stereo_scale=gauge,
        K=K,
        train=train,
        test=test,
    )
    widths = dict(
        prior=shaft_width(depth[0], K, shaft), stereo=shaft_width(zs, K, shaft)
    )
    (dest / "shaft.json").write_text(json.dumps(widths, allow_nan=False))


def freeze():
    from drends_mesh_reference import mesh_reference
    from drends_metrology import region

    rows = []
    for seq in P["development"]:
        for start in P["starts"]:
            folder = OUT / seq / str(start)
            with np.load(folder / "geometry.npz") as d:
                _, ref = mesh_reference(seq, [start])
                roi = region(
                    LANDMARKS[seq]["0"]["polygon"]
                    if start == 0
                    else P["development_roi24"][seq]
                )
                valid = roi & (ref[0] > 0) & (d["first"] > 0)
                if valid.sum() < 50:
                    raise ValueError("Insufficient development reference")
                rows.append(
                    dict(
                        sequence=seq,
                        start=start,
                        mono_scale=float(np.median(ref[0][valid] / d["first"][valid])),
                        shaft_mm=json.loads((folder / "shaft.json").read_text())[
                            "stereo"
                        ],
                    )
                )
    diameter = [r["shaft_mm"] for r in rows if r["shaft_mm"] is not None]
    if len(diameter) < 2:
        raise ValueError("Fewer than two independent startup diameter readings")
    body = dict(
        development=P["development"],
        heldout=P["holdout"],
        rows=rows,
        mono_scale=float(np.median([x["mono_scale"] for x in rows])),
        diameter_mm=float(np.median(diameter)),
        protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
    )
    frozen = OUT / "frozen.json"
    if frozen.exists() and json.loads(frozen.read_text()) != body:
        raise ValueError("Existing frozen calibration differs")
    frozen.write_text(json.dumps(body, indent=2))
    print(body, flush=True)


def score():
    from drends_mesh_reference import mesh_reference
    from drends_metrology import endpoint

    frozen = json.loads((OUT / "frozen.json").read_text())
    assert not set(frozen["development"]).intersection(P["holdout"])
    assert (
        hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == frozen["protocol_sha256"]
    )
    rows = []
    for seq in P["holdout"]:
        for start in P["starts"]:
            folder = OUT / seq / str(start)
            with np.load(folder / "geometry.npz") as d:
                K, ref = mesh_reference(seq, d["test"].tolist())
                np.testing.assert_allclose(K, d["K"], atol=1e-4)
                w = json.loads((folder / "shaft.json").read_text())["prior"]
                scales = dict(
                    mono=frozen["mono_scale"],
                    shaft=frozen["diameter_mm"] / w if w else None,
                    stereo_scale=float(d["stereo_scale"]),
                    stereo_shape=float(d["stereo_scale"]),
                )
                for i, t in enumerate(d["test"]):
                    points = (
                        LANDMARKS[seq][str(t)]["chord"]
                        if start == 0
                        else P["new_chords"][seq][str(t)]
                    )
                    maps = {
                        name: (d["local"] if name == "stereo_shape" else d["mono"])[i]
                        * s
                        for name, s in scales.items()
                        if s
                    }
                    maps["reference"] = ref[i]
                    native = {}
                    for name in ARMS:
                        if name not in maps:
                            native[name] = False
                            continue
                        support = (
                            (ref[i] > 0) & np.isfinite(maps[name]) & (maps[name] > 0)
                        )
                        native[name] = all(
                            endpoint(pt, ref[i], support, K) is not None
                            for pt in points
                        )
                    common = np.logical_and.reduce(
                        [(z > 0) & np.isfinite(z) for z in maps.values()]
                    )
                    lengths = {}
                    for name, z in maps.items():
                        a, b = [endpoint(xy, z, common, K) for xy in points]
                        lengths[name] = (
                            float(np.linalg.norm(a - b))
                            if a is not None and b is not None
                            else None
                        )
                    ok = len(maps) == 5 and all(v is not None for v in lengths.values())
                    rows.append(
                        dict(
                            sequence=seq,
                            start=start,
                            frame=int(t),
                            points=points,
                            measurable=ok,
                            native_measurable=native,
                            length_mm=lengths,
                            scales=scales,
                        )
                    )
    usable = [r for r in rows if r["measurable"]]
    if not usable:
        raise ValueError("No jointly measurable tissue spans")
    mae = {
        a: float(
            np.mean(
                [abs(r["length_mm"][a] - r["length_mm"]["reference"]) for r in usable]
            )
        )
        for a in ARMS
    }
    result = dict(
        rows=rows,
        mae_mm=mae,
        usable=len(usable),
        eligible=len(rows),
        scale_gain=mae["mono"] - mae["stereo_scale"],
        shape_gain=mae["stereo_scale"] - mae["stereo_shape"],
        shaft_gain=mae["mono"] - mae["shaft"],
        native_counts={a: sum(r["native_measurable"][a] for r in rows) for a in ARMS},
    )
    result["by_organ"] = {}
    result["by_window"] = {}
    for key, levels, dest in (
        ("sequence", P["holdout"], "by_organ"),
        ("start", P["starts"], "by_window"),
    ):
        for level in levels:
            subset = [r for r in usable if r[key] == level]
            result[dest][level] = dict(
                n=len(subset),
                mae_mm={
                    a: float(
                        np.mean(
                            [
                                abs(r["length_mm"][a] - r["length_mm"]["reference"])
                                for r in subset
                            ]
                        )
                    )
                    if subset
                    else None
                    for a in ARMS
                },
            )
    (OUT / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(mae, len(usable))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "infer", "freeze", "score"))
    parser.add_argument("--sequence", choices=P["development"] + P["holdout"])
    a = parser.parse_args()
    if a.mode == "freeze":
        freeze()
    elif a.mode == "score":
        score()
    else:
        for seq in [a.sequence] if a.sequence else P["development"] + P["holdout"]:
            if a.mode == "prepare":
                prepare(seq)
            else:
                if seq in P["holdout"] and not (OUT / "frozen.json").exists():
                    raise ValueError(
                        "Freeze development calibration before held-out runs"
                    )
                for start in P["starts"]:
                    print(seq, start, flush=True)
                    infer(seq, start)
