"""Independent ToF metrology on recorded DRENDS deformations and a printed target."""

import json
from pathlib import Path

import cv2
import numpy as np
from drends_physical import (
    ROOT,
    OUT,
    W,
    H,
    TEST,
    SEQUENCES,
    calibration,
    project_reference,
)

ARMS = ("static", "rgb", "unchecked", "verified")
ANNOT = Path("drends_landmarks.json")


def region(points):
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.asarray(points, np.int32)], 1)
    return mask.astype(bool)


def endpoint(uv, z, valid, K):
    x, y = np.rint(uv).astype(int)
    yy, xx = np.ogrid[:H, :W]
    nearby = valid & ((xx - x) ** 2 + (yy - y) ** 2 <= 4**2)
    if nearby.sum() < 3:
        return None
    return np.linalg.solve(K, [*uv, 1.0]) * np.median(z[nearby])


def board(reference=project_reference):
    """Check first recorded board image only; the pattern CSV has extraneous rows."""
    seq = "Seq_Pattern"
    K, refs = reference(seq, [0])
    p = calibration()
    cap = cv2.VideoCapture(str(ROOT / seq / "left.mp4"))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Unreadable calibration target")
    size = tuple(map(int, p["img_size"]))
    mx, my = cv2.initUndistortRectifyMap(
        p["left_K"], p["left_D"], p["left_R"], p["left_P"], size, cv2.CV_32FC1
    )
    rect = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
    ok, corners = cv2.findChessboardCornersSB(
        cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY), (4, 3)
    )
    if not ok:
        raise ValueError("Expected 4 by 3 internal target corners")
    uv = (corners.reshape(3, 4, 2) + 0.5) * [W / size[0], H / size[1]] - 0.5
    nodes = {
        (y, x): endpoint(uv[y, x], refs[0], refs[0] > 0, K)
        for y in range(3)
        for x in range(4)
    }
    lengths = []
    for (y, x), pt in nodes.items():
        for nxt in ((y, x + 1), (y + 1, x)):
            if pt is not None and nodes.get(nxt) is not None:
                lengths.append(float(np.linalg.norm(pt - nodes[nxt])))
    hull = cv2.convexHull(uv.reshape(-1, 2).astype(np.float32)).reshape(-1, 2)
    y, x = np.where(region(hull) & (refs[0] > 0))
    rays = np.linalg.solve(K, np.stack([x, y, np.ones_like(x)]))
    xyz = (rays * refs[0, y, x]).T
    # A plane gives a separate board-only check where black squares absorb the ToF signal.
    # Even tiles fit the plane, odd tiles estimate its residual.
    train = (x // 12 + y // 12) % 2 == 0
    selected = train.copy()
    for _ in range(5):
        center = xyz[selected].mean(axis=0)
        normal = np.linalg.svd(xyz[selected] - center, full_matrices=False)[2][-1]
        dist = np.abs((xyz - center) @ normal)
        selected = train & (dist <= max(1.0, 3 * np.median(dist[train])))
    vec = np.linalg.solve(K, np.c_[uv.reshape(-1, 2), np.ones(12)].T).T
    corners3d = (vec * ((center @ normal) / (vec @ normal))[:, None]).reshape(3, 4, 3)
    spans = np.r_[
        np.linalg.norm(np.diff(corners3d, axis=1), axis=-1).ravel(),
        np.linalg.norm(np.diff(corners3d, axis=0), axis=-1).ravel(),
    ]
    return dict(
        frame=0,
        direct_measurable=len(lengths),
        possible=17,
        nominal_mm=15,
        direct_lengths_mm=lengths,
        plane_lengths_mm=spans.tolist(),
        plane_mae_mm=float(np.abs(spans - 15).mean()),
        fit_samples=int(selected.sum()),
        check_samples=int((~train).sum()),
        check_plane_median_mm=float(np.median(dist[~train])),
    )


def score(seq, annotations, reference=None, include_external=False):
    folder = OUT / seq
    K, refs = project_reference(seq)
    with np.load(folder / "predictions.npz") as pred:
        np.testing.assert_allclose(pred["K"], K, atol=1e-4)
        np.testing.assert_array_equal(pred["test"], TEST)
        prior = pred["first_prior"]
        cal = (
            region(annotations["0"]["polygon"])
            & (refs[0] > 0)
            & (prior > 0)
            & np.isfinite(prior)
        )
        if not cal.any():
            raise ValueError("No calibration rays")
        gauge = float(np.median(refs[0][cal] / prior[cal]))
        predictions = {name: pred[name] * gauge for name in ARMS if name != "static"}
        predictions["static"] = np.broadcast_to(prior * gauge, pred["rgb"].shape)
        if include_external:
            with np.load(folder / "endo4.npz") as ext:
                np.testing.assert_array_equal(ext["test"], TEST)
                predictions["endo4"] = ext["depth"] * gauge
    if reference is not None:
        mesh_K, refs = reference(seq, (0, *TEST))
        np.testing.assert_allclose(mesh_K, K)
    stamps = np.genfromtxt(ROOT / seq / "timestamps.csv", delimiter=",", names=True)
    frames = []
    for i, t in enumerate(TEST):
        ann = annotations[str(t)]
        roi = region(ann["polygon"])
        ref = refs[i + 1]
        valid = roi & (ref > 0)
        depths = {name: maps[i] for name, maps in predictions.items()}
        masks = {name: valid & np.isfinite(z) & (z > 0) for name, z in depths.items()}
        common = np.logical_and.reduce(list(masks.values()))
        if not common.any():
            raise ValueError(f"Missing shared rays in {seq}, frame {t}")
        row = dict(
            frame=t,
            skew_ms=float(abs(stamps["helios"][t] - stamps["left"][t]) * 1000),
            region=int(roi.sum()),
            labeled=int(valid.sum()),
            common=int(common.sum()),
            arms={},
        )
        for name, z in depths.items():
            err = np.abs(z - ref)
            signed = (z - ref)[common].astype(float)
            offset = float(np.median(signed))
            row["arms"][name] = dict(
                abs_sum_mm=float(err[common].astype(float).sum()),
                covered=int(masks[name].sum()),
                signed_median_mm=offset,
                residual_abs_sum_mm=float(np.abs(signed - offset).sum()),
                within2=int((masks[name] & (err <= 2)).sum()),
                within4=int((masks[name] & (err <= 4)).sum()),
            )
        lengths = {}
        points = ann["chord"]
        if not all(roi[y, x] for x, y in points):
            raise ValueError("Endpoint outside the annotated tissue region")
        for name, z in dict(reference=ref, **depths).items():
            a, b = [endpoint(pt, z, common, K) for pt in points]
            lengths[name] = (
                float(np.linalg.norm(a - b))
                if a is not None and b is not None
                else None
            )
        row["length_mm"] = lengths
        frames.append(row)
    metrics = {}
    labeled = sum(f["labeled"] for f in frames)
    shared = sum(f["common"] for f in frames)
    for arm in predictions:
        a = [r["arms"][arm] for r in frames]
        errs = [
            abs(r["length_mm"][arm] - r["length_mm"]["reference"])
            for r in frames
            if r["length_mm"][arm] is not None
        ]
        metrics[arm] = dict(
            mae_mm=sum(v["abs_sum_mm"] for v in a) / shared,
            oracle_offset_mae_mm=sum(v["residual_abs_sum_mm"] for v in a) / shared,
            coverage=sum(v["covered"] for v in a) / labeled,
            correct2=sum(v["within2"] for v in a) / labeled,
            correct4=sum(v["within4"] for v in a) / labeled,
            chord_mae_mm=float(np.mean(errs)) if errs else None,
            chords=len(errs),
        )
    return dict(
        sequence=seq,
        mm_per_model_unit=gauge,
        calibration_rays=int(cal.sum()),
        frames=frames,
        metrics=metrics,
        gate=json.loads((folder / "gate.json").read_text()),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    annotations = json.loads(ANNOT.read_text())
    out = dict(
        board=board(),
        clips=[
            score(s, annotations[s], include_external=args.external) for s in SEQUENCES
        ],
    )
    filename = "external_scores.json" if args.external else "scores.json"
    (OUT / filename).write_text(json.dumps(out, indent=2, allow_nan=False))
