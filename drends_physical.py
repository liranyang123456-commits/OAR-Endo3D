"""Held-out geometry and metrology for the four medium-light DRENDS ex vivo sequences."""

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(".local/data/drends")
OUT = Path("runs/drends_physical")
SEQUENCES = (
    "Seq01_Colon_Med",
    "Seq04_Intestine_Med",
    "Seq07_Stomach_Med",
    "Seq10_Pancreas_Med",
)
TEST = (3, 11, 19)
H, W = 256, 320
EGO = Path("/mnt/d/ego_motiion_Camera")
RAFT = Path(
    "/root/.cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth"
)


def calibration():
    return {
        k: np.asarray(v)
        for k, v in json.loads((ROOT / "calibration.json").read_text()).items()
    }


def camera_frames(seq):
    p = calibration()
    size = tuple(map(int, p["img_size"]))
    mx, my = cv2.initUndistortRectifyMap(
        p["left_K"], p["left_D"], p["left_R"], p["left_P"], size, cv2.CV_32FC1
    )
    cap = cv2.VideoCapture(str(ROOT / seq / "left.mp4"))
    rows = np.genfromtxt(ROOT / seq / "timestamps.csv", delimiter=",", names=True)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count == len(rows) + 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, count - 2)
        ok1, last = cap.read()
        ok2, extra = cap.read()
        if not (ok1 and ok2 and np.array_equal(last, extra)):
            raise ValueError("Unmatched exposure at the end of the RGB stream")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    elif count != len(rows):
        raise ValueError("Unmatched exposure counts")
    if not np.all(np.diff(rows["left"]) > 0) or not np.array_equal(
        rows["frame_id"], np.arange(len(rows))
    ):
        raise ValueError("Frame counts or timestamps do not agree")
    dest = OUT / seq / "input"
    (dest / "color").mkdir(exist_ok=True, parents=True)
    K = p["left_P"][:, :3].copy()
    K[0] *= W / size[0]
    K[1] *= H / size[1]
    intr = dict(width=W, height=H, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
    (dest / "intrinsics.json").write_text(json.dumps(intr))
    for i in range(26):
        ok, im = cap.read()
        if not ok:
            raise ValueError(f"Unreadable frame {i}")
        small = cv2.resize(
            cv2.remap(im, mx, my, cv2.INTER_LINEAR),
            (W, H),
            interpolation=cv2.INTER_AREA,
        )
        if not cv2.imwrite(str(dest / "color" / f"{i:06d}.png"), small):
            raise OSError(dest)
    cap.release()


def project_reference(seq, frames=(0, *TEST)):
    """Project only measured ToF samples; keep nearest axial sample and reject depth edges."""
    import h5py

    p = calibration()
    comp = json.loads((ROOT / "fine_transform.json").read_text())[seq]
    rot = Rotation.from_euler("xyz", p["he_lap_R"], degrees=True).as_matrix()
    fix = Rotation.from_euler("xyz", comp["R"], degrees=True).as_matrix()
    K = p["left_P"][:, :3].copy()
    K[0] *= W / 1920
    K[1] *= H / 1080
    ws = cv2.imread(str(ROOT / "workspace_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    maps = []
    with h5py.File(ROOT / seq / "point_clouds.hdf5") as f:
        for i in frames:
            # The authors' v1 decoder divides raw xyz by 1000 before applying translations in metres.
            xyz = f["xyz"][i].astype(np.float64) / 1000
            pts = xyz[np.all(np.isfinite(xyz) & (np.abs(xyz) < 2), axis=-1)]
            use_ws = ws[np.all(np.isfinite(xyz) & (np.abs(xyz) < 2), axis=-1)]
            pts = (pts @ rot.T + p["he_lap_T"]) @ fix - np.asarray(comp["T"])
            valid = (pts[:, 2] > 0.01) & (pts[:, 2] < 0.3)
            pts = pts[valid]
            use_ws = use_ws[valid]
            uv = np.rint((pts @ K.T)[:, :2] / pts[:, 2, None]).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            index = uv[ok, 1] * W + uv[ok, 0]
            depth = pts[ok, 2] * 1000
            z = np.full(H * W, np.inf)
            np.minimum.at(z, index, depth)
            zw = np.full(H * W, np.inf)
            np.minimum.at(zw, index[use_ws[ok]], depth[use_ws[ok]])
            # Workspace points behind a closer point must not enter the evaluation.
            keep = np.isfinite(z) & (zw == z)
            z = np.where(keep, z, 0).astype("float32").reshape(H, W)
            kernel = np.ones((5, 5), np.uint8)
            measured = z > 0
            neighbors = cv2.filter2D(
                measured.astype("uint8"), -1, kernel, borderType=cv2.BORDER_CONSTANT
            )
            nearest = cv2.erode(np.where(measured, z, np.float32(1e6)), kernel)
            continuous = cv2.dilate(z, kernel) - nearest < 5
            maps.append(np.where(measured & (neighbors >= 3) & continuous, z, 0))
    return K, np.stack(maps)


def fit(seq, external=False, example=False):
    from dynamic_scene_study import (
        Surface,
        geometry_targets,
        image,
        prepare_window,
        propose,
        verify_updates,
    )
    from dynamic_motion import interpolate_motion, reference_tracks
    from material_motion import estimate_track_motion
    from refine import DLNRMatcher

    dest = OUT / seq
    args = SimpleNamespace(
        start=0,
        window=26,
        stride=3,
        rounds=2,
        sequence=dest / "input",
        egolite_root=EGO,
        egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
        raft_checkpoint=RAFT,
    )
    (
        paths,
        train,
        checks,
        tests,
        rgb,
        K,
        depth,
        scale,
        masks,
        xy,
        nodes,
        tracks,
        cycles,
        _,
        anchor,
        _,
        poses,
        _,
        _,
    ) = prepare_window(args)
    np.testing.assert_array_equal(tests, TEST)
    if external:
        from endo4_comparison import fit_and_render
        from tempfile import TemporaryDirectory

        times = np.genfromtxt(ROOT / seq / "timestamps.csv", delimiter=",", names=True)[
            "left"
        ]
        clip = dict(
            test=tests.tolist(), sequence=seq, protocol={"points": 16000}, scale_mm=1.0
        )
        options = SimpleNamespace(upstream=Path(".local/Endo-4DGS"), coarse=9, fine=63)
        with TemporaryDirectory(dir=dest) as tmp:
            work = Path(tmp)
            np.savez(
                work / "train.npz",
                fit=train,
                rgb=rgb,
                mask=masks,
                K=K,
                camera=poses,
                depth=depth,
                scale=scale,
            )
            fit_and_render(
                options,
                clip,
                work,
                checkpoints=(72,),
                times=times,
                evaluation_poses=np.repeat(np.eye(4)[None], len(times), axis=0),
                on_checkpoint=lambda step, z: np.savez_compressed(
                    dest / "endo4.npz", depth=z, test=tests
                ),
            )
        return
    field, noise = estimate_track_motion(
        nodes, tracks, cycles, depth, K, poses, anchor, scale
    )
    surf = Surface(
        rgb, depth, masks, K, poses, nodes, field, scale, 16000, reference_seed=True
    )
    fixed = dict(
        rgb=rgb,
        depths=depth,
        masks=masks,
        poses=poses,
        anchor=anchor,
        steps=36,
        freeze_field=True,
    )
    surf.fit(seed=14, **fixed)
    # The 50 recorded states are irregularly spaced. Interpolate by actual exposure time.
    times = np.genfromtxt(ROOT / seq / "timestamps.csv", delimiter=",", names=True)[
        "left"
    ]
    times = times - times[0]
    checkpose, checkfield = interpolate_motion(
        times[train], times[checks], poses, field
    )
    _, checknoise = interpolate_motion(times[train], times[checks], poses, noise)
    _, testfield = interpolate_motion(times[train], times[tests], poses, field)
    checkrgb = (
        np.stack([image(paths[i], (H, W)) for i in checks]).astype("float32") / 255
    )
    held, cycle = reference_tracks(np.concatenate([rgb[:1], checkrgb]), xy, RAFT)
    matcher = DLNRMatcher(
        Path(".local/vendor/gs2mesh"),
        Path(".local/checkpoints/DLNR_Middlebury.pth"),
        10,
    )
    mid = len(train) // 2
    delta, cand = propose(surf, nodes, K, poses[mid], field[mid], matcher)
    ix = np.arange(0, len(checks), 2)
    visibility = np.stack([surf.capture(checkpose[i], checkfield[i])[1] for i in ix])
    weights, audit = verify_updates(
        nodes,
        xy,
        delta,
        cand,
        held[1:][ix],
        cycle[1:][ix],
        checkpose[ix],
        checkfield[ix],
        checknoise[ix],
        visibility,
        K,
        agreement=True,
    )
    if example:
        from geometry import project
        if not np.any(weights>0):
            raise ValueError("No accepted candidate in the illustrated sequence")
        node=int(np.argmax(weights))
        views=[]
        for j in ix:
            base=nodes[node:node+1]+checkfield[j,node:node+1]
            old=project(base,K,checkpose[j])[0][0]
            new=project(base+delta[node:node+1],K,checkpose[j])[0][0]
            obs=held[1+j,node]
            views.append(dict(frame=int(checks[j]),old=old.tolist(),new=new.tolist(),observed=obs.tolist()))
        (dest/"check_example.json").write_text(json.dumps(dict(node=node,weight=float(weights[node]),
           first_xy=xy[node].tolist(),views=views,audit=audit),indent=2,allow_nan=False))
        return
    records = {}
    for name, w in (
        ("rgb", None),
        ("unchecked", cand.astype(float)),
        ("verified", weights),
    ):
        branch = copy.deepcopy(surf)
        targets = None if w is None else geometry_targets(branch, nodes, delta, w)
        branch.fit(seed=15, targets=targets, **fixed)
        records[name] = np.stack([branch.capture(np.eye(4), d)[1] for d in testfield])
    np.savez_compressed(
        dest / "predictions.npz",
        first_prior=depth[0],
        K=K,
        train=train,
        check=checks[ix],
        test=tests,
        **records,
    )
    (dest / "gate.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fit", "external","example"))
    parser.add_argument("--sequence", choices=SEQUENCES)
    args = parser.parse_args()
    for seq in [args.sequence] if args.sequence else SEQUENCES:
        print(args.mode, seq, flush=True)
        if args.mode == "external" and (OUT / seq / "endo4.npz").exists():
            with np.load(OUT / seq / "endo4.npz") as saved:
                np.testing.assert_array_equal(saved["test"], TEST)
                if saved["depth"].shape != (len(TEST), H, W):
                    raise ValueError("Invalid external readout")
            continue
        if args.mode == "prepare":
            camera_frames(seq)
        else:
            fit(seq, external=args.mode == "external",example=args.mode=="example")
