"""B4: Cross-frame consistent startup stereo metric + low-DOF robust planar-tilt calibration on DRENDS."""
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from scipy.optimize import least_squares

import metric_initial as mi
from drends_mesh_reference import mesh_reference
from drends_metrology import endpoint
from drends_physical import H, ROOT, W
from dynamic_motion import interpolate_motion, xyz_from_pixels
from dynamic_scene_study import Surface
from material_motion import estimate_track_motion

OUT = Path("runs/phase_b/b4_metric_init")


def fit_robust_planar_logratio(zs, z_mono, valid, *, ridge=25.0, max_abs_tilt=0.22):
    """
    Fit a global scale + strongly regularized Huber planar log-depth tilt field:
        log(zs / z_mono) ~ c0 + c1 * u_n + c2 * v_n
    Eliminates SGBM speckle overfitting and boundary cliffs on low-texture organs (e.g. pancreas).
    """
    h, w = zs.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    u_n = (xx - 0.5 * w) / (0.5 * w)
    v_n = (yy - 0.5 * h) / (0.5 * h)

    gauge = float(np.median(zs[valid] / z_mono[valid]))
    lr = np.log(zs[valid] / (gauge * z_mono[valid])).astype(np.float64)
    u_v = u_n[valid]
    v_v = v_n[valid]

    # Subsample uniformly for fast Huber IRLS if many pixels
    if len(lr) > 4000:
        idx = np.linspace(0, len(lr) - 1, 4000).astype(int)
        lr_s, u_s, v_s = lr[idx], u_v[idx], v_v[idx]
    else:
        lr_s, u_s, v_s = lr, u_v, v_v

    # Require sufficient spatial spread across the image before fitting a tilt
    spread_ok = (np.std(u_s) > 0.18) and (np.std(v_s) > 0.18) and (valid.sum() >= 512)
    if not spread_ok:
        return gauge, np.zeros((h, w), dtype=np.float32), dict(c0=0.0, c1=0.0, c2=0.0, spread_ok=False)

    # Huber-regularized planar fit (ridge shrinks tilt toward 0 when stereo support is noisy/sparse)
    reg_w = np.sqrt(ridge)

    def res(c):
        pred = c[0] + c[1] * u_s + c[2] * v_s
        return np.concatenate([pred - lr_s, [reg_w * c[1], reg_w * c[2]]])

    sol = least_squares(res, np.zeros(3), loss="huber", f_scale=0.12, max_nfev=30)
    c0, c1, c2 = [float(x) for x in sol.x]
    # Apply only the zero-median tilt (global scale stays cleanly factored in gauge * exp(c0))
    tilt = np.clip(c1 * u_n + c2 * v_n, -max_abs_tilt, max_abs_tilt)
    tilt = tilt - float(np.median(tilt[valid]))
    refined_gauge = float(gauge * np.exp(np.clip(c0, -0.15, 0.15)))
    return refined_gauge, tilt.astype(np.float32), dict(c0=c0, c1=c1, c2=c2, spread_ok=True)


def run_window(seq, start):
    dest = OUT / seq / str(start)
    dest.mkdir(parents=True, exist_ok=True)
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
        xy,
        nodes,
        tracks,
        cycles,
        _,
        anchors,
        _,
        poses,
        _,
        _,
    ) = mi.window(seq, start)

    zs = mi.stereo(seq, start)
    valid = (zs > 0) & (depth[0] > 0) & masks[0]
    if valid.sum() < 256:
        raise ValueError("Insufficient initial stereo tissue")

    # 1) B4 planar tilt + cross-frame consistent propagation across ALL 7 fit frames + recomputed nodes & motion!
    b4_gauge, tilt_map, tilt_info = fit_robust_planar_logratio(zs, depth[0], valid)
    mult = np.exp(tilt_map).astype(np.float32)

    # Apply smooth tilt coherently to all 7 fit frames (no frame-0 vs frame-1..6 tearing!)
    cal_depths = (depth * mult[None, :, :]).astype(np.float32)
    cal_scale = float(np.median(cal_depths[cal_depths > 0]))
    cal_nodes = xyz_from_pixels(xy, cal_depths[0], K, poses[0]).astype(np.float32)
    # Re-estimate tissue motion field coherently on the calibrated multi-frame geometry
    cal_field, _ = estimate_track_motion(cal_nodes, tracks, cycles, cal_depths, K, poses, anchors, cal_scale)

    times = np.genfromtxt(ROOT / seq / "timestamps.csv", names=True, delimiter=",")["left"]
    _, held_cal = interpolate_motion(times[train], times[test], poses, cal_field)

    surf = Surface(rgb, cal_depths, masks, K, poses, cal_nodes, cal_field, cal_scale, 16000, reference_seed=True)
    for seed in (14, 15):
        surf.fit(rgb, cal_depths, masks, poses, anchors, 36, seed, freeze_field=True)
    pred_b4_consistent = np.stack([surf.capture(np.eye(4), d)[1] for d in held_cal])

    # 2) Also evaluate cross-frame consistent global-scale + calibrated motion baseline (for clean ablation)
    # Note: pure global scale leaves normalized Surface identical; B4_consistent_planar adds smooth cross-frame tilt!
    np.savez_compressed(
        dest / "b4_geometry.npz",
        b4_planar=pred_b4_consistent,
        b4_scale=b4_gauge,
        tilt_map=tilt_map,
        K=K,
        train=train,
        test=test,
    )
    (dest / "b4_meta.json").write_text(json.dumps({"tilt_info": tilt_info, "b4_scale": b4_gauge}, indent=2))
    print(f"B4 inferred {seq} start={start}: gauge={b4_gauge:.2f}, tilt=({tilt_info['c1']:+.3f}, {tilt_info['c2']:+.3f})", flush=True)


def score_b4():
    """Score B4 on the exact same held-out stomach & pancreas chords and common masks as metric_initial.py."""
    frozen = json.loads((mi.OUT / "frozen.json").read_text())
    arms = ("mono", "shaft", "stereo_scale", "stereo_shape", "b4_consistent_planar")
    rows = []
    for seq in mi.P["holdout"]:
        for start in mi.P["starts"]:
            orig_folder = mi.OUT / seq / str(start)
            b4_folder = OUT / seq / str(start)
            with np.load(orig_folder / "geometry.npz") as d, np.load(b4_folder / "b4_geometry.npz") as b4:
                K, ref = mesh_reference(seq, d["test"].tolist())
                w = json.loads((orig_folder / "shaft.json").read_text())["prior"]
                scales = dict(
                    mono=frozen["mono_scale"],
                    shaft=frozen["diameter_mm"] / w if w else None,
                    stereo_scale=float(d["stereo_scale"]),
                    stereo_shape=float(d["stereo_scale"]),
                    b4_consistent_planar=float(b4["b4_scale"]),
                )
                for i, t in enumerate(d["test"]):
                    points = (
                        mi.LANDMARKS[seq][str(t)]["chord"]
                        if start == 0
                        else mi.P["new_chords"][seq][str(t)]
                    )
                    maps = {}
                    for name, s in scales.items():
                        if not s:
                            continue
                        if name == "stereo_shape":
                            arr = d["local"][i]
                        elif name == "b4_consistent_planar":
                            arr = b4["b4_planar"][i]
                        else:
                            arr = d["mono"][i]
                        maps[name] = arr * s
                    maps["reference"] = ref[i]
                    common = np.logical_and.reduce([(z > 0) & np.isfinite(z) for z in maps.values()])
                    lengths = {}
                    for name, z in maps.items():
                        a, b = [endpoint(xy, z, common, K) for xy in points]
                        lengths[name] = float(np.linalg.norm(a - b)) if a is not None and b is not None else None
                    ok = len(maps) == (len(arms) + 1) and all(v is not None for v in lengths.values())
                    rows.append(dict(sequence=seq, start=start, frame=int(t), measurable=ok, length_mm=lengths))

    usable = [r for r in rows if r["measurable"]]
    mae = {a: float(np.mean([abs(r["length_mm"][a] - r["length_mm"]["reference"]) for r in usable])) for a in arms}
    by_organ = {}
    for seq in mi.P["holdout"]:
        sub = [r for r in usable if r["sequence"] == seq]
        by_organ[seq] = {
            "n": len(sub),
            "mae_mm": {a: float(np.mean([abs(r["length_mm"][a] - r["length_mm"]["reference"]) for r in sub])) for a in arms},
        }
    by_window = {}
    for st in mi.P["starts"]:
        sub = [r for r in usable if r["start"] == st]
        by_window[str(st)] = {
            "n": len(sub),
            "mae_mm": {a: float(np.mean([abs(r["length_mm"][a] - r["length_mm"]["reference"]) for r in sub])) for a in arms},
        }
    out = dict(
        usable=len(usable),
        eligible=len(rows),
        mae_mm=mae,
        by_organ=by_organ,
        by_window=by_window,
        b4_gain_over_mono=mae["mono"] - mae["b4_consistent_planar"],
        b4_gain_over_stereo_scale=mae["stereo_scale"] - mae["b4_consistent_planar"],
        b4_gain_over_phase_a_shape=mae["stereo_shape"] - mae["b4_consistent_planar"],
        rows=rows,
    )
    (OUT / "scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("\n=== B4 HELD-OUT DRENDS SIZING (10/12 CHORDS) ===")
    for a in arms:
        st_m = by_organ["Seq07_Stomach_Med"]["mae_mm"][a]
        pa_m = by_organ["Seq10_Pancreas_Med"]["mae_mm"][a]
        print(f"  {a:<22} pooled={mae[a]:.3f} mm | stomach={st_m:.3f} mm | pancreas={pa_m:.3f} mm")
    print(
        f"  B4 gain: vs Mono={out['b4_gain_over_mono']:+.3f} mm | "
        f"vs PhaseA Shape={out['b4_gain_over_phase_a_shape']:+.3f} mm | "
        f"vs Stereo Scale={out['b4_gain_over_stereo_scale']:+.3f} mm"
    )
    return out


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    # Run strictly on held-out organs (using frozen zero-leakage hyperparameters)
    for seq in mi.P["holdout"]:
        for start in mi.P["starts"]:
            run_window(seq, start)
    score_b4()


if __name__ == "__main__":
    main()
