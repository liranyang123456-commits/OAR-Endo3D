"""Decouple write-back actuator strength from verifier selection on EndoEgoSim and DRENDS."""
import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

import drends_metrology as metro
from drends_physical import EGO, H, OUT as PHYSICAL, RAFT, TEST, W
from drends_threshold_sweep import TIERS, gate_arrays, swept_gate
from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, geometry_targets, gpu, image, prepare_window, propose
from fixed_candidate_study import OUT as CANDIDATES
from geometry import project
from inverse_scene_study import depth_loss
from material_motion import estimate_track_motion
from oracle_propagation_study import layout as region_layout, load_base, shifts_array
from refine import DLNRMatcher

OUT = Path("runs/writeback_actuator")
ACTIVE_CLIPS = ("seq_00900187", "seq_00900346", "seq_00900669")


def fit_with_actuator(
    base,
    fixed,
    target_ids,
    target_shifts,
    *,
    init_shift=False,
    target_weight=0.3,
    prior_mask=None,
):
    """Run 36-step surfel refit with configurable write-back strength and prior masking."""
    model = copy.deepcopy(base)
    ids_t, expected_t = None, None
    if len(target_ids):
        ids_t = torch.as_tensor(target_ids, dtype=torch.long, device="cuda")
        delta_t = gpu(target_shifts)
        with torch.no_grad():
            expected_t = model.model.params["means"][ids_t].detach() + delta_t
            if init_shift:
                model.model.params["means"][ids_t] = expected_t.clone()

    rgb = fixed["rgb"]
    depths = fixed["depths"].copy()
    if prior_mask is not None:
        # Suppress uncorrected monocular prior depth loss inside the updated footprint
        depths = np.where(prior_mask, 0.0, depths).astype(np.float32)
    masks = fixed["masks"]
    poses = fixed["poses"]
    steps = fixed["steps"]
    seed = fixed["seed"]

    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(rgb)) for _ in range((steps + len(rgb) - 1) // len(rgb))])
    image_t, depth_t = gpu(rgb), gpu(depths)
    mask_t = torch.as_tensor(masks, device="cuda")
    prior_field = model.field.detach().clone()
    scale = model.model.depth_scale

    for frame in order[:steps]:
        field = prior_field[frame]
        color, depth, alpha, *_ = model.model.render(poses[frame], offsets=model.offsets(field))
        valid = mask_t[frame]
        photo = torch.sqrt((color[valid] - image_t[frame][valid]).square() + 1e-4).mean()
        loss = photo + 0.12 * depth_loss(depth, alpha, depth_t[frame], scale) + 0.05 * (1.0 - alpha[valid]).mean()
        if ids_t is not None:
            loss += target_weight * (model.model.params["means"][ids_t] - expected_t).abs().mean() / scale
        loss += 0.005 * model.model.texture().square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss in actuator study")
        model.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.model.params.values(), model.field], 2.0)
        model.optimizer.step()
    return model


def projected_prior_mask(base, target_ids, poses, fields, K, shape, radius=6):
    """Build per-fit-frame boolean masks covering projected locations of updated surfels."""
    out = np.zeros((len(poses), shape[0], shape[1]), dtype=bool)
    if not len(target_ids):
        return out
    means = base.model.params["means"].detach().cpu().numpy()[target_ids]
    with torch.no_grad():
        for i, (p, f) in enumerate(zip(poses, fields)):
            off = base.offsets(gpu(f)).cpu().numpy()[target_ids]
            uv, z = project(means + off, K, p)
            ok = (z > 0) & np.isfinite(uv).all(-1)
            canvas = np.zeros(shape, dtype=np.uint8)
            for u, v in np.rint(uv[ok]).astype(int):
                if 0 <= u < shape[1] and 0 <= v < shape[0]:
                    cv2.circle(canvas, (int(u), int(v)), radius, 1, -1)
            out[i] = canvas > 0
    return out


def propagate_simple(base, selected, delta, nodes, xy, depth0, mask0, K, pose0, radius_px=14, extras=16):
    """Depth-consistent local surfel propagation (for DRENDS where partition masks are not precomputed)."""
    means = base.model.params["means"].detach().cpu().numpy()
    if not len(selected):
        return np.array([], dtype=int), np.zeros((0, 3), dtype=np.float32)
    dist, match = cKDTree(means).query(nodes[selected])
    eligible = dist < 0.065 * base.model.depth_scale
    pins, first = np.unique(match[eligible], return_index=True)
    owners = selected[eligible][first]
    if not len(pins):
        return np.array([], dtype=int), np.zeros((0, 3), dtype=np.float32)

    uv, _ = project(means, K, pose0)
    h, w = depth0.shape
    seed_xy = np.rint(uv).astype(int).clip([0, 0], [w - 1, h - 1])
    valid = mask0[seed_xy[:, 1], seed_xy[:, 0]] & (depth0[seed_xy[:, 1], seed_xy[:, 0]] > 0)

    t_ids = list(pins.tolist())
    t_shifts = [delta[o].copy() for o in owners]
    unpinned = np.ones(len(means), dtype=bool)
    unpinned[pins] = False
    d_xy, nearest = cKDTree(xy[owners]).query(seed_xy)
    for idx, src in enumerate(owners):
        near = np.flatnonzero((nearest == idx) & (d_xy <= radius_px) & valid & unpinned)
        if not len(near):
            continue
        c_xy = xy[src].astype(int)
        z0 = depth0[c_xy[1], c_xy[0]]
        zn = depth0[seed_xy[near, 1], seed_xy[near, 0]]
        same = np.abs(zn - z0) <= 0.08 * np.minimum(zn, z0)
        local = near[same]
        local = local[np.lexsort((local, d_xy[local]))][:extras]
        for a in local:
            t_ids.append(int(a))
            t_shifts.append(delta[src] * (1.0 - d_xy[a] / (2.0 * radius_px)))
            unpinned[a] = False
    return np.array(t_ids, dtype=int), np.asarray(t_shifts, dtype=np.float32)


def run_endoegosim():
    results = {}
    for seq in ACTIVE_CLIPS:
        base, fixed, seed_xy, xy, nodes, motion, labels, units, test_fields, test_cameras = load_base(seq)
        with np.load(CANDIDATES / seq / "audit.npz") as audit:
            delta = audit["delta"]
            sel_full = np.flatnonzero(audit["selected_full"])
            sel_oracle = np.flatnonzero(audit["selected_oracle"])
            helpful = audit["helpful"]
            harmful = audit["harmful"]
        with np.load(CANDIDATES / seq / "depths.npz") as deps:
            truth = deps["reference"]

        def render(m):
            return np.stack([m.capture(p, f)[1] * units for p, f in zip(test_cameras, test_fields)])

        K = base.model.K[0].cpu().numpy()
        shape = fixed["depths"].shape[1:]

        # Build single and region target layouts for deployed (unit weight) and oracle (unit weight)
        layouts = {}
        for sel_name, sel_idx in (("deployed", sel_full), ("oracle", sel_oracle)):
            t_ids, t_shifts, _, _ = region_layout(base, sel_idx, delta, nodes, xy, seed_xy, labels, motion, fixed)
            layouts[sel_name] = {
                "single": (np.array(t_ids["single"], dtype=int), shifts_array(t_shifts["single"])),
                "region": (np.array(t_ids["region"], dtype=int), shifts_array(t_shifts["region"])),
            }

        # Combined prior mask for fair zero_decoupled control per selector
        depth_maps = {}
        direct_maps = {}
        # 1) Standard soft_single & region_soft (matched against standard zero)
        m_zero = fit_with_actuator(base, fixed, np.array([], dtype=int), np.zeros((0, 3), np.float32))
        depth_maps["zero_std"] = render(m_zero)

        for sel_name in ("deployed", "oracle"):
            # soft_single
            ids_s, sh_s = layouts[sel_name]["single"]
            m_ss = fit_with_actuator(base, fixed, ids_s, sh_s, init_shift=False, target_weight=0.3, prior_mask=None)
            depth_maps[f"{sel_name}_soft_single"] = render(m_ss)

            # region_soft
            ids_r, sh_r = layouts[sel_name]["region"]
            m_rs = fit_with_actuator(base, fixed, ids_r, sh_r, init_shift=False, target_weight=0.3, prior_mask=None)
            depth_maps[f"{sel_name}_region_soft"] = render(m_rs)

            # Direct placement on region (to measure exact affected footprint)
            m_dir = copy.deepcopy(base)
            with torch.no_grad():
                idx_t = torch.as_tensor(ids_r, dtype=torch.long, device="cuda")
                m_dir.model.params["means"][idx_t] += gpu(sh_r)
            direct_maps[sel_name] = render(m_dir)

            # region_decoupled + matched zero_decoupled sharing the exact same prior mask!
            pmask = projected_prior_mask(base, ids_r, fixed["poses"], motion, K, shape, radius=6)
            m_zd = fit_with_actuator(base, fixed, np.array([], dtype=int), np.zeros((0, 3), np.float32), prior_mask=pmask)
            depth_maps[f"{sel_name}_zero_decoupled"] = render(m_zd)
            m_rd = fit_with_actuator(
                base, fixed, ids_r, sh_r, init_shift=True, target_weight=1.5, prior_mask=pmask
            )
            depth_maps[f"{sel_name}_region_decoupled"] = render(m_rd)

        base_render = render(base)
        common = (truth > 0) & np.logical_and.reduce([np.isfinite(z) & (z > 0) for z in depth_maps.values()])
        common &= np.isfinite(base_render) & (base_render > 0)

        clip_out = {
            "sequence": seq,
            "k": int(len(sel_full)),
            "deployed_helpful": int(helpful[sel_full].sum()),
            "deployed_harmful": int(harmful[sel_full].sum()),
            "oracle_helpful": int(helpful[sel_oracle].sum()),
            "oracle_harmful": int(harmful[sel_oracle].sum()),
            "centers_single": {s: int(len(layouts[s]["single"][0])) for s in ("deployed", "oracle")},
            "centers_region": {s: int(len(layouts[s]["region"][0])) for s in ("deployed", "oracle")},
            "common_rays": int(common.sum()),
            "arms": {},
        }

        for sel_name in ("deployed", "oracle"):
            footprint = common & (np.abs(direct_maps[sel_name] - base_render) > 0.01)
            for act_name, pred_key, ctrl_key in (
                ("soft_single", f"{sel_name}_soft_single", "zero_std"),
                ("region_soft", f"{sel_name}_region_soft", "zero_std"),
                ("region_decoupled", f"{sel_name}_region_decoupled", f"{sel_name}_zero_decoupled"),
            ):
                zp = depth_maps[pred_key]
                zc = depth_maps[ctrl_key]
                ep = np.abs(zp.astype(float) - truth)
                ec = np.abs(zc.astype(float) - truth)
                whole_gain = float(ec[common].mean() - ep[common].mean())
                fp_gain = float(ec[footprint].mean() - ep[footprint].mean()) if footprint.any() else None
                clip_out["arms"][f"{sel_name}_{act_name}"] = dict(
                    whole_mae_mm=float(ep[common].mean()),
                    ctrl_whole_mae_mm=float(ec[common].mean()),
                    whole_gain_mm=whole_gain,
                    footprint_rays=int(footprint.sum()),
                    footprint_mae_mm=float(ep[footprint].mean()) if footprint.any() else None,
                    ctrl_footprint_mae_mm=float(ec[footprint].mean()) if footprint.any() else None,
                    footprint_gain_mm=fp_gain,
                )
        results[seq] = clip_out
        print(
            seq,
            "k=", clip_out["k"],
            "ORACLE whole:",
            f"ss={clip_out['arms']['oracle_soft_single']['whole_gain_mm']:+.5f}",
            f"rs={clip_out['arms']['oracle_region_soft']['whole_gain_mm']:+.5f}",
            f"rd={clip_out['arms']['oracle_region_decoupled']['whole_gain_mm']:+.5f}",
            "ORACLE fp:",
            f"ss={clip_out['arms']['oracle_soft_single']['footprint_gain_mm']:+.4f}",
            f"rd={clip_out['arms']['oracle_region_decoupled']['footprint_gain_mm']:+.4f}",
            "| DEPLOYED fp:",
            f"ss={clip_out['arms']['deployed_soft_single']['footprint_gain_mm']:+.4f}",
            f"rd={clip_out['arms']['deployed_region_decoupled']['footprint_gain_mm']:+.4f}",
            flush=True,
        )
    return results


def run_drends():
    annotations = json.loads(Path("drends_landmarks.json").read_text())
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
    drends_out = {}
    drends_dir = OUT / "drends"
    drends_dir.mkdir(parents=True, exist_ok=True)
    for seq in metro.SEQUENCES:
        folder = drends_dir / seq
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "predictions.npz").exists() and (folder / "meta.json").exists():
            drends_out[seq] = json.loads((folder / "meta.json").read_text())
            continue
        dest = PHYSICAL / seq / "input"
        args = type("A", (), dict(
            start=0, window=26, stride=3, rounds=2, sequence=dest,
            egolite_root=EGO, egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
            raft_checkpoint=RAFT,
        ))()
        (paths, train, checks, tests, rgb, K, depth, scale, masks, xy, nodes, tracks, cycles,
         _, anchor, _, poses, _, _) = prepare_window(args)
        field, noise = estimate_track_motion(nodes, tracks, cycles, depth, K, poses, anchor, scale)
        surf = Surface(rgb, depth, masks, K, poses, nodes, field, scale, 16000, reference_seed=True)
        fixed = dict(rgb=rgb, depths=depth, masks=masks, poses=poses, anchor=anchor, steps=36, seed=15, freeze_field=True)
        surf.fit(seed=14, **{k: v for k, v in fixed.items() if k != "seed"})
        times = np.genfromtxt(Path(metro.ROOT) / seq / "timestamps.csv", delimiter=",", names=True)["left"]
        times = times - times[0]
        checkpose, checkfield = interpolate_motion(times[train], times[checks], poses, field)
        _, checknoise = interpolate_motion(times[train], times[checks], poses, noise)
        _, testfield = interpolate_motion(times[train], times[tests], poses, field)
        checkrgb = np.stack([image(paths[i], (H, W)) for i in checks]).astype("float32") / 255.0
        held, cycle = reference_tracks(np.concatenate([rgb[:1], checkrgb]), xy, RAFT)
        mid = len(train) // 2
        delta, proposed = propose(surf, nodes, K, poses[mid], field[mid], matcher)
        ix = np.arange(0, len(checks), 2)
        visibility = np.stack([surf.capture(checkpose[i], checkfield[i])[1] for i in ix])
        support, gains, evidence, checkable = gate_arrays(
            nodes, xy, delta, proposed, held[1:][ix], cycle[1:][ix], checkpose[ix],
            checkfield[ix], checknoise[ix], visibility, K
        )
        w_t0 = swept_gate(support, gains, evidence, checkable, TIERS["t0"])
        w_t3 = swept_gate(support, gains, evidence, checkable, TIERS["t3"])
        sel_t0 = np.flatnonzero(w_t0 > 0)
        sel_t3 = np.flatnonzero(w_t3 > 0)

        def capture_test(m):
            return np.stack([m.capture(np.eye(4), d)[1] for d in testfield])

        records = {}
        # Standard soft_single baseline
        m_rgb = fit_with_actuator(surf, fixed, np.array([], dtype=int), np.zeros((0, 3), np.float32))
        records["rgb"] = capture_test(m_rgb)

        # Region-decoupled for t3
        ids_t3, sh_t3 = propagate_simple(surf, sel_t3, delta, nodes, xy, depth[0], masks[0], K, poses[0])
        pmask_t3 = projected_prior_mask(surf, ids_t3, poses, field, K, (H, W), radius=6)
        m_rgb_d3 = fit_with_actuator(surf, fixed, np.array([], dtype=int), np.zeros((0, 3), np.float32), prior_mask=pmask_t3)
        m_t3_d = fit_with_actuator(surf, fixed, ids_t3, sh_t3, init_shift=True, target_weight=1.5, prior_mask=pmask_t3)
        records["rgb_decoupled_t3"] = capture_test(m_rgb_d3)
        records["t3_decoupled"] = capture_test(m_t3_d)

        # Also single-point t3 soft for reference
        t_t3 = geometry_targets(surf, nodes, delta, (w_t3 > 0).astype(float))
        if t_t3 is not None:
            ids_s3 = t_t3[0].cpu().numpy()
            sh_s3 = (t_t3[1] - surf.model.params["means"][t_t3[0]]).detach().cpu().numpy()
        else:
            ids_s3, sh_s3 = np.array([], dtype=int), np.zeros((0, 3), np.float32)
        m_t3_s = fit_with_actuator(surf, fixed, ids_s3, sh_s3, init_shift=False, target_weight=0.3, prior_mask=None)
        records["t3_soft_single"] = capture_test(m_t3_s)

        np.savez_compressed(folder / "predictions.npz", first_prior=depth[0], K=K, train=train,
                            check=checks[ix], test=tests, **records)
        meta = dict(
            t0_accepted=int(len(sel_t0)),
            t3_accepted=int(len(sel_t3)),
            t3_region_centers=int(len(ids_t3)),
        )
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        (folder / "gate.json").write_text(json.dumps(dict(proposed=int(proposed.sum()), checkable=int(checkable.sum()), accepted=int(len(sel_t3))), indent=2))
        drends_out[seq] = meta

    orig_out, orig_arms = metro.OUT, metro.ARMS
    metro.OUT, metro.ARMS = drends_dir, ("static", "rgb", "t3_soft_single", "rgb_decoupled_t3", "t3_decoupled")
    try:
        for seq in metro.SEQUENCES:
            scored = metro.score(seq, annotations[seq])
            drends_out[seq]["metrics"] = scored["metrics"]
            m = scored["metrics"]
            g_soft = m["rgb"]["mae_mm"] - m["t3_soft_single"]["mae_mm"]
            g_dec = m["rgb_decoupled_t3"]["mae_mm"] - m["t3_decoupled"]["mae_mm"]
            print(
                f"DRENDS {seq:<20} t3={drends_out[seq]['t3_accepted']:>2} ({drends_out[seq]['t3_region_centers']:>4} surfels) "
                f"soft_gain={g_soft:+.4f}mm decoupled_gain={g_dec:+.4f}mm "
                f"(rgb_d={m['rgb_decoupled_t3']['mae_mm']:.3f} vs t3_d={m['t3_decoupled']['mae_mm']:.3f})",
                flush=True,
            )
    finally:
        metro.OUT, metro.ARMS = orig_out, orig_arms
    return drends_out


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    sim_res = run_endoegosim()
    drends_res = run_drends()
    payload = {"endoegosim": sim_res, "drends": drends_res}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("\nSaved write-back actuator study to", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
