"""2x2 error-source and reprojection SNR attribution for the dynamic track verifier."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dynamic_motion import ego_sequence, interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, image, normalize_poses, verify_updates
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, RAFT, STUDY
from geometry import project, sample
from inverse_appearance import InverseSurfels
from material_motion import estimate_track_motion
from material_motion_study import material_subset
from track_verification import pixel_roles

EGO = Path("/mnt/d/ego_motiion_Camera")
OUT = Path("runs/verification_snr")
CLIPS = (
    "seq_00900141",
    "seq_00900179",
    "seq_00900187",
    "seq_00900346",
    "seq_00900528",
    "seq_00900669",
)


def snr_diagnostics(nodes, xy, delta, proposed, held_xy, fb, poses, fields, noise, model_depths, K):
    """Measure projected shift magnitude |pi(X+d+delta) - pi(X+d)| vs baseline residual e0."""
    registration, scoring = pixel_roles(model_depths.shape[1:])
    reg = registration[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    test = scoring[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    delta_u_list, e0_list, de_list, sigma_list, support_list, raw_list = [], [], [], [], [], []
    directions = []
    for i in range(len(poses)):
        world = nodes + fields[i]
        before, z = project(world, K, poses[i])
        after, new_z = project(world + delta, K, poses[i])
        observed = held_xy[i]
        e0 = np.linalg.norm(before - observed, axis=-1)
        e1 = np.linalg.norm(after - observed, axis=-1)
        du = np.linalg.norm(after - before, axis=-1)
        camera_noise = (
            float(np.clip(np.median(e0[reg & np.isfinite(e0)]), 0.7, 12.0))
            if np.any(reg & np.isfinite(e0))
            else 12.0
        )
        front = sample(model_depths[i], before, cv2.INTER_NEAREST)
        sigma = np.sqrt(
            0.8**2 + fb[i] ** 2 + camera_noise**2 + (K[0, 0] * noise[i] / np.maximum(z, 1.0)) ** 2
        )
        valid = (
            np.isfinite(e0)
            & np.isfinite(e1)
            & (z > 0)
            & (new_z > 0)
            & (front > 0)
            & (np.abs(front - z) < 0.09 * z)
            & (e0 < 2.5 * camera_noise + 4.0)
        )
        support_list.append(valid)
        delta_u_list.append(np.where(valid, du, np.nan))
        e0_list.append(np.where(valid, e0, np.nan))
        de_list.append(np.where(valid, e0 - e1, np.nan))
        sigma_list.append(np.where(valid, sigma, np.nan))
        raw_list.append(np.where(valid, e0 - e1, 0.0))
        ray = world - poses[i, :3, 3]
        directions.append(ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-6))

    support = np.stack(support_list)
    directions = np.stack(directions)
    parallax = np.zeros(len(nodes))
    for i in range(len(poses)):
        for j in range(i):
            cosine = (directions[i] * directions[j]).sum(-1)
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
            parallax = np.maximum(parallax, np.where(support[i] & support[j], angle, 0.0))

    checkable = proposed & test & (support.sum(0) >= 2) & (parallax >= 0.8)
    du_arr = np.stack(delta_u_list)
    e0_arr = np.stack(e0_list)
    de_arr = np.stack(de_list)
    sig_arr = np.stack(sigma_list)
    raw_mean = np.sum(raw_list, axis=0) / np.maximum(support.sum(0), 1)
    with np.errstate(all="ignore"):
        node_du = np.nanmedian(du_arr, axis=0)
        node_e0 = np.nanmedian(e0_arr, axis=0)
        node_sig = np.nanmedian(sig_arr, axis=0)
    return dict(
        checkable=checkable,
        parallax=parallax,
        raw_mean=raw_mean,
        node_du=node_du,
        node_e0=node_e0,
        node_sig=node_sig,
        du_samples=du_arr[:, checkable][support[:, checkable]],
        e0_samples=e0_arr[:, checkable][support[:, checkable]],
        de_samples=de_arr[:, checkable][support[:, checkable]],
        sig_samples=sig_arr[:, checkable][support[:, checkable]],
    )


def summarize_arm(weights, diag, snr, labeled, helpful, harmful, gain_mm):
    checkable_l = diag["checkable"] & labeled
    accepted_l = (weights > 0) & labeled
    accepted_all = weights > 0
    h_acc = int((accepted_l & helpful).sum())
    b_acc = int((accepted_l & harmful).sum())
    n_acc = int(accepted_all.sum())
    # Sign agreement on checkable labeled proposals with |gain_mm| > 0.5 mm
    decisive = checkable_l & (helpful | harmful)
    sign_ok = int((decisive & ((snr["raw_mean"] > 0) == helpful)).sum())
    decisive_n = int(decisive.sum())
    # Same restricted to proposals with median projected shift > 0.5 px
    high_du = decisive & np.isfinite(snr["node_du"]) & (snr["node_du"] > 0.5)
    high_du_ok = int((high_du & ((snr["raw_mean"] > 0) == helpful)).sum())
    du_s = snr["du_samples"]
    e0_s = snr["e0_samples"]
    sig_s = snr["sig_samples"]
    ratio_s = du_s / np.maximum(e0_s, 1e-6) if len(du_s) else np.array([])
    return dict(
        checkable=int(diag["checkable"].sum()),
        checkable_labeled=int(checkable_l.sum()),
        accepted=n_acc,
        accepted_labeled=int(accepted_l.sum()),
        helpful_accepted=h_acc,
        harmful_accepted=b_acc,
        neutral_accepted=int(accepted_l.sum()) - h_acc - b_acc,
        precision_hh=float(h_acc / (h_acc + b_acc)) if (h_acc + b_acc) > 0 else None,
        net_gain_mm=float(gain_mm[accepted_l].sum()) if accepted_l.any() else 0.0,
        mean_gain_mm=float(gain_mm[accepted_l].mean()) if accepted_l.any() else None,
        decisive_checkable=decisive_n,
        sign_correct=sign_ok,
        sign_accuracy=float(sign_ok / decisive_n) if decisive_n > 0 else None,
        high_du_decisive=int(high_du.sum()),
        high_du_sign_correct=high_du_ok,
        median_delta_u_px=float(np.median(du_s)) if len(du_s) else None,
        p90_delta_u_px=float(np.percentile(du_s, 90)) if len(du_s) else None,
        median_e0_px=float(np.median(e0_s)) if len(e0_s) else None,
        median_sigma_px=float(np.median(sig_s)) if len(sig_s) else None,
        median_snr=float(np.median(ratio_s)) if len(ratio_s) else None,
        frac_snr_ge_05=float(np.mean(ratio_s >= 0.5)) if len(ratio_s) else None,
        frac_snr_ge_10=float(np.mean(ratio_s >= 1.0)) if len(ratio_s) else None,
        samples=int(len(du_s)),
    ), dict(du=du_s, e0=e0_s, sig=sig_s, ratio=ratio_s)


def run_clip(seq):
    prior = STUDY / seq
    ref = ARCHIVE / seq
    report = json.loads((prior / "summary.json").read_text())
    fit, checks = map(np.array, (report["fit"], report["checks"][0]))
    units = float(report["scale_mm"])
    with np.load(Path("runs/endo4_comparison") / seq / "train.npz") as cache:
        rgb, depth, mask, K, camera, scale = [cache[k] for k in ("rgb", "depth", "mask", "K", "camera", "scale")]
    with np.load(Path("runs/dynamic_motion_oracle") / seq / "motion_inputs.npz") as inputs:
        xy, nodes = inputs["xy"], inputs["nodes"]
    with np.load(prior / "displacement.npz") as disp:
        motion = np.concatenate((np.zeros_like(disp["track"][:1]), disp["track"] / units))
    with np.load(CANDIDATES / seq / "audit.npz") as audit:
        delta = audit["delta"]
        proposed = audit["candidate"]
        labeled = audit["labeled"]
        helpful = audit["helpful"]
        harmful = audit["harmful"]
        gain_mm = audit["gain_mm"]
        deployed_weight = audit["deployed_weight"]

    shape = depth.shape[1:]
    surface = Surface(rgb, depth, mask, K, camera, nodes, motion, float(scale), 16000, reference_seed=True)
    saved = InverseSurfels.load(prior / "track_surfels.npz", K, shape)
    with torch.no_grad():
        for key, value in saved.params.items():
            surface.model.params[key].copy_(value)
    del saved

    # Recompute exact fit tracks, EgoLite anchor weights, and motion noise for faithful replay
    fit_tracks, fit_cycles = reference_tracks(rgb, xy, RAFT)
    intr = json.loads((ref / "intrinsics.json").read_text())
    _, _, _, _, anchor_maps, _, sigma_maps = ego_sequence(
        [ref / "color" / f"{i:06d}.png" for i in fit], intr, EGO, EGO / "results/egolite/r_v2/best.pth"
    )
    anchor_list = []
    for f_i in range(len(rgb)):
        at = fit_tracks[f_i]
        rel = sample(anchor_maps[f_i] / (1.0 + sigma_maps[f_i]), at)
        anchor_list.append(np.where(np.isfinite(at[:, 0]), rel, np.nan))
    anchors = np.nanmedian(np.stack(anchor_list), axis=0).clip(0.0, 1.0).astype(np.float32)
    _, est_noise = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, camera, anchors, float(scale))

    check_camera, check_field = interpolate_motion(fit, checks, camera, motion)
    _, check_noise = interpolate_motion(fit, checks, camera, est_noise)
    frames = np.stack([image(ref / "color" / f"{i:06}.png", shape) for i in checks]).astype(np.float32) / 255.0
    tracked, cycle = reference_tracks(np.concatenate((rgb[:1], frames)), xy, RAFT)

    # Ground-truth poses and persistent material displacement at check frames
    gt_poses_all = normalize_poses(np.loadtxt(ref / "pose_c2w.txt").reshape(-1, 4, 4), fit[0])
    gt_poses_all[:, :3, 3] /= units
    gt_check_camera = gt_poses_all[checks]

    true_nodes_mm, truth_disp_mm, truth_vis, _, _ = material_subset(
        Path("runs/persistent_material_labels") / f"{seq}.npz", xy, shape, np.arange(26)
    )
    gt_check_field = truth_disp_mm[checks] / units
    gt_check_field = np.where(np.isfinite(gt_check_field), gt_check_field, 0.0).astype(np.float32)

    # Noiseless ground-truth 2D observations of the true material point at check frames
    gt_obs = []
    for idx_i, frame_idx in enumerate(checks):
        gt_world_t = (true_nodes_mm + truth_disp_mm[frame_idx]) / units
        uv_gt, z_gt = project(gt_world_t, K, gt_check_camera[idx_i])
        bad = (~truth_vis[frame_idx]) | (z_gt <= 0) | (~np.isfinite(uv_gt).all(-1))
        uv_gt = np.where(bad[:, None], np.nan, uv_gt)
        gt_obs.append(uv_gt.astype(np.float32))
    gt_obs = np.stack(gt_obs)
    zero_noise = np.zeros_like(check_noise)
    zero_cycle = np.zeros_like(cycle[1:])

    arms_spec = {
        "est_pose_est_field": (check_camera, check_field, check_noise, tracked[1:], cycle[1:]),
        "gt_pose_est_field": (gt_check_camera, check_field, check_noise, tracked[1:], cycle[1:]),
        "est_pose_gt_field": (check_camera, gt_check_field, zero_noise, tracked[1:], cycle[1:]),
        "gt_pose_gt_field": (gt_check_camera, gt_check_field, zero_noise, tracked[1:], cycle[1:]),
        "gt_all_ideal_track": (gt_check_camera, gt_check_field, zero_noise, gt_obs, zero_cycle),
    }

    clip_res = {
        "sequence": seq,
        "proposed": int(proposed.sum()),
        "labeled": int(labeled.sum()),
        "helpful_pool": int(helpful.sum()),
        "harmful_pool": int(harmful.sum()),
        "archived_accepted": int((deployed_weight > 0).sum()),
        "arms": {},
    }
    raw_samples = {}
    for name, (poses_arm, fields_arm, noise_arm, obs_arm, fb_arm) in arms_spec.items():
        vis_depth = np.stack([surface.capture(p, f)[1] for p, f in zip(poses_arm, fields_arm)])
        diag = {}
        weights, _ = verify_updates(
            nodes, xy, delta, proposed, obs_arm, fb_arm, poses_arm, fields_arm,
            noise_arm, vis_depth, K, agreement=True, diagnostics=diag
        )
        snr = snr_diagnostics(
            nodes, xy, delta, proposed, obs_arm, fb_arm, poses_arm, fields_arm,
            noise_arm, vis_depth, K
        )
        summary, samples = summarize_arm(weights, diag, snr, labeled, helpful, harmful, gain_mm)
        clip_res["arms"][name] = summary
        raw_samples[name] = samples
    print(
        seq,
        "arch:", clip_res["archived_accepted"],
        "est/est:", clip_res["arms"]["est_pose_est_field"]["accepted"],
        f"(+{clip_res['arms']['est_pose_est_field']['helpful_accepted']}/-{clip_res['arms']['est_pose_est_field']['harmful_accepted']})",
        "gtP/estF:", clip_res["arms"]["gt_pose_est_field"]["accepted"],
        f"(+{clip_res['arms']['gt_pose_est_field']['helpful_accepted']}/-{clip_res['arms']['gt_pose_est_field']['harmful_accepted']})",
        "estP/gtF:", clip_res["arms"]["est_pose_gt_field"]["accepted"],
        f"(+{clip_res['arms']['est_pose_gt_field']['helpful_accepted']}/-{clip_res['arms']['est_pose_gt_field']['harmful_accepted']})",
        "gtP/gtF:", clip_res["arms"]["gt_pose_gt_field"]["accepted"],
        f"(+{clip_res['arms']['gt_pose_gt_field']['helpful_accepted']}/-{clip_res['arms']['gt_pose_gt_field']['harmful_accepted']})",
        "ideal:", clip_res["arms"]["gt_all_ideal_track"]["accepted"],
        f"(+{clip_res['arms']['gt_all_ideal_track']['helpful_accepted']}/-{clip_res['arms']['gt_all_ideal_track']['harmful_accepted']})",
        flush=True,
    )
    return clip_res, raw_samples


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    per_clip = {}
    pooled_samples = {
        k: {"du": [], "e0": [], "sig": [], "ratio": []}
        for k in ("est_pose_est_field", "gt_pose_est_field", "est_pose_gt_field", "gt_pose_gt_field", "gt_all_ideal_track")
    }
    for seq in CLIPS:
        res, samples = run_clip(seq)
        per_clip[seq] = res
        for arm, d in samples.items():
            for field in ("du", "e0", "sig", "ratio"):
                if len(d[field]):
                    pooled_samples[arm][field].append(d[field])

    pooled = {}
    csv_rows = []
    for arm in pooled_samples:
        c_list = [per_clip[s]["arms"][arm] for s in CLIPS]
        checkable = sum(x["checkable"] for x in c_list)
        checkable_l = sum(x["checkable_labeled"] for x in c_list)
        accepted = sum(x["accepted"] for x in c_list)
        accepted_l = sum(x["accepted_labeled"] for x in c_list)
        helpful = sum(x["helpful_accepted"] for x in c_list)
        harmful = sum(x["harmful_accepted"] for x in c_list)
        decisive = sum(x["decisive_checkable"] for x in c_list)
        sign_ok = sum(x["sign_correct"] for x in c_list)
        high_du = sum(x["high_du_decisive"] for x in c_list)
        high_du_ok = sum(x["high_du_sign_correct"] for x in c_list)
        net_mm = sum(x["net_gain_mm"] for x in c_list)
        du_all = np.concatenate(pooled_samples[arm]["du"]) if pooled_samples[arm]["du"] else np.array([])
        e0_all = np.concatenate(pooled_samples[arm]["e0"]) if pooled_samples[arm]["e0"] else np.array([])
        sig_all = np.concatenate(pooled_samples[arm]["sig"]) if pooled_samples[arm]["sig"] else np.array([])
        rat_all = np.concatenate(pooled_samples[arm]["ratio"]) if pooled_samples[arm]["ratio"] else np.array([])
        row = dict(
            arm=arm,
            checkable=checkable,
            checkable_labeled=checkable_l,
            accepted=accepted,
            accepted_labeled=accepted_l,
            helpful=helpful,
            harmful=harmful,
            neutral=accepted_l - helpful - harmful,
            precision_hh=float(helpful / (helpful + harmful)) if (helpful + harmful) > 0 else None,
            net_gain_mm=float(net_mm),
            mean_gain_mm=float(net_mm / accepted_l) if accepted_l > 0 else None,
            decisive_checkable=decisive,
            sign_accuracy=float(sign_ok / decisive) if decisive > 0 else None,
            high_du_decisive=high_du,
            high_du_sign_accuracy=float(high_du_ok / high_du) if high_du > 0 else None,
            median_delta_u_px=float(np.median(du_all)) if len(du_all) else None,
            p90_delta_u_px=float(np.percentile(du_all, 90)) if len(du_all) else None,
            median_e0_px=float(np.median(e0_all)) if len(e0_all) else None,
            median_sigma_px=float(np.median(sig_all)) if len(sig_all) else None,
            median_snr=float(np.median(rat_all)) if len(rat_all) else None,
            frac_snr_ge_05=float(np.mean(rat_all >= 0.5)) if len(rat_all) else None,
            frac_snr_ge_10=float(np.mean(rat_all >= 1.0)) if len(rat_all) else None,
            samples=int(len(du_all)),
        )
        pooled[arm] = row
        csv_rows.append(row)

    payload = {"clips": per_clip, "pooled": pooled}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    with (OUT / "pooled.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n=== POOLED 6-CLIP 2x2 SNR & ERROR ATTRIBUTION ===")
    for r in csv_rows:
        prec = "n/a" if r["precision_hh"] is None else f"{100*r['precision_hh']:.1f}%"
        sacc = "n/a" if r["sign_accuracy"] is None else f"{100*r['sign_accuracy']:.1f}%"
        print(
            f"{r['arm']:<20} chk={r['checkable_labeled']:>4} acc={r['accepted']:>3} "
            f"(+{r['helpful']:>2}/-{r['harmful']:>2} prec={prec:>5} net={r['net_gain_mm']:>+6.1f}mm) "
            f"du={r['median_delta_u_px']:.3f}px e0={r['median_e0_px']:.2f}px "
            f"SNR={r['median_snr']:.3f} signAcc={sacc}"
        )


if __name__ == "__main__":
    main()
