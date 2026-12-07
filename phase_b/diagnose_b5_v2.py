"""Test first-principles B5 pure-rotation depth scale alignment (vs hard overwrite) strictly on Dev 6."""
import copy
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np

from dynamic_motion import ego_sequence, interpolate_motion, reference_tracks
from dynamic_scene_study import Surface
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, RAFT, STUDY
from geometry import project, sample
from material_motion import estimate_track_motion
from oracle_propagation_study import load_base
from phase_b.b1_writeback import (
    bilateral_surfel_graph,
    confidence_prior_weights,
    fit_b1,
    map_nodes_to_surfels,
    solve_bilateral_field,
)
from phase_b.b3_proposals import propose_multiframe_ray_triangulation
from phase_b.b5_joint_ba import (
    CLIPS,
    EGO,
    rotation_warp_canonical_depths,
    select_and_refine_fit_poses,
)


def scale_align_rotated_depths(depths, rot_poses, K):
    """
    Remove inter-frame monocular depth scale drift under pure rotation (t=0) while
    preserving full-FOV multi-frame depth averaging (no border holes or nearest-neighbor artifacts).
    """
    z_warp = rotation_warp_canonical_depths(depths[0], rot_poses, K)
    out = [depths[0].astype(np.float32)]
    scales = [1.0]
    for i in range(1, len(depths)):
        ok = (z_warp[i] > 0) & (depths[i] > 0) & np.isfinite(z_warp[i]) & np.isfinite(depths[i])
        if ok.sum() >= 50:
            s_i = float(np.clip(np.median(z_warp[i][ok] / depths[i][ok]), 0.5, 2.0))
        else:
            s_i = 1.0
        scales.append(s_i)
        out.append((depths[i] * s_i).astype(np.float32))
    return np.stack(out), scales


def main():
    cv2.setNumThreads(2)
    for mode_name in ("scale_align", "keep_orig_depth"):
        print(f"\n=== Dev 6 pure_rotation depth variant: {mode_name} ===", flush=True)
        gains = []
        for seq in ("seq_00900179", "seq_00900528"):
            prior = STUDY / seq
            ref = ARCHIVE / seq
            report = json.loads((prior / "summary.json").read_text())
            fit, tests = map(np.array, (report["fit"], report["test"]))
            units = float(report["scale_mm"])
            base, fixed, seed_xy, xy, nodes, motion_orig, _, _, test_fields_orig, test_cameras = load_base(seq)
            rgb, depth, mask, cam_orig = fixed["rgb"], fixed["depths"], fixed["masks"], fixed["poses"]
            K = base.model.K[0].cpu().numpy()
            scale = float(base.model.depth_scale)
            shape = depth.shape[1:]
            with np.load(CANDIDATES / seq / "depths.npz") as deps:
                truth = deps["reference"]

            fit_tracks, fit_cycles = reference_tracks(rgb, xy, RAFT)
            intr = json.loads((ref / "intrinsics.json").read_text())
            _, _, _, _, anchor_maps, _, sigma_maps = ego_sequence(
                [ref / "color" / f"{i:06d}.png" for i in fit], intr, EGO, EGO / "results/egolite/r_v2/best.pth"
            )
            anchors = np.nanmedian(
                np.stack([np.where(np.isfinite(fit_tracks[i][:, 0]), sample(anchor_maps[i] / (1.0 + sigma_maps[i]), fit_tracks[i]), np.nan) for i in range(len(rgb))]),
                axis=0,
            ).clip(0.0, 1.0).astype(np.float32)

            cam_b5, b5_diag = select_and_refine_fit_poses(nodes, fit_tracks, fit_cycles, anchors, motion_orig, cam_orig, K, scale)
            motion_b5, _ = estimate_track_motion(nodes, fit_tracks, fit_cycles, depth, K, cam_b5, anchors, scale)
            _, test_fields_b5 = interpolate_motion(fit, tests, cam_b5, motion_b5)

            if mode_name == "scale_align":
                depths_b5, sc = scale_align_rotated_depths(depth, cam_b5, K)
            else:
                depths_b5, sc = depth.copy(), [1.0] * len(depth)

            surf_b5 = Surface(rgb, depths_b5, mask, K, cam_b5, nodes, motion_b5, scale, 16000, reference_seed=True)
            fixed_b5 = dict(rgb=rgb, depths=depths_b5, masks=mask, poses=cam_b5, anchor=anchors, steps=36, seed=15, freeze_field=True)
            surf_b5.fit(rgb, depths_b5, mask, cam_b5, anchors, 36, 14, freeze_field=True)
            means_b5 = surf_b5.model.params["means"].detach().cpu().numpy()
            quats_b5 = surf_b5.model.params["quats"].detach().cpu().numpy()
            uv_b5, _ = project(means_b5, K, cam_b5[0])
            seed_xy_b5 = np.rint(uv_b5).astype(int).clip([0, 0], [shape[1] - 1, shape[0] - 1])
            _, edges_b5, ew_b5 = bilateral_surfel_graph(means_b5, quats_b5, depth[0], seed_xy_b5, scale)
            m_b5 = fit_b1(surf_b5, fixed_b5, np.zeros_like(means_b5), np.zeros(len(means_b5), np.float32), edges_b5, ew_b5)

            means_a = base.model.params["means"].detach().cpu().numpy()
            quats_a = base.model.params["quats"].detach().cpu().numpy()
            _, edges_a, ew_a = bilateral_surfel_graph(means_a, quats_a, depth[0], seed_xy, scale)
            m_a = fit_b1(base, fixed, np.zeros_like(means_a), np.zeros(len(means_a), np.float32), edges_a, ew_a)

            z_a = np.stack([m_a.capture(p, f)[1] * units for p, f in zip(test_cameras, test_fields_orig)])
            z_b = np.stack([m_b5.capture(p, f)[1] * units for p, f in zip(test_cameras, test_fields_b5)])
            common = (truth > 0) & (z_a > 0) & (z_b > 0)
            ea, eb = np.abs(z_a - truth), np.abs(z_b - truth)
            gain = float(ea[common].mean() - eb[common].mean())
            c2a = float(100.0 * ((truth > 0) & (z_a > 0) & (ea <= 2.0)).sum() / (truth > 0).sum())
            c2b = float(100.0 * ((truth > 0) & (z_b > 0) & (eb <= 2.0)).sum() / (truth > 0).sum())
            gains.append(gain)
            print(f"  {seq}: scales={[round(x,3) for x in sc]} | MAE {ea[common].mean():.3f}->{eb[common].mean():.3f} (gain={gain:+.4f}mm) 2mm {c2a:.1f}%->{c2b:.1f}%", flush=True)


if __name__ == "__main__":
    main()
