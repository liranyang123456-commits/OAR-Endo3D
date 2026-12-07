"""Stage-wise diagnosis and RGB-only surface transfer on deforming tissue."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dynamic_motion import interpolate_motion
from dynamic_scene_study import Surface, gpu, normalize_poses, prepare_window, read_depth
from geometry import project, sample
from inverse_scene_study import write_json
from material_motion import estimate_track_motion
from material_motion_study import material_subset
from material_stage_attribution import SEQUENCES
from pose_refine import update_depths
from rgb_depth_factorial import triangulate_tracks

DIAGNOSTIC = ("00900669", "00900346", "00900528")
# First unused undistorted test ID in each motion type x tunnel/organ stratum.
EXTENSION = ("00900106", "00900107", "00900109", "00900117", "00900147", "00900209", "00900233", "00900248")


def fit_surface(w, initial, field):
    s = Surface(w.rgb, w.depth, w.masks, w.K, w.camera, w.nodes, field, w.scale, 16000, reference_seed=True)
    means = s.model.params["means"]
    xyz = means.detach().cpu().numpy()
    uv, z = project(xyz, w.K, w.camera[0])
    base = sample(w.depth[0], uv, cv2.INTER_NEAREST)
    proposed = sample(initial, uv, cv2.INTER_NEAREST)
    ratio = np.divide(proposed, base, out=np.ones_like(z), where=(base > 0) & (proposed > 0))
    with torch.no_grad():
        origin = w.camera[0, :3, 3]
        means.copy_(gpu(origin + (xyz - origin) * ratio[:, None]))
    s.fit(w.rgb, w.depth, w.masks, w.camera, w.anchor, 36, 14, freeze_field=True)
    return s, uv, z * ratio


class Window:
    def __init__(self, args, sid):
        args.sequence = args.sequence_root / ("seq_" + sid)
        (
            self.paths,
            self.fit,
            self.check,
            self.test,
            self.rgb,
            self.K,
            self.depth,
            self.scale,
            self.masks,
            self.xy,
            self.nodes,
            self.tracks,
            self.cycles,
            _,
            self.anchor,
            self.camera_seed,
            self.camera,
            self.legacy,
            _,
        ) = prepare_window(args)
        self.field, self.noise = estimate_track_motion(
            self.nodes, self.tracks, self.cycles, self.depth, self.K, self.camera, self.anchor, self.scale
        )
        self.z0 = sample(self.depth[0], self.xy, cv2.INTER_NEAREST)

    def tri(self, cam, field, cycles=None, tracks=None, masks=None):
        return triangulate_tracks(
            self.xy,
            self.tracks if tracks is None else tracks,
            self.cycles if cycles is None else cycles,
            self.masks if masks is None else masks,
            self.depth[0],
            self.K,
            cam,
            field,
        )


class Reference:
    def __init__(self, w, seq):
        self.first = read_depth(seq, [w.fit[0]], w.depth.shape[1:])[0]
        valid = (self.first > 0) & (w.depth[0] > 0)
        self.units = float(np.median(self.first[valid] / w.depth[0][valid]))
        self.camera = normalize_poses(np.loadtxt(seq / "pose_c2w.txt").reshape(-1, 4, 4), w.fit[0])
        self.camera[:, :3, 3] /= self.units
        self.truth = read_depth(seq, w.test, w.depth.shape[1:])

    def render(self, w, s, field):
        _, state = interpolate_motion(w.fit, w.test, w.camera, field)
        return np.stack([s.capture(p, f)[1] * self.units for p, f in zip(self.camera[w.test], state)])


def ray_scores(truth, renders):
    valid = (truth > 0) & np.isfinite(truth)
    common = valid & np.logical_and.reduce([(p > 0) & np.isfinite(p) for p in renders.values()])
    if not all(m.any() for m in common):
        raise ValueError("Empty shared support in a test frame")
    err = {k: abs(p.astype(float) - truth) for k, p in renders.items()}
    return common, dict(
        valid=int(valid.sum()),
        shared=int(common.sum()),
        coverage=float(common.sum() / valid.sum()),
        mae={k: float(d[common].mean()) for k, d in err.items()},
        correct2_coverage={
            k: float(((d <= 2) & (renders[k] > 0) & valid).sum() / valid.sum()) for k, d in err.items()
        },
        individual_coverage={
            k: float((valid & (p > 0) & np.isfinite(p)).sum() / valid.sum()) for k, p in renders.items()
        },
    )


def diagnose(w, args, out):
    ref = Reference(w, args.sequence)
    _, dis, visible, _, _ = material_subset(
        args.labels / (args.sequence.name + ".npz"), w.xy, w.depth.shape[1:], np.arange(26)
    )
    # All oracle branches get identical RGB correspondences with the same visibility restriction.
    cycles = np.where(visible[w.fit] & visible[0], w.cycles, np.inf)
    sparse, accepted, images = {}, {}, {}
    settings = {
        "rigid": (w.camera, 0 * w.field),
        "EE": (w.camera, w.field),
        "RE": (ref.camera[w.fit], w.field),
        "ER": (w.camera, dis[w.fit] / ref.units),
        "RR": (ref.camera[w.fit], dis[w.fit] / ref.units),
    }
    for k, (cam, field) in settings.items():
        z, ok, agree, errors, angles = w.tri(cam, field, cycles)
        sparse[k] = np.where(ok, z, w.z0)
        accepted[k] = ok
        supports = (
            w.xy[ok],
            z[ok] / w.z0[ok],
            np.where(agree, errors, 0).sum(0)[ok] / agree.sum(0)[ok],
            np.where(agree, angles, 0).max(0)[ok],
        )
        valid = w.masks[0] & (w.depth[0] > 0)
        dense, _, _ = update_depths([supports], 1.0, w.depth[:1], np.ones_like(w.depth[:1]), valid[None])
        images[k] = np.where(valid, dense[0], w.depth[0])
    images["prior"] = w.depth[0]
    sparse["prior"] = w.z0
    target = sample(ref.first, w.xy, cv2.INTER_NEAREST)
    common = (target > 0) & visible[0]
    sparse_common = common & np.logical_and.reduce(list(accepted.values()))
    dmask = (ref.first > 0) & valid
    stages = {}
    renders = {}
    for k, depth in images.items():
        s, uv, cz = fit_surface(w, depth, w.field)
        ct = sample(ref.first, uv, cv2.INTER_NEAREST)
        stages[k] = dict(
            support=int(accepted[k].sum()) if k in accepted else 0,
            sparse_mm=float(abs(sparse[k][common] * ref.units - target[common]).mean()),
            shared_accepted_sparse_mm=float(
                abs(sparse[k][sparse_common] * ref.units - target[sparse_common]).mean()
            )
            if sparse_common.any()
            else None,
            dense_mm=float(abs(depth[dmask] * ref.units - ref.first[dmask]).mean()),
            center_mm=float(abs(cz[ct > 0] * ref.units - ct[ct > 0]).mean()),
        )
        if k in accepted:
            ix, iy = w.xy.astype(int).T
            at = common & accepted[k]
            yx = np.zeros_like(dmask)
            yx[iy[at], ix[at]] = True
            only_spread = dmask & ~yx & (abs(depth - w.depth[0]) > 1e-5 * w.scale)
            gain = abs(w.depth[0] * ref.units - ref.first) - abs(depth * ref.units - ref.first)
            stages[k]["source_audit"] = dict(
                count=int(at.sum()),
                raw_gain_mm=float(
                    np.mean(
                        abs(w.z0[at] * ref.units - target[at]) - abs(sparse[k][at] * ref.units - target[at])
                    )
                )
                if at.any()
                else None,
                propagated_gain_same_nodes_mm=float(gain[yx].mean()) if at.any() else None,
                changed_other_pixels=int(only_spread.sum()),
                propagated_gain_other_pixels_mm=float(gain[only_spread].mean())
                if only_spread.any()
                else None,
            )
        renders[k] = ref.render(w, s, w.field)
    mask, metrics = ray_scores(ref.truth, renders)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "rays.npz", truth=ref.truth, common=mask, **renders)
    write_json(
        out / "summary.json",
        dict(
            stages=stages,
            common_sparse=int(common.sum()),
            shared_accepted=int(sparse_common.sum()),
            surface=metrics,
            scale=ref.units,
        ),
    )
    print(args.sequence.name, stages, metrics["mae"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("diagnose", "evaluate", "feedback"))
    p.add_argument("--sequence-root", type=Path, default=Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test"))
    p.add_argument("--egolite-root", type=Path, default=Path("/mnt/d/ego_motiion_Camera"))
    p.add_argument(
        "--egolite-checkpoint",
        type=Path,
        default=Path("/mnt/d/ego_motiion_Camera/results/egolite/r_v2/best.pth"),
    )
    p.add_argument(
        "--raft-checkpoint",
        type=Path,
        default=Path("/root/.cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth"),
    )
    p.add_argument("--endo", type=Path, default=Path("runs/material_surface_transfer/endo3r"))
    p.add_argument("--labels", type=Path, default=Path("runs/persistent_material_labels"))
    p.add_argument("--output", type=Path, default=Path("runs/material_surface_transfer"))
    p.add_argument("--sequences", nargs="+")
    p.add_argument(
        "--dense-support-retry", action="store_true", help="Separate sensitivity run on a 3-pixel node grid."
    )
    p.set_defaults(start=0, window=26, stride=3, rounds=2)
    args = p.parse_args()
    cv2.setNumThreads(2)
    cohorts = {"diagnose": DIAGNOSTIC, "evaluate": (*SEQUENCES, *EXTENSION), "feedback": EXTENSION}
    for sid in args.sequences or cohorts[args.mode]:
        args.material_step = 3 if args.dense_support_retry else 7
        out = args.output / ("dense_retry" if args.dense_support_retry else args.mode) / ("seq_" + sid)
        try:
            w = Window(args, sid)
        except ValueError as exc:
            if args.mode != "evaluate" or not str(exc).startswith("Insufficient textured reference support"):
                raise
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "failure.json", dict(sequence=sid, grid=args.material_step, reason=str(exc)))
            print(sid, exc, flush=True)
            continue
        if args.mode == "diagnose":
            diagnose(w, args, out)
        elif args.mode == "evaluate":
            from material_surface_validation import evaluate

            evaluate(w, args, out)
        else:
            from material_surface_feedback import feedback

            feedback(w, args, out)


if __name__ == "__main__":
    main()
