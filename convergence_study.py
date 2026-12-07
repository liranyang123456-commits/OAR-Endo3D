"""Paired continuous trajectories with identical fit frames, seed centers and budgets."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from endo4_comparison import fit_and_render

STEPS = (36, 108, 360, 720)
SEEDS = (14, 27, 53)
ROOT = Path("runs/convergence")
EGO = Path("/mnt/d/ego_motiion_Camera")
ARCHIVE = EGO / "sim_data_abs/test"
STUDY = Path("runs/persistent_material_study")


def run(clip, seed, arm):
    import torch
    from dynamic_scene_study import Surface, normalize_poses, prepare_window
    from dynamic_motion import interpolate_motion
    from material_motion import estimate_track_motion

    seq = clip["sequence"]
    folder = ROOT / seq / str(seed) / arm
    folder.mkdir(parents=True, exist_ok=True)

    def save(step, depth):
        if depth.shape != (len(clip["test"]), 256, 320) or not np.isfinite(depth).all():
            raise ValueError(f"Invalid held-out depth at {step}")
        dest = folder / f"{step}.npz"
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp, depth=depth, fit=clip["fit"], test=clip["test"], seed=seed, step=step
        )
        os.replace(tmp, dest)

    if all((folder / f"{s}.npz").exists() for s in STEPS):
        return
    if arm == "endo4":
        args = SimpleNamespace(
            archive=ARCHIVE,
            upstream=Path(".local/Endo-4DGS"),
            coarse=9,
            fine=STEPS[-1] - 9,
        )
        fit_and_render(
            args,
            clip,
            Path("runs/endo4_comparison") / seq,
            seed=seed,
            checkpoints=STEPS,
            on_checkpoint=save,
        )
        return

    args = SimpleNamespace(
        start=0,
        window=26,
        stride=3,
        rounds=2,
        sequence=ARCHIVE / seq,
        egolite_root=EGO,
        egolite_checkpoint=EGO / "results/egolite/r_v2/best.pth",
        raft_checkpoint=Path(
            "/root/.cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth"
        ),
    )
    (
        paths,
        fit,
        checks,
        test,
        rgb,
        K,
        depths,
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
    ) = prepare_window(args)
    np.testing.assert_array_equal(fit, clip["fit"])
    np.testing.assert_array_equal(test, clip["test"])
    with np.load(Path("runs/endo4_comparison") / seq / "train.npz") as cache:
        np.testing.assert_allclose(depths, cache["depth"], rtol=1e-4, atol=2e-3)
        np.testing.assert_allclose(poses, cache["camera"], rtol=1e-4, atol=2e-3)
    field, noise = estimate_track_motion(
        nodes, tracks, cycles, depths, K, poses, anchors, scale
    )
    model = Surface(
        rgb,
        depths,
        masks,
        K,
        poses,
        nodes,
        field,
        scale,
        clip["protocol"]["points"],
        reference_seed=True,
    )
    _, test_field = interpolate_motion(fit, test, poses, field)
    units = clip["scale_mm"]
    test_poses = normalize_poses(
        np.loadtxt(args.sequence / "pose_c2w.txt").reshape(-1, 4, 4), fit[0]
    )[test]
    test_poses[:, :3, 3] /= units

    @torch.no_grad()
    def snapshot(step):
        if step in STEPS:
            save(
                step,
                np.stack(
                    [
                        model.capture(c, d)[1] * units
                        for c, d in zip(test_poses, test_field)
                    ]
                ),
            )

    updates = {}
    if arm == "verified":
        from dynamic_scene_study import image, propose, verify_updates, geometry_targets
        from dynamic_motion import reference_tracks
        from refine import DLNRMatcher

        checkpose, checkfield = interpolate_motion(fit, checks, poses, field)
        _, checknoise = interpolate_motion(fit, checks, poses, noise)
        checkrgb = (
            np.stack([image(paths[i], depths.shape[1:]) for i in checks]).astype(
                "float32"
            )
            / 255
        )
        observed, cycle = reference_tracks(
            np.concatenate([rgb[:1], checkrgb]), xy, args.raft_checkpoint
        )
        matcher = DLNRMatcher(
            Path(".local/vendor/gs2mesh"),
            Path(".local/checkpoints/DLNR_Middlebury.pth"),
            10,
        )

        @torch.no_grad()
        def refresh(round_index):
            # Keep the proposal tissue state fixed; the two verification groups are disjoint.
            mid = len(fit) // 2
            delta, candidates = propose(
                model, nodes, K, poses[mid], field[mid], matcher
            )
            ix = np.arange(round_index, len(checks), 2)
            visibility = np.stack(
                [model.capture(checkpose[i], checkfield[i])[1] for i in ix]
            )
            w, audit = verify_updates(
                nodes,
                xy,
                delta,
                candidates,
                observed[1:][ix],
                cycle[1:][ix],
                checkpose[ix],
                checkfield[ix],
                checknoise[ix],
                visibility,
                K,
                agreement=True,
            )
            (folder / f"round_{round_index + 1}.json").write_text(
                json.dumps(audit, indent=2)
            )
            return geometry_targets(model, nodes, delta, w)

        updates = {37: lambda: refresh(0), 109: lambda: refresh(1)}
    model.fit(
        rgb,
        depths,
        masks,
        poses,
        anchors,
        STEPS[-1],
        seed,
        freeze_field=True,
        after_step=snapshot,
        target_updates=updates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("endo4", "track", "verified"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--clip")
    args = parser.parse_args()
    clips = json.loads((STUDY / "summary.json").read_text())["sequences"]
    for seed in [args.seed] if args.seed is not None else SEEDS:
        for clip in clips:
            if args.clip and args.clip != clip["sequence"]:
                continue
            print(args.arm, seed, clip["sequence"], flush=True)
            run(clip, seed, args.arm)
