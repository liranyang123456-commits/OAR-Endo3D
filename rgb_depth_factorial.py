"""First-frame RGB triangulation and a fixed-camera depth x motion factorial."""
import argparse
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
import torch

from dynamic_motion import interpolate_motion
from dynamic_scene_study import Surface, gpu, normalize_poses, prepare_window, read_depth
from geometry import project, sample
from inverse_scene_study import write_json
from material_motion import estimate_track_motion
from material_stage_attribution import SEQUENCES
from pose_refine import update_depths


def triangulate_tracks(xy, tracks, cycles, masks, depth, K, cameras, field=None):
    """Solve for the reference depth with optional frame-specific world displacements."""
    if field is None:
        field = np.zeros((*tracks.shape[:2], 3))
    inv = np.linalg.inv(K)
    source = cameras[0, :3, 3]
    rays = (np.c_[xy, np.ones(len(xy))] @ inv.T) @ cameras[0, :3, :3].T
    z0 = sample(depth, xy, cv2.INTER_NEAREST)
    source_ok = (z0 > 0) & (sample(masks[0].astype('uint8'), xy) > 0)
    prior_points = source + rays * z0[:, None]
    candidates, angles = [], []
    for target, cycle, pose, mask, delta in zip(tracks[1:], cycles[1:], cameras[1:], masks[1:], field[1:]):
        bearing = np.c_[target, np.ones(len(xy))] @ inv.T
        a = rays @ pose[:3, :3]
        b = (source + delta - pose[:3, 3]) @ pose[:3, :3]
        # Solve the two pinhole equations with depth constrained to a source ray.
        design = a[:, :2] - bearing[:, :2] * a[:, 2:]
        rhs = bearing[:, :2] * b[:, 2:] - b[:, :2]
        z = (design * rhs).sum(1) / np.maximum((design**2).sum(1), 1e-12)
        uv, target_z = project(source + rays * z[:, None] + delta, K, pose)
        view = prior_points + delta - pose[:3, 3]
        angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(rays, view), axis=1), (rays*view).sum(1)))
        ok = (source_ok & (cycle < 1.4) & (sample(mask.astype('uint8'), target, cv2.INTER_NEAREST) > 0)
              & (angle > .9) & (target_z > 0) & (z > .4*z0) & (z < 2.5*z0)
              & (np.linalg.norm(uv-target, axis=1) < 2.4))
        candidates.append(np.where(ok, z, np.nan))
        angles.append(angle)
    zs = np.stack(candidates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(zs, axis=0)
        agree = np.abs(zs-median) < .15*median
        z = np.nanmedian(np.where(agree, zs, np.nan), axis=0)
    errors = []
    for i, (pose, target) in enumerate(zip(cameras[1:], tracks[1:])):
        uv, tz = project(source + rays*z[:, None] + field[i+1], K, pose)
        error = np.linalg.norm(uv-target, axis=1)
        agree[i] &= (error < 2.4) & (tz > 0)
        errors.append(error)
    good = agree.sum(0) >= 2
    return z, good, agree, np.stack(errors), np.stack(angles)


def first_frame_depth(xy, tracks, cycles, masks, depth, K, cameras):
    z, good, agree, errors, angles = triangulate_tracks(xy, tracks, cycles, masks, depth, K, cameras)
    source = cameras[0, :3, 3]
    rays = (np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(K).T) @ cameras[0, :3, :3].T
    z0 = sample(depth, xy, cv2.INTER_NEAREST)
    count = int(good.sum())
    support = (xy[good], z[good]/z0[good],
               np.where(agree, errors, 0).sum(0)[good]/agree.sum(0)[good],
               np.where(agree, angles, 0).max(0)[good])
    valid = masks[0] & (depth > 0)
    dense, _, stats = update_depths([support], 1., depth[None], np.ones_like(depth[None]), valid[None])
    refined = np.where(valid, dense[0], depth)
    # Score both depths on exactly the same accepted training correspondences.
    # This diagnostic is conditioned on acceptance and is not a validation score.
    selected = agree & good[None]
    reprojection = {}
    for key, image in [('prior', depth), ('rgb', refined)]:
        points = source + rays * sample(image, xy, cv2.INTER_NEAREST)[:, None]
        residuals = np.stack([np.linalg.norm(project(points, K, pose)[0] - target, axis=1)
                              for pose, target in zip(cameras[1:], tracks[1:])])
        reprojection[key] = float(np.median(residuals[selected])) if selected.any() else None
    return refined, dict(nodes=len(xy), supported=count, accepted_observations=int(selected.sum()),
                         median_reprojection_px=reprojection, **stats['frame_depth_support'][0])


def fit_cells(rgb, depths, masks, K, camera, nodes, fields, scale, anchors, refined):
    models = {}
    for motion, field in fields.items():
        for init in ('prior', 'rgb'):
            s = Surface(rgb, depths, masks, K, camera, nodes, field, scale, 16000, reference_seed=True)
            means = s.model.params['means']
            xyz = means.detach().cpu().numpy()
            uv, z = project(xyz, K, camera[0])
            prior = sample(depths[0], uv, cv2.INTER_NEAREST)
            updated = sample(refined, uv, cv2.INTER_NEAREST)
            ratio = np.divide(updated, prior, out=np.ones_like(z), where=(prior > 0) & (updated > 0))
            if init == 'rgb':
                center = camera[0, :3, 3]
                with torch.no_grad():
                    means.copy_(gpu(center + (xyz-center)*ratio[:, None]))
            s.fit(rgb, depths, masks, camera, anchors, 36, 14, freeze_field=True)
            models[init+'_'+motion] = s
    return models, dict(centers=len(z), changed_centers=int((np.abs(ratio-1) > 1e-5).sum()))


def score(renders, truth, mask):
    if not mask.any():
        raise ValueError("Empty common ray support")
    mae = {k: float(np.abs(z[mask].astype(float)-truth[mask]).mean()) for k, z in renders.items()}
    gains = {k[:-4]: v-mae[k[:-4]+'_track'] for k, v in mae.items() if k.endswith('_ego')}
    return dict(rays=int(mask.sum()), mae_mm=mae, motion_gain_mm=gains,
                interaction_mm=gains['rgb']-gains['prior'])


def run(args, sid):
    args.sequence = args.sequence_root / ('seq_'+sid)
    (_, fit, checks, tests, rgb, K, depths, scale, masks, xy, nodes, tracks, cycles, _, anchors, _,
     camera, legacy, _) = prepare_window(args)
    improved, _ = estimate_track_motion(nodes, tracks, cycles, depths, K, camera, anchors, scale)
    fields = {'ego': legacy, 'track': improved}
    refined, stats = first_frame_depth(xy, tracks, cycles, masks, depths[0], K, camera)
    models, seed_stats = fit_cells(rgb, depths, masks, K, camera, nodes, fields, scale, anchors, refined)

    # Evaluation boundary: first access to simulator labels and previous diagnostic outputs.
    shape = depths.shape[1:]
    first = read_depth(args.sequence, [fit[0]], shape)[0]
    valid = (first > 0) & (depths[0] > 0)
    units = float(np.median(first[valid]/depths[0][valid]))
    actual = normalize_poses(np.loadtxt(args.sequence/'pose_c2w.txt').reshape(-1, 4, 4), fit[0])[tests]
    actual[:, :3, 3] /= units
    truth = read_depth(args.sequence, tests, shape)
    renders = {}
    for name, s in models.items():
        _, state = interpolate_motion(fit, tests, camera, fields[name.split('_')[1]])
        renders[name] = np.stack([s.capture(cam, f)[1]*units for cam, f in zip(actual, state)])
    valid_test = (truth > 0) & np.isfinite(truth)
    common = valid_test & np.logical_and.reduce([(z > 0) & np.isfinite(z) for z in renders.values()])
    old = args.archive / args.sequence.name
    prior_report = json.loads((old/'summary.json').read_text())
    np.testing.assert_array_equal(prior_report['fit'], fit)
    np.testing.assert_array_equal(prior_report['test'], tests)
    with np.load(old/'stage_depths.npz') as a:
        np.testing.assert_array_equal(a['reference'], truth)
        nested = common & a['sensitivity_common']
        refs = {'oracle_'+m: a['refdepth_fit_'+m] for m in fields}
        replay = {m: float(np.abs(a['replay_fit_'+m][nested] - renders['prior_'+m][nested]).mean()) for m in fields}
    if not all(np.all(np.isfinite(z[nested]) & (z[nested] > 0)) for z in refs.values()):
        raise ValueError("Invalid archived depth on nested support")
    tissue = valid & masks[0]
    result = dict(sequence=sid, fit=fit.tolist(), test=tests.tolist(), excluded_checks=checks.tolist(),
                  steps=36, seed=14, scale_mm=units, support=stats, **seed_stats,
                  valid_rays=int(valid_test.sum()), primary=score(renders, truth, common),
                  nested=score(dict(renders, **refs), truth, nested), archived_baseline_difference_mm=replay,
                  first_mae_mm={k: float(np.abs(z[tissue]*units-first[tissue]).mean())
                                for k,z in [('prior',depths[0]),('rgb',refined)]})
    out = args.output / args.sequence.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'evaluation.npz', reference=truth, common=common, nested=nested,
                        first_prior=depths[0], first_rgb=refined, fit=fit, tests=tests, camera=camera,
                        **renders, **refs)
    write_json(out/'summary.json', result)
    print(sid, stats, result['primary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence_root', type=Path)
    parser.add_argument('--egolite-root', required=True, type=Path)
    parser.add_argument('--egolite-checkpoint', required=True, type=Path)
    parser.add_argument('--raft-checkpoint', required=True, type=Path)
    parser.add_argument('--archive', type=Path, default=Path('runs/material_stage_attribution'))
    parser.add_argument('--output', type=Path, default=Path('runs/rgb_depth_factorial'))
    parser.add_argument('--sequences', choices=SEQUENCES, nargs='+', default=SEQUENCES)
    parser.set_defaults(start=0, window=26, stride=3, rounds=2)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for sid in args.sequences:
        run(args, sid)
