"""Frozen neighborhood-check transfer to the previously unused descending-colon mesh."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import neighborhood_check as direct
import trial_refit_study as trial
from checked_propagation_study import assigned
from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, gpu, image, normalize_poses, prepare_window, propose, read_depth, scene_arguments, verify_updates
from fixed_candidate_study import ARCHIVE, RAFT
from geometry import project
from material_motion import estimate_track_motion
from material_partition_study import partition
from refine import DLNRMatcher
from splat import Surfels

OUT = Path("runs/independent_boundary")
EGO = ARCHIVE.parents[1]
SOURCE = Path("/mnt/e/World_Agent_Enoscopy/datasets/C3VD/desc_mold/desc_mold/desc_mold_core.stl")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trajectory(path):
    poses = np.loadtxt(path).reshape(-1,4,4)[:26]
    rel = normalize_poses(poses, 0)
    return hashlib.sha256(np.rint(rel*1e6).astype("<i8").tobytes()).hexdigest()


def protocol():
    old = [p.stem for p in sorted(Path("runs/persistent_material_labels").glob("seq_*.npz"))]
    meta = {p.parent.name: json.loads(p.read_text()) for p in sorted(ARCHIVE.glob("seq_*/meta.json"))}
    assert len(old) == 14 and all(meta[k].get("organ") != "desc_mold" for k in old)
    cohort = [k for k,m in meta.items() if m.get("organ") == "desc_mold"]
    traces = {k:trajectory(ARCHIVE/k/"pose_c2w.txt") for k in old+cohort}
    assert len(set(traces[k] for k in cohort)) == len(cohort)
    assert not set(traces[k] for k in cohort) & set(traces[k] for k in old)
    prior = json.loads((trial.OUT/"protocol.json").read_text())
    for module, lock in [(trial,prior),(direct,prior["direct_protocol"])]:
        assert digest(Path(module.__file__)) == lock["source_sha256"]
    return dict(cohort=cohort,previous=old,source_mesh=str(SOURCE),mesh_sha256=digest(SOURCE),
                relative_trajectory_sha256=traces,motion_type={k:meta[k]["motion_type"] for k in cohort},
                selector=prior, source_sha256={p:digest(Path(p)) for p in
                ["independent_boundary_study.py","checked_propagation_study.py","oracle_propagation_study.py",
                 "material_partition_study.py","dynamic_scene_study.py","material_motion.py"]},
                eligibility="All test clips on desc_mold; one mesh; first 26 frames; retain all abstentions.",
                endpoint="Clipwise trial minus zero depth MAE on common local guard tissue rays; whole surface secondary.",
                coverage="Valid and within 2 mm divided by all reference tissue rays in each baseline zone.",
                strata="Initial candidates: estimated peak node displacement <1% vs >=1% median prior depth; supported parallax <0.8 vs >=0.8 degrees. Local guard observable if two check views supply votes.",
                controls="Original gate, direct preview, seven-step trial, zero, three fixed random subsets at each preview count. All final fits 36 steps.",
                evaluation="Simulator camera and first-frame tissue scale for evaluation only; per-clip, no ray-level inference.")


def zone_map(base, classes, cameras, fields):
    colors = gpu(np.eye(3,dtype=np.float32)[classes])
    zones = []
    with torch.no_grad(), patch.object(base.model, "appearance", return_value=colors):
        for p,f in zip(cameras,fields):
            blend = Surfels.render(base.model,p,offsets=base.offsets(gpu(f)))[0].cpu().numpy()
            zones.append(np.where(blend.max(-1)>0,blend.argmax(-1),2))
    return np.asarray(zones,np.uint8)


def run(seq, matcher):
    folder = OUT/seq
    folder.mkdir(exist_ok=True)
    args = scene_arguments(argparse.ArgumentParser()).parse_args([
        str(ARCHIVE/seq),str(folder),"--egolite-root",str(EGO),"--egolite-checkpoint",
        str(EGO/"results/egolite/r_v2/best.pth"),"--raft-checkpoint",str(RAFT)])
    (paths,fit,checks,tests,rgb,K,depth,scale,masks,xy,nodes,tracks,cycles,_,anchors,_,camera,_,_) = prepare_window(args)
    motion,noise = estimate_track_motion(nodes,tracks,cycles,depth,K,camera,anchors,scale)
    blank = Surface(rgb,depth,masks,K,camera,nodes,motion,scale,args.points,reference_seed=True)
    uv,_ = project(blank.model.params["means"].detach().cpu().numpy(),K,camera[0])
    shape = depth.shape[1:]
    pixels = np.rint(uv).astype(int).clip([0,0],[shape[1]-1,shape[0]-1])
    fixed = dict(rgb=rgb,depths=depth,masks=masks,poses=camera,anchor=anchors,steps=args.steps,freeze_field=True)
    initial = copy.deepcopy(blank)
    initial.fit(seed=14,**fixed)
    with torch.no_grad():
        for name,value in initial.model.params.items():
            blank.model.params[name].copy_(value)
    del initial
    first,second = checks[::2],checks[1::2]
    dump(folder/"summary.json", dict(fit=fit.tolist(),checks=[first.tolist(),second.tolist()],test=tests.tolist()))
    check_rgb = np.stack([image(paths[i],shape) for i in checks]).astype(np.float32)/255
    held,cycle = reference_tracks(np.concatenate((rgb[:1],check_rgb)),xy,RAFT)
    poses,fields = interpolate_motion(fit,first,camera,motion)
    _,sigma = interpolate_motion(fit,first,camera,noise)
    mid = len(fit)//2
    delta,proposed = propose(blank,nodes,K,camera[mid],motion[mid],matcher)
    front = np.stack([blank.capture(p,f)[1] for p,f in zip(poses,fields)])
    diag = {}
    weights,counts = verify_updates(nodes,xy,delta,proposed,held[1::2],cycle[1::2],poses,fields,sigma,front,K,
                                    agreement=True,diagnostics=diag)
    selected = np.flatnonzero(weights>0)
    print(seq,counts,flush=True)
    labels = partition(depth[0],masks[0]&(depth[0]>0),xy,motion,scale)
    fixed.update(anchor=np.zeros(len(nodes)),seed=15)
    targets,classes = assigned(blank,selected,weights,delta,(nodes,xy,pixels,labels,motion,fixed))
    ids,shift,owners = targets["region"]
    with patch.object(direct,"STUDY",OUT),patch.object(trial,"STUDY",OUT),patch.object(trial,"DIRECT",OUT):
        prior = direct.evidence(blank,fixed,xy,nodes,motion,labels,seq,selected,ids,shift,owners)
        dump(folder/"decisions.json",prior)
        rows = trial.score_candidates(seq,blank,fixed,nodes,xy,motion,labels,selected,ids,shift,owners)
    choices = {k:[r["node"] for r in rows if r[k]["accepted"]] for k in ("direct","trial")}
    choices.update(zero=[],original=selected.tolist())
    for k in ("direct","trial"):
        for seed in direct.CONFIG["random_seeds"]:
            choices[f"{k}_random{seed}"] = np.random.default_rng(seed).choice(selected,len(choices[k]),replace=False).tolist()
    dump(folder/"screen.json",dict(first_gate=counts,choices=choices,rows=rows))
    np.savez_compressed(folder/"proposals.npz",xy=xy,proposed=proposed,weights=weights,shift=delta,
                        relative_motion=np.linalg.norm(motion,axis=-1).max(0)/scale,**diag)
    # Finish every training-frame fit before opening reference depths or scoring cameras.
    fits = {key:trial.fit_subset(blank,fixed,ids,shift,np.isin(owners,key)) for key in
            sorted({tuple(sorted(c)) for c in choices.values()})}
    ref0 = read_depth(args.sequence,[fit[0]],shape)[0]
    valid = (ref0>0)&(depth[0]>0)
    if valid.sum()<100:
        raise ValueError("Insufficient scale reference")
    units = float(np.median(ref0[valid]/depth[0][valid]))
    cameras = normalize_poses(np.loadtxt(args.sequence/"pose_c2w.txt").reshape(-1,4,4),fit[0])[tests]
    cameras[:,:3,3] /= units
    _,states = interpolate_motion(fit,tests,camera,motion)
    gt = read_depth(args.sequence,tests,shape)
    rendered = {key:np.stack([m.capture(p,f)[1]*units for p,f in zip(cameras,states)]) for key,m in fits.items()}
    images = {arm:rendered[tuple(sorted(c))] for arm,c in choices.items()}
    common = (gt>0)&np.logical_and.reduce([np.isfinite(v)&(v>0) for v in rendered.values()])
    zones = zone_map(blank,classes,cameras,states)
    np.savez_compressed(folder/"rays.npz",reference=gt,common=common,zones=zones,units=units,**images)
    print(seq,"complete",len(selected),len(choices["direct"]),len(choices["trial"]),common.sum(),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    lock = OUT/"protocol.json"
    spec = protocol()
    if lock.exists():
        assert spec == json.loads(lock.read_text())
    else:
        dump(lock,spec)
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"),Path(".local/checkpoints/DLNR_Middlebury.pth"),10)
    for clip in spec["cohort"]:
        if not (OUT/clip/"rays.npz").exists():
            run(clip,matcher)
