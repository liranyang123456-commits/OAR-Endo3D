"""Propagate frozen round-one material-node proposals and replay the shared surfel fit."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from dynamic_scene_study import Surface, geometry_targets, gpu, normalize_poses
from fixed_candidate_study import ARCHIVE, OUT as CANDIDATES, STUDY, ordered
from geometry import project
from inverse_appearance import InverseSurfels
from material_partition_study import PARAMS, partition
from splat import Surfels

ROOT = Path("runs/oracle_propagation")
DEV = "seq_00900346"
RULE = dict(radius_px=14, extras_per_seed=16, annulus_px=2, emergency_k=20,
            delta_threshold_mm=.01, steps=36, seed=15, partition=PARAMS)
ARMS = ("control","single","region","cross")
ZONES = ("interior","boundary","outside")


def load_base(seq):
    report = json.loads((STUDY/seq/"summary.json").read_text())
    units = report["scale_mm"]
    with np.load(Path("runs/endo4_comparison")/seq/"train.npz") as cache:
        rgb,depth,mask,K,camera,scale = [cache[k] for k in ("rgb","depth","mask","K","camera","scale")]
        np.testing.assert_array_equal(cache["fit"],report["fit"])
    with np.load(Path("runs/dynamic_motion_oracle")/seq/"motion_inputs.npz") as inputs:
        xy,nodes = inputs["xy"],inputs["nodes"]
        np.testing.assert_allclose(inputs["estimated_camera"],camera,atol=.002)
    with np.load(STUDY/seq/"displacement.npz") as a:
        np.testing.assert_array_equal(xy,a["xy"])
        motion=np.concatenate((np.zeros_like(a["track"][:1]),a["track"]/units))
        test_state=a["test_track"]/units
    surface=Surface(rgb,depth,mask,K,camera,nodes,motion,float(scale),16000,reference_seed=True)
    uv,_=project(surface.model.params["means"].detach().cpu().numpy(),K,camera[0])
    height,width=depth.shape[1:]
    seed_xy=np.rint(uv).astype(int).clip([0,0],[width-1,height-1])
    saved=InverseSurfels.load(STUDY/seq/"track_surfels.npz",K,depth.shape[1:])
    assert torch.equal(surface.model.groups,saved.groups)
    with torch.no_grad():
        for key,value in saved.params.items():
            surface.model.params[key].copy_(value)
    geometry=partition(depth[0],mask[0]&(depth[0]>0),xy,motion,float(scale))
    test_camera=normalize_poses(np.loadtxt(ARCHIVE/seq/"pose_c2w.txt").reshape(-1,4,4),report["fit"][0])[report["test"]]
    test_camera[:,:3,3]/=units
    fixed=dict(rgb=rgb,depths=depth,masks=mask,poses=camera,anchor=np.zeros(len(nodes)),
               steps=RULE["steps"],seed=RULE["seed"],freeze_field=True)
    return surface,fixed,seed_xy,xy,nodes,motion,geometry,units,test_state,test_camera


def layout(surface, selected, delta, nodes, xy, seed_xy, labels, motion, fixed):
    means=surface.model.params["means"].detach().cpu().numpy()
    classes=np.full(len(means),2,np.uint8)
    target_ids={k:[] for k in ARMS}
    offsets={k:[] for k in ARMS}
    crossing={"other_component":0,"guard":0}
    if not len(selected):
        return target_ids,offsets,classes,crossing
    # Pin exactly the associations used by the earlier geometry_targets implementation.
    dist,match=cKDTree(means).query(nodes[selected])
    eligible=dist<.065*surface.model.depth_scale
    pins,first=np.unique(match[eligible],return_index=True)
    owners=selected[eligible][first]
    for arm in ARMS[1:]:
        target_ids[arm]=pins.tolist()
        offsets[arm]=list(delta[owners].copy())
    if not len(pins):
        return target_ids,offsets,classes,crossing
    distance,nearest=cKDTree(xy[owners]).query(seed_xy)
    valid=fixed["masks"][0][seed_xy[:,1],seed_xy[:,0]]
    unpinned=np.ones(len(means),bool)
    unpinned[pins]=False
    depth=fixed["depths"][0]
    surf_label=labels[seed_xy[:,1],seed_xy[:,0]]
    # training-only motion assigned to each canonical center by the existing node weights
    with torch.no_grad():
        trajectories=np.stack([surface.offsets(gpu(f)).cpu().numpy() for f in motion])
    for index,source in enumerate(owners):
        near=np.flatnonzero((nearest==index)&(distance<=RULE["radius_px"])&valid)
        if not len(near):
            continue
        center=xy[source].astype(int)
        label=labels[center[1],center[0]]
        positions=seed_xy[near]
        # A short pixel segment prevents shortcuts through holes in one connected component.
        t=np.linspace(0,1,2*RULE["radius_px"]+1)
        samples=np.rint(center+(positions-center)[:,None,:]*t[None,:,None]).astype(int)
        line_ok=(labels[samples[:,:,1],samples[:,:,0]]==label).all(1)
        same=(label>0)&(surf_label[near]==label)&line_ok
        z=depth[positions[:,1],positions[:,0]]
        same &= abs(z-depth[center[1],center[0]]) <= PARAMS["depth_span"]*np.minimum(z,depth[center[1],center[0]])
        same &= np.linalg.norm(trajectories[:,near]-motion[:,source,None,:],axis=-1).max(0)<=PARAMS["motion_span"]*surface.model.depth_scale
        classes[near[same]]=0
        classes[near[surf_label[near]==0]]=1
        local=near[same & unpinned[near]]
        local=local[np.lexsort((local,distance[local]))][:RULE["extras_per_seed"]]
        opposite=near[unpinned[near] & (surf_label[near]!=label)]
        available=set(opposite.tolist())
        for a in local:
            shell=int(distance[a]//RULE["annulus_px"])
            options=[b for b in available if int(distance[b]//RULE["annulus_px"])==shell]
            b=min(options,key=lambda j:(surf_label[j]==0,abs(distance[j]-distance[a]),j)) if options else a
            if b!=a:
                available.remove(b)
                crossing["guard" if surf_label[b]==0 else "other_component"]+=1
            shift=delta[source]*(1-distance[a]/(2*RULE["radius_px"]))
            for name,idx in [("region",a),("cross",b)]:
                target_ids[name].append(int(idx))
                offsets[name].append(shift)
    assert len(target_ids["region"])==len(set(target_ids["region"]))==len(set(target_ids["cross"]))
    np.testing.assert_array_equal(offsets["region"],offsets["cross"])
    return target_ids,offsets,classes,crossing


def run(seq):
    out=ROOT/seq
    out.mkdir(parents=True,exist_ok=True)
    base,fixed,seed_xy,xy,nodes,motion,labels,units,fields,cameras=load_base(seq)
    with np.load(CANDIDATES/seq/"audit.npz") as audit:
        selected=np.flatnonzero(audit["selected_oracle"])
        native=len(selected)
        if not native:
            selected=np.sort(ordered(audit["eligible"],audit["gain_mm"])[:RULE["emergency_k"]])
        delta=audit["delta"]
        proposed=int(audit["candidate"].sum())
        eligible=int(audit["eligible"].sum())
    ids,shifts,classes,crossing=layout(base,selected,delta,nodes,xy,seed_xy,labels,motion,fixed)
    saved={f"ids_{k}":np.array(v,dtype=int) for k,v in ids.items()}
    saved.update({f"shift_{k}":np.asarray(v).reshape(-1,3) for k,v in shifts.items()})
    old_targets=geometry_targets(base,nodes,delta,np.isin(np.arange(len(nodes)),selected).astype(float))
    if old_targets is not None:
        np.testing.assert_array_equal(old_targets[0].cpu().numpy(),ids["single"])
        np.testing.assert_allclose(old_targets[1].cpu().numpy(),(base.model.params["means"][ids["single"]]+gpu(shifts_array(shifts["single"]))).detach().cpu().numpy())
    def render(model):
        return np.stack([model.capture(p,f)[1]*units for p,f in zip(cameras,fields)])
    # Region labels are rasterized only once, on the unchanged baseline surface.
    colors=gpu(np.eye(3,dtype=np.float32)[classes])
    with torch.no_grad(),patch.object(base.model,"appearance",return_value=colors):
        zones=np.stack([Surfels.render(base.model,p,offsets=base.offsets(gpu(f)))[0].argmax(-1).cpu().numpy()
                        for p,f in zip(cameras,fields)])
    images={}
    for arm in ARMS:
        key=next((k for k in ARMS if "fit_"+k in images and ids[k]==ids[arm] and np.array_equal(shifts[k],shifts[arm])),None)
        if key is not None:
            for stage in ("direct","fit"):
                images[f"{stage}_{arm}"]=images[f"{stage}_{key}"]
            continue
        model=copy.deepcopy(base)
        targets=None
        if ids[arm]:
            index=torch.as_tensor(ids[arm],device="cuda")
            centers=model.model.params["means"]
            with torch.no_grad():
                before=centers[index].clone()
                after=before+gpu(shifts_array(shifts[arm]))
                centers[index]=after
                images["direct_"+arm]=render(model)
                centers[index]=before
            targets=(index,after)
        else:
            images["direct_"+arm]=render(model)
        model.fit(targets=targets,**fixed)
        images["fit_"+arm]=render(model)
    with np.load(CANDIDATES/seq/"depths.npz") as last:
        truth=last["reference"]
        old_common=last["common"]
        replay=float(abs(images["direct_control"]-last["mapped_control"]).mean())
        if native:
            assert abs(images["direct_single"]-last["mapped_oracle"]).mean()<.0001
    assert replay<.0001
    valid=truth>0
    common=old_common & np.logical_and.reduce([np.isfinite(z)&(z>0) for z in images.values()])
    eps=RULE["delta_threshold_mm"]
    footprint=abs(images["direct_single"]-images["direct_control"])>eps
    result={}
    for stage in ("direct","fit"):
        ctrl=images[stage+"_control"]
        for arm in ARMS:
            key=stage+"_"+arm
            z=images[key]
            err=abs(z.astype(float)-truth)
            gain=abs(ctrl.astype(float)-truth)-err
            changed=abs(z-ctrl)>eps
            masks={"all":common,"original_footprint":common&footprint,
                   **{s:common&(zones==i) for i,s in enumerate(ZONES)}}
            result[key]={"coverage":float((valid&(z>0)).sum()/valid.sum()),"regions":{}}
            for name,mask in masks.items():
                result[key]["regions"][name]=dict(n=int(mask.sum()),mae=float(err[mask].mean()) if mask.any() else None,
                    gain=float(gain[mask].mean()) if mask.any() else None,changed=int((changed&mask).sum()),
                    improved=int(((gain>eps)&mask).sum()),worsened=int(((gain< -eps)&mask).sum()))
    np.savez_compressed(out/"rays.npz",truth=truth,common=common,old_common=old_common,zones=zones,
                        single_footprint=footprint,**images)
    np.savez_compressed(out/"targets.npz",selected=selected,classes=classes,partition=labels,**saved)
    row=dict(sequence=seq,requested_k=native or RULE["emergency_k"],native_k=native,k=len(selected),
             proposed=proposed,eligible=eligible,centers={k:len(v) for k,v in ids.items()},crossing=crossing,
             valid=int(valid.sum()),common=int(common.sum()),original_fraction=float((old_common&footprint).sum()/old_common.sum()),
             replay=replay,metrics=result)
    (out/"summary.json").write_text(json.dumps(row,indent=2,allow_nan=False))
    print(seq,"K",len(selected),"center counts",row["centers"],"cross",crossing,flush=True)
    for arm in ARMS[1:]:
        print(arm,[(stage,result[stage+"_"+arm]["regions"]["all"]["gain"]) for stage in ("direct","fit")],flush=True)


def shifts_array(values):
    return np.array(values,dtype=np.float32)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["development","replication"])
    phase=parser.parse_args().phase
    cv2.setNumThreads(2)
    ROOT.mkdir(exist_ok=True,parents=True)
    protocol=dict(rule=RULE,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    lock=ROOT/"protocol.json"
    if phase=="development":
        run(DEV)
        lock.write_text(json.dumps(protocol,indent=2))
    else:
        assert json.loads(lock.read_text())==protocol,"Replication must use the frozen development implementation"
        for directory in sorted(CANDIDATES.glob("seq_*")):
            if directory.is_dir() and directory.name!=DEV:
                run(directory.name)
