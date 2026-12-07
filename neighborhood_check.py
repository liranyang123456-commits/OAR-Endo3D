"""Inspect the local depth footprint of a virtual proposal using separately reserved RGB frames."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from checked_propagation_study import OUT as PREVIOUS
from dynamic_motion import interpolate_motion, neighbors, reference_tracks
from dynamic_scene_study import gpu, image
from fixed_candidate_study import ARCHIVE, RAFT, STUDY
from geometry import project, sample
from oracle_propagation_study import DEV, ROOT as ORACLE, RULE, load_base

OUT = Path("runs/neighborhood_check")
CONFIG = dict(radius=RULE["radius_px"], min_pixels=3, min_views=2, parallax_deg=.8,
              z_tolerance=.09, relative_depth_change=.0001, random_seeds=[14,27,53])
STAGES = ("direct","fit")


def signed_votes(scores, support, zone):
    medians, counts = [], []
    for s, valid in zip(scores,support):
        ok = valid & zone
        counts.append(int(ok.sum()))
        medians.append(float(np.median(s[ok])) if counts[-1]>=CONFIG["min_pixels"] else None)
    return medians,counts


def evidence(base, fixed, xy, nodes, motion, labels, seq, selected, idx, shift, owner):
    if not len(selected):
        return []
    report = json.loads((STUDY/seq/"summary.json").read_text())
    fit, first_checks, checks, test = map(np.array,(report["fit"],*report["checks"],report["test"]))
    assert len(set.intersection(set(checks),set(np.r_[fit,first_checks,test])))==0
    poses, fields = interpolate_motion(fit,checks,fixed["poses"],motion)
    K = base.model.K[0].detach().cpu().numpy()
    refpose=fixed["poses"][0]
    shape=labels.shape
    frame_images=np.stack([image(ARCHIVE/seq/"color"/f"{i:06}.png",shape) for i in checks])/255.
    before=base.capture(refpose,motion[0])[1]
    yy,xx=np.indices(shape)
    union=np.zeros(shape,bool)
    for cx,cy in xy[selected]:
        union |= (xx-cx)**2+(yy-cy)**2 <= CONFIG["radius"]**2
    # Reserve different track locations from all original material-node centers.
    union[xy[:,1].astype(int),xy[:,0].astype(int)]=False
    valid_ref=fixed["masks"][0] & (before>0)
    y,x=np.where(union&valid_ref)
    pixels=np.column_stack((x,y))
    z0=before[y,x]
    directions=np.c_[pixels,np.ones(len(x))] @ np.linalg.inv(K).T @ refpose[:3,:3].T
    xyz=refpose[:3,3]+directions*z0[:,None]
    tracks,cycle=reference_tracks(np.concatenate((fixed["rgb"][:1],frame_images)).astype(np.float32),pixels,RAFT)
    # The baseline material association stays fixed when its reference-ray depth changes.
    ids,w=neighbors(nodes,xyz)
    cameras=[]; rays=[]
    for i,(p,field) in enumerate(zip(poses,fields)):
        local=field[ids]
        offset=(local*w[:,:,None]).sum(1)
        spread=np.sqrt((w*((local-offset[:,None])**2).sum(-1)).sum(1))
        q=xyz+offset
        uv,z=project(q,K,p)
        err=np.linalg.norm(uv-tracks[i+1],axis=1)
        front=base.capture(p,field)[1]
        surface_z=sample(front,uv,cv2.INTER_NEAREST)
        valid=(z>0)&(surface_z>0)&(abs(surface_z-z)<CONFIG["z_tolerance"]*z)&np.isfinite(err)
        # Robust residual scale over reserved local RGB tracks; no adjustment of camera parameters.
        noise=float(np.clip(np.median(err[valid]),.7,12)) if valid.any() else 12.
        sigma=np.sqrt(.8**2+noise**2+cycle[i+1]**2+(K[0,0]*spread/np.maximum(z,.001))**2)
        cameras.append((p,q,tracks[i+1],err,sigma,valid&(err<2.5*noise+4),front))
        ray=q-p[:3,3]
        rays.append(ray/np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-9))
    rows=[]
    centers=base.model.params["means"]
    for node in selected:
        use=owner==node
        index=torch.as_tensor(idx[use],device="cuda")
        with torch.no_grad():
            original=centers[index].clone()
            try:
                centers[index]=original+gpu(shift[use])
                after=base.capture(refpose,motion[0])[1]
            finally:
                centers[index]=original
        radius=((pixels-xy[node])**2).sum(1)<=CONFIG["radius"]**2
        lab=labels[y,x]
        node_label=labels[int(xy[node,1]),int(xy[node,0])]
        interior=radius & (lab>0)&(lab==node_label)
        guard=radius & (lab==0)
        z1=after[y,x]
        changed=(abs(z1-z0)>CONFIG["relative_depth_change"]*z0)&(z1>0)
        delta=directions*(z1-z0)[:,None]
        scores,support=[],[]
        for p,q,obs,e,sigma,valid,front in cameras:
            uv,z=project(q+delta,K,p)
            surface_z=sample(front,uv,cv2.INTER_NEAREST)
            s=(e-np.linalg.norm(uv-obs,axis=1))/sigma
            scores.append(s)
            support.append(valid&changed&np.isfinite(s)&(z>0)&(surface_z>0)&
                           (abs(surface_z-z)<CONFIG["z_tolerance"]*z))
        stereo=np.zeros_like(support,dtype=bool)
        for i in range(len(rays)):
            for j in range(i):
                ok=support[i]&support[j]&((rays[i]*rays[j]).sum(1)<=np.cos(np.deg2rad(CONFIG["parallax_deg"])))
                stereo[i]|=ok
                stereo[j]|=ok
        inside,ni=signed_votes(scores,stereo,interior)
        edge,ne=signed_votes(scores,stereo,guard)
        iv=[s for s in inside if s is not None]
        ev=[s for s in edge if s is not None]
        inner_ok=sum(s>0 for s in iv)>=CONFIG["min_views"]
        # No exposed guard in the local aperture requires only the interior test.
        # If a guard is present, an unobservable guard causes abstention.
        lost=int(np.count_nonzero(guard&(z1<=0)))
        guard_ok=not guard.any() or (len(ev)>=CONFIG["min_views"] and min(ev)>=0 and not lost)
        rows.append(dict(node=int(node),centers=int(use.sum()),interior_counts=ni,boundary_counts=ne,
                         interior_votes=inside,boundary_votes=edge,boundary_present=bool(guard.any()),
                         lost_boundary=lost,interior_pass=bool(inner_ok),boundary_pass=bool(guard_ok),
                         accepted=bool(inner_ok and guard_ok)))
    return rows


def run(seq):
    folder=OUT/seq
    folder.mkdir(exist_ok=True)
    base,fixed,_,xy,nodes,motion,labels,units,fields,cameras=load_base(seq)
    with np.load(PREVIOUS/seq/"targets.npz") as t:
        selected,idx,shift,owner=[t[k] for k in ("real","checked_region_centers","checked_region_shift","checked_region_owners")]
    rows=evidence(base,fixed,xy,nodes,motion,labels,seq,selected,idx,shift,owner)
    (folder/"decisions.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    full=[r["node"] for r in rows if r["accepted"]]
    choices=dict(interior=[r["node"] for r in rows if r["interior_pass"]],neighborhood=full)
    for seed in CONFIG["random_seeds"]:
        choices[f"random{seed}"]=np.random.default_rng(seed).choice(selected,len(full),replace=False).tolist()
    cache={}; images={}
    def render(model):
        return np.stack([model.capture(p,f)[1]*units for p,f in zip(cameras,fields)])
    with np.load(PREVIOUS/seq/"rays.npz") as prev:
        for arm,choice in choices.items():
            key=tuple(sorted(choice))
            if key not in cache:
                if not choice or set(choice)==set(selected):
                    old="checked_region" if choice else "zero"
                    cache[key]=[prev[f"{s}_{old}"] for s in STAGES]
                else:
                    model=copy.deepcopy(base)
                    take=np.isin(owner,choice)
                    ids=torch.as_tensor(idx[take],device="cuda")
                    means=model.model.params["means"]
                    with torch.no_grad():
                        start=means[ids].clone()
                        end=start+gpu(shift[take])
                        means[ids]=end
                        direct=render(model)
                        means[ids]=start
                    model.fit(targets=(ids,end),**fixed)
                    cache[key]=[direct,render(model)]
            for s,z in zip(STAGES,cache[key]):
                images[f"{s}_{arm}"]=z
        common=prev["common"]&np.logical_and.reduce([np.isfinite(v)&(v>0) for v in images.values()])
    np.savez_compressed(folder/"rays.npz",common=common,**images)
    (folder/"choices.json").write_text(json.dumps(choices,indent=2))
    print(seq,len(selected),"interior",len(choices["interior"]),"dual",len(full),int(common.sum()),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["development","replication"])
    phase=parser.parse_args().phase
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert digest("oracle_propagation_study.py")==json.loads((ORACLE/"protocol.json").read_text())["source_sha256"]
    assert digest("checked_propagation_study.py")==json.loads((PREVIOUS/"protocol.json").read_text())["source_sha256"]
    protocol=dict(parameters=CONFIG,source_sha256=digest(__file__),check_frames=[5,13,21],stages=STAGES)
    protocol=json.loads(json.dumps(protocol))
    path=OUT/"protocol.json"
    if phase=="development":
        path.write_text(json.dumps(protocol,indent=2))
        run(DEV)
    else:
        assert protocol==json.loads(path.read_text())
        for p in sorted(PREVIOUS.glob("seq_*")):
            if p.name!=DEV:
                run(p.name)
