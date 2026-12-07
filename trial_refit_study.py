"""Score isolated trial refits on held-back RGB, then refit each chosen subset from scratch."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dynamic_motion import interpolate_motion, neighbors, reference_tracks
from dynamic_scene_study import gpu, image
from fixed_candidate_study import ARCHIVE, RAFT, STUDY
from geometry import project, sample
from neighborhood_check import CONFIG, OUT as DIRECT, PREVIOUS, signed_votes
from oracle_propagation_study import DEV, load_base

OUT=Path("runs/trial_refit")
TRIAL_STEPS=7  # A single pass over the seven fit frames; no choice based on deletion outcomes.


def fit_subset(base, fixed, target_ids, shift, keep):
    model=copy.deepcopy(base)
    target=None
    if keep.any():
        ids=torch.as_tensor(target_ids[keep],device="cuda")
        target=ids,model.model.params["means"][ids].detach()+gpu(shift[keep])
    model.fit(targets=target,**fixed)
    return model


class CheckViews:
    """Normalized projected residuals relative to a stage-matched zero-target surface."""
    def __init__(self, model, fixed, nodes, motion, labels, pixels, tracks, cycle, poses, fields, aperture):
        self.pixels=pixels
        self.labels=labels
        self.y,self.x=pixels[:,1],pixels[:,0]
        K=self.K=model.model.K[0].cpu().numpy()
        ref=fixed["poses"][0]
        self.z=model.capture(ref,motion[0])[1][self.y,self.x]
        self.directions=np.c_[pixels,np.ones(len(pixels))] @ np.linalg.inv(K).T @ ref[:3,:3].T
        xyz=ref[:3,3]+self.directions*self.z[:,None]
        ids,w=neighbors(nodes,xyz)
        self.views=[]
        self.rays=[]
        for i,(p,f) in enumerate(zip(poses,fields)):
            local=f[ids]
            offset=(local*w[:,:,None]).sum(1)
            spread=np.sqrt((w*((local-offset[:,None])**2).sum(-1)).sum(1))
            q=xyz+offset
            uv,z=project(q,K,p)
            obs=tracks[i+1]
            err=np.linalg.norm(uv-obs,axis=1)
            front=model.capture(p,f)[1]
            surf=sample(front,uv,cv2.INTER_NEAREST)
            good=(self.z>0)&(z>0)&(surf>0)&(abs(surf-z)<CONFIG["z_tolerance"]*z)&np.isfinite(err)
            local_noise=err[good&aperture]
            noise=float(np.clip(np.median(local_noise),.7,12)) if len(local_noise) else 12.
            sigma=np.sqrt(.8**2+noise**2+cycle[i+1]**2+(K[0,0]*spread/np.maximum(z,.001))**2)
            self.views.append((p,q,obs,err,sigma,good&(err<2.5*noise+4),front))
            ray=q-p[:3,3]
            self.rays.append(ray/np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-9))
        self.pairs=[(i,j,(self.rays[i]*self.rays[j]).sum(1)<=np.cos(np.deg2rad(CONFIG["parallax_deg"])))
                    for i in range(len(poses)) for j in range(i)]

    def score(self, after, center):
        z1=after[self.y,self.x]
        diff=z1-self.z
        changed=abs(diff)>CONFIG["relative_depth_change"]*self.z
        proposed=self.directions*diff[:,None]
        scores,support=[],[]
        for p,q,obs,err,sigma,good,front in self.views:
            uv,z=project(q+proposed,self.K,p)
            surf=sample(front,uv,cv2.INTER_NEAREST)
            s=(err-np.linalg.norm(uv-obs,axis=1))/sigma
            scores.append(s)
            support.append(good&(z1>0)&np.isfinite(s)&(z>0)&(surf>0)&(abs(surf-z)<CONFIG["z_tolerance"]*z))
        paired=np.zeros_like(support,dtype=bool)
        for i,j,angle in self.pairs:
            both=support[i]&support[j]&angle
            paired[i]|=both
            paired[j]|=both
        radius=(((self.pixels-center)**2).sum(1)<=CONFIG["radius"]**2)&(self.z>0)
        label=self.labels[self.y,self.x]
        interior=radius&(label>0)&(label==self.labels[int(center[1]),int(center[0])])
        boundary=radius&(label==0)
        inn,ni=signed_votes(scores,paired&changed,interior)
        edge,ne=signed_votes(scores,paired&changed,boundary)
        # Whole-image diagnostic: changed-ray gains divided by all paired observable rays.
        # This is an independent image-domain sign estimate, not used to relax the guard.
        whole=[float(s[ok&changed].sum()/ok.sum()) if ok.sum()>=CONFIG["min_pixels"] else None
               for s,ok in zip(scores,paired)]
        iv=[v for v in inn if v is not None]
        ev=[v for v in edge if v is not None]
        detected=any(v<0 for v in ev)
        lost=int((boundary&(z1<=0)).sum())
        ipass=sum(v>0 for v in iv)>=2
        epass=not boundary.any() or (len(ev)>=2 and not detected and not lost)
        return dict(inside=inn,edge=edge,whole=whole,inside_pixels=ni,edge_pixels=ne,
                    whole_pixels=paired.sum(1).tolist(),edge_present=bool(boundary.any()),lost=lost,
                    accepted=bool(ipass and epass),inside_pass=bool(ipass),edge_pass=bool(epass))


def score_candidates(seq,base,fixed,nodes,xy,motion,labels,selected,ids,shift,owners):
    if not len(selected):
        return []
    report=json.loads((STUDY/seq/"summary.json").read_text())
    fit,original,checks,test=map(np.array,(report["fit"],*report["checks"],report["test"]))
    assert len(fit)==TRIAL_STEPS and checks.tolist()==[5,13,21] and not set(checks)&set(np.r_[fit,original,test])
    poses,fields=interpolate_motion(fit,checks,fixed["poses"],motion)
    check_rgb=np.stack([image(ARCHIVE/seq/"color"/f"{i:06}.png",labels.shape) for i in checks])/255.
    trial=dict(fixed,steps=TRIAL_STEPS)
    neutral=fit_subset(base,trial,ids,shift,np.zeros(len(ids),bool))
    ref=fixed["poses"][0]
    mask=fixed["masks"][0].copy()
    mask &= (base.capture(ref,motion[0])[1]>0)|(neutral.capture(ref,motion[0])[1]>0)
    mask[xy[:,1].astype(int),xy[:,0].astype(int)]=False
    y,x=np.where(mask)
    px=np.c_[x,y]
    aperture=np.logical_or.reduce([((px-c)**2).sum(1)<=CONFIG["radius"]**2 for c in xy[selected]])
    tracks,cycle=reference_tracks(np.concatenate((fixed["rgb"][:1],check_rgb)).astype(np.float32),px,RAFT)
    kwargs=(fixed,nodes,motion,labels,px,tracks,cycle,poses,fields,aperture)
    scorers={k:CheckViews(m,*kwargs) for k,m in (("direct",base),("trial",neutral))}
    rows=[]
    for node in selected:
        keep=owners==node
        index=torch.as_tensor(ids[keep],device="cuda")
        means=base.model.params["means"]
        with torch.no_grad():
            original=means[index].clone()
            try:
                means[index]=original+gpu(shift[keep])
                direct=base.capture(ref,motion[0])[1]
            finally:
                means[index]=original
        candidate=fit_subset(base,trial,ids,shift,keep)
        preview=candidate.capture(ref,motion[0])[1]
        rows.append(dict(node=int(node),direct=scorers["direct"].score(direct,xy[node]),
                         trial=scorers["trial"].score(preview,xy[node])))
    prior=json.loads((DIRECT/seq/"decisions.json").read_text())
    assert [r["node"] for r in rows]==[r["node"] for r in prior]
    for row,old in zip(rows,prior):
        assert row["direct"]["accepted"]==old["accepted"]
        for src,dst in (("inside","interior_votes"),("edge","boundary_votes")):
            arr=lambda a:np.array([np.nan if v is None else v for v in a])
            np.testing.assert_allclose(arr(row["direct"][src]),arr(old[dst]),atol=5e-5,rtol=.001,equal_nan=True)
    return rows


def run(seq):
    folder=OUT/seq
    folder.mkdir(exist_ok=True)
    base,fixed,_,xy,nodes,motion,labels,units,fields,cameras=load_base(seq)
    with np.load(PREVIOUS/seq/"targets.npz") as t:
        selected,ids,shift,owner=[t[k] for k in ("real","checked_region_centers","checked_region_shift","checked_region_owners")]
    rows=score_candidates(seq,base,fixed,nodes,xy,motion,labels,selected,ids,shift,owner)
    choices={k:[r["node"] for r in rows if r[k]["accepted"]] for k in ("direct","trial")}
    choices.update(zero=[],original=selected.tolist())
    for seed in CONFIG["random_seeds"]:
        choices[f"random{seed}"]=np.random.default_rng(seed).choice(selected,len(choices["trial"]),replace=False).tolist()
    (folder/"decisions.json").write_text(json.dumps(dict(rows=rows,choices=choices),indent=2,allow_nan=False))
    images,cache={},{}
    for arm,keep in choices.items():
        key=tuple(sorted(keep))
        if key not in cache:
            model=fit_subset(base,fixed,ids,shift,np.isin(owner,keep))
            cache[key]=np.stack([model.capture(p,f)[1]*units for p,f in zip(cameras,fields)])
        images[arm]=cache[key]
    with np.load(DIRECT/seq/"rays.npz") as prior:
        common=prior["common"]&np.logical_and.reduce([np.isfinite(v)&(v>0) for v in images.values()])
    np.savez_compressed(folder/"rays.npz",common=common,**images)
    print(seq,'direct',choices["direct"],'trial',choices["trial"],'common',common.sum(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["development","replication"])
    phase=parser.parse_args().phase
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    lock=json.loads((DIRECT/"protocol.json").read_text())
    assert lock["source_sha256"]==digest("neighborhood_check.py")
    protocol=dict(trial_steps=TRIAL_STEPS,final_steps=36,seed=15,whole_score="diagnostic only",
                  source_sha256=digest(__file__),direct_protocol=lock)
    OUT.mkdir(exist_ok=True)
    path=OUT/"protocol.json"
    cv2.setNumThreads(2)
    if phase=="development":
        path.write_text(json.dumps(protocol,indent=2))
        run(DEV)
    else:
        assert protocol==json.loads(path.read_text())
        for p in sorted(DIRECT.glob("seq_*")):
            if p.name!=DEV:
                run(p.name)
