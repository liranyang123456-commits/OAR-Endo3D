"""Equal-count replay of archived first-round EndoEgoSim surface proposals."""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dynamic_motion import interpolate_motion, reference_tracks
from dynamic_scene_study import Surface, geometry_targets, image, normalize_poses, verify_updates
from inverse_appearance import InverseSurfels
from material_motion_study import material_subset

STUDY = Path("runs/persistent_material_study")
OUT = Path("runs/fixed_candidates")
ARCHIVE = Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test")
RAFT = Path("/root/.cache/torch/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth")
RANDOM_SEEDS = (14, 27, 53)


def ordered(pool, *scores):
    ids = np.flatnonzero(pool)
    return ids[np.lexsort((ids, *(-score[ids] for score in reversed(scores))))]


def run(seq):
    prior, ref, out = STUDY/seq, ARCHIVE/seq, OUT/seq
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((prior/"summary.json").read_text())
    fit, test, checks = map(np.array, (report["fit"], report["test"], report["checks"][0]))
    units = report["scale_mm"]
    with np.load(Path("runs/endo4_comparison")/seq/"train.npz") as cache:
        rgb, depth, mask, K, camera, scale = [cache[k] for k in ("rgb","depth","mask","K","camera","scale")]
        np.testing.assert_array_equal(cache["fit"], fit)
    with np.load(Path("runs/dynamic_motion_oracle")/seq/"motion_inputs.npz") as inputs:
        xy, nodes = inputs["xy"], inputs["nodes"]
        np.testing.assert_allclose(camera,inputs["estimated_camera"],atol=2e-3)
    with np.load(prior/"displacement.npz") as disp:
        np.testing.assert_array_equal(xy,disp["xy"])
        motion=np.concatenate((np.zeros_like(disp["track"][:1]),disp["track"]/units))
        test_state=disp["test_track"]/units
    with np.load(prior/"agreement_gate_1_audit.npz") as archive:
        delta, proposed, labeled, helpful, harmful, weight = [archive[k] for k in
                ("delta","proposed","labeled","helpful","harmful","weight")]
    with np.load(prior/"evaluation_rays.npz") as rays:
        gt, archived_depth = rays["reference"], rays["track"]
    surface = Surface(rgb,depth,mask,K,camera,nodes,motion,float(scale),16000,reference_seed=True)
    shape = depth.shape[1:]
    saved = InverseSurfels.load(prior/"track_surfels.npz",K,shape)
    assert torch.equal(surface.model.groups,saved.groups)
    with torch.no_grad():
        for key,value in saved.params.items():
            surface.model.params[key].copy_(value)
    del saved
    check_camera,check_field = interpolate_motion(fit,checks,camera,motion)
    frames = np.stack([image(ref/"color"/f"{i:06}.png",shape) for i in checks]).astype(np.float32)/255
    tracked,cycle = reference_tracks(np.concatenate((rgb[:1],frames)),xy,RAFT)
    visibility = np.stack([surface.capture(p,f)[1] for p,f in zip(check_camera,check_field)])
    diag={}
    # Visibility, parallax and raw pixel gains do not depend on the uncertainty scale.
    # The complete rule uses its original, persisted decisions and uncertainties.
    verify_updates(nodes,xy,delta,proposed,tracked[1:],cycle[1:],check_camera,check_field,
                   np.zeros(check_field.shape[:2]),visibility,K,agreement=True,diagnostics=diag)
    eligible=diag["checkable"] & labeled
    assert np.all(eligible[weight>0]), (seq, np.flatnonzero((weight>0)&~eligible))
    k=int((weight>0).sum())
    selections={"control": np.array([],dtype=int), "repeat_control": np.array([],dtype=int), "full": np.flatnonzero(weight>0),
                "visibility": ordered(eligible,diag["support"],diag["parallax"])[:k],
                "raw": ordered(eligible,diag["raw"])[:k]}
    for seed in RANDOM_SEEDS:
        selections[f"random{seed}"]=np.random.default_rng(seed).choice(np.flatnonzero(eligible),k,replace=False)
    # Evaluation-only material coordinates in the same first-camera gauge.
    true_nodes,_,_,_,_=material_subset(Path("runs/persistent_material_labels")/f"{seq}.npz",xy,shape,np.arange(26))
    gain=np.linalg.norm(units*nodes-true_nodes,axis=1)-np.linalg.norm(units*(nodes+delta)-true_nodes,axis=1)
    np.testing.assert_array_equal(labeled & (gain>.5), helpful)
    np.testing.assert_array_equal(labeled & (gain<-.5), harmful)
    selections["oracle"]=ordered(eligible,gain)[:k]
    selections["oracle_all"]=ordered(labeled,gain)[:k]
    selections["deployed"]=selections["full"]
    selected_arrays={name:np.isin(np.arange(len(nodes)),ids) for name,ids in selections.items()}
    np.savez_compressed(out/"audit.npz",candidate=proposed,labeled=labeled,eligible=eligible,
                        gain_mm=gain,delta=delta,helpful=helpful,harmful=harmful,
                        deployed_weight=weight,**diag,**{f"selected_{name}":v for name,v in selected_arrays.items()})
    true_cameras=normalize_poses(np.loadtxt(ref/"pose_c2w.txt").reshape(-1,4,4),fit[0])[test]
    true_cameras[:,:3,3]/=units
    interp_cameras,_=interpolate_motion(fit,test,camera,motion)

    def render(model, poses=true_cameras):
        return np.stack([model.capture(p,f)[1]*units for p,f in zip(poses,test_state)])

    pre=render(surface)
    assert np.mean(abs(pre-archived_depth))<.02, (seq,float(abs(pre-archived_depth).mean()))
    direct, fitted, estimated, audit, confidence={},{},{},{},{}
    control_centers=None
    for name,ids in selections.items():
        selected=selected_arrays[name]
        weights=weight if name=="deployed" else selected.astype(float)
        targets=geometry_targets(surface,nodes,delta,weights)
        n_targets=len(targets[0]) if targets is not None else 0
        audit[name]=dict(accepted=int(len(ids)),helpful=int(helpful[ids].sum()),harmful=int(harmful[ids].sum()),
                         net_mm=float(gain[ids].sum()),targets=n_targets)
        if not n_targets and "control" in fitted and name!="repeat_control":
            direct[name],fitted[name],estimated[name]=direct["control"],fitted["control"],estimated["control"]
            confidence[name]=confidence["control"]
            continue
        model=copy.deepcopy(surface)
        # Intervene on mapped centers directly, then restore before the real soft-target refit.
        direct[name]=pre
        if targets is not None:
            indices,expected=targets
            centers=model.model.params["means"]
            with torch.no_grad():
                baseline=centers[indices].clone()
                centers[indices]=expected
                direct[name]=render(model)
                centers[indices]=baseline
        model.fit(rgb,depth,mask,camera,np.zeros(len(nodes)),36,15,targets=targets,freeze_field=True)
        if name=="control":
            control_centers=model.model.params["means"].detach().clone()
        if n_targets:
            with torch.no_grad():
                movement=model.model.params["means"][indices]-control_centers[indices]
                intended=expected-baseline
                audit[name]["median_fraction_along_target"]=float(torch.median((movement*intended).sum(1) /
                                                           intended.square().sum(1).clamp_min(1e-12)))
        fitted[name]=render(model)
        with torch.no_grad():
            confidence[name]=np.stack([model.model.render(p,offsets=model.offsets(torch.as_tensor(
                f,device=model.field.device,dtype=model.field.dtype)))[2].cpu().numpy().reshape(shape)
                for p,f in zip(true_cameras,test_state)])
        estimated[name]=render(model,interp_cameras)
        print(seq,name,len(ids),n_targets,flush=True)
    valid=(gt>0)&np.isfinite(gt)
    outputs={}
    for stage,images in (("mapped",direct),("fit",fitted),("estimated_pose",estimated)):
        for name,z in images.items():
            assert np.isfinite(z).all()
            outputs[f"{stage}_{name}"]=z
    common=valid & np.logical_and.reduce([z>0 for z in [*direct.values(),*fitted.values()]])
    pose_common=common & np.logical_and.reduce([z>0 for z in estimated.values()])
    metrics={}
    for key,z in outputs.items():
        shared=pose_common if key.startswith("estimated_pose_") else common
        err=np.abs(z.astype(float)-gt)
        metrics[key]=dict(mae=float(err[shared].mean()),coverage=float((valid&(z>0)).sum()/valid.sum()),
                          correct2=float((valid&(z>0)&(err<=2)).sum()/valid.sum()),
                          pose_common_mae=float(err[pose_common].mean()))
    for name,z in fitted.items():
        metric=metrics["fit_"+name]
        indices=np.flatnonzero(valid & (z>0))
        ordered_rays=indices[np.argsort(-confidence[name].ravel()[indices],kind="stable")]
        error=np.abs(z.ravel()[ordered_rays].astype(float)-gt.ravel()[ordered_rays])
        metric["mae_at_coverage"]={str(p):float(error[:n].mean()) for p in (10,25,50,60,70,80,90,95)
                                   if 0<(n:=int(p*valid.sum()/100))<=len(indices)}
        added=valid & (z>0) & (fitted["control"]<=0)
        metric["new_rays"]=int(added.sum())
        metric["new_correct2"]=int((added & (abs(z-gt)<=2)).sum())
    np.savez_compressed(out/"depths.npz",reference=gt,common=common,pose_common=pose_common,**outputs)
    result=dict(sequence=seq,k=k,proposed=int(proposed.sum()),labeled=int(labeled.sum()),eligible=int(eligible.sum()),
                helpful=int(helpful.sum()),harmful=int(harmful.sum()),eligible_helpful=int(helpful[eligible].sum()),
                eligible_harmful=int(harmful[eligible].sum()),valid=int(valid.sum()),common=int(common.sum()),
                pose_common=int(pose_common.sum()),replay_mae=float(abs(pre-archived_depth).mean()),
                checkable=int(diag["checkable"].sum()),archive_checkable=report["audit"]["agreement_gate_1"]["checkable"],
                audit=audit,metrics=metrics,fit=fit.tolist(),checks=checks.tolist(),test=test.tolist())
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("finished",seq,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences",nargs="*")
    args=parser.parse_args()
    cv2.setNumThreads(2)
    for sequence in args.sequences or sorted(d.name for d in STUDY.glob("seq_*") if d.is_dir()):
        run(sequence)
