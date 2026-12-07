"""Replay the deployed trajectory check with the frozen surface propagation rule."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from dynamic_scene_study import geometry_targets, gpu
from fixed_candidate_study import OUT as ARCHIVE
from oracle_propagation_study import DEV, ROOT as ORACLE, RULE, layout, load_base
from splat import Surfels

OUT = Path("runs/checked_propagation")
STAGES = ("direct", "fit")


def assigned(base, selected, weight, delta, geometry):
    # Tie order in the deployed center mapper is confidence, then node index.
    selected = selected[np.argsort(-weight[selected], kind="stable")]
    # Trace ownership through the *same* layout: two channels carry ID and taper.
    tags = np.column_stack((np.arange(len(delta)), np.ones(len(delta)), np.zeros(len(delta))))
    ids, tags_out, classes, _ = layout(base, selected, tags, *geometry)
    result = {}
    for mode in ("single", "region"):
        idx = np.array(ids[mode], dtype=int)
        tag = np.asarray(tags_out[mode]).reshape(-1, 3)
        taper = tag[:, 1]
        owner = np.rint(tag[:, 0] / taper).astype(int)
        shift = delta[owner] * (weight[owner] * taper)[:, None]
        result[mode] = (idx, shift.astype(np.float32), owner)
    return result, classes


def run(seq):
    folder = OUT / seq
    folder.mkdir(parents=True, exist_ok=True)
    base, fixed, pixels, xy, nodes, motion, labels, units, fields, cameras = load_base(seq)
    with np.load(ARCHIVE / seq / "audit.npz") as a:
        real, oracle = (np.flatnonzero(a[k]) for k in ("selected_full", "selected_oracle"))
        delta, weight, harmful = a["delta"], a["deployed_weight"], a["harmful"]
        gain, helpful = a["gain_mm"], a["helpful"]
    assert len(real) == len(oracle)
    np.testing.assert_array_equal(real, np.flatnonzero(weight > 0))
    context = (nodes, xy, pixels, labels, motion, fixed)
    deployed, classes = assigned(base, real, weight, delta, context)
    oracle_targets, _ = assigned(base, oracle, np.ones(len(delta)), delta, context)
    isolated, _ = assigned(base, real, np.ones(len(delta)), delta, context)
    exact = geometry_targets(base, nodes, delta, weight)
    if exact is not None:
        idx, shift, _ = deployed["single"]
        np.testing.assert_array_equal(idx, exact[0].cpu().numpy())
        np.testing.assert_allclose(base.model.params["means"][idx].detach().cpu().numpy()+shift,
                                   exact[1].cpu().numpy(), atol=2e-7)
    colors = gpu(np.eye(3, dtype=np.float32)[classes])
    with torch.no_grad(), patch.object(base.model, "appearance", return_value=colors):
        zone_images = []
        for p, f in zip(cameras, fields):
            blend = Surfels.render(base.model, p, offsets=base.offsets(gpu(f)))[0].cpu().numpy()
            zone_images.append(np.where(blend.max(-1)>0, blend.argmax(-1), 2))
    bad = real[harmful[real]]
    names = {"zero": (np.array([],int), np.empty((0,3),np.float32), np.array([],int))}
    for mode in ("single","region"):
        for selector, targets in (("checked",deployed),("oracle",oracle_targets),("unit",isolated)):
            names[f"{selector}_{mode}"] = targets[mode]
        if seq == DEV:
            idx, shift, owner = deployed[mode]
            # Keep original ownership; deletion never reallocates a neighbor to another node.
            for key, removed in [("minus12",bad), *((f"omit{b}",[b]) for b in bad)]:
                keep = ~np.isin(owner,removed)
                names[f"{key}_{mode}"] = idx[keep], shift[keep], owner[keep]
    def render(model):
        return np.stack([model.capture(p,f)[1]*units for p,f in zip(cameras,fields)])
    direct_base = render(base)
    images, done = {}, {}
    for arm, (idx, shift, _) in names.items():
        signature = (idx.tobytes(), shift.tobytes())
        if signature in done:
            for stage in STAGES:
                images[f"{stage}_{arm}"] = images[f"{stage}_{done[signature]}"]
            continue
        model = copy.deepcopy(base)
        expected = None
        direct = direct_base
        if len(idx):
            indices = torch.as_tensor(idx, device="cuda")
            means = model.model.params["means"]
            with torch.no_grad():
                before = means[indices].clone()
                after = before + gpu(shift)
                means[indices] = after
                direct = render(model)
                means[indices] = before
            expected = indices, after
        model.fit(targets=expected, **fixed)
        images[f"direct_{arm}"], images[f"fit_{arm}"] = direct, render(model)
        done[signature] = arm
        print(seq, arm, len(idx), flush=True)
    with np.load(ARCHIVE /seq/"depths.npz") as old:
        truth, previous = old["reference"], old["common"]
        for k, archived in [("zero","control"),("checked_single","deployed"),
                            ("unit_single","full"),("oracle_single","oracle")]:
            np.testing.assert_allclose(images["direct_"+k],old["mapped_"+archived],atol=.001,rtol=0)
    common = previous & np.logical_and.reduce([np.isfinite(v)&(v>0) for v in images.values()])
    assert common.any() and np.isfinite(truth[common]).all() and (truth[common]>0).all()
    np.savez_compressed(folder/"rays.npz", reference=truth, previous=previous, common=common,
                        zones=np.stack(zone_images), **images)
    target_data = {f"{name}_{key}":arr for name,triple in names.items()
                   if not name.startswith(("omit","minus")) for key,arr in zip(("centers","shift","owners"),triple)}
    np.savez_compressed(folder/"targets.npz", real=real, oracle=oracle, harmful=bad, helpful=real[helpful[real]],
                        gain=gain[real], weight=weight[real], xy=xy[real], seed_xy=pixels, **target_data)
    print("finished",seq,int(common.sum()),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="*")
    args = parser.parse_args()
    lock = json.loads((ORACLE/"protocol.json").read_text())
    assert hashlib.sha256(Path("oracle_propagation_study.py").read_bytes()).hexdigest()==lock["source_sha256"]
    OUT.mkdir(exist_ok=True)
    protocol = dict(frozen_rule=lock, accepted="archived native count per clip, including abstentions",
                    primary="deployed confidence scaled shifts", zone_definition="per-clip real accepted neighborhoods on baseline",
                    refit=RULE["steps"], source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2))
    cv2.setNumThreads(2)
    for seq in args.sequences or [DEV,*sorted(p.name for p in ARCHIVE.glob("seq_*") if p.name!=DEV)]:
        run(seq)
