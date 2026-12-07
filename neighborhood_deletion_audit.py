"""Complete the development clip's leave-one-source-out bank for boundary attribution."""
import copy
import numpy as np
import torch
from neighborhood_check import DEV, OUT, PREVIOUS, gpu, load_base


def run():
    base,fixed,_,_,_,_,_,units,fields,cameras=load_base(DEV)
    with np.load(PREVIOUS/DEV/"targets.npz") as t:
        selected,ids,shifts,owners = [t[k] for k in ("real","checked_region_centers","checked_region_shift","checked_region_owners")]
    images={}
    with np.load(PREVIOUS/DEV/"rays.npz") as old:
        for node in selected:
            if f"fit_omit{node}_region" in old.files:
                continue
            model=copy.deepcopy(base)
            keep=owners!=node
            idx=torch.as_tensor(ids[keep],device="cuda")
            target=model.model.params["means"][idx].detach()+gpu(shifts[keep])
            model.fit(targets=(idx,target),**fixed)
            images[f"fit_omit{node}_region"]=np.stack([model.capture(p,f)[1]*units for p,f in zip(cameras,fields)])
    np.savez_compressed(OUT/DEV/"additional_deletions.npz",**images)


if __name__=="__main__":
    run()
