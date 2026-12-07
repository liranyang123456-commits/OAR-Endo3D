"""Cache Endo3R predictions from the original seven fitting frames only."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from dynamic_scene_study import image, split_frames
from endo3r_init import initialize_endo3r
from material_surface_transfer import EXTENSION, SEQUENCES

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("/mnt/e/SOTA_Methods/Endo3R/checkpoints/endo3r.pth")
    )
    p.add_argument("--output", type=Path, default=Path("runs/material_surface_transfer/endo3r"))
    p.add_argument("--sequences", nargs="+", default=(*SEQUENCES, *EXTENSION))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    for sid in args.sequences:
        paths = sorted((args.root / ("seq_" + sid) / "color").glob("*.png"))
        fit, _, _ = split_frames(SimpleNamespace(start=0, window=26, stride=3, rounds=2), paths)
        # EgoLite load_frames resizes the original input to 320 by 256.
        rgb = np.stack([image(paths[t], (256, 320)) for t in fit])
        _, depth, _, _, _ = initialize_endo3r(rgb, Path(".local/vendor/endo3r"), args.checkpoint)
        temporary = args.output / (sid + ".tmp.npz")
        np.savez_compressed(temporary, first=depth[0], fit=fit)
        temporary.replace(args.output / (sid + ".npz"))
        print(sid, flush=True)
