"""Render unseen-specimen clips on the C3VDv2 colon2 sigmoid mold (never seen by the initializer)."""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/d/ego_motiion_Camera")

import endosim.scene.organ as organ
from endosim.config import GenConfig
from endosim.dataset.generator import generate_sequence
from endosim.dataset.writer import write_sequence

OUT = Path("/mnt/d/ego_motiion_Camera/sim_unseen2/test")
# Cross-specimen anatomy: the colon2 sigmoid mold from C3VDv2 (JHU Dataverse, CC BY 4.0).
PARTS = {
    "c2_sigmoid": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/c2_sigmoid/c2_sigmoid/c2_sigmoid_core.stl",
}
SEEDS = (710007, 710008, 710009, 710010, 710011, 710012)


def main():
    organ.C3VD_ROOT = "/mnt/e/World_Agent_Enoscopy/datasets/C3VD"
    organ.ORGAN_MESHES = {k: (p, None) for k, p in PARTS.items()}
    cfg = GenConfig.load("/mnt/d/ego_motiion_Camera/sim_data_abs/gen_config.json")
    cfg.tissue.kind = "organ"
    cfg.objects.n_objects_range = [0, 0]
    cfg.output.save_flow = False
    for seed in SEEDS:
        seq_id = f"seq_{seed:08d}"
        out_dir = OUT / seq_id
        if (out_dir / "meta.json").exists():
            print("skip", seq_id, flush=True)
            continue
        cfg_seq = copy.deepcopy(cfg)
        seq = generate_sequence(seq_id, seed, cfg_seq, bank=None, split="test",
                                meta_split="test", use_gpu=True)
        info = write_sequence(seq, str(out_dir))
        print(seq_id, "c2_sigmoid", info.get("n_frames"), flush=True)
    for seq_dir in sorted(OUT.glob("seq_*")):
        meta = json.loads((seq_dir / "meta.json").read_text())
        print(seq_dir.name, meta.get("organ"), meta.get("motion_type"), meta.get("n_frames"))


if __name__ == "__main__":
    main()
