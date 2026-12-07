"""Render unseen-geometry EndoEgoSim clips on mold parts the initializer never rendered."""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/d/ego_motiion_Camera")

import endosim.scene.organ as organ
from endosim.config import GenConfig
from endosim.dataset.generator import generate_sequence
from endosim.dataset.writer import write_sequence

OUT = Path("/mnt/d/ego_motiion_Camera/sim_unseen/test")
# Complementary castings of two molds; only the *_core* meshes were ever rendered into training.
PARTS = {
    "cecum_mold_top": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/cecum_mold/cecum_mold/cecum_mold_top.stl",
    "desc_mold_bottom": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/desc_mold/desc_mold/desc_mold_bottom.stl",
    "trans_mold_top": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/trans_mold/trans_mold/trans_mold_top.stl",
}
SEEDS = {"cecum_mold_top": (710001, 710002), "desc_mold_bottom": (710003, 710004),
         "trans_mold_top": (710005, 710006)}


def main():
    organ.C3VD_ROOT = "/mnt/e/World_Agent_Enoscopy/datasets/C3VD"
    organ.ORGAN_MESHES = {k: (p, None) for k, p in PARTS.items()}
    cfg = GenConfig.load("/mnt/d/ego_motiion_Camera/sim_data_abs/gen_config.json")
    cfg.tissue.kind = "organ"
    cfg.objects.n_objects_range = [0, 0]
    cfg.output.save_flow = False
    for name, seeds in SEEDS.items():
        for seed in seeds:
            seq_id = f"seq_{seed:08d}"
            out_dir = OUT / seq_id
            if (out_dir / "meta.json").exists():
                print("skip", seq_id, flush=True)
                continue
            cfg_seq = copy.deepcopy(cfg)
            seq = generate_sequence(seq_id, seed, cfg_seq, bank=None, split="test",
                                    meta_split="test", use_gpu=True)
            info = write_sequence(seq, str(out_dir))
            print(seq_id, name, info.get("n_frames"), flush=True)
    for seq_dir in sorted(OUT.glob("seq_*")):
        meta = json.loads((seq_dir / "meta.json").read_text())
        print(seq_dir.name, meta.get("organ"), meta.get("motion_type"), meta.get("n_frames"))


if __name__ == "__main__":
    main()
