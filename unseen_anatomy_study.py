"""Frozen boundary-check transfer onto geometries the initializer never rendered."""
import hashlib
import json
from pathlib import Path

import cv2

import local_rollback_study as lr
from dynamic_scene_study import normalize_poses
from fixed_candidate_study import RAFT
from refine import DLNRMatcher

ROOT = Path("/mnt/d/ego_motiion_Camera/sim_unseen/test")
OUT = Path("runs/unseen_anatomy")
# Complementary castings of seen molds: the initializer only ever rendered *_core* meshes.
PARTS = {
    "cecum_mold_top": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/cecum_mold/cecum_mold/cecum_mold_top.stl",
    "desc_mold_bottom": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/desc_mold/desc_mold/desc_mold_bottom.stl",
    "trans_mold_top": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/trans_mold/trans_mold/trans_mold_top.stl",
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trajectory(path):
    poses = np.loadtxt(path).reshape(-1, 4, 4)[:26]
    return hashlib.sha256(np.rint(normalize_poses(poses, 0) * 1e6).astype("<i8").tobytes()).hexdigest()


def protocol():
    import numpy as np
    prior = json.loads((Path("runs/local_rollback") / "protocol.json").read_text())
    assert json.loads(json.dumps(lr.RULE)) == prior["rule"], "Rule must stay frozen"
    trained = set()
    ego = Path("/mnt/d/ego_motiion_Camera")
    for split in ("sim_data/train", "sim_data_abs/train", "sim_data_r2s/train"):
        for f in sorted((ego / split).glob("*/meta.json")):
            trained.add(json.loads(f.read_text()).get("organ"))
    cohort = sorted(p.name for p in ROOT.glob("seq_*") if (p / "meta.json").exists())
    assert len(cohort) == 6
    organs = {}
    for k in cohort:
        meta = json.loads((ROOT / k / "meta.json").read_text())
        organs[k] = meta["organ"]
        assert meta["organ"] in PARTS, meta["organ"]
        assert meta["organ"] not in trained, f"{meta['organ']} appeared in a training split"
    traces = {k: trajectory(ROOT / k / "pose_c2w.txt") for k in cohort}
    assert len(set(traces.values())) == len(cohort)
    return dict(cohort=cohort, organs=organs, part_paths=PARTS,
                part_sha256={k: digest(v) for k, v in PARTS.items()},
                trained_organs=sorted(x for x in trained if x),
                trajectory_sha256=traces, rule=lr.RULE,
                provenance="Complementary castings of molds whose *_core* meshes alone were rendered during training; no training split lists these parts.",
                endpoint=prior["rule"]["endpoint"],
                arms="zero, original gate, direct veto, trial veto, zone-gated rollback on both vote sets; 36-step final fits",
                source_sha256={p: digest(p) for p in
                               ["unseen_anatomy_study.py", "local_rollback_study.py",
                                "generate_unseen_clips.py", *prior["source_sha256"]]})


if __name__ == "__main__":
    import numpy as np
    cv2.setNumThreads(2)
    spec = protocol()
    lock = OUT / "protocol.json"
    if lock.exists():
        assert spec == json.loads(lock.read_text())
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        dump(lock, spec)  # Frozen before any cohort scoring begins.
    lr.ARCHIVE = ROOT  # case_transfer composes ARCHIVE/seq and ARCHIVE.parents[1] for EgoLite.
    lr.OUT = OUT
    # evidence/score_candidates read frame images through their own module bindings.
    import neighborhood_check as direct_mod
    import trial_refit_study as trial_mod
    for module in (lr, direct_mod, trial_mod):
        module.ARCHIVE = ROOT
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
    for clip in spec["cohort"]:
        if not (OUT / clip / "metrics.json").exists():
            lr.case_transfer(clip, matcher, spec)
