"""Frozen boundary-check transfer onto a specimen absent from every initializer split."""
import hashlib
import json
from pathlib import Path

import cv2

import local_rollback_study as lr
from dynamic_scene_study import normalize_poses
from refine import DLNRMatcher

ROOT = Path("/mnt/d/ego_motiion_Camera/sim_unseen2/test")
OUT = Path("runs/unseen_specimen")
MOLD = {"c2_sigmoid": "/mnt/e/World_Agent_Enoscopy/datasets/C3VD/c2_sigmoid/c2_sigmoid/c2_sigmoid_core.stl"}
ARCHIVE_MD5 = "a57ecebf674297f9f3e4d59ce1e0f334"  # c2_sigmoid_mold.zip, JHU Dataverse file id 14259.


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trajectory(path):
    import numpy as np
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
    for k in cohort:
        meta = json.loads((ROOT / k / "meta.json").read_text())
        assert meta["organ"] == "c2_sigmoid", meta["organ"]
    assert "c2_sigmoid" not in trained
    traces = {k: trajectory(ROOT / k / "pose_c2w.txt") for k in cohort}
    assert len(set(traces.values())) == len(cohort)
    return dict(cohort=cohort, mold_paths=MOLD, mold_sha256={k: digest(v) for k, v in MOLD.items()},
                mold_archive_md5=ARCHIVE_MD5,
                provenance="C3VDv2 colon2 sigmoid mold (doi:10.7281/T1/JC64MK, file id 14259, CC BY 4.0); "
                           "no initializer training split lists the c2 anatomy.",
                trained_organs=sorted(x for x in trained if x), trajectory_sha256=traces, rule=lr.RULE,
                endpoint=prior["rule"]["endpoint"],
                arms="zero, original gate, direct veto, trial veto, zone-gated rollback on both vote sets; 36-step final fits",
                source_sha256={p: digest(p) for p in
                               ["unseen_specimen_study.py", "generate_unseen_specimen.py",
                                "local_rollback_study.py", *prior["source_sha256"]]})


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
    lr.ARCHIVE = ROOT
    lr.OUT = OUT
    import neighborhood_check as direct_mod
    import trial_refit_study as trial_mod
    for module in (lr, direct_mod, trial_mod):
        module.ARCHIVE = ROOT
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
    for clip in spec["cohort"]:
        if not (OUT / clip / "metrics.json").exists():
            try:
                lr.case_transfer(clip, matcher, spec)
            except ValueError as exc:
                if "Insufficient textured reference support" not in str(exc):
                    raise
                (OUT / clip).mkdir(exist_ok=True)
                dump(OUT / clip / "failure.json", dict(sequence=clip, reason=str(exc)))
                print(clip, "abstained before the first gate:", exc, flush=True)
