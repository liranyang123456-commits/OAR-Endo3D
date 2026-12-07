"""Second pre-registered transfer cohort after the cecum_t1_a cohort abstained entirely."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from dynamic_scene_study import normalize_poses
from fixed_candidate_study import ARCHIVE
from local_rollback_study import OUT, RULE, case_transfer, digest, dump
from refine import DLNRMatcher

MESHES = [Path("/mnt/e/World_Agent_Enoscopy/datasets/C3VD/cecum_mold/cecum_mold/cecum_mold_core.stl"),
          Path("/mnt/e/World_Agent_Enoscopy/datasets/C3VD/trans_mold/trans_mold/trans_mold_core.stl")]


def protocol2():
    prior = json.loads((OUT / "protocol.json").read_text())
    assert json.loads(json.dumps(RULE)) == prior["rule"], "Rule must stay frozen across transfer cohorts"
    previous = prior["previous_windows"]
    used_names = set(previous) | set(prior["cohort"]) | set(prior["desc_mold_cohort"])
    meta = {p.parent.name: json.loads(p.read_text()) for p in sorted(ARCHIVE.glob("seq_*/meta.json"))}
    traces = {}
    for k in previous + prior["desc_mold_cohort"] + prior["cohort"]:
        traces[k] = prior["trajectory_sha256"][k]
    used = set(traces.values())
    cohort = []
    for organ, mesh in (("cecum_mold", MESHES[0]), ("trans_mold", MESHES[1])):
        for k, m in meta.items():
            if m.get("organ") != organ or k in used_names:
                continue
            poses = np.loadtxt(ARCHIVE / k / "pose_c2w.txt").reshape(-1, 4, 4)[:26]
            rel = normalize_poses(poses, 0)
            trace = hashlib.sha256(np.rint(rel * 1e6).astype("<i8").tobytes()).hexdigest()
            if trace not in used:
                cohort.append(k)
                traces[k] = trace
                used.add(trace)
    assert len(cohort) == 6 and len({traces[k] for k in cohort}) == 6
    return dict(cohort=cohort, meshes=[str(p) for p in MESHES], mesh_sha256=[digest(p) for p in MESHES],
                rule=RULE, rule_unchanged_from=prior["rule"], trajectory_sha256=traces,
                registration="Frozen after cohort one reported; no clip of this cohort had been scored.",
                arms=prior["arms"], source_sha256={p: digest(p) for p in
                ["local_rollback_study.py", "local_rollback_transfer2.py", *prior["source_sha256"]]})


if __name__ == "__main__":
    cv2.setNumThreads(2)
    spec = protocol2()
    lock = OUT / "protocol2.json"
    if lock.exists():
        assert spec == json.loads(lock.read_text())
    else:
        dump(lock, spec)  # Frozen before any cohort-two scoring begins.
    matcher = DLNRMatcher(Path(".local/vendor/gs2mesh"), Path(".local/checkpoints/DLNR_Middlebury.pth"), 10)
    for clip in spec["cohort"]:
        if not (OUT / clip / "metrics.json").exists():
            try:
                case_transfer(clip, matcher, spec)
            except ValueError as exc:
                if "Insufficient textured reference support" not in str(exc):
                    raise
                (OUT / clip).mkdir(exist_ok=True)
                dump(OUT / clip / "failure.json", dict(sequence=clip, reason=str(exc)))
                print(clip, "abstained before the first gate:", exc, flush=True)
