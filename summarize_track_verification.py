"""Summarize held-out geometry and candidate decisions for frozen C3VD runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_c3vd_study import group_statistics, paired_error
from verify_c3vd_study import EXTRA_REAL


def report_study(source, verification):
    rows = {}
    for folder in sorted(verification.iterdir()):
        if not (folder / "metrics.json").is_file():
            continue
        row = json.loads((folder / "metrics.json").read_text())
        row["cohort"] = "development" if folder.name == "cecum_t1_a" else "replication"
        row["candidate_rates"] = {}
        audit = row["candidate_audit"]
        for name in ("verified", "legacy", "unchecked"):
            decision = audit[name]
            row["candidate_rates"][name] = {
                "acceptance": decision["accepted_labeled"] / max(audit["labeled_candidates"], 1),
                "reject_harmful": decision["rejected_harmful"] / max(audit["harmful"], 1),
                "reject_helpful": decision["rejected_helpful"] / max(audit["helpful"], 1),
            }
        region = audit["scored_region"]["unchecked"]
        count = audit["verified"]["accepted_labeled"]
        audit["same_budget_expected"]["support_only"] = {
            key: region[key] * count / region["accepted_labeled"] if region["accepted_labeled"] else None
            for key in ("accepted_harmful", "accepted_helpful")
        }
        endo = source / folder.name / "endo3r" / "heldout_depths_baseline.npz"
        if endo.is_file():
            with np.load(endo) as control, np.load(folder / "depth.npz") as verified:
                reference = control["reference"]
                valid = control["valid"] & (reference > 0)
                row["endo3r_pair"] = paired_error(reference, valid, control["baseline"], verified["depth"])
        rows[folder.name] = row

    cohort = [row for row in rows.values() if row["cohort"] == "replication"]
    paired = {name: group_statistics(row["paired"][name]["gain_mm"] for row in cohort if name in row["paired"])
              for name in ("baseline", "virtual_unchecked", "virtual_checked", "real_mvs_fused", EXTRA_REAL)}
    if any("endo3r_pair" in row for row in cohort):
        paired["endo3r"] = group_statistics(row["endo3r_pair"]["gain_mm"] for row in cohort if "endo3r_pair" in row)
    budget = {}
    for name in ("legacy", "unchecked", "support_only"):
        budget[name] = {}
        for label in ("harmful", "helpful"):
            field = f"accepted_{label}"
            difference = [row["candidate_audit"]["verified"][field] - row["candidate_audit"]["same_budget_expected"][name][field]
                          for row in cohort if row["candidate_audit"]["same_budget_expected"][name][field] is not None]
            budget[name][field] = {
                "sequence_deltas": difference,
                "median_delta": float(np.median(difference)) if difference else None,
            }
    return {"sequences": rows, "replication_only_common_rays": paired, "equal_candidate_budget": budget}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("verification", type=Path)
    args = parser.parse_args()
    payload = report_study(args.source, args.verification)
    (args.verification / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(payload["replication_only_common_rays"], indent=2))
