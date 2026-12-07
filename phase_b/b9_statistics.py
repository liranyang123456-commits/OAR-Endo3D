"""B9: Paired non-parametric statistical tests (Wilcoxon signed-rank + 10,000-resample 95% bootstrap CIs)
across all 30 Phase B validation sequences, DRENDS 12 tissue patches, B4 sizing chords, and SCARED 18 clips."""
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
for _sp in ("/root/.cache/tmi-endo4/libs", "/root/.cache/tmi-drends"):
    if Path(_sp).exists() and _sp not in sys.path:
        sys.path.append(_sp)

import numpy as np
from scipy.stats import wilcoxon

OUT = Path("runs/phase_b/b9_statistics")


def paired_stats(diffs, name="", n_boot=10000, seed=42):
    """Positive diffs favor the new method (lower error)."""
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samp = arr[idx]
    med_ci = np.percentile(np.median(samp, axis=1), [2.5, 97.5]).tolist()
    mean_ci = np.percentile(np.mean(samp, axis=1), [2.5, 97.5]).tolist()
    nz = arr[np.abs(arr) > 1e-12]
    if len(nz) >= 3:
        stat, p_two = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        _, p_gt = wilcoxon(nz, alternative="greater", zero_method="wilcox")
    else:
        stat, p_two, p_gt = np.nan, np.nan, np.nan
    res = dict(
        name=name,
        n=int(n),
        n_nonzero=int(len(nz)),
        median=float(np.median(arr)),
        median_ci95=[float(med_ci[0]), float(med_ci[1])],
        mean=float(np.mean(arr)),
        mean_ci95=[float(mean_ci[0]), float(mean_ci[1])],
        wins_gt0=int((arr > 0).sum()),
        non_neg_001=int((arr >= -0.01).sum()),
        wilcoxon_stat=None if np.isnan(stat) else float(stat),
        wilcoxon_p_two=None if np.isnan(p_two) else float(p_two),
        wilcoxon_p_greater=None if np.isnan(p_gt) else float(p_gt),
    )
    p_str = "n/a" if res["wilcoxon_p_two"] is None else f"{res['wilcoxon_p_two']:.4g}"
    print(
        f"  {name:<36} n={n:>2} (nz={len(nz):>2}) | med={res['median']:+.4f} [{med_ci[0]:+.4f}, {med_ci[1]:+.4f}] | "
        f"mean={res['mean']:+.4f} [{mean_ci[0]:+.4f}, {mean_ci[1]:+.4f}] | wins={res['wins_gt0']}/{n} | p_2s={p_str}"
    )
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b5 = json.loads(Path("runs/phase_b/b5_joint_ba/summary.json").read_text())
    b6 = json.loads(Path("runs/phase_b/b6_extension/summary.json").read_text())
    b4 = json.loads(Path("runs/phase_b/b4_metric_init/scores.json").read_text())

    # Collect all 24 scored simulation clips (Dev 6 + E1 7 + E2a 6 + E2b 5)
    sim_pose_gain, sim_rot_gain, sim_mae_gain = [], [], []
    dev_pose, dev_rot, dev_mae = [], [], []
    ext_pose, ext_rot, ext_mae = [], [], []

    for seq, d in b5["clips"].items():
        pg = d["fit_pose_rmse_mm"]["orig"] - d["fit_pose_rmse_mm"]["b5"]
        rg = d["fit_rot_deg"]["orig"] - d["fit_rot_deg"]["b5"]
        mg = d["surface_mae_mm"]["gain_full"]
        dev_pose.append(pg); dev_rot.append(rg); dev_mae.append(mg)
        sim_pose_gain.append(pg); sim_rot_gain.append(rg); sim_mae_gain.append(mg)

    for key in ("E1_endosim_ext8", "E2a_unseen_castings", "E2b_c3vdv2_c2_sigmoid"):
        for c in b6[key]["clips"]:
            if c["status"] != "scored":
                continue
            pg = c["fit_pose_rmse_mm"]["orig"] - c["fit_pose_rmse_mm"]["b5"]
            rg = c["fit_rot_deg"]["orig"] - c["fit_rot_deg"]["b5"]
            mg = c["mae_mm"]["gain"]
            ext_pose.append(pg); ext_rot.append(rg); ext_mae.append(mg)
            sim_pose_gain.append(pg); sim_rot_gain.append(rg); sim_mae_gain.append(mg)

    results = {}
    print("=== 1. SIMULATION COHORTS (24 SCORED SEQUENCES) ===")
    results["all24_pose_mm"] = paired_stats(sim_pose_gain, "All 24 sim: Pose RMSE gain (mm)")
    results["all24_rot_deg"] = paired_stats(sim_rot_gain, "All 24 sim: Rotation gain (deg)")
    results["all24_mae_mm"] = paired_stats(sim_mae_gain, "All 24 sim: Surface MAE gain (mm)")
    results["dev6_pose_mm"] = paired_stats(dev_pose, "Dev 6: Pose RMSE gain (mm)")
    results["dev6_rot_deg"] = paired_stats(dev_rot, "Dev 6: Rotation gain (deg)")
    results["dev6_mae_mm"] = paired_stats(dev_mae, "Dev 6: Surface MAE gain (mm)")
    results["ext18_rot_deg"] = paired_stats(ext_rot, "Ext 18 (E1+E2a+E2b): Rot gain (deg)")
    results["ext18_mae_mm"] = paired_stats(ext_mae, "Ext 18 (E1+E2a+E2b): MAE gain (mm)")

    # 2. DRENDS 12 tissue patches (if b7 summary exists)
    b7_path = Path("runs/phase_b/b7_baselines/summary.json")
    if b7_path.exists():
        b7 = json.loads(b7_path.read_text())["drends_5way"]["per_organ"]
        print("\n=== 2. DRENDS 12 TISSUE PATCHES (5-WAY COMMON RAYS) ===")
        p_b_vs_a, p_b_vs_st, p_b_vs_eg, p_b_vs_e4 = [], [], [], []
        for s, od in b7.items():
            for pr in od["patches"]:
                m = pr["mae5"]
                p_b_vs_a.append(m["phase_a"] - m["phase_b"])
                p_b_vs_st.append(m["static"] - m["phase_b"])
                p_b_vs_eg.append(m["endogaussian"] - m["phase_b"])
                p_b_vs_e4.append(m["endo4"] - m["phase_b"])
        results["drends12_b_vs_a"] = paired_stats(p_b_vs_a, "DRENDS 12 patches: B vs Phase A")
        results["drends12_b_vs_static"] = paired_stats(p_b_vs_st, "DRENDS 12 patches: B vs Static")
        results["drends12_b_vs_endogaussian"] = paired_stats(p_b_vs_eg, "DRENDS 12 patches: B vs EndoGauss")
        results["drends12_b_vs_endo4"] = paired_stats(p_b_vs_e4, "DRENDS 12 patches: B vs Endo-4DGS")

    # 3. B4 Held-out DRENDS sizing chords (10 chords)
    print("\n=== 3. B4 HELD-OUT DRENDS SIZING (10 CHORDS) ===")
    ch_b4_vs_shape, ch_b4_vs_mono, ch_st_vs_mono = [], [], []
    for row in b4["rows"]:
        if not row.get("measurable"):
            continue
        lm = row["length_mm"]
        ref = lm["reference"]
        e_b4 = abs(lm["b4_consistent_planar"] - ref)
        e_sh = abs(lm["stereo_shape"] - ref)
        e_mo = abs(lm["mono"] - ref)
        e_sc = abs(lm["stereo_scale"] - ref)
        ch_b4_vs_shape.append(e_sh - e_b4)
        ch_b4_vs_mono.append(e_mo - e_b4)
        ch_st_vs_mono.append(e_mo - e_sc)
    results["b4_vs_phase_a_shape"] = paired_stats(ch_b4_vs_shape, "B4 10 chords: B4 vs Phase A shape")
    results["b4_vs_mono"] = paired_stats(ch_b4_vs_mono, "B4 10 chords: B4 vs Mono")
    results["stereo_scale_vs_mono"] = paired_stats(ch_st_vs_mono, "B4 10 chords: Stereo scale vs Mono")

    # 4. Public Endo3R DRENDS 12 tissue patches
    b8_dir = Path("runs/phase_b/b8_public_frontend/endo3r")
    if b8_dir.exists():
        import drends_metrology as metro
        ann = json.loads(Path("drends_landmarks.json").read_text())
        orig_out = metro.OUT
        metro.OUT = b8_dir
        e3r_b_vs_a, e3r_b_vs_st = [], []
        try:
            for s in metro.SEQUENCES:
                sc = metro.score(s, ann[s])
                for fr in sc["frames"]:
                    n = max(fr["common"], 1)
                    ma = fr["arms"]["rgb"]["abs_sum_mm"] / n
                    mb = fr["arms"]["verified"]["abs_sum_mm"] / n
                    ms = fr["arms"]["static"]["abs_sum_mm"] / n
                    e3r_b_vs_a.append(ma - mb)
                    e3r_b_vs_st.append(ms - mb)
        finally:
            metro.OUT = orig_out
        print("\n=== 4. PUBLIC ENDO3R DRENDS 12 PATCHES ===")
        results["endo3r_drends12_b_vs_a"] = paired_stats(e3r_b_vs_a, "Endo3R DRENDS 12 patches: B vs A")
        results["endo3r_drends12_b_vs_st"] = paired_stats(e3r_b_vs_st, "Endo3R DRENDS 12 patches: B vs St")

    # 5. SCARED 18 clips (RQ1: Continuous vs Acquired R20)
    sc_tex = Path("manuscript/tmi/scared18_supp_table.tex")
    if sc_tex.exists():
        import re
        sc_diffs = []
        for line in sc_tex.read_text().splitlines():
            if line.startswith(("D", "G")) and "&" in line:
                tok = line.split("&")[-1].replace("\\\\", "").strip()
                m = re.search(r"[+-]?\d+\.\d+", tok)
                if m:
                    sc_diffs.append(float(m.group(0)))
        if sc_diffs:
            print("\n=== 5. SCARED 18 CLIPS (RQ1) ===")
            results["scared18_cont_vs_real"] = paired_stats(sc_diffs, "SCARED 18: Cont vs Acquired R20")

    # 6. Pre-specified primary confirmatory family with Holm-Bonferroni multiplicity correction
    primary_keys = ["ext18_mae_mm", "ext18_rot_deg", "stereo_scale_vs_mono"]
    raw_p = [(k, results[k]["wilcoxon_p_two"]) for k in primary_keys if k in results]
    sorted_p = sorted(raw_p, key=lambda x: x[1])
    m_tests = len(sorted_p)
    holm_map = {}
    running_max = 0.0
    for rank_idx, (k, p_val) in enumerate(sorted_p):
        adj = min(1.0, p_val * (m_tests - rank_idx))
        running_max = max(running_max, adj)
        holm_map[k] = float(running_max)
    results["primary_holm_family"] = {
        "tests": primary_keys,
        "m": m_tests,
        "raw_p_two": {k: float(p) for k, p in raw_p},
        "holm_p_two": holm_map,
        "significant_alpha_005": [k for k in primary_keys if holm_map.get(k, 1.0) < 0.05],
    }
    print("\n=== 6. PRIMARY CONFIRMATORY FAMILY (HOLM-BONFERRONI, m=3) ===")
    for k in primary_keys:
        print(f"  {k:<24} raw_p={results[k]['wilcoxon_p_two']:.4g} | holm_p={holm_map[k]:.4g}")

    # 7. Cluster-level sensitivity analyses (anatomical molds, 4 DRENDS organs, 2 sizing organs / 4 organ-windows)
    mold_buckets = {}
    for key in ("E1_endosim_ext8", "E2a_unseen_castings", "E2b_c3vdv2_c2_sigmoid"):
        for c in b6[key]["clips"]:
            if c["status"] != "scored":
                continue
            mold_id = c.get("organ") or f"unlabeled_{c['sequence']}"
            mold_buckets.setdefault(mold_id, {"mae": [], "rot": [], "seqs": []})
            mold_buckets[mold_id]["mae"].append(c["mae_mm"]["gain"])
            mold_buckets[mold_id]["rot"].append(c["fit_rot_deg"]["orig"] - c["fit_rot_deg"]["b5"])
            mold_buckets[mold_id]["seqs"].append(c["sequence"])
    mold_mae = [float(np.mean(v["mae"])) for v in mold_buckets.values()]
    mold_rot = [float(np.mean(v["rot"])) for v in mold_buckets.values()]

    organ_sens = {}
    if b7_path.exists():
        b7_full = json.loads(b7_path.read_text())["drends_5way"]["per_organ"]
        org_b_vs_a = [b7_full[s]["arms"]["phase_a"]["mae5_mm"] - b7_full[s]["arms"]["phase_b"]["mae5_mm"] for s in b7_full]
        org_b_vs_st = [b7_full[s]["arms"]["static"]["mae5_mm"] - b7_full[s]["arms"]["phase_b"]["mae5_mm"] for s in b7_full]
        organ_sens["drends_resnet_4organs_b_vs_a"] = {
            "n_organs": len(org_b_vs_a),
            "per_organ_mm": [float(x) for x in org_b_vs_a],
            "mean_mm": float(np.mean(org_b_vs_a)),
            "median_mm": float(np.median(org_b_vs_a)),
            "wins_gt0": int(sum(x > 0 for x in org_b_vs_a)),
        }
        organ_sens["drends_resnet_4organs_b_vs_static"] = {
            "n_organs": len(org_b_vs_st),
            "per_organ_mm": [float(x) for x in org_b_vs_st],
            "mean_mm": float(np.mean(org_b_vs_st)),
            "median_mm": float(np.median(org_b_vs_st)),
            "wins_gt0": int(sum(x > 0 for x in org_b_vs_st)),
        }
        if all("endogaussian_native" in b7_full[s]["arms"] for s in b7_full):
            org_b_vs_egn = [b7_full[s]["arms"]["endogaussian_native"]["mae5_mm"] - b7_full[s]["arms"]["phase_b"]["mae5_mm"] for s in b7_full]
            organ_sens["drends_resnet_4organs_b_vs_eg_native"] = {
                "n_organs": len(org_b_vs_egn),
                "per_organ_mm": [float(x) for x in org_b_vs_egn],
                "mean_mm": float(np.mean(org_b_vs_egn)),
                "median_mm": float(np.median(org_b_vs_egn)),
                "wins_gt0": int(sum(x > 0 for x in org_b_vs_egn)),
            }

    b8_json = Path("runs/phase_b/b8_public_frontend/summary.json")
    if b8_json.exists():
        e3r_orgs = json.loads(b8_json.read_text())["endo3r"]["organs"]
        e3r_diffs = [e3r_orgs[s]["phase_a"]["mae_mm"] - e3r_orgs[s]["phase_b"]["mae_mm"] for s in e3r_orgs]
        organ_sens["drends_endo3r_4organs_b_vs_a"] = {
            "n_organs": len(e3r_diffs),
            "per_organ_mm": [float(x) for x in e3r_diffs],
            "mean_mm": float(np.mean(e3r_diffs)),
            "median_mm": float(np.median(e3r_diffs)),
            "wins_gt0": int(sum(x > 0 for x in e3r_diffs)),
            "non_neg_001": int(sum(x >= -0.01 for x in e3r_diffs)),
        }

    # Sizing cluster sensitivity: 2 organs and 4 organ-window clusters
    ow_buckets = {}
    for row in b4["rows"]:
        if not row.get("measurable"):
            continue
        lm = row["length_mm"]
        ref = lm["reference"]
        key_ow = f"{row['sequence']}_w{row['start']}"
        ow_buckets.setdefault(key_ow, []).append(abs(lm["mono"] - ref) - abs(lm["stereo_scale"] - ref))
    ow_means = [float(np.mean(v)) for v in ow_buckets.values()]
    org_sizing_gains = [
        b4["by_organ"][s]["mae_mm"]["mono"] - b4["by_organ"][s]["mae_mm"]["stereo_scale"]
        for s in ("Seq07_Stomach_Med", "Seq10_Pancreas_Med")
    ]
    organ_sens["sizing_stereo_vs_mono_clusters"] = {
        "n_organs": 2,
        "organ_gains_mm": [float(x) for x in org_sizing_gains],
        "organ_wins": int(sum(x > 0 for x in org_sizing_gains)),
        "n_organ_windows": len(ow_means),
        "organ_window_gains_mm": ow_means,
        "organ_window_wins": int(sum(x > 0 for x in ow_means)),
    }
    organ_sens["ext18_mold_clusters"] = {
        "n_clusters": len(mold_buckets),
        "clusters": {k: v["seqs"] for k, v in mold_buckets.items()},
        "mae_cluster_stats": paired_stats(mold_mae, "Ext18 mold-cluster MAE gain"),
        "rot_cluster_stats": paired_stats(mold_rot, "Ext18 mold-cluster Rot gain"),
    }
    results["cluster_sensitivity"] = organ_sens

    # 8. Traceability verification for Section IV-B and IV-D auxiliary numbers
    c3vd_sum = json.loads(Path("runs/c3vd_tmi_study/study_summary.json").read_text())["sequences"]
    repl4 = [v for k, v in c3vd_sum.items() if v.get("cohort") == "replication"]
    inter_4 = float(np.median([v["factorial_effects"]["interaction_mm"] for v in repl4]))
    jg_4 = float(np.median([v["factorial_effects"]["joint_gain_mm"] for v in repl4]))
    acc_before = float(np.median([v["factorial_mesh"]["vggt"]["reference_mesh"]["accuracy_mean_mm"] for v in repl4]))
    comp_before = float(np.median([v["factorial_mesh"]["vggt"]["reference_mesh"]["completeness_mean_mm"] for v in repl4]))
    acc_after = float(np.median([v["factorial_mesh"]["vggt-ba"]["reference_mesh"]["accuracy_mean_mm"] for v in repl4]))
    comp_after = float(np.median([v["factorial_mesh"]["vggt-ba"]["reference_mesh"]["completeness_mean_mm"] for v in repl4]))
    results["traceability_checks"] = {
        "c3vd_repl4_interaction_median_mm": inter_4,
        "c3vd_repl4_joint_gain_median_mm": jg_4,
        "c3vd_repl4_mesh_acc_before_after_mm": [acc_before, acc_after],
        "c3vd_repl4_mesh_comp_before_after_mm": [comp_before, comp_after],
        "sizing_w0_stereo_shape_mm": b4["by_window"]["0"]["mae_mm"]["stereo_shape"],
        "sizing_w24_stereo_shape_mm": b4["by_window"]["24"]["mae_mm"]["stereo_shape"],
        "sizing_w24_consistent_planar_mm": b4["by_window"]["24"]["mae_mm"]["b4_consistent_planar"],
    }
    print("\n=== 8. TRACEABILITY VERIFICATION ===")
    for k, v in results["traceability_checks"].items():
        print(f"  {k}: {v}")

    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nSaved runs/phase_b/b9_statistics/summary.json")


if __name__ == "__main__":
    main()
