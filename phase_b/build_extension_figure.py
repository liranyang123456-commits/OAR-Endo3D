"""Build a publication-grade 4-panel overview figure for Frozen Phase B external validation."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "runs/phase_b/b6_extension"
DEV = ROOT / "runs/phase_b/b5_joint_ba/summary.json"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    data = json.loads((EXT / "summary.json").read_text())
    dev = json.loads(DEV.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=0.91, hspace=0.48, wspace=0.30)

    # Panel a: E1 EndoEgoSim 8 Extension clips
    ax = axes[0, 0]
    e1_scored = [c for c in data["E1_endosim_ext8"]["clips"] if c["status"] == "scored"]
    x1 = np.arange(len(e1_scored))
    g1 = [c["mae_mm"]["gain"] for c in e1_scored]
    colors1 = ["#14566b" if g >= -0.005 else "#c4702a" for g in g1]
    ax.bar(x1, g1, color=colors1, width=0.62)
    ax.axhline(0, color="#495057", lw=0.7)
    ax.set_xticks(x1)
    ax.set_xticklabels([c["sequence"][-3:] for c in e1_scored], fontsize=6.8)
    ax.set_ylabel("MAE gain vs Phase A (mm)")
    ax.set_title(f"a  E1: EndoEgoSim ext. ({len(e1_scored)} scored)", loc="left", fontweight="bold", fontsize=8.0)

    # Panel b: E2a Castings + E2b C3VDv2 c2_sigmoid
    ax = axes[0, 1]
    e2a = [c for c in data["E2a_unseen_castings"]["clips"] if c["status"] == "scored"]
    e2b = [c for c in data["E2b_c3vdv2_c2_sigmoid"]["clips"] if c["status"] == "scored"]
    e2_all = e2a + e2b
    x2 = np.arange(len(e2_all))
    g2 = [c["mae_mm"]["gain"] for c in e2_all]
    colors2 = ["#26766e" if i < len(e2a) else "#14566b" for i in range(len(e2_all))]
    colors2 = [col if g >= -0.005 else "#c4702a" for col, g in zip(colors2, g2)]
    ax.bar(x2, g2, color=colors2, width=0.65)
    ax.axvline(len(e2a) - 0.5, color="#8b9294", ls="--", lw=0.8)
    ax.axhline(0, color="#495057", lw=0.7)
    ax.set_xticks(x2)
    ax.set_xticklabels([c["sequence"][-2:] for c in e2_all], fontsize=6.5)
    ax.set_ylabel("MAE gain vs Phase A (mm)")
    ax.set_title("b  E2: Unseen castings | C3VDv2 c2_sigmoid", loc="left", fontweight="bold", fontsize=8.0)

    # Panel c: E3 DRENDS ex vivo ToF MAE (Static vs Phase A vs Phase B)
    ax = axes[1, 0]
    organs = [
        ("Seq01_Colon_Med", "Colon"),
        ("Seq04_Intestine_Med", "Intestine"),
        ("Seq07_Stomach_Med", "Stomach"),
        ("Seq10_Pancreas_Med", "Pancreas"),
    ]
    x3 = np.arange(len(organs))
    w = 0.25
    org_d = data["E3_drends_exvivo"]["organs"]
    ax.bar(x3 - w, [org_d[k]["metrics"]["static"]["mae_mm"] for k, _ in organs], width=w, color="#b8c2c7", label="Static prior")
    ax.bar(x3, [org_d[k]["metrics"]["phase_a"]["mae_mm"] for k, _ in organs], width=w, color="#c4702a", label="Phase A")
    ax.bar(x3 + w, [org_d[k]["metrics"]["phase_b"]["mae_mm"] for k, _ in organs], width=w, color="#14566b", label="Phase B (frozen)")
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in organs])
    ax.set_ylabel("ToF depth MAE (mm)")
    ax.set_title("c  E3: DRENDS ex vivo organs (ToF)", loc="left", fontweight="bold", fontsize=8.0)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")

    # Panel d: Fit-camera pose RMSE reduction across all simulation cohorts
    ax = axes[1, 1]
    cohorts = [
        ("Dev (6)", dev["pooled"]["fit_pose_rmse_median_mm"]["orig"], dev["pooled"]["fit_pose_rmse_median_mm"]["b5"]),
        ("E1 Ext", data["E1_endosim_ext8"]["pose_rmse_median_mm"]["orig"], data["E1_endosim_ext8"]["pose_rmse_median_mm"]["b5"]),
        ("E2a Cast", data["E2a_unseen_castings"]["pose_rmse_median_mm"]["orig"], data["E2a_unseen_castings"]["pose_rmse_median_mm"]["b5"]),
        ("E2b C3VDv2", data["E2b_c3vdv2_c2_sigmoid"]["pose_rmse_median_mm"]["orig"], data["E2b_c3vdv2_c2_sigmoid"]["pose_rmse_median_mm"]["b5"]),
    ]
    x4 = np.arange(len(cohorts))
    ax.bar(x4 - 0.18, [c[1] for c in cohorts], width=0.34, color="#c4702a", label="Phase A (EgoLite)")
    ax.bar(x4 + 0.18, [c[2] for c in cohorts], width=0.34, color="#14566b", label="Phase B (B5 BA)")
    ax.set_xticks(x4)
    ax.set_xticklabels([c[0] for c in cohorts], fontsize=6.8)
    ax.set_ylabel("Median fit-pose RMSE (mm)")
    ax.set_title("d  Fit-camera pose RMSE across cohorts", loc="left", fontweight="bold", fontsize=8.0)
    ax.legend(frameon=False, fontsize=6.4)

    fig.savefig(EXT / "extension_validation.pdf")
    fig.savefig(EXT / "extension_validation.png", dpi=200)
    plt.close(fig)
    print("Saved extension validation overview to", EXT / "extension_validation.png")


if __name__ == "__main__":
    main()
