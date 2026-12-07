"""Summarize and plot all four Phase B upgrades (B1, B2, B3, B4) against Phase A baselines."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "phase_b"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    b1 = json.loads((OUT / "b1_writeback/summary.json").read_text())
    b2 = json.loads((OUT / "b2_verifier/summary.json").read_text())
    b3 = json.loads((OUT / "b3_proposals/summary.json").read_text())
    b4 = json.loads((OUT / "b4_metric_init/scores.json").read_text())
    b5_path = OUT / "b5_joint_ba/summary.json"
    b5 = json.loads(b5_path.read_text()) if b5_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=0.91, hspace=0.45, wspace=0.30)

    # Panel (a) B1: Whole-surface Oracle gain Phase A soft vs B1 bilateral+ARAP+decoupled
    ax = axes[0, 0]
    clips = ["seq_00900187", "seq_00900346", "seq_00900669"]
    x = np.arange(len(clips))
    w = 0.26
    ax.bar(x - w, [1e3 * b1[c]["phase_a_soft_whole_gain_mm"] for c in clips], width=w, color="#b8c2c7", label="Phase A soft")
    ax.bar(x, [1e3 * b1[c]["step_a2_decoupled_whole_gain_mm"] for c in clips], width=w, color="#7db7b0", label="A2 decoupled")
    ax.bar(x + w, [1e3 * b1[c]["b1_whole_gain_mm"] for c in clips], width=w, color="#14566b", label="B1 bilat+ARAP")
    ax.set_xticks(x)
    ax.set_xticklabels([c[-3:] for c in clips])
    ax.set_ylabel("Whole-surface gain (µm)")
    ax.set_title("a  B1: Write-back actuator (Oracle)", loc="left", fontweight="bold", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.5)

    # Panel (b) B2: Anchor-PnP check localization precision & harmful rejection
    ax = axes[0, 1]
    b2_arms = [("phase_a", "Phase A\n(interp)"), ("pnp_only_old_gate", "B2 Anchor\nPnP"), ("b2_pnp_mds", "B2 PnP\n+ MDS")]
    y = np.arange(len(b2_arms))
    h_vals = [b2["pooled"]["arms"][k]["h"] for k, _ in b2_arms]
    b_vals = [-b2["pooled"]["arms"][k]["b"] for k, _ in b2_arms]
    ax.barh(y, h_vals, color="#26766e", height=0.55, label="Helpful (>0.5mm)")
    ax.barh(y, b_vals, color="#c4702a", height=0.55, label="Harmful (>0.5mm)")
    ax.axvline(0, color="#495057", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in b2_arms])
    ax.invert_yaxis()
    ax.set_xlabel("Accepted shifts (-harmful / +helpful)")
    ax.set_title("b  B2: Check-camera PnP + MDS gate", loc="left", fontweight="bold", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")

    # Panel (c) B5+B3+B1 vs B3+B1: End-to-end surface MAE gain on 6 EndoEgoSim clips
    ax = axes[1, 0]
    c6 = sorted(b3["clips"].keys())
    x6 = np.arange(len(c6))
    g_b3_b1 = [b3["clips"][c]["surface_mae_mm"]["gain_b3_b1"] for c in c6]
    if b5 is not None:
        g_b5_full = [b5["clips"][c]["surface_mae_mm"]["gain_full"] for c in c6]
        ax.bar(x6 - 0.18, g_b3_b1, width=0.35, color="#b8c2c7", label="B3+B1 (EgoLite pose)")
        ax.bar(x6 + 0.18, g_b5_full, width=0.35, color="#14566b", label="B5+B3+B1 (Joint BA)")
        ax.set_title("c  B5+B3+B1: Joint BA + multi-frame surface gain", loc="left", fontweight="bold", fontsize=8.0)
    else:
        g_b3_b2_b1 = [b3["clips"][c]["surface_mae_mm"]["gain_b3_b2_b1"] for c in c6]
        ax.bar(x6 - 0.18, g_b3_b1, width=0.35, color="#14566b", label="B3+B1")
        ax.bar(x6 + 0.18, g_b3_b2_b1, width=0.35, color="#26766e", label="B3+B2+B1")
        ax.set_title("c  B3+B2+B1: Real multi-frame surface gain", loc="left", fontweight="bold", fontsize=8.2)
    ax.axhline(0, color="#495057", lw=0.7)
    ax.set_xticks(x6)
    ax.set_xticklabels([c[-3:] for c in c6])
    ax.set_ylabel("Surface MAE gain (mm)")
    ax.legend(frameon=False, fontsize=6.3)

    # Panel (d) B4: Held-out DRENDS tissue sizing (Stomach + Pancreas)
    ax = axes[1, 1]
    b4_arms = [
        ("mono", "Mono"),
        ("shaft", "Shaft"),
        ("stereo_scale", "Stereo\nscale"),
        ("stereo_shape", "Phase A\nshape"),
        ("b4_consistent_planar", "B4\nconsistent"),
    ]
    x4 = np.arange(len(b4_arms))
    st_v = [b4["by_organ"]["Seq07_Stomach_Med"]["mae_mm"][k] for k, _ in b4_arms]
    pa_v = [b4["by_organ"]["Seq10_Pancreas_Med"]["mae_mm"][k] for k, _ in b4_arms]
    pl_v = [b4["mae_mm"][k] for k, _ in b4_arms]
    ax.bar(x4 - 0.25, st_v, width=0.24, color="#26766e", label="Stomach (6)")
    ax.bar(x4, pa_v, width=0.24, color="#c4702a", label="Pancreas (4)")
    ax.bar(x4 + 0.25, pl_v, width=0.24, color="#14566b", label="Pooled (10)")
    ax.set_xticks(x4)
    ax.set_xticklabels([lbl for _, lbl in b4_arms], fontsize=6.8)
    ax.set_ylabel("Chord length MAE (mm)")
    ax.set_title("d  B4: Cross-frame DRENDS metric init", loc="left", fontweight="bold", fontsize=8.2)
    ax.legend(frameon=False, fontsize=6.5)

    fig.savefig(OUT / "phase_b_overview.pdf")
    fig.savefig(OUT / "phase_b_overview.png", dpi=200)
    plt.close(fig)
    print("Saved Phase B overview chart to", OUT / "phase_b_overview.png")


if __name__ == "__main__":
    main()
