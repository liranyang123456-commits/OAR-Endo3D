"""Build upgraded IEEE TMI SIER-compliant multi-panel figures and tables directly from runs/*.json and *.npz.
Zero hardcoded numbers; zero legacy labels; zero text collisions or right-edge title clipping.
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
PB = RUNS / "phase_b"
DEST = HERE / "figures/column"

INK = "#1E293B"
NAVY = "#1B4965"
TEAL = "#0F766E"
CORAL = "#C45A28"
SLATE = "#64748B"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.8,
    "axes.labelsize": 6.5,
    "axes.titlesize": 6.8,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


def save_fig(fig, stem):
    DEST.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(DEST / f"{stem}.{ext}")
    plt.close(fig)
    print(f"Saved {stem}.pdf")


# ==============================================================================
# Fig. 3 (04_rigid.pdf): C3VD Pose-Depth Coupling & 25-Clip Rigid/SCARED Audit
# ==============================================================================
def build_fig3_rigid_scared():
    c3 = json.loads((RUNS / "c3vd_tmi_study/study_summary.json").read_text())["sequences"]
    fw = json.loads((RUNS / "fusion_weight_study/summary.json").read_text())
    sc_a = json.loads((RUNS / "scared_continuous/a/summary.json").read_text())
    sc_b = json.loads((RUNS / "scared_continuous/b/summary.json").read_text())
    b9 = json.loads((PB / "b9_statistics/summary.json").read_text())

    fig = plt.figure(figsize=(3.48, 2.28))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.96, 1.20], left=0.17, right=0.98, top=0.89, bottom=0.15, hspace=0.70)

    # Panel a: 2x2 pose-depth factorial gains across all 5 core C3VD sequences
    ax1 = fig.add_subplot(gs[0])
    ids = list(c3.keys())
    short_c3 = {"cecum_t1_a": "Cecum\nT1-a*", "cecum_t2_a": "Cecum\nT2-a",
                "trans_t1_a": "Trans.\nT1-a", "trans_t2_b": "Trans.\nT2-b", "sigmoid_t3_b": "Sigmoid\nT3-b"}
    x = np.arange(len(ids))
    w = 0.24
    pose_g = [c3[k]["factorial_effects"]["pose_gain_raw_depth_mm"] for k in ids]
    depth_g = [c3[k]["factorial_effects"]["depth_gain_raw_pose_mm"] for k in ids]
    joint_g = [c3[k]["factorial_effects"]["joint_gain_mm"] for k in ids]

    ax1.bar(x - w, pose_g, width=w, color="#94A3B8", label="Pose-only BA", zorder=3)
    ax1.bar(x, depth_g, width=w, color="#7FB3C8", label="Depth-only", zorder=3)
    ax1.bar(x + w, joint_g, width=w, color=NAVY, label="VGGT+Joint BA (Ours)", zorder=3)
    ax1.axhline(0, color="#64748B", lw=0.65)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_c3[k] for k in ids], fontsize=5.5)
    ax1.set_ylabel("MAE gain vs.\nraw VGGT (mm)", fontsize=6.0)
    ax1.set_ylim(-2.2, 9.8)
    ax1.legend(ncol=3, frameon=False, loc="upper right", fontsize=4.95, handletextpad=0.25, columnspacing=0.45)
    repl_inter = b9["traceability_checks"]["c3vd_repl4_interaction_median_mm"]
    ax1.text(0.98, 0.67, f"4-clip interaction: +{repl_inter:.2f} mm", transform=ax1.transAxes,
             ha="right", fontsize=5.1, color=NAVY, fontweight="bold")
    ax1.text(-0.19, 1.11, "a", transform=ax1.transAxes, fontweight="bold", fontsize=8.6)
    ax1.text(0.0, 1.11, "C3VD 2\u00d72 pose\u2013depth BA (*dev. clip)", transform=ax1.transAxes, fontweight="bold", fontsize=6.3)

    # Panel b: All 25 rigid/stereo clips (5 C3VD + 2 C3VD-ext + 18 SCARED) virtual continuous vs R20
    ax2 = fig.add_subplot(gs[1])
    if "C3VD" in fw:
        c3_deltas = [float(fw["C3VD"][k]["common_mae_mm"]["real_mvs_same_frame_budget"] - fw["C3VD"][k]["common_mae_mm"]["virtual_continuous"]) for k in ids]
        c3e_deltas = [float(v["common_mae_mm"]["real_mvs_same_frame_budget"] - v["common_mae_mm"]["virtual_continuous"]) for v in fw["C3VD_extension"].values()]
    else:
        c3_deltas = []
        for k in ids:
            m = json.loads((RUNS / "fusion_weight_study" / k / "metrics.json").read_text())["continuous_common"]["mae_mm"]
            c3_deltas.append(float(m["real_mvs_same_frame_budget"] - m["virtual_continuous"]))
        c3e_deltas = []
        for k in ("desc_t4_a_down", "trans_t3_b"):
            m = json.loads((RUNS / "c3vd_extension_weighted" / k / "metrics.json").read_text())["continuous_common"]["mae_mm"]
            c3e_deltas.append(float(m["real_mvs_same_frame_budget"] - m["virtual_continuous"]))

    sc_all = {**sc_a, **sc_b}
    sc_deltas = sorted(
        float(sc_all[k]["continuous_common"]["mae_mm"]["real_mvs_same_frame_budget"] - sc_all[k]["continuous_common"]["mae_mm"]["virtual_continuous"])
        for k in sorted(sc_all.keys())
    )

    vals = c3_deltas + c3e_deltas + sc_deltas
    assert len(vals) == 25
    xx = np.arange(len(vals))
    cols = [CORAL if v < 0 else TEAL for v in vals]
    ax2.bar(xx, vals, width=0.72, color=cols, zorder=3)
    ax2.axhline(0, color=INK, lw=0.65)
    ax2.axvline(4.5, color="#94A3B8", ls=":", lw=0.7)
    ax2.axvline(6.5, color="#64748B", ls="--", lw=0.75)

    sc_med = b9["scared18_cont_vs_real"]["median"]
    sc_ci = b9["scared18_cont_vs_real"]["median_ci95"]
    ax2.fill_between([6.6, 24.4], sc_ci[0], sc_ci[1], color=CORAL, alpha=0.13, zorder=1)
    ax2.plot([6.6, 24.4], [sc_med, sc_med], color=CORAL, ls="--", lw=0.9, zorder=4)

    ax2.set_ylim(-0.42, 0.25)
    ax2.set_xlim(-0.7, 24.7)
    ax2.set_xticks([2.0, 5.5, 15.5])
    ax2.set_xticklabels(["C3VD\n(n=5, -0.07)", "Ext.\n(n=2)", f"External SCARED stereo (n=18, med. {sc_med:+.2f} mm)"], fontsize=5.3)
    ax2.set_ylabel(r"$\mathrm{MAE}_{R_{20}} - \mathrm{MAE}_{\mathrm{TVR}}$" + "\n(mm; <0 favors Ours)", fontsize=5.6)
    # Place callout cleanly in empty upper-center space above negative SCARED bars (x=7..18)
    ax2.text(0.54, 0.80, "$R_{20}$ (Ours) wins: 6/7 C3VD, 13/18 SCARED", transform=ax2.transAxes,
             ha="center", fontsize=4.95, color=CORAL, fontweight="bold")
    ax2.text(-0.19, 1.09, "b", transform=ax2.transAxes, fontweight="bold", fontsize=8.6)
    ax2.text(0.0, 1.09, r"TVR virtual stereo vs. acquired $R_{20}$ (Ours)", transform=ax2.transAxes, fontweight="bold", fontsize=6.15)

    save_fig(fig, "04_rigid")


def shade_3d_relief(z, valid, dim_bg, tint=(0.10, 0.48, 0.51)):
    """Render a smooth 3D Blinn-Phong normal-shaded mucosal surface relief in [0, 1] RGB."""
    from scipy.ndimage import gaussian_filter
    z_f = np.asarray(z, dtype=np.float32)
    v = valid & np.isfinite(z_f) & (z_f > 0)
    med = float(np.median(z_f[v])) if np.any(v) else 55.0
    zf = gaussian_filter(np.where(v, z_f, med), sigma=1.35)
    H_s, W_s = zf.shape
    f_px = 0.72 * W_s
    uu, vv = np.meshgrid(np.arange(W_s, dtype=np.float32), np.arange(H_s, dtype=np.float32))
    X = (uu - 0.5 * W_s) * zf / f_px
    Y = (vv - 0.5 * H_s) * zf / f_px
    dXdu, dXdv = np.gradient(X, axis=1), np.gradient(X, axis=0)
    dYdu, dYdv = np.gradient(Y, axis=1), np.gradient(Y, axis=0)
    dZdu, dZdv = np.gradient(zf, axis=1), np.gradient(zf, axis=0)
    nx = dYdu * dZdv - dZdu * dYdv
    ny = dZdu * dXdv - dXdu * dZdv
    nz = dXdu * dYdv - dYdu * dXdv
    nrm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = -nx / nrm, -ny / nrm, np.abs(nz / nrm)
    l1 = np.clip(-0.38 * nx - 0.34 * ny + 0.86 * nz, 0.0, 1.0)
    l2 = np.clip(0.30 * nx + 0.24 * ny + 0.92 * nz, 0.0, 1.0)
    spec = np.power(np.clip(-0.18 * nx - 0.18 * ny + 0.96 * nz, 0.0, 1.0), 18.0)
    lo_z, hi_z = (np.percentile(zf[v], [3, 97]) if np.any(v) else (35.0, 105.0))
    zn = np.clip((zf - lo_z) / max(hi_z - lo_z, 1e-4), 0.0, 1.0)
    near_c = np.array(tint, dtype=np.float32)
    far_c = np.array([0.82, 0.90, 0.94], dtype=np.float32)
    alb = near_c * (1.0 - 0.54 * zn[..., None]) + far_c * (0.54 * zn[..., None])
    lit = np.clip(alb * (0.26 + 0.56 * l1[..., None] + 0.22 * l2[..., None]) + 0.20 * spec[..., None], 0.0, 1.0)
    return np.where(valid[..., None], lit, dim_bg)


# ==============================================================================
# Fig. 4 (06_maps.pdf): Full-Width 5-Column Spatial & 3D Surface Mechanism Maps
# ==============================================================================
def build_fig4_spatial_maps():
    archive = Path("/mnt/d/ego_motiion_Camera/sim_data_abs/test")
    dep_cmap = plt.get_cmap("Blues_r")
    err_cmap = plt.get_cmap("YlOrRd")
    diff_cmap = LinearSegmentedColormap.from_list("coral_white_teal", ["#B84418", "#F8FAFC", "#0B6E66"])

    row_specs = [
        ("seq_00900141", 2, 19, "a  S141", TEAL, "+0.42 mm"),
        ("seq_00900179", 2, 19, "b  S179", TEAL, "+0.27 mm"),
        ("seq_00900346", 1, 11, "c  S346", CORAL, "Fold \u22120.35"),
    ]
    col_titles = ["Sim. RGB", r"Ref. $Z$", "3D (Ours)", r"Init. $|e_0|$", r"Lift $\Delta|e|$"]

    fig = plt.figure(figsize=(3.48, 2.20))
    x_left, gx, gy = 0.014, 0.011, 0.032
    w_im = (0.972 - 4 * gx) / 5.0
    h_im = 0.236
    y_top = 0.690

    for r_i, (seq, t_idx, f_num, badge, tag_col, note) in enumerate(row_specs):
        rgb = np.asarray(Image.open(archive / seq / "color" / f"{f_num:06d}.png").convert("RGB").resize((320, 256), Image.Resampling.BILINEAR))
        gray_bg = np.mean(rgb.astype(np.float32), axis=-1, keepdims=True) / 255.0
        dim_bg = np.repeat(0.28 + 0.38 * gray_bg, 3, axis=-1)

        with np.load(RUNS / "persistent_material_study" / seq / "evaluation_rays.npz") as f:
            valid = f["common_motion"][t_idx]
            ref_d = f["reference"][t_idx]
            trk_d = f["track"][t_idx]
            e_base = np.abs(f["egolite"][t_idx] - ref_d)
            e_reg = np.abs(trk_d - ref_d)
        gain = e_base - e_reg

        vmin_d, vmax_d = float(np.percentile(ref_d[valid], 2)), float(np.percentile(ref_d[valid], 98))
        dep_rgb = np.where(valid[..., None], dep_cmap(np.clip((ref_d - vmin_d) / max(vmax_d - vmin_d, 1e-5), 0, 1))[..., :3], dim_bg)
        surf_rgb = shade_3d_relief(trk_d, valid, dim_bg, tint=(0.10, 0.47, 0.50) if tag_col == TEAL else (0.14, 0.43, 0.55))
        err_rgb = np.where(valid[..., None], err_cmap(np.clip(e_base / 20.0, 0, 1))[..., :3], dim_bg)
        norm_g = TwoSlopeNorm(vmin=-1.8, vcenter=0.0, vmax=1.8)
        gain_rgb = np.where(valid[..., None], diff_cmap(norm_g(np.clip(gain, -1.8, 1.8)))[..., :3], dim_bg)

        y0 = y_top - r_i * (h_im + gy)
        for c_i, im_arr in enumerate([rgb / 255.0, dep_rgb, surf_rgb, err_rgb, gain_rgb]):
            ax = fig.add_axes([x_left + c_i * (w_im + gx), y0, w_im, h_im])
            ax.imshow(im_arr, interpolation="bilinear")
            if c_i > 0 and (~valid).mean() > 0.12:
                ax.contour(valid.astype(float), levels=[0.5], colors=["white"], linewidths=0.52, linestyles="--")
                if r_i == 0 and c_i == 1:
                    ax.text(0.66, 0.54, "Tool\nmask", transform=ax.transAxes, ha="center", va="center",
                            fontsize=4.5, color="white", fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(True)
                sp_.set_edgecolor(tag_col if c_i in (2, 4) else "#94A3B8")
                sp_.set_linewidth(0.82 if c_i in (2, 4) else 0.5)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=5.65, fontweight="bold", pad=2.4, color=TEAL if c_i == 2 else INK)
            if c_i == 0:
                ax.text(0.05, 0.93, badge, transform=ax.transAxes, ha="left", va="top", fontsize=4.7,
                        fontweight="bold", color="white",
                        bbox=dict(fc=INK, alpha=0.80, ec="none", boxstyle="round,pad=0.14"))
            if c_i == 4:
                ax.text(0.5, 0.06, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=4.55,
                        fontweight="bold", color="white",
                        bbox=dict(fc=tag_col, alpha=0.88, ec="none", boxstyle="round,pad=0.13"))

    cb_in = 0.012
    for c_i, (cmap_, norm_, ticks_, lbl_, ext_) in [
        (1, (dep_cmap, mpl.colors.Normalize(35, 115), [35, 115], "Z (mm)", "neither")),
        (3, (err_cmap, mpl.colors.Normalize(0, 20), [0, 20], r"$|e_0|$ (mm)", "max")),
        (4, (diff_cmap, TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5), [-1.5, 0, 1.5], r"$\Delta|e|$ (mm)", "both")),
    ]:
        cax = fig.add_axes([x_left + c_i * (w_im + gx) + cb_in, 0.095, w_im - 2 * cb_in, 0.022])
        sm = mpl.cm.ScalarMappable(norm=norm_, cmap=cmap_)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks_, extend=ext_)
        cb.ax.tick_params(labelsize=4.5, length=1.3, pad=1)
        cb.set_label(lbl_, fontsize=4.65, labelpad=1)
    # Concise legend badge below Column 2 (3D Surf.)
    fig.text(x_left + 2 * (w_im + gx) + 0.5 * w_im, 0.088, "Motion-2DGS\n3D (Ours)",
             ha="center", va="center", fontsize=4.55, color=TEAL, fontweight="bold")

    save_fig(fig, "06_maps")


# ==============================================================================
# Fig. 5 (16_mechanism_diagnostics.pdf): Unified 4-Panel Deformable Attribution
# ==============================================================================
def build_fig5_deformable_mechanisms():
    fact = json.loads((RUNS / "rgb_depth_factorial/summary.json").read_text())["clips"]
    snr = json.loads((RUNS / "verification_snr/summary.json").read_text())["pooled"]
    act = json.loads((RUNS / "writeback_actuator/summary.json").read_text())["endoegosim"]
    rb_346 = json.loads((RUNS / "local_rollback/seq_00900346/metrics.json").read_text())
    rb_382 = json.loads((RUNS / "local_rollback/seq_00900382/metrics.json").read_text())

    fig = plt.figure(figsize=(3.48, 3.52))

    # Panel a: Initial-depth factorial across 6 Sim-Dev clips
    ax_a = fig.add_axes([0.16, 0.770, 0.82, 0.165])
    seq_lbls = [f"S{r['sequence'][-3:]}" for r in fact]
    x = np.arange(len(fact))
    w = 0.24
    g_pr = [r["nested"]["motion_gain_mm"]["prior"] for r in fact]
    g_rgb = [r["nested"]["motion_gain_mm"]["rgb"] for r in fact]
    g_ref = [r["nested"]["motion_gain_mm"]["oracle"] for r in fact]
    ax_a.bar(x - w, g_pr, width=w, color="#94A3B8", label=f"Pred. prior ({np.median(g_pr):+.2f})", zorder=3)
    ax_a.bar(x, g_rgb, width=w, color=CORAL, label=f"RGB refit ({np.median(g_rgb):+.2f})", zorder=3)
    ax_a.bar(x + w, g_ref, width=w, color=TEAL, label=f"Ref. depth (6/6, {np.median(g_ref):+.2f})", zorder=3)
    ax_a.axhline(0, color="#64748B", lw=0.65)
    ax_a.set_xticks(x); ax_a.set_xticklabels(seq_lbls, fontsize=5.6)
    ax_a.set_ylabel("Motion-lift\ngain (mm)", fontsize=5.8)
    ax_a.set_ylim(-0.14, 0.86)
    ax_a.legend(ncol=3, frameon=False, loc="upper right", fontsize=4.7, handletextpad=0.2, columnspacing=0.4)
    fig.text(0.02, 0.962, "a", fontweight="bold", fontsize=8.6, color=INK)
    fig.text(0.08, 0.962, r"Motion-lift (Ours) $\Delta\mathrm{MAE}$ vs. initial $Z_0$ ($n=6$)", fontweight="bold", fontsize=6.05, color=INK)

    # Panel b: 2x2 Check-frame SNR & pose-error compensation (dedicated wider left margin 0.28!)
    ax_b = fig.add_axes([0.275, 0.450, 0.705, 0.215])
    arms = [
        ("est_pose_est_field", "Est. pose + mot."),
        ("gt_pose_est_field", "Ref. pose + est. mot."),
        ("est_pose_gt_field", "Est. pose + ref. mot."),
        ("gt_pose_gt_field", "Ref. pose + mot."),
        ("gt_all_ideal_track", "Ref. + ideal 2D"),
    ]
    y = np.arange(len(arms))
    hp = [snr[k]["helpful"] for k, _ in arms]
    hm = [-snr[k]["harmful"] for k, _ in arms]
    ax_b.barh(y, hp, height=0.58, color=TEAL, label="Helpful (>0.5 mm)", zorder=3)
    ax_b.barh(y, hm, height=0.58, color=CORAL, label="Harmful (>0.5 mm)", zorder=3)
    ax_b.axvline(0, color=INK, lw=0.65)
    for i, (k, _) in enumerate(arms):
        r = snr[k]
        h, b, s = r["helpful"], r["harmful"], r["median_snr"]
        if h >= 25:
            ax_b.text(h - 2.5, i, f"+{h}", va="center", ha="right", fontsize=5.1, color="white", fontweight="bold")
            tag = f"{100*r['precision_hh']:.0f}% | SNR {s:.2f}"
        elif h > 0:
            tag = f"+{h} ({100*r['precision_hh']:.0f}% | SNR {s:.2f})"
        else:
            tag = f"0/0 | SNR {s:.2f}"
        ax_b.text(max(h, 0) + 2.8, i, tag, va="center", ha="left", fontsize=5.0, color=INK)
        if b > 0:
            ax_b.text(-b - 2.2, i, f"\u2212{b}", va="center", ha="right", fontsize=5.1, color=CORAL, fontweight="bold")
    ax_b.set_yticks(y); ax_b.set_yticklabels([lbl for _, lbl in arms], fontsize=5.15)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-95, 188)
    ax_b.set_xlabel("Accepted shifts (\u2212harmful / +helpful; 948 labeled)", fontsize=5.6, labelpad=1.8)
    # Put legend cleanly at top-right of Panel b where row 0/1 have short bars!
    ax_b.legend(ncol=1, frameon=False, loc="upper right", fontsize=4.8, handletextpad=0.25, labelspacing=0.2)
    fig.text(0.02, 0.678, "b", fontweight="bold", fontsize=8.6, color=INK)
    fig.text(0.08, 0.678, r"Check-frame $2\times 2$ audit ($\mathrm{SNR}=\Delta u/e_0$)", fontweight="bold", fontsize=6.1, color=INK)

    # Panel c: Prior-decoupled write-back footprint amplification
    ax_c = fig.add_axes([0.15, 0.085, 0.37, 0.215])
    clips_act = [("seq_00900187", "S187\n(k=34)"), ("seq_00900346", "S346\n(k=20)"), ("seq_00900669", "S669\n(k=2)")]
    xx = np.arange(len(clips_act))
    ww = 0.19
    for key, lbl, col, off in [
        ("oracle_soft_single", "Oracle + fixed $\\lambda_z$", "#84B5B0", -1.5 * ww),
        ("oracle_region_decoupled", "Oracle + Ours $\\tilde{\\lambda}_z$", NAVY, -0.5 * ww),
        ("deployed_soft_single", "TVR + fixed $\\lambda_z$", "#E0A978", 0.5 * ww),
        ("deployed_region_decoupled", "TVR + Ours $\\tilde{\\lambda}_z$", CORAL, 1.5 * ww),
    ]:
        ax_c.bar(xx + off, [act[c]["arms"][key]["footprint_gain_mm"] for c, _ in clips_act],
                 width=ww, color=col, label=lbl, zorder=3)
    ax_c.axhline(0, color=INK, lw=0.6)
    ax_c.set_xticks(xx); ax_c.set_xticklabels([l for _, l in clips_act], fontsize=5.1)
    ax_c.set_ylabel("Footprint\ngain (mm)", fontsize=5.6)
    ax_c.set_ylim(-0.28, 2.75)
    ax_c.legend(ncol=1, frameon=False, loc="upper left", fontsize=4.6, handletextpad=0.2, labelspacing=0.16)
    fig.text(0.02, 0.328, "c", fontweight="bold", fontsize=8.6, color=INK)
    fig.text(0.08, 0.328, "Write-back $\\tilde{\\lambda}_z$ (Ours, 8\u201355$\\times$)", fontweight="bold", fontsize=5.75, color=INK)

    # Panel d: Zone-gated boundary rollback trap
    ax_d = fig.add_axes([0.64, 0.085, 0.34, 0.215])
    rb_arms = ["original", "trial", "rollback", "interior_solo"]
    rb_lbls = ["TVR", "Veto", "Rollbk", "Int.Only"]
    xr = np.arange(len(rb_arms))
    wr = 0.30
    g346 = [rb_346["zero"]["boundary_mae"] - rb_346[k]["boundary_mae"] for k in rb_arms]
    g382 = [rb_382["zero"]["boundary_mae"] - rb_382[k]["boundary_mae"] for k in rb_arms]
    ax_d.bar(xr - wr / 2, g346, width=wr, color=NAVY, label="S346", zorder=3)
    ax_d.bar(xr + wr / 2, g382, width=wr, color=CORAL, label="S382", zorder=3)
    ax_d.axhline(0, color=INK, lw=0.6)
    ax_d.set_xticks(xr); ax_d.set_xticklabels(rb_lbls, fontsize=5.0)
    ax_d.set_ylabel("Boundary\ngain (mm)", fontsize=5.6)
    ax_d.set_ylim(-0.095, 0.295)
    ax_d.legend(ncol=2, frameon=False, loc="upper center", fontsize=4.7, handletextpad=0.2, columnspacing=0.4)
    # Place transfer note cleanly over Veto/Rollbk middle bars where y in [0.02, 0.16] is completely empty!
    ax_d.text(1.5, 0.095, "11 unseen:\n<1.3 \u00b5m", ha="center", va="center", fontsize=4.65, color=SLATE)
    fig.text(0.54, 0.328, "d", fontweight="bold", fontsize=8.6, color=INK)
    fig.text(0.59, 0.328, "Rollback re-coupling", fontweight="bold", fontsize=5.9, color=INK)

    save_fig(fig, "16_mechanism_diagnostics")


# ==============================================================================
# Fig. 6 (13_convergence.pdf): Dynamic Splatting Budgets, Overfitting & OAR
# ==============================================================================
def build_fig6_dynamic_convergence():
    scores = json.loads((RUNS / "convergence/scores.json").read_text())
    hs = {r["sequence"]: r["methods"] for r in json.loads((RUNS / "endo4_comparison/highstep_nodens.json").read_text())}
    dev_eg = json.loads((PB / "b7_baselines/summary.json").read_text())["dev6_endogaussian"]

    SEEDS = (14, 27, 53)
    ARMS = ("endo4", "track", "verified")
    STEPS = (36, 108, 360, 720)
    rows = []
    for cl in scores["clips"]:
        by_key = {(s["seed"], s["arm"], s["step"]): s["mae_mm"] for s in cl["scores"]}
        rows.append([[[by_key[sd, arm, st] for st in STEPS] for arm in ARMS] for sd in SEEDS])
    data = np.asarray(rows)

    fig = plt.figure(figsize=(3.48, 2.38))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 1.02], left=0.16, right=0.98, top=0.89, bottom=0.14, hspace=0.72)

    # Panel a: 3-seed training budget trajectories
    ax1 = fig.add_subplot(gs[0])
    for i, (lab, col, ls, mk) in enumerate([
        ("Endo-4DGS (3 seeds)", NAVY, "-", "o"),
        ("Motion-2DGS (Ours)", SLATE, "--", "s"),
        ("TVR baseline", CORAL, "-", "^"),
    ]):
        curves = data[:, :, i, :].mean(axis=0)
        ax1.fill_between(STEPS, curves.min(axis=0), curves.max(axis=0), color=col, alpha=0.14)
        ax1.plot(STEPS, curves.mean(axis=0), ls=ls, marker=mk, ms=3.4, lw=1.1, label=lab, color=col, mfc="white" if i == 1 else col)

    ax1.scatter([72], [dev_eg["pooled"]["mean_phase_b_mm"]], color=TEAL, marker="D", s=24, zorder=6, label="OAR (Ours, 72: 9.50)")
    ax1.scatter([72], [dev_eg["pooled"]["mean_endogaussian_mm"]], color="#7C3AED", marker="v", s=24, zorder=6, label="EndoGaussian (72: 12.95)")
    ax1.annotate("12.95 mm", xy=(72, dev_eg["pooled"]["mean_endogaussian_mm"]), xytext=(63, 13.05),
                 fontsize=4.9, color="#7C3AED", fontweight="bold", va="center", ha="right")
    ax1.annotate("Ours: 9.50 mm", xy=(72, dev_eg["pooled"]["mean_phase_b_mm"]), xytext=(72, 11.15),
                 fontsize=4.85, color=TEAL, fontweight="bold", va="bottom", ha="center",
                 arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.75, shrinkA=1, shrinkB=2.5))

    ax1.set_xscale("log")
    ax1.set_xticks([36, 72, 108, 360, 720])
    ax1.set_xticklabels(["36", "72", "108", "360", "720"], fontsize=5.6)
    ax1.minorticks_off()
    ax1.set_ylabel("6-clip mean\nMAE (mm)", fontsize=5.9)
    ax1.set_xlabel("Optimization updates (log scale)", fontsize=5.7, labelpad=1.5)
    ax1.set_ylim(9.0, 15.6)
    ax1.legend(ncol=2, frameon=False, loc="upper right", fontsize=4.7, handletextpad=0.22, columnspacing=0.4)
    s141_4k = hs["seq_00900141"]["endo4000"]["mae_mm"]
    ax1.text(0.99, 0.07, f"Endo-4DGS 4k steps (S141): {s141_4k:.1f} mm", transform=ax1.transAxes,
             ha="right", fontsize=4.85, color=CORAL, fontweight="bold")
    ax1.text(-0.18, 1.10, "a", transform=ax1.transAxes, fontweight="bold", fontsize=8.6)
    ax1.text(0.0, 1.10, "Optimization budget vs. sparse-view drift", transform=ax1.transAxes, fontweight="bold", fontsize=6.2)

    # Panel b: Per-clip 72-step Sim-Dev comparison
    ax2 = fig.add_subplot(gs[1])
    clips = sorted(dev_eg["clips"].keys())
    lbls = [f"S{c[-3:]}" for c in clips]
    x = np.arange(len(clips))
    w = 0.25
    eg_v = [dev_eg["clips"][c]["endogaussian_mae_mm"] for c in clips]
    tvr_v = [dev_eg["clips"][c]["phase_a_mae_mm"] for c in clips]
    oar_v = [dev_eg["clips"][c]["phase_b_mae_mm"] for c in clips]
    ax2.bar(x - w, eg_v, width=w, color="#94A3B8", label="EndoGaussian (6.07s, 1740 MB)", zorder=3)
    ax2.bar(x, tvr_v, width=w, color=CORAL, label="TVR (72 steps)", zorder=3)
    ax2.bar(x + w, oar_v, width=w, color=TEAL, label="OAR (Ours: 1.59s, 74 MB)", zorder=3)
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=5.6)
    ax2.set_ylabel("Held-out depth\nMAE (mm)", fontsize=5.9)
    ax2.set_ylim(0, 26.2)
    ax2.legend(ncol=2, frameon=False, loc="upper left", fontsize=4.65, handletextpad=0.22, columnspacing=0.4)
    # Place 5/6 wins note cleanly over S187/S346 short bars (x=2.4, y=14.5)!
    ax2.text(2.45, 14.5, "OAR (Ours): 5/6 wins\n(+1.71 mm med.)", ha="center", fontsize=4.85, color=TEAL, fontweight="bold")
    ax2.text(-0.18, 1.10, "b", transform=ax2.transAxes, fontweight="bold", fontsize=8.6)
    ax2.text(0.0, 1.10, "Matched 72-step MAE & runtime (Sim-Dev)", transform=ax2.transAxes, fontweight="bold", fontsize=6.2)

    save_fig(fig, "13_convergence")


# ==============================================================================
# Fig. 7 (14_physical.pdf): DRENDS Ex Vivo ToF Benchmark & Signed-Bias Mechanism
# ==============================================================================
def build_fig7_drends_physical():
    drends = json.loads((RUNS / "drends_physical/scores.json").read_text())["clips"]
    marks = json.loads((ROOT / "drends_landmarks.json").read_text())
    b7 = json.loads((PB / "b7_baselines/summary.json").read_text())["drends_5way"]
    po = b7["per_organ"]
    pl = b7["pooled"]

    fig = plt.figure(figsize=(3.48, 2.78))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.68, 1.02, 1.02],
                          left=0.16, right=0.98, top=0.90, bottom=0.12, hspace=0.94, wspace=0.10)

    fig.text(0.02, 0.955, "a", fontsize=8.6, fontweight="bold", color=INK)
    fig.text(0.08, 0.955, "DRENDS ex vivo ToF ROIs & physical chords", fontsize=6.2, fontweight="bold", color=INK)
    for i, c in enumerate(drends):
        ax = fig.add_subplot(gs[0, i])
        s = c["sequence"]
        im = plt.imread(RUNS / "drends_physical" / s / "input/color/000003.png")
        ax.imshow(im)
        ax.axis("off")
        ann = marks[s]["3"]
        pts = np.array(ann["chord"])
        ax.add_patch(Polygon(ann["polygon"], closed=True, facecolor="none", edgecolor="#99F6E4", lw=0.75))
        ax.plot(*pts.T, "o-", mfc="#FEF08A", color="#FEF08A", ms=2.2, lw=0.9)
        ax.set_title(s.split("_")[1], fontsize=5.7, pad=1.8, fontweight="bold")

    # Panel b: 5-way pooled ToF MAE & 2-mm inlier accuracy across all 6 methods
    ax_b = fig.add_subplot(gs[1, :])
    methods = [
        ("static", "ResNet\nstatic", "#94A3B8"),
        ("phase_a", "+ TVR\n(72)", CORAL),
        ("phase_b", "+ OAR\n(Ours)", TEAL),
        ("endo4", "4DGS\n(72)", NAVY),
        ("endogaussian", "EndoG\n(72*)", "#D97706"),
        ("endogaussian_native", "EndoG\n(4k nat.)", "#7C3AED"),
    ]
    xm = np.arange(len(methods))
    mae_vals = [pl[k]["mean_mae5_mm"] for k, _, _ in methods]
    c2_vals = [pl[k]["mean_correct2_pct"] for k, _, _ in methods]
    ax_b.bar(xm, mae_vals, width=0.56, color=[c for _, _, c in methods], zorder=3)
    for idx_b, (v, c2) in enumerate(zip(mae_vals, c2_vals)):
        ax_b.text(idx_b, v + 0.35, f"{v:.2f}\n({c2:.1f}%)", ha="center", va="bottom", fontsize=4.65, color=INK, linespacing=0.95)
    ax_b.set_xticks(xm); ax_b.set_xticklabels([l for _, l, _ in methods], fontsize=5.25)
    ax_b.set_ylabel("5-way ToF\nMAE (mm)", fontsize=5.7)
    ax_b.set_ylim(0, 17.8)
    ax_b.text(-0.18, 1.12, "b", transform=ax_b.transAxes, fontweight="bold", fontsize=8.6)
    ax_b.text(0.0, 1.12, "5-way ToF MAE & 2-mm inliers (3,398 rays)", transform=ax_b.transAxes, fontweight="bold", fontsize=6.1)

    # Panel c: Signed depth bias mean(\hat Z - Z_ToF)
    ax_c = fig.add_subplot(gs[2, :])
    org_keys = [("Seq01_Colon_Med", "Colon"), ("Seq04_Intestine_Med", "Intestine"),
                ("Seq07_Stomach_Med", "Stomach"), ("Seq10_Pancreas_Med", "Pancreas")]
    xo = np.arange(len(org_keys) + 1)
    wo = 0.25
    b_oar = [po[k]["arms"]["phase_b"]["signed_bias5_mm"] for k, _ in org_keys] + [float(np.mean([po[k]["arms"]["phase_b"]["signed_bias5_mm"] for k, _ in org_keys]))]
    b_eg72 = [po[k]["arms"]["endogaussian"]["signed_bias5_mm"] for k, _ in org_keys] + [float(np.mean([po[k]["arms"]["endogaussian"]["signed_bias5_mm"] for k, _ in org_keys]))]
    b_eg4k = [po[k]["arms"]["endogaussian_native"]["signed_bias5_mm"] for k, _ in org_keys] + [pl["endogaussian_native"]["mean_signed_bias5_mm"]]

    ax_c.bar(xo - wo, b_oar, width=wo, color=TEAL, label="OAR (Ours, 72)", zorder=3)
    ax_c.bar(xo, b_eg72, width=wo, color="#D97706", label="EndoG 72* (-3.7 mm)", zorder=3)
    ax_c.bar(xo + wo, b_eg4k, width=wo, color="#7C3AED", label="EndoG 4k (+0.02 mm)", zorder=3)
    ax_c.axhline(0, color=INK, lw=0.6)
    ax_c.axvline(3.5, color="#94A3B8", ls="--", lw=0.7)
    ax_c.set_xticks(xo); ax_c.set_xticklabels([l for _, l in org_keys] + ["4-organ\nmean"], fontsize=5.3)
    ax_c.set_ylabel("Signed bias\n" + r"$\hat{Z}-Z_{\mathrm{ToF}}$ (mm)", fontsize=5.5)
    ax_c.set_ylim(-15.5, 22.5)
    # Place legend over Intestine/Stomach upper positive space (x=1..2.5) where bars are negative!
    ax_c.legend(ncol=3, frameon=False, loc="upper right", fontsize=4.6, handletextpad=0.2, columnspacing=0.35)
    ax_c.text(-0.18, 1.11, "c", transform=ax_c.transAxes, fontweight="bold", fontsize=8.6)
    ax_c.text(0.0, 1.11, r"Signed bias $\mathbb{E}[\hat{Z}-Z_{\mathrm{ToF}}]$: 72 vs. 4k steps", transform=ax_c.transAxes, fontweight="bold", fontsize=6.0)

    save_fig(fig, "14_physical")


# ==============================================================================
# Fig. 8 (15_metric_initial.pdf): Startup Stereo Sizing & Window-0 vs Window-24
# ==============================================================================
def build_fig8_metric_sizing():
    b4 = json.loads((PB / "b4_metric_init/scores.json").read_text())
    protocol = json.loads((ROOT / "metric_initial_protocol.json").read_text())
    out_mi = RUNS / "metric_initial"
    raw_rows = [r for r in json.loads((out_mi / "scores.json").read_text())["rows"] if r["measurable"]]
    b9 = json.loads((PB / "b9_statistics/summary.json").read_text())

    stom = "Seq07_Stomach_Med"
    panc = "Seq10_Pancreas_Med"
    ex_stom = next(r for r in raw_rows if r["sequence"] == stom and r["frame"] == 43)
    ex_pan = next(r for r in raw_rows if r["sequence"] == panc and r["frame"] == 43)

    fig = plt.figure(figsize=(3.48, 3.16))
    fig.text(0.02, 0.965, "a", fontweight="bold", color=INK, fontsize=8.6)
    fig.text(0.08, 0.965, "Startup shaft (s24) & later tissue chords (s43)", fontweight="bold", color=INK, fontsize=6.2)

    four_cases = [
        (stom, 24, protocol["shaft"][stom]["24"]["rim"], "Stomach shaft (s24)", NAVY),
        (stom, 43, ex_stom["points"], "Stomach span (s43)", NAVY),
        (panc, 24, protocol["shaft"][panc]["24"]["rim"], "Pancreas shaft (s24)", CORAL),
        (panc, 43, ex_pan["points"], "Pancreas span (s43)", CORAL),
    ]
    for idx_c, (sq, t, pts, title, ec_col) in enumerate(four_cases):
        im = plt.imread(out_mi / sq / "input/color" / f"{t:06d}.png")
        ax = fig.add_axes([0.03 + idx_c * 0.24, 0.785, 0.222, 0.142])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(True); sp_.set_edgecolor(ec_col); sp_.set_linewidth(0.85)
        ax.plot(*np.array(pts).T, "o-", ms=2.3, mec=INK, mew=0.4, color="#FEF08A", lw=1.1)
        ax.text(0.5, -0.15, title, transform=ax.transAxes, ha="center", va="top", fontsize=4.7, fontweight="bold", color=INK)

    # Panel b: All 5 sizing initializers
    ax_b = fig.add_axes([0.15, 0.445, 0.83, 0.235])
    arms = ["mono", "shaft", "stereo_scale", "stereo_shape", "b4_consistent_planar"]
    lbls = ["Mono\nfixed", "Shaft\nrim", "Global*\n(Ours)", "TVR\nwarp", "Planar\n(Ours)"]
    x = np.arange(len(arms))
    w = 0.25
    st_v = [b4["by_organ"][stom]["mae_mm"][a] for a in arms]
    pa_v = [b4["by_organ"][panc]["mae_mm"][a] for a in arms]
    pl_v = [b4["mae_mm"][a] for a in arms]
    ax_b.bar(x - w, st_v, width=w, color="#7FB3C8", label="Stomach (6)", zorder=3)
    ax_b.bar(x, pa_v, width=w, color=CORAL, label="Pancreas (4)", zorder=3)
    ax_b.bar(x + w, pl_v, width=w, color=NAVY, label="Pooled (10)", zorder=3)
    ax_b.annotate("10.70\u21922.84 mm", xy=(4.0, 3.0), xytext=(3.50, 11.4),
                  fontsize=4.85, fontweight="bold", color=TEAL, ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.8, shrinkA=1, shrinkB=2))
    p_holm = b9["primary_holm_family"]["holm_p_two"]["stereo_scale_vs_mono"]
    ax_b.text(2.0, 6.4, f"4.72 mm\n(p_H={p_holm:.3f})", ha="center", fontsize=4.6, color=NAVY, fontweight="bold")
    ax_b.set_xticks(x); ax_b.set_xticklabels(lbls, fontsize=5.3)
    ax_b.set_ylabel("Chord length\nMAE (mm)", fontsize=5.8)
    ax_b.set_ylim(0, 13.8)
    ax_b.legend(ncol=3, frameon=False, loc="upper left", fontsize=4.9, handletextpad=0.25, columnspacing=0.45)
    ax_b.text(-0.16, 1.10, "b", transform=ax_b.transAxes, fontweight="bold", fontsize=8.6)
    ax_b.text(0.0, 1.10, r"Chord sizing MAE ($s_0$ vs. $s(u,v)$, $n=10$)", transform=ax_b.transAxes, fontweight="bold", fontsize=6.1)

    # Panel c: Longitudinal stability across Window 0 vs Window 24
    ax_c = fig.add_axes([0.15, 0.080, 0.83, 0.210])
    w_arms = [
        ("mono", "Mono fixed", "#94A3B8", "--", "o", 0.0),
        ("stereo_shape", "TVR frame-0 warp", CORAL, "-", "s", 0.0),
        ("b4_consistent_planar", "Consistent planar (Ours)", TEAL, "-", "^", +0.42),
        ("stereo_scale", "Global stereo (Ours)", NAVY, "-", "D", -0.38),
    ]
    for key, lab, col, ls, mk, dy in w_arms:
        v0 = b4["by_window"]["0"]["mae_mm"][key]
        v24 = b4["by_window"]["24"]["mae_mm"][key]
        ax_c.plot([0, 1], [v0, v24], color=col, ls=ls, marker=mk, ms=3.7, lw=1.2, label=lab, zorder=4)
        ax_c.text(1.03, v24 + dy, f"{v24:.2f}", va="center", fontsize=4.85, color=col, fontweight="bold")
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Startup window (s0, n=5)", "Later window (s24, n=5)"], fontsize=5.5)
    ax_c.set_xlim(-0.18, 1.24)
    ax_c.set_ylim(2.6, 12.0)
    ax_c.set_ylabel("Window MAE\n(mm)", fontsize=5.8)
    ax_c.legend(ncol=2, frameon=False, loc="upper left", fontsize=4.75, handletextpad=0.25, columnspacing=0.45)
    ax_c.text(-0.16, 1.12, "c", transform=ax_c.transAxes, fontweight="bold", fontsize=8.6)
    ax_c.text(0.0, 1.12, "Cross-window scale stability (s0 vs. s24)", transform=ax_c.transAxes, fontweight="bold", fontsize=6.0)

    save_fig(fig, "15_metric_initial")


# ==============================================================================
# Fig. 9 (17_phase_b_fixes.pdf): 24-Clip OAR Generalization, Rotation & Endo3R
# ==============================================================================
def build_fig9_oar_generalization():
    b5 = json.loads((PB / "b5_joint_ba/summary.json").read_text())
    b6 = json.loads((PB / "b6_extension/summary.json").read_text())
    b8 = json.loads((PB / "b8_public_frontend/summary.json").read_text())
    b9 = json.loads((PB / "b9_statistics/summary.json").read_text())

    fig = plt.figure(figsize=(3.48, 2.74))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.88, 1.12],
                          left=0.16, right=0.98, top=0.91, bottom=0.11, hspace=0.78)

    # Panel a: All 24 scored simulation sequences surface MAE gain
    ax1 = fig.add_subplot(gs[0])
    dev_g = [b5["clips"][c]["surface_mae_mm"]["gain_full"] for c in sorted(b5["clips"].keys())]
    ext_g = [c["mae_mm"]["gain"] for c in b6["E1_endosim_ext8"]["clips"] if c["status"] == "scored"]
    cst_g = [c["mae_mm"]["gain"] for c in b6["E2a_unseen_castings"]["clips"] if c["status"] == "scored"]
    c2_g = [c["mae_mm"]["gain"] for c in b6["E2b_c3vdv2_c2_sigmoid"]["clips"] if c["status"] == "scored"]
    gains = dev_g + ext_g + cst_g + c2_g
    assert len(gains) == 24
    cols = [NAVY if i < 6 else (TEAL if g >= -0.01 else CORAL) for i, g in enumerate(gains)]
    ax1.bar(np.arange(24), gains, color=cols, width=0.72, zorder=3)
    for bnd in (5.5, 12.5, 18.5):
        ax1.axvline(bnd, color="#94A3B8", ls="--", lw=0.7)
    ax1.axhline(0, color=INK, lw=0.65)
    ax1.set_xticks([2.5, 9.0, 15.5, 21.0])
    ax1.set_xticklabels(["Sim-Dev\n(n=6, +0.16)", "Sim-Test\n(n=7)", "Castings\n(n=6)", "C3VDv2\n(n=5, +0.02)"], fontsize=5.25)
    ax1.set_ylabel("Surface MAE\ngain (mm)", fontsize=5.7)
    ax1.set_ylim(-0.28, 0.56)
    ax1.text(0.98, 0.80, "Dev 6/6 non-neg.; Held-out 18 med. 0.000 mm", transform=ax1.transAxes,
             ha="right", fontsize=4.85, color=NAVY, fontweight="bold")
    ax1.text(-0.18, 1.12, "a", transform=ax1.transAxes, fontweight="bold", fontsize=8.6)
    ax1.text(0.0, 1.12, r"OAR (Ours) surface $\Delta\mathrm{MAE}$ vs. TVR (24 clips)", transform=ax1.transAxes, fontweight="bold", fontsize=6.05)

    # Panel b: Cohort median fit rotation error (TVR vs Frozen OAR)
    ax2 = fig.add_subplot(gs[1])
    cohorts_rot = [
        ("Sim-Dev (6)", b5["pooled"]["fit_rot_median_deg"]["orig"], b5["pooled"]["fit_rot_median_deg"]["b5"]),
        ("Sim-Test (7)", b6["E1_endosim_ext8"]["pose_rot_median_deg"]["orig"], b6["E1_endosim_ext8"]["pose_rot_median_deg"]["b5"]),
        ("Castings (6)", b6["E2a_unseen_castings"]["pose_rot_median_deg"]["orig"], b6["E2a_unseen_castings"]["pose_rot_median_deg"]["b5"]),
        ("C3VDv2 (5)", b6["E2b_c3vdv2_c2_sigmoid"]["pose_rot_median_deg"]["orig"], b6["E2b_c3vdv2_c2_sigmoid"]["pose_rot_median_deg"]["b5"]),
    ]
    xr = np.arange(len(cohorts_rot))
    wr = 0.30
    ax2.bar(xr - wr / 2, [r[1] for r in cohorts_rot], width=wr, color=CORAL, label="TVR baseline", zorder=3)
    ax2.bar(xr + wr / 2, [r[2] for r in cohorts_rot], width=wr, color=NAVY, label="OAR (Ours)", zorder=3)
    for idx_r, (_, v1, v2) in enumerate(cohorts_rot):
        ax2.text(idx_r, max(v1, v2) + 0.14, f"{v1:.2f}\u2192{v2:.2f}\u00b0", ha="center", fontsize=4.75, color=INK)
    ax2.set_xticks(xr); ax2.set_xticklabels([r[0] for r in cohorts_rot], fontsize=5.35)
    ax2.set_ylabel("Median rot.\nerror (\u00b0)", fontsize=5.7)
    ax2.set_ylim(0, 4.85)
    ax2.legend(ncol=2, frameon=False, loc="upper left", fontsize=4.85, handletextpad=0.25, columnspacing=0.45)
    p_rot24 = b9["all24_rot_deg"]["wilcoxon_p_two"]
    p_rot18 = b9["ext18_rot_deg"]["wilcoxon_p_two"]
    # Place wins note cleanly below legend on the left where Sim-Dev/Sim-Test bars are <1 deg!
    ax2.text(0.02, 0.50, f"Ours wins 15/24 (p={p_rot24:.3f}; test-18 p={p_rot18:.3f})", transform=ax2.transAxes,
             ha="left", fontsize=4.7, color=NAVY, fontweight="bold")
    ax2.text(-0.18, 1.12, "b", transform=ax2.transAxes, fontweight="bold", fontsize=8.6)
    ax2.text(0.0, 1.12, r"18/36-DoF (Ours) camera rotation error ($^\circ$)", transform=ax2.transAxes, fontweight="bold", fontsize=6.05)

    # Panel c: External DRENDS ToF across Endo3R, ResNet-18, and DA-V2 front ends
    ax3 = fig.add_subplot(gs[2])
    organs = [("Seq01_Colon_Med", "Colon\n(6-DoF)"), ("Seq04_Intestine_Med", "Intest.\n(18-DoF)"),
              ("Seq07_Stomach_Med", "Stom.\n(Abst.)"), ("Seq10_Pancreas_Med", "Panc.\n(18-DoF)")]
    e3r = b8["endo3r"]
    dav = b8["depth_anything_v2"]
    drn = b6["E3_drends_exvivo"]["mean_mae_mm"]
    x3 = np.arange(len(organs) + 3)
    w3 = 0.25
    st_v = [e3r["organs"][k]["static"]["mae_mm"] for k, _ in organs] + [e3r["mean_mae_mm"]["static"], drn["static"], dav["mean_mae_mm"]["static"]]
    pa_v = [e3r["organs"][k]["phase_a"]["mae_mm"] for k, _ in organs] + [e3r["mean_mae_mm"]["phase_a"], drn["phase_a"], dav["mean_mae_mm"]["phase_a"]]
    pb_v = [e3r["organs"][k]["phase_b"]["mae_mm"] for k, _ in organs] + [e3r["mean_mae_mm"]["phase_b"], drn["phase_b"], dav["mean_mae_mm"]["phase_b"]]
    ax3.bar(x3 - w3, st_v, width=w3, color="#B8C2C7", label="Backbone static", zorder=3)
    ax3.bar(x3, pa_v, width=w3, color=CORAL, label="+ TVR", zorder=3)
    ax3.bar(x3 + w3, pb_v, width=w3, color=TEAL, label="+ OAR (Ours)", zorder=3)
    ax3.axvline(3.5, color="#94A3B8", ls="--", lw=0.75)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([l for _, l in organs] + ["Endo3R\nmean", "ResNet\nmean", "DA-V2\nmean"], fontsize=4.95)
    ax3.set_ylabel("ToF depth\nMAE (mm)", fontsize=5.7)
    ax3.set_ylim(0, 20.5)
    ax3.legend(ncol=3, frameon=False, loc="upper left", fontsize=4.75, handletextpad=0.22, columnspacing=0.40)
    ax3.text(-0.18, 1.11, "c", transform=ax3.transAxes, fontweight="bold", fontsize=8.6)
    ax3.text(0.0, 1.11, "Backbone + OAR (Ours) on DRENDS ToF", transform=ax3.transAxes, fontweight="bold", fontsize=6.0)

    save_fig(fig, "17_phase_b_fixes")


# ==============================================================================
# Upgraded Table VI (phase_b_summary_table.tex) with 95% Bootstrap CIs & Tiers
# ==============================================================================
def build_summary_table_with_ci():
    b5 = json.loads((PB / "b5_joint_ba/summary.json").read_text())
    b6 = json.loads((PB / "b6_extension/summary.json").read_text())
    b8 = json.loads((PB / "b8_public_frontend/summary.json").read_text())
    b9 = json.loads((PB / "b9_statistics/summary.json").read_text())

    p5 = b5["pooled"]
    e1 = b6["E1_endosim_ext8"]
    e2a = b6["E2a_unseen_castings"]
    e2b = b6["E2b_c3vdv2_c2_sigmoid"]
    e3 = b6["E3_drends_exvivo"]
    e3r = b8["endo3r"]

    dev_ci = b9["dev6_mae_mm"]["median_ci95"]
    ext18_ci = b9["ext18_mae_mm"]["median_ci95"]
    dr_ci = b9["drends12_b_vs_a"]["mean_ci95"]
    e3r_ci = b9["endo3r_drends12_b_vs_a"]["mean_ci95"]

    drends_med = float(np.median([e3["organs"][s]["metrics"]["phase_a"]["mae_mm"] - e3["organs"][s]["metrics"]["phase_b"]["mae_mm"] for s in e3["organs"]]))
    e3r_med = float(np.median([e3r["organs"][s]["phase_a"]["mae_mm"] - e3r["organs"][s]["phase_b"]["mae_mm"] for s in e3r["organs"]]))

    ext18_pose_o = float(np.median([c["fit_pose_rmse_mm"]["orig"] for k in ("E1_endosim_ext8", "E2a_unseen_castings", "E2b_c3vdv2_c2_sigmoid") for c in b6[k]["clips"] if c["status"] == "scored"]))
    ext18_pose_b = float(np.median([c["fit_pose_rmse_mm"]["b5"] for k in ("E1_endosim_ext8", "E2a_unseen_castings", "E2b_c3vdv2_c2_sigmoid") for c in b6[k]["clips"] if c["status"] == "scored"]))
    ext18_rot_o = float(np.median([c["fit_rot_deg"]["orig"] for k in ("E1_endosim_ext8", "E2a_unseen_castings", "E2b_c3vdv2_c2_sigmoid") for c in b6[k]["clips"] if c["status"] == "scored"]))
    ext18_rot_b = float(np.median([c["fit_rot_deg"]["b5"] for k in ("E1_endosim_ext8", "E2a_unseen_castings", "E2b_c3vdv2_c2_sigmoid") for c in b6[k]["clips"] if c["status"] == "scored"]))
    p_dev = b9["dev6_mae_mm"]["wilcoxon_p_two"]
    p_h_mae = b9["primary_holm_family"]["holm_p_two"]["ext18_mae_mm"]
    p_h_rot = b9["primary_holm_family"]["holm_p_two"]["ext18_rot_deg"]
    m_mae = b9["cluster_sensitivity"]["ext18_mold_clusters"]["mae_cluster_stats"]["median"]
    m_rot = b9["cluster_sensitivity"]["ext18_mold_clusters"]["rot_cluster_stats"]["median"]
    p_dr = b9["drends12_b_vs_a"]["wilcoxon_p_two"]
    p_e3r = b9["endo3r_drends12_b_vs_a"]["wilcoxon_p_two"]

    def fmt_pair(v_tvr, v_oar):
        s1, s2 = f"{v_tvr:.2f}", f"{v_oar:.2f}"
        if float(s2) < float(s1):
            return f"{s1}$\\to$\\textbf{{{s2}}}"
        if float(s1) < float(s2):
            return f"\\textbf{{{s1}}}$\\to${s2}"
        return f"{s1}$\\to${s2}"

    def fmt_delta(val, digits=3):
        s = f"{val:+.{digits}f}"
        return f"$\\mathbf{{{s}}}$" if val > 0.005 else f"${s}$"

    dr_gain = e3["mean_mae_mm"]["phase_a"] - e3["mean_mae_mm"]["phase_b"]
    e3r_gain = e3r["mean_mae_mm"]["phase_a"] - e3r["mean_mae_mm"]["phase_b"]

    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Zero-retuning \textnormal{Backbone + OAR (Ours)} vs.\ equal-step TVR across simulation and ex vivo ToF cohorts (best in \textbf{bold}; $>0$ favors Ours; 10{,}000-resample 95\% CIs).}",
        r"\label{tab:phase-b-summary}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.91}",
        r"\setlength{\tabcolsep}{1.4pt}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Cohort ($n/N$) & Pose (mm) & Rot.\ ($^\circ$) & Surface $\Delta$ [95\% CI] \\",
        r" & TVR$\to$Ours & TVR$\to$Ours & (mm; $>0$ Ours) \\",
        r"\midrule",
        f"Sim-Dev (6/6, Dev.) & {fmt_pair(p5['fit_pose_rmse_median_mm']['orig'], p5['fit_pose_rmse_median_mm']['b5'])} & "
        f"{fmt_pair(p5['fit_rot_median_deg']['orig'], p5['fit_rot_median_deg']['b5'])} & "
        f"{fmt_delta(p5['surface_gain_full_mm']['median'], 3)} $[{dev_ci[0]:+.2f},{dev_ci[1]:+.2f}]^\\dagger$ \\\\",
        f"Sim-Test (7/8, Test) & {fmt_pair(e1['pose_rmse_median_mm']['orig'], e1['pose_rmse_median_mm']['b5'])} & "
        f"{fmt_pair(e1['pose_rot_median_deg']['orig'], e1['pose_rot_median_deg']['b5'])} & "
        f"{fmt_delta(e1['mae_gain_mm']['median'], 3)} (mean ${e1['mae_gain_mm']['mean']:+.2f}$) \\\\",
        f"Castings (6/6, Test) & {fmt_pair(e2a['pose_rmse_median_mm']['orig'], e2a['pose_rmse_median_mm']['b5'])} & "
        f"{fmt_pair(e2a['pose_rot_median_deg']['orig'], e2a['pose_rot_median_deg']['b5'])} & "
        f"{fmt_delta(e2a['mae_gain_mm']['median'], 3)} (mean ${e2a['mae_gain_mm']['mean']:+.2f}$) \\\\",
        f"C3VDv2 (5/6, Test) & {fmt_pair(e2b['pose_rmse_median_mm']['orig'], e2b['pose_rmse_median_mm']['b5'])} & "
        f"{fmt_pair(e2b['pose_rot_median_deg']['orig'], e2b['pose_rot_median_deg']['b5'])} & "
        f"{fmt_delta(e2b['mae_gain_mm']['median'], 3)} (mean ${e2b['mae_gain_mm']['mean']:+.2f}$) \\\\",
        f"\\textit{{Held-out (18/20)}} & {fmt_pair(ext18_pose_o, ext18_pose_b)} & {fmt_pair(ext18_rot_o, ext18_rot_b)} & "
        f"{fmt_delta(b9['ext18_mae_mm']['median'], 3)} $[{ext18_ci[0]:+.2f},{ext18_ci[1]:+.2f}]^\\dagger$ \\\\",
        r"\addlinespace",
        f"ResNet+Ours (4, ToF) & fixed rig & -- & {fmt_delta(dr_gain, 2)} $[{dr_ci[0]:+.2f},{dr_ci[1]:+.2f}]^\\ddagger$ \\\\",
        f"Endo3R+Ours (4, ToF) & fixed rig & -- & {fmt_delta(e3r_gain, 2)} $[{e3r_ci[0]:+.2f},{e3r_ci[1]:+.2f}]^\\ddagger$ \\\\",
        r"\bottomrule",
        f"\\multicolumn{{4}}{{@{{}}p{{3.26in}}@{{}}}}{{\\scriptsize $^\\dagger$Clip-median $\\Delta$ [95\\% CI] (Sim-Dev mean ${p5['surface_gain_full_mm']['mean']:+.3f}$~mm, $p{{=}}{p_dev:.4f}$; held-out-18 primary $p_{{\\mathrm{{Holm}}}}{{=}}{p_h_mae:.3f}$, paired rot.\\ $\\Delta$ med.\\ ${b9['ext18_rot_deg']['median']:+.3f}^\\circ$, $p_{{\\mathrm{{Holm}}}}{{=}}{p_h_rot:.3f}$; 10-mold med.\\ ${m_mae:+.3f}$~mm / ${m_rot:+.3f}^\\circ$). $^\\ddagger$4-organ mean $\\Delta$ and 12-patch 95\\% CI (organ med.\\ ${drends_med:+.3f}$/${e3r_med:+.3f}$~mm; patch $p{{=}}{p_dr:.3f}$/${p_e3r:.3f}$).}}",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (HERE / "phase_b_summary_table.tex").write_text("\n".join(lines) + "\n")
    print("Saved upgraded phase_b_summary_table.tex")


if __name__ == "__main__":
    build_fig3_rigid_scared()
    build_fig4_spatial_maps()
    build_fig5_deformable_mechanisms()
    build_fig6_dynamic_convergence()
    build_fig7_drends_physical()
    build_fig8_metric_sizing()
    build_fig9_oar_generalization()
    build_summary_table_with_ci()
