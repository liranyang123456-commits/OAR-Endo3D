"""Build Figure 9 (18_visual_comparisons.pdf): Dense 40-panel (4 rows x 10 columns) multi-cohort
qualitative RGB, reference depth, 3D reconstructed surface relief, and error/residual gallery across
2 C3VD phantoms (a1, a2), 2 SCARED ex vivo stereo scenes (b1, b2), and ALL 4 DRENDS physical ToF
porcine organs (c1 Colon, c2 Intestine, d1 Stomach, d2 Pancreas)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("/root/miniconda3/envs/vrih_dfsfm/lib/python3.10/site-packages", "/root/.cache/tmi-drends", str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import drends_metrology as metro
from c3vd import Rectification
from drends_mesh_reference import mesh_reference
from scared_study import read_left_video, rectification as scared_rect

OUT_FIG = HERE / "figures/column/18_visual_comparisons"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 5.3,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def colorize_depth(z, valid, vmin=None, vmax=None, cmap="Blues_r", bg_val=236):
    v = valid & np.isfinite(z) & (z > 0)
    if vmin is None or vmax is None:
        vmin, vmax = np.percentile(z[v], [2, 98])
    cm = mpl.colormaps[cmap]
    norm = np.clip((z - vmin) / max(vmax - vmin, 1e-5), 0.0, 1.0)
    rgb = (cm(norm)[..., :3] * 255).astype(np.uint8)
    rgb[~v] = bg_val
    return rgb, float(vmin), float(vmax)


def shade_3d_surface(z, valid, fov_mask=None, tint=(0.10, 0.48, 0.51), bg_val=236):
    """Render a smooth Blinn-Phong 3D normal-shaded mucosal surface relief from metric depth z."""
    from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
    v = valid & np.isfinite(z) & (z > 0)
    zf = np.asarray(z, dtype=np.float32).copy()
    if np.any(v):
        _, idx = distance_transform_edt(~v, return_indices=True)
        zf = zf[tuple(idx)]
    else:
        zf[:] = 50.0
    zf = gaussian_filter(zf, sigma=1.45)
    show = binary_fill_holes(binary_closing(v, iterations=4)) if fov_mask is None else fov_mask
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
    lo_z, hi_z = (np.percentile(zf[show], [3, 97]) if np.any(show) else (30.0, 90.0))
    zn = np.clip((zf - lo_z) / max(hi_z - lo_z, 1e-4), 0.0, 1.0)
    near_c = np.array(tint, dtype=np.float32)
    far_c = np.array([0.82, 0.90, 0.94], dtype=np.float32)
    alb = near_c * (1.0 - 0.54 * zn[..., None]) + far_c * (0.54 * zn[..., None])
    lit = np.clip(alb * (0.26 + 0.56 * l1[..., None] + 0.22 * l2[..., None]) + 0.20 * spec[..., None], 0.0, 1.0)
    out = (lit * 255.0).astype(np.uint8)
    out[~show] = bg_val
    return out


def colorize_abs_err(err, valid, vmax=12.0, bg_val=236):
    cm = mpl.colormaps["YlOrRd"]
    norm = np.clip(err / vmax, 0.0, 1.0)
    rgb = (cm(norm)[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = bg_val
    return rgb


def colorize_residual(res, valid, vlim=12.0):
    coral = np.array([196, 90, 40], dtype=np.float32)   # negative shift (-vlim)
    white = np.array([247, 249, 251], dtype=np.float32)  # 0 mm error
    navy = np.array([27, 73, 101], dtype=np.float32)     # positive shift (+vlim)
    t = np.clip(res / vlim, -1.0, 1.0)[..., None]
    pos = np.clip(t, 0.0, 1.0)
    neg = np.clip(-t, 0.0, 1.0)
    rgb = np.where(t >= 0, white * (1.0 - pos) + navy * pos, white * (1.0 - neg) + coral * neg)
    out = np.clip(rgb, 0, 255).astype(np.uint8)
    out[~valid] = 236
    return out


def load_c3vd(seq_name, short_lbl, badge, test_k, vmax_err=10.0):
    ba_npz = np.load(ROOT / f"runs/c3vd_tmi_study/{seq_name}/vggt-ba/heldout_depths.npz")
    ref = ba_npz["reference"][test_k]
    z_tvr = ba_npz["virtual_checked"][test_k]
    z_r20 = ba_npz["real_mvs_fused"][test_k]
    v = (ref > 0) & (z_tvr > 0) & (z_r20 > 0)

    cal_cands = list(Path("/mnt/e/World_Agent_Enoscopy/datasets/C3VD").rglob("*calib*.txt"))
    seq_cands = list(Path("/mnt/e/World_Agent_Enoscopy/datasets/C3VD").glob(f"{seq_name}*"))
    split = json.loads((ROOT / f"runs/c3vd_tmi_study/{seq_name}/vggt-ba/split.json").read_text())
    fid = split["test_ids"][test_k]
    rgb = None
    if cal_cands and seq_cands:
        cfiles = list(seq_cands[0].rglob(f"{fid:04d}_color.png"))
        if cfiles:
            rect = Rectification(cal_cands[0], 280, 224, 0.72)
            rgb = rect.rgb(cfiles[0])
    if rgb is None:
        vimg = ROOT / f"runs/c3vd_tmi_study/{seq_name}/vggt-ba/virtual/{min(test_k,5):02d}_center.png"
        rgb = np.asarray(Image.open(vimg).convert("RGB"))

    d_vis, d0, d1 = colorize_depth(ref, ref > 0)
    surf_vis = shade_3d_surface(z_r20, z_r20 > 0, fov_mask=(ref > 0) | (z_tvr > 0))
    m_tvr = float(np.abs(z_tvr - ref)[v].mean())
    m_r20 = float(np.abs(z_r20 - ref)[v].mean())
    return [
        (rgb, f"{short_lbl} (f{fid})", "#1E293B", False, badge),
        (d_vis, f"GT {d0:.0f}\u2013{d1:.0f} mm", "#1E293B", False, None),
        (surf_vis, "3D (Ours)", "#0F766E", False, None),
        (colorize_abs_err(np.abs(z_tvr - ref), v, vmax_err), f"TVR |e| {m_tvr:.2f}", "#C45A28", False, None),
        (colorize_abs_err(np.abs(z_r20 - ref), v, vmax_err), f"Ours |e| {m_r20:.2f}", "#0F766E", True, None),
    ]


def load_scared(sub, clip_name, short_lbl, badge, vmax_err=14.0):
    npz = np.load(ROOT / f"runs/scared_continuous/{sub}/{clip_name}/keyframe_depths.npz")
    ref = npz["reference"]
    z_tvr = npz["virtual_continuous"]
    z_r20 = npz["real_mvs_same_frame_budget"]
    v = (ref > 0) & (z_tvr > 0) & (z_r20 > 0)

    parts = clip_name.split("_")
    ds_tag, kf_tag = f"{parts[0]}_{parts[1]}", f"{parts[2]}_{parts[3]}"
    sc_root = Path("/mnt/e/World_Agent_Enoscopy/datasets/SCARED")
    clip_dirs = list(sc_root.rglob(f"{ds_tag}/**/{kf_tag}")) if sc_root.exists() else []
    rgb = None
    if clip_dirs:
        _, _, _, mapping = scared_rect(clip_dirs[0])
        rgb = read_left_video(clip_dirs[0], {0}, mapping)[0]
    if rgb is None:
        rgb = np.asarray(Image.open(ROOT / f"runs/scared_continuous/{sub}/{clip_name}/virtual/00_center.png").convert("RGB"))

    d_vis, d0, d1 = colorize_depth(ref, ref > 0)
    surf_vis = shade_3d_surface(z_r20, z_r20 > 0, fov_mask=(ref > 0) | (z_tvr > 0))
    m_tvr = float(np.abs(z_tvr - ref)[v].mean())
    m_r20 = float(np.abs(z_r20 - ref)[v].mean())
    return [
        (rgb, f"SCARED {short_lbl}", "#1E293B", False, badge),
        (d_vis, f"GT {d0:.0f}\u2013{d1:.0f} mm", "#1E293B", False, None),
        (surf_vis, "3D (Ours)", "#0F766E", False, None),
        (colorize_abs_err(np.abs(z_tvr - ref), v, vmax_err), f"TVR |e| {m_tvr:.2f}", "#C45A28", False, None),
        (colorize_abs_err(np.abs(z_r20 - ref), v, vmax_err), f"Ours |e| {m_r20:.2f}", "#0F766E", True, None),
    ]


def load_drends_organ(seq, short_lbl, badge, ti=1):
    annotations = json.loads((ROOT / "drends_landmarks.json").read_text())[seq]
    _, refs = metro.project_reference(seq)
    _, mesh_refs = mesh_reference(seq, (0, *metro.TEST))

    e3_npz = np.load(ROOT / f"runs/phase_b/b8_public_frontend/endo3r/{seq}/predictions.npz")
    prior_e3 = e3_npz["first_prior"]
    cal_e3 = metro.region(annotations["0"]["polygon"]) & (refs[0] > 0) & (prior_e3 > 0) & np.isfinite(prior_e3)
    g_e3 = float(np.median(refs[0][cal_e3] / prior_e3[cal_e3]))
    z_tvr = e3_npz["rgb"][ti] * g_e3
    z_oar = e3_npz["verified"][ti] * g_e3

    b6_npz = np.load(ROOT / f"runs/phase_b/b6_extension/drends/{seq}/predictions.npz")
    prior_b6 = b6_npz["first_prior"]
    cal_b6 = metro.region(annotations["0"]["polygon"]) & (refs[0] > 0) & (prior_b6 > 0) & np.isfinite(prior_b6)
    g_b6 = float(np.median(refs[0][cal_b6] / prior_b6[cal_b6]))
    z_eg = np.load(ROOT / f"runs/phase_b/b7_baselines/{seq}_endogaussian.npz")["depth"][ti] * g_b6

    t_frame = metro.TEST[ti]
    rgb = np.asarray(Image.open(ROOT / f"runs/drends_physical/{seq}/input/color/{t_frame:06d}.png").convert("RGB"))
    poly = np.asarray(annotations[str(t_frame)]["polygon"], np.int32)
    roi = metro.region(poly)
    mref = mesh_refs[ti + 1]
    sref = refs[ti + 1]
    vm = roi & (mref > 0) & (z_eg > 0) & (z_tvr > 0) & (z_oar > 0)
    vt = roi & (sref > 0) & (z_eg > 0) & (z_tvr > 0) & (z_oar > 0)

    ys, xs = np.where(vm)
    cy, cx = int(0.5 * (ys.min() + ys.max())), int(0.5 * (xs.min() + xs.max()))
    ch, cw = 168, 210  # exact 5:4 matching 280x224!
    y0 = int(np.clip(cy - ch // 2, 0, rgb.shape[0] - ch))
    x0 = int(np.clip(cx - cw // 2, 0, rgb.shape[1] - cw))
    sl = (slice(y0, y0 + ch), slice(x0, x0 + cw))

    rgb_vis = rgb.copy()
    cv2.polylines(rgb_vis, [poly], True, (255, 255, 255), 2, cv2.LINE_AA)
    surf_oar = shade_3d_surface(z_oar, np.isfinite(z_oar) & (z_oar > 0), fov_mask=np.ones_like(z_oar, dtype=bool))
    cv2.polylines(surf_oar, [poly], True, (254, 240, 138), 2, cv2.LINE_AA)
    dim_bg = (0.36 * rgb + 162).astype(np.uint8)

    def blend(p):
        out = dim_bg.copy()
        out[vm] = p[vm]
        cv2.polylines(out, [poly], True, (27, 73, 101), 1, cv2.LINE_AA)
        return out[sl]

    mae_eg = float(np.abs(z_eg - sref)[vt].mean())
    mae_tvr = float(np.abs(z_tvr - sref)[vt].mean())
    mae_oar = float(np.abs(z_oar - sref)[vt].mean())
    return [
        (rgb_vis[sl], f"{short_lbl} (s{t_frame})", "#1E293B", False, badge),
        (surf_oar[sl], "3D (Ours)", "#0F766E", False, None),
        (blend(colorize_residual(z_eg - mref, vm, 14.0)), f"EndoG ({mae_eg:.2f})", "#C45A28", False, None),
        (blend(colorize_residual(z_tvr - mref, vm, 14.0)), f"+TVR ({mae_tvr:.2f})", "#1E293B", False, None),
        (blend(colorize_residual(z_oar - mref, vm, 14.0)), f"+Ours ({mae_oar:.2f})", "#0F766E", True, None),
    ]


def build():
    rows_data = [
        load_c3vd("cecum_t1_a", "Cecum-T1a", "a1", 2, 10.0) + load_c3vd("sigmoid_t3_b", "Sigmoid-T3b", "a2", 2, 6.0),
        load_scared("a", "dataset_7_keyframe_3", "G7-S3", "b1", 15.0) + load_scared("b", "dataset_2_keyframe_3", "G2-S3", "b2", 8.0),
        load_drends_organ("Seq01_Colon_Med", "Colon", "c1", 1) + load_drends_organ("Seq04_Intestine_Med", "Intest.", "c2", 1),
        load_drends_organ("Seq07_Stomach_Med", "Stom.", "d1", 1) + load_drends_organ("Seq10_Pancreas_Med", "Panc.", "d2", 1),
    ]

    W, H = 7.16, 2.94
    fig = plt.figure(figsize=(W, H))
    x0_left = 0.04 / W
    total_w = 7.08 / W
    gap_small = 0.020 / W
    gap_pair = 0.072 / W
    pw = (total_w - 8 * gap_small - gap_pair) / 10.0
    ph = 0.175
    gap_y = 0.042
    y_top = 0.948 - ph

    for r_idx, panels in enumerate(rows_data):
        yy = y_top - r_idx * (ph + gap_y)
        for c_idx, (img, ttl, col, is_bold, badge) in enumerate(panels):
            xx = x0_left + c_idx * (pw + gap_small) + (gap_pair - gap_small if c_idx >= 5 else 0.0)
            ax = fig.add_axes([xx, yy, pw, ph])
            ax.imshow(img, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            is_3d = ttl == "3D (Ours)"
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.85 if (is_bold or is_3d) else 0.5)
                sp.set_edgecolor("#0F766E" if (is_bold or is_3d) else "#94A3B8")
            ax.set_title(ttl, fontsize=5.15, fontweight="bold" if (is_bold or is_3d) else "normal", color=col, pad=1.4)
            if badge is not None:
                ax.text(0.05, 0.93, badge, transform=ax.transAxes, ha="left", va="top",
                        fontsize=5.0, fontweight="bold", color="white",
                        bbox=dict(fc="#1E293B", alpha=0.82, ec="none", boxstyle="round,pad=0.14"))

    # Bottom print-readable colorbar & 3D surface legend strip
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    res_cmap = LinearSegmentedColormap.from_list("res_cwn", ["#C45A28", "#F7F9FB", "#1B4965"])
    cb_specs = [
        (0.18 / W, 1.40 / W, mpl.colormaps["Blues_r"], Normalize(0, 1), [0, 1], ["Near", "Far"], "GT depth (rows a, b)"),
        (3.25 / W, 1.45 / W, mpl.colormaps["YlOrRd"], Normalize(0, 12), [0, 6, 12], ["0", "6", "12+"], "Rigid/stereo |e| (mm)"),
        (5.16 / W, 1.72 / W, res_cmap, Normalize(-14, 14), [-14, 0, 14], ["-14", "0", "+14"], r"ToF residual $\hat{Z}-Z_{\mathrm{ToF}}$ (mm)"),
    ]
    for cx, cw, cm, nm, tks, tlbls, clbl in cb_specs:
        cax = fig.add_axes([cx, 0.055, cw, 0.022])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=nm, cmap=cm), cax=cax, orientation="horizontal")
        cb.set_ticks(tks)
        cb.set_ticklabels(tlbls)
        cb.ax.tick_params(labelsize=5.0, length=1.5, pad=1.0, colors="#1E293B")
        cb.outline.set_linewidth(0.5)
        cb.outline.set_edgecolor("#64748B")
        cax.set_title(clbl, fontsize=5.15, fontweight="bold", color="#1E293B", pad=1.5)

    fig.text(2.41 / W, 0.072, "Ours: VGGT+R20 (a,b) &\nEndo3R+OAR (c,d) 3D / |e|",
             ha="center", va="center", fontsize=4.95, fontweight="bold", color="#0F766E",
             bbox=dict(fc="#F0FDFA", ec="#0F766E", lw=0.6, boxstyle="round,pad=0.20"))

    for ext in ("pdf", "svg"):
        fig.savefig(OUT_FIG.with_suffix("." + ext))
    plt.close(fig)
    print("Saved dense 40-panel", OUT_FIG.with_suffix(".pdf"))


if __name__ == "__main__":
    build()
