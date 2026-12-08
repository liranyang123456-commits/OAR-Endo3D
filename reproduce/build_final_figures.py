"""Final main-text figures: overview (Fig. 1), rigid controls (Fig. 2), observability attribution (Fig. 3),
budget sweep vs. Endo-4DGS (Fig. 4), DRENDS ROIs & planar metric sizing cure (Fig. 5),
and frozen OAR validation (Fig. 6). All figures are vector PDF/SVG with editable text."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = HERE / "figures" / "column"
CASE = ROOT / "runs/drends_physical/Seq01_Colon_Med"
SIM = ROOT / "runs/persistent_material_study/seq_00900346"
PB = ROOT / "runs/phase_b"

INK, TEAL, BLUE, RUST, GRAY = "#1E293B", "#0F766E", "#1B4965", "#C45A28", "#64748B"
BORDER, PANEL_BG = "#CBD5E1", "#F8FAFC"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.0, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, stem):
    for ext in ("pdf", "svg"):
        fig.savefig(DEST / f"{stem}.{ext}")
    plt.close(fig)
    print("saved", stem)


# ----------------------------------------------------------------------------- Fig. 1
def cam(bg, x, y, color, s=0.125):
    bg.add_patch(Polygon([(x - s, y + s * 0.9), (x + s, y + s * 0.9), (x + s * 0.45, y - s * 0.2), (x - s * 0.45, y - s * 0.2)],
                         closed=True, fc="white", ec=color, lw=0.9, zorder=5))
    bg.add_patch(Circle((x, y - s * 0.45), s * 0.32, fc=color, ec="none", zorder=6))


def arrow(bg, p, q, color=GRAY, lw=1.0, style="-|>", ls="-", rad=0.0, z=4):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def thumb(bg, img, x, y, w, h, edge=INK, z=3):
    bg.imshow(img, extent=(x, x + w, y, y + h), origin="upper", zorder=z, aspect="auto")
    bg.add_patch(Rectangle((x, y), w, h, fc="none", ec=edge, lw=0.6, zorder=z + 1))


def pill(bg, x, y, text, color, w=0.84, fill="#FFF7ED"):
    bg.add_patch(FancyBboxPatch((x, y), w, 0.155, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec=color, lw=0.75, zorder=6))
    bg.text(x + w / 2, y + 0.077, text, fontsize=5.55, color=color, ha="center", va="center", zorder=7, fontweight="bold")


def shade_3d_surface(z, valid=None, tint=(0.14, 0.49, 0.52), bg=245):
    """Render a crisp, smooth 3D Blinn-Phong shaded mucosal surface relief from a metric depth map."""
    from scipy.ndimage import gaussian_filter
    z_f = np.asarray(z, dtype=np.float32)
    v = ((z_f > 0) & np.isfinite(z_f)) if valid is None else (valid & (z_f > 0) & np.isfinite(z_f))
    zf = z_f.copy()
    med = float(np.median(zf[v])) if np.any(v) else 50.0
    zf[~v] = med
    zf_s = gaussian_filter(zf, sigma=1.35)
    H_s, W_s = zf_s.shape
    f_px = 0.72 * W_s
    uu, vv = np.meshgrid(np.arange(W_s, dtype=np.float32), np.arange(H_s, dtype=np.float32))
    X = (uu - 0.5 * W_s) * zf_s / f_px
    Y = (vv - 0.5 * H_s) * zf_s / f_px
    dXdu, dXdv = np.gradient(X, axis=1), np.gradient(X, axis=0)
    dYdu, dYdv = np.gradient(Y, axis=1), np.gradient(Y, axis=0)
    dZdu, dZdv = np.gradient(zf_s, axis=1), np.gradient(zf_s, axis=0)
    nx = dYdu * dZdv - dZdu * dYdv
    ny = dZdu * dXdv - dXdu * dZdv
    nz = dXdu * dYdv - dYdu * dXdv
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = -nx / norm, -ny / norm, -nz / norm
    nz = np.where(nz < 0, -nz, nz)
    l1 = np.clip(-0.38 * nx - 0.34 * ny + 0.86 * nz, 0.0, 1.0)
    l2 = np.clip(0.32 * nx + 0.25 * ny + 0.91 * nz, 0.0, 1.0)
    spec = np.power(np.clip(-0.18 * nx - 0.18 * ny + 0.96 * nz, 0.0, 1.0), 18.0)
    lo_z, hi_z = (np.percentile(zf_s[v], [3, 97]) if np.any(v) else (30.0, 90.0))
    zn = np.clip((zf_s - lo_z) / max(hi_z - lo_z, 1e-4), 0.0, 1.0)
    base_near = np.array(tint, dtype=np.float32)
    base_far = np.array([0.82, 0.89, 0.93], dtype=np.float32)
    albedo = base_near * (1.0 - 0.52 * zn[..., None]) + base_far * (0.52 * zn[..., None])
    lit = albedo * (0.26 + 0.56 * l1[..., None] + 0.22 * l2[..., None]) + 0.18 * spec[..., None]
    rgb = np.clip(lit * 255.0, 0, 255).astype(np.uint8)
    rgb[~v] = bg
    return rgb


def draw_3d_mesh_patch(ax, z, box_xywh, rgb_tex=None, azim_deg=-28.0, elev_deg=24.0,
                       tint=(0.08, 0.50, 0.52), wire_stride=4, z_ord=4):
    """Project and painter-sort an interior-cropped 3D endoscopic depth map into a silky oblique 3D shaded mesh."""
    from matplotlib.collections import PolyCollection
    from scipy.ndimage import gaussian_filter
    bx, by, bw, bh = box_xywh
    z_raw = np.asarray(z, dtype=np.float32)
    # Crop interior 16% border so fisheye circular corner masks never create boundary cliffs
    my, mx = int(0.16 * z_raw.shape[0]), int(0.16 * z_raw.shape[1])
    z_f = z_raw[my:-my, mx:-mx]
    v = (z_f > 0) & np.isfinite(z_f)
    med = float(np.median(z_f[v])) if np.any(v) else 45.0
    zf = gaussian_filter(np.where(v, z_f, med), sigma=2.2)
    sy = max(1, zf.shape[0] // 34)
    sx = max(1, zf.shape[1] // 44)
    zs = zf[::sy, ::sx]
    hs, ws = zs.shape
    uu, vv = np.meshgrid(np.linspace(-1.0, 1.0, ws), np.linspace(-0.76, 0.76, hs))
    lo_z, hi_z = np.percentile(zs, [2, 98])
    zn = np.clip((zs - lo_z) / max(hi_z - lo_z, 1e-4), 0.0, 1.0)
    # Smooth 3D perspective mucosal relief (X right, Y up, Z depth)
    X = uu * (0.82 + 0.24 * zn)
    Y = -vv * (0.82 + 0.24 * zn)
    Z = -0.88 * zn

    dXdu, dXdv = np.gradient(X, axis=1), np.gradient(X, axis=0)
    dYdu, dYdv = np.gradient(Y, axis=1), np.gradient(Y, axis=0)
    dZdu, dZdv = np.gradient(Z, axis=1), np.gradient(Z, axis=0)
    nx = dYdu * dZdv - dZdu * dYdv
    ny = dZdu * dXdv - dXdu * dZdv
    nz = dXdu * dYdv - dYdu * dXdv
    nrm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / nrm, ny / nrm, np.abs(nz / nrm)
    l1 = np.clip(-0.38 * nx + 0.44 * ny + 0.82 * nz, 0.0, 1.0)
    l2 = np.clip(0.30 * nx - 0.20 * ny + 0.93 * nz, 0.0, 1.0)
    spec = np.power(np.clip(-0.18 * nx + 0.28 * ny + 0.94 * nz, 0.0, 1.0), 18.0)
    near_c = np.array(tint, dtype=np.float32)
    far_c = np.array([0.78, 0.90, 0.95], dtype=np.float32)
    alb = near_c * (1.0 - 0.58 * zn[..., None]) + far_c * (0.58 * zn[..., None])
    col_grid = np.clip(alb * (0.28 + 0.56 * l1[..., None] + 0.22 * l2[..., None]) + 0.22 * spec[..., None], 0.0, 1.0)

    az, el = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    ca, sa = np.cos(az), np.sin(az)
    ce, se = np.cos(el), np.sin(el)
    Xr = ca * X - sa * Z
    Zr1 = sa * X + ca * Z
    Yr = ce * Y - se * Zr1
    Zr = se * Y + ce * Zr1

    x_min, x_max = Xr.min(), Xr.max()
    y_min, y_max = Yr.min(), Yr.max()
    px = bx + 0.04 * bw + 0.92 * bw * (Xr - x_min) / max(x_max - x_min, 1e-5)
    py = by + 0.05 * bh + 0.90 * bh * (Yr - y_min) / max(y_max - y_min, 1e-5)

    quads, fcols, depths = [], [], []
    for r in range(hs - 1):
        for c in range(ws - 1):
            quads.append([(px[r, c], py[r, c]), (px[r, c + 1], py[r, c + 1]),
                          (px[r + 1, c + 1], py[r + 1, c + 1]), (px[r + 1, c], py[r + 1, c])])
            fcols.append(0.25 * (col_grid[r, c] + col_grid[r, c + 1] + col_grid[r + 1, c + 1] + col_grid[r + 1, c]))
            depths.append(0.25 * (Zr[r, c] + Zr[r, c + 1] + Zr[r + 1, c + 1] + Zr[r + 1, c]))
    order = np.argsort(depths)
    pc = PolyCollection([quads[i] for i in order], facecolors=[fcols[i] for i in order],
                        edgecolors="none", antialiased=True, zorder=z_ord)
    ax.add_collection(pc)
    for r in range(0, hs, wire_stride):
        ax.plot(px[r, :], py[r, :], color="white", alpha=0.34, lw=0.40, zorder=z_ord + 0.2)
    for c in range(0, ws, wire_stride + 1):
        ax.plot(px[:, c], py[:, c], color="white", alpha=0.30, lw=0.36, zorder=z_ord + 0.2)
    ax.plot(px[0, :], py[0, :], color="#0F766E", alpha=0.65, lw=0.60, zorder=z_ord + 0.3)
    ax.plot(px[-1, :], py[-1, :], color="#0F766E", alpha=0.65, lw=0.60, zorder=z_ord + 0.3)
    ax.plot(px[:, 0], py[:, 0], color="#0F766E", alpha=0.65, lw=0.60, zorder=z_ord + 0.3)
    ax.plot(px[:, -1], py[:, -1], color="#0F766E", alpha=0.65, lw=0.60, zorder=z_ord + 0.3)
    return px, py


def flow_hsv_thumb(im0, im1):
    """Compute a crisp optical-flow HSV visualization between two endoscopic RGB frames."""
    import cv2
    g0 = cv2.cvtColor(im0, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY)
    fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1])
    hsv = np.zeros((*g0.shape, 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 90.0 / np.pi).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / (np.percentile(mag, 96) + 1e-4) * 255, 0, 255).astype(np.uint8)
    hsv[..., 2] = 248
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def static_anchor_thumb(im0, im1):
    """Compute static-anchor confidence map ws(u) suppressing specularities and high-motion folds."""
    import cv2
    g0 = cv2.cvtColor(im0, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g1 = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    fl = cv2.calcOpticalFlowFarneback((g0 * 255).astype(np.uint8), (g1 * 255).astype(np.uint8),
                                      None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.linalg.norm(fl, axis=-1)
    spec = np.clip((g0 - 0.78) / 0.20, 0.0, 1.0)
    mot = np.clip((mag - np.median(mag)) / (np.percentile(mag, 90) - np.median(mag) + 1e-4), 0.0, 1.0)
    ws = np.clip((1.0 - 0.65 * mot) * (1.0 - 0.85 * spec), 0.05, 1.0)
    cm = mpl.colormaps["YlGnBu"]
    return (cm(ws)[..., :3] * 255).astype(np.uint8)


def draw_3d_frustum(ax, apex, base_ctr, right_v, up_v, color, lw=0.85, fill_alpha=0.12, z=6):
    c1 = base_ctr - right_v - up_v
    c2 = base_ctr + right_v - up_v
    c3 = base_ctr + right_v + up_v
    c4 = base_ctr - right_v + up_v
    corners = [c1, c2, c3, c4]
    ax.add_patch(Polygon(corners, closed=True, fc=color, alpha=fill_alpha, ec=color, lw=lw, zorder=z))
    for c in corners:
        ax.plot([apex[0], c[0]], [apex[1], c[1]], color=color, lw=lw * 0.85, zorder=z)
    ax.add_patch(Circle(apex, 0.017, fc=color, ec="white", lw=0.4, zorder=z + 1))


def overview():
    """Visual-first IEEE TMI overview: concise keywords + core equations + medical imagery + true 3D renderings."""
    W, H = 7.16, 3.12
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(0, H)
    bg.axis("off")

    sp = np.load(CASE / "predictions.npz")
    ex = json.loads((CASE / "check_example.json").read_text())
    c3_sig = np.load(ROOT / "runs/c3vd_tmi_study/sigmoid_t3_b/vggt-ba/heldout_depths.npz")
    c3_cec = np.load(ROOT / "runs/c3vd_tmi_study/cecum_t1_a/vggt-ba/heldout_depths.npz")
    c3_sig_rgb = np.asarray(Image.open(ROOT / "runs/c3vd_tmi_study/sigmoid_t3_b/vggt-ba/virtual/02_center.png").convert("RGB"))
    c3_cec_rgb = np.asarray(Image.open(ROOT / "runs/c3vd_tmi_study/cecum_t1_a/vggt-ba/virtual/02_center.png").convert("RGB"))
    marks_pan = json.loads((ROOT / "metric_initial_protocol.json").read_text())

    def frame(i):
        return np.asarray(Image.open(CASE / "input/color" / f"{i:06}.png").convert("RGB"))

    def depth_thumb(arr, cmap_name="Blues_r"):
        v = (arr > 0) & np.isfinite(arr)
        lo_, hi_ = np.percentile(arr[v], [2, 98])
        cm = mpl.colormaps[cmap_name]
        rgb = (cm(np.clip((arr - lo_) / (hi_ - lo_), 0, 1))[..., :3] * 255).astype(np.uint8)
        rgb[~v] = 242
        return rgb

    im_k0 = frame(int(sp["train"][0]))
    im_k1 = frame(int(sp["train"][2]))
    fl_rgb = flow_hsv_thumb(im_k0, im_k1)
    ws_rgb = static_anchor_thumb(im_k0, im_k1)

    # ==================== TIER A: Ego-Motion Priors & 2D-3D Surfel Lifting ====================
    bg.add_patch(FancyBboxPatch((0.04, 1.92), 7.08, 1.15, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=PANEL_BG, ec=BORDER, lw=0.85, zorder=1))
    bg.add_patch(FancyBboxPatch((0.04, 2.86), 7.08, 0.21, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#E2E8F0", ec=BORDER, lw=0.7, zorder=2))
    bg.text(0.12, 2.965, "a   Static-Anchor Ego-Motion Initialization & Camera-Compensated 2D\u20133D Surfel Lifting",
            fontsize=7.15, fontweight="bold", color=INK, va="center", zorder=5)

    # A1. Medical RGB pair + Optical Flow visual maps
    thumb(bg, im_k0, 0.13, 2.38, 0.52, 0.40, BLUE, z=3)
    thumb(bg, im_k1, 0.21, 2.30, 0.52, 0.40, BLUE, z=4)
    thumb(bg, fl_rgb, 0.80, 2.34, 0.52, 0.40, TEAL, z=4)
    bg.text(0.43, 2.15, r"$(I_k, I_{k+1})$", fontsize=5.95, color=INK, fontweight="bold", ha="center", zorder=5)
    bg.text(1.06, 2.15, r"Flow $u_{k\to k+1}$", fontsize=5.95, color=TEAL, fontweight="bold", ha="center", zorder=5)
    bg.text(0.73, 2.00, r"Disjoint $\mathcal{F} / \mathcal{C} / \mathcal{T}$", fontsize=5.45, color=GRAY, ha="center", zorder=5)
    arrow(bg, (1.36, 2.52), (1.54, 2.52), color=BLUE, lw=1.05)

    # A2. Compact Multi-Scale Warp Encoder
    bg.add_patch(FancyBboxPatch((1.56, 1.99), 1.48, 0.81, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec=BLUE, lw=0.75, zorder=2))
    bg.text(2.30, 2.70, "Paired Warp Encoder", fontsize=6.05, color=BLUE, fontweight="bold", ha="center", zorder=5)
    pyr = [(1.64, 0.36, "#DCE8F2", "1/8"), (1.92, 0.26, "#8EB4D0", "1/16+"), (2.22, 0.36, "#2B5B84", "Warp")]
    for px_, ph_, pfc_, plbl_ in pyr:
        bg.add_patch(Rectangle((px_, 2.43 - ph_ / 2), 0.24, ph_, fc=pfc_, ec=BLUE, lw=0.55, zorder=4))
        bg.text(px_ + 0.12, 2.43, plbl_, fontsize=5.3, color=INK if px_ < 2.1 else "white",
                ha="center", va="center", fontweight="bold", zorder=5)
    bg.add_patch(FancyBboxPatch((2.53, 2.27), 0.44, 0.32, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#F0FDFA", ec=TEAL, lw=0.6, zorder=4))
    bg.text(2.75, 2.43, "Heads", fontsize=5.4, color=TEAL, fontweight="bold", ha="center", va="center", zorder=5)
    bg.text(2.30, 2.075, r"$\tilde{F}_{k+1}=\mathcal{W}(F_{k+1},u)$", fontsize=5.7, color=INK, ha="center", zorder=5)
    arrow(bg, (3.06, 2.52), (3.24, 2.52), color=BLUE, lw=1.05)

    # A3. Physical Scene Prior Maps (Depth Z_k + Static Anchors w_s + SE(3) Ego-Motion)
    bg.add_patch(FancyBboxPatch((3.26, 1.99), 1.66, 0.81, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec=TEAL, lw=0.75, zorder=2))
    bg.text(4.09, 2.70, "Scene Priors (or Endo3R / DA-V2)", fontsize=5.85, color=TEAL, fontweight="bold", ha="center", zorder=5)
    thumb(bg, depth_thumb(sp["first_prior"]), 3.34, 2.26, 0.52, 0.38, BLUE, z=4)
    thumb(bg, ws_rgb, 3.94, 2.26, 0.52, 0.38, TEAL, z=4)
    draw_3d_frustum(bg, np.array([4.69, 2.57]), np.array([4.69, 2.39]), np.array([0.11, 0.0]), np.array([0.0, 0.06]), BLUE, lw=0.75, z=5)
    bg.text(3.60, 2.15, r"$Z_k$", fontsize=5.85, color=INK, fontweight="bold", ha="center", zorder=5)
    bg.text(4.20, 2.15, r"$w_s(u)$", fontsize=5.85, color=TEAL, fontweight="bold", ha="center", zorder=5)
    bg.text(4.69, 2.15, r"$(R_k,t_k)$", fontsize=5.65, color=BLUE, fontweight="bold", ha="center", zorder=5)
    bg.text(4.09, 2.025, r"$w_s = (p_0{+}\alpha_d p_1)e^{-\log\sigma_v^2}$", fontsize=5.35, color=INK, ha="center", zorder=5)
    arrow(bg, (4.94, 2.52), (5.12, 2.52), color=TEAL, lw=1.05)

    # A4. 3D Surfel Cloud + True 3D Perspective Surface Mesh + Core Fit Equation
    bg.add_patch(FancyBboxPatch((5.14, 1.99), 1.90, 0.81, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec=BLUE, lw=0.75, zorder=2))
    bg.text(6.09, 2.70, "3D Motion Lifting & Planar 2DGS", fontsize=5.95, color=BLUE, fontweight="bold", ha="center", zorder=5)
    means = np.load(SIM / "track_surfels.npz")["means"][::6]
    xm, ym, zm = means.T
    proj = np.stack([xm + 0.18 * zm, 0.34 * ym - 0.23 * zm], axis=1)
    lo, hi = np.percentile(proj, [2, 98], axis=0)
    uv = (proj - lo) / (hi - lo)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] <= 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= 1)
    order = np.argsort(-zm[ok])
    mix = np.clip((zm[ok][order] - 17) / 95, 0, 1)[:, None]
    surf_cols = (np.array([15, 118, 110]) * (1 - mix) + np.array([191, 219, 232]) * mix) / 255
    bg.scatter(5.20 + uv[ok][order, 0] * 0.80, 2.25 + (1 - uv[ok][order, 1]) * 0.36, s=1.8, c=surf_cols, zorder=4, linewidths=0)
    for ax0_, ay0_, dx_, dy_ in [(5.38, 2.37, 0.11, 0.08), (5.63, 2.48, 0.12, -0.06), (5.80, 2.33, -0.10, 0.09)]:
        arrow(bg, (ax0_, ay0_), (ax0_ + dx_, ay0_ + dy_), color=RUST, lw=0.85, z=6)
    # Right sub-render: True 3D perspective anatomical mucosal mesh!
    draw_3d_mesh_patch(bg, c3_cec["real_mvs_fused"][2], (6.08, 2.22, 0.90, 0.43), rgb_tex=c3_cec_rgb,
                       azim_deg=-26.0, elev_deg=23.0, tint=(0.10, 0.47, 0.50), wire_stride=5, z_ord=4)
    bg.text(5.60, 2.15, r"Surfel $X{+}d_t(X)$", fontsize=5.5, color=INK, ha="center", zorder=5)
    bg.text(6.53, 2.15, "3D Surface Mesh", fontsize=5.5, color=TEAL, fontweight="bold", ha="center", zorder=5)
    bg.text(6.09, 2.025, r"$\mathcal{L}_{\mathrm{fit}}=\mathcal{L}_{\mathrm{rgb}}(\hat{I}_t,I_t)+\lambda_z\mathcal{L}_z(\hat{Z}_t,Z_t)$", fontsize=5.4, color=BLUE, fontweight="bold", ha="center", zorder=5)

    # ==================== TIER B: Online OAR Pipeline (b1 -> b2) + Standalone Offline Audit (b3) ====================
    cols_spec = [
        (0.04, 2.29, "b1  Multi-Frame OAR Triangulation", TEAL, "-"),
        (2.47, 2.29, "b2  Bilateral Write-Back & Sizing", TEAL, "-"),
        (4.88, 2.24, "b3  Standalone Check Audit (Offline)", BLUE, "--"),
    ]
    for x0, w0, title, ec_c, ls_c in cols_spec:
        bg.add_patch(FancyBboxPatch((x0, 0.05), w0, 1.75, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=PANEL_BG, ec=ec_c if ls_c == "--" else BORDER, lw=0.85, ls=ls_c, zorder=1))
        bg.add_patch(FancyBboxPatch((x0, 1.59), w0, 0.21, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#E2E8F0", ec=BORDER, lw=0.7, zorder=2))
        bg.text(x0 + 0.08, 1.695, title, fontsize=6.45, fontweight="bold", color=INK, va="center", zorder=5)

    # Clear causal arrows: Tier A -> b1 (solid OAR) -> b2 (solid OAR); Tier A -> b3 (dashed offline tap)
    bg.plot([5.75, 5.75, 1.18], [1.92, 1.855, 1.855], color=TEAL, lw=1.1, zorder=5)
    arrow(bg, (1.18, 1.865), (1.18, 1.795), color=TEAL, lw=1.1)
    arrow(bg, (2.33, 0.72), (2.47, 0.72), color=TEAL, lw=1.2)
    arrow(bg, (6.00, 1.92), (6.00, 1.80), color=GRAY, lw=0.95, ls="--")

    # --- b1: 3D Camera-Frustum Ray Triangulation on 3D Perspective Surface + Core Equations ---
    bg.add_patch(FancyBboxPatch((0.11, 1.20), 2.15, 0.33, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#FFF7ED", ec=RUST, lw=0.7, ls="--", zorder=2))
    cam(bg, 0.25, 1.39, RUST, 0.052)
    cam(bg, 0.48, 1.39, RUST, 0.052)
    bg.text(1.37, 1.41, "Virtual Stereo: Bias Inheritance", fontsize=5.6, color=RUST, fontweight="bold", ha="center", zorder=5)
    bg.text(1.37, 1.255, r"Echoes fitted surface ($\delta_{\mathrm{virt}}$)", fontsize=5.3, color=INK, ha="center", zorder=5)

    bg.add_patch(FancyBboxPatch((0.11, 0.11), 2.15, 1.03, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="#F0FDFA", ec=TEAL, lw=0.85, zorder=2))
    px_m1, py_m1 = draw_3d_mesh_patch(bg, c3_cec["real_mvs_fused"][2], (0.16, 0.40, 0.92, 0.47), rgb_tex=c3_cec_rgb,
                                      azim_deg=-25.0, elev_deg=25.0, tint=(0.09, 0.46, 0.49), wire_stride=5, z_ord=3)
    hr1, wc1 = px_m1.shape[0] // 2, px_m1.shape[1] // 2
    target_pt = np.array([px_m1[hr1, wc1], py_m1[hr1, wc1]])
    for apx, bctr, rv in [
        (np.array([0.27, 1.06]), np.array([0.33, 0.95]), np.array([0.065, 0.015])),
        (np.array([0.62, 1.08]), np.array([0.62, 0.96]), np.array([0.070, 0.0])),
        (np.array([0.97, 1.05]), np.array([0.91, 0.94]), np.array([0.065, -0.015])),
    ]:
        draw_3d_frustum(bg, apx, bctr, rv, np.array([0.0, 0.038]), TEAL, lw=0.72, fill_alpha=0.14, z=5)
        bg.plot([bctr[0], target_pt[0]], [bctr[1], target_pt[1]], color=TEAL, lw=0.85, zorder=5)
    bg.add_patch(Circle(target_pt, 0.025, fc="#FEF08A", ec=TEAL, lw=0.8, zorder=7))
    bg.text(0.62, 0.305, "Multi-View Ray SfM", fontsize=5.35, color=TEAL, fontweight="bold", ha="center", zorder=5)

    bg.text(1.66, 0.99, "18/36-DoF Switch", fontsize=5.8, color=TEAL, fontweight="bold", ha="center", zorder=5)
    bg.text(1.66, 0.82, r"$e_{\mathrm{best}} < 0.82\,e_{\mathrm{rot}}$", fontsize=5.55, color=INK, ha="center", zorder=5)
    bg.text(1.66, 0.63, r"Trans.: $\min_z\sum_k w_k\rho_{\mathrm{H}}(e_k)$", fontsize=5.4, color=INK, ha="center", zorder=5)
    bg.text(1.66, 0.45, r"Rot.: $\frac{1}{2}Z_{\mathrm{warp}}+\frac{1}{2}s_k Z_k$", fontsize=5.4, color=TEAL, ha="center", zorder=5)
    bg.text(1.185, 0.17, "Direct OAR Path (Bypasses Check Gate)", fontsize=5.4, color=TEAL, fontweight="bold", ha="center", zorder=5)

    # --- b2: 3D Fold-Aware Bilateral Write-Back + Ex Vivo Stereo Chord Sizing ---
    bg.add_patch(FancyBboxPatch((2.54, 1.20), 2.15, 0.33, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#FFF7ED", ec=RUST, lw=0.7, ls="--", zorder=2))
    bg.text(3.615, 1.41, "Prior Damping & Frame-0 Warp", fontsize=5.6, color=RUST, fontweight="bold", ha="center", zorder=5)
    bg.text(3.615, 1.255, r"Fixed $\lambda_z$ damps $\delta$; frame-0 warp drifts", fontsize=5.3, color=INK, ha="center", zorder=5)

    bg.add_patch(FancyBboxPatch((2.54, 0.11), 2.15, 1.03, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="#F0FDFA", ec=TEAL, lw=0.85, zorder=2))
    # Left visual: True 3D tilted sigmoid fold mesh + bilateral edge-stopping graph overlay!
    px_m2, py_m2 = draw_3d_mesh_patch(bg, c3_sig["reference"][2], (2.60, 0.58, 0.98, 0.48), rgb_tex=c3_sig_rgb,
                                      azim_deg=-30.0, elev_deg=26.0, tint=(0.11, 0.44, 0.56), wire_stride=5, z_ord=3)
    pts_g = [
        (px_m2[12, 11], py_m2[12, 11]),
        (px_m2[10, 20], py_m2[10, 20]),
        (px_m2[20, 15], py_m2[20, 15]),
    ]
    fold_pt = (px_m2[18, 31], py_m2[18, 31])
    for p1, p2 in [(pts_g[0], pts_g[1]), (pts_g[0], pts_g[2]), (pts_g[1], pts_g[2])]:
        bg.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#FEF08A", lw=1.05, zorder=6)
    for px_, py_ in pts_g:
        bg.add_patch(Circle((px_, py_), 0.021, fc="#FEF08A", ec=TEAL, lw=0.65, zorder=7))
    bg.plot([pts_g[1][0], fold_pt[0]], [pts_g[1][1], fold_pt[1]], color=RUST, lw=1.0, ls=":", zorder=6)
    bg.add_patch(Circle(fold_pt, 0.020, fc="#FED7AA", ec=RUST, lw=0.65, zorder=7))
    bg.text(0.5 * (pts_g[1][0] + fold_pt[0]), 0.5 * (pts_g[1][1] + fold_pt[1]) + 0.02, "\u00d7",
            fontsize=7.6, color=RUST, fontweight="bold", ha="center", va="center", zorder=8)

    # Right visual: Real DRENDS ex vivo organ stereo sizing image with physical chord!
    pan_im = np.asarray(Image.open(ROOT / "runs/metric_initial/Seq10_Pancreas_Med/input/color/000024.png").convert("RGB"))
    thumb(bg, pan_im, 3.65, 0.59, 0.96, 0.45, BLUE, z=3)
    rim_pts = np.asarray(marks_pan["shaft"]["Seq10_Pancreas_Med"]["24"]["rim"], dtype=np.float32)
    rx = 3.65 + 0.96 * rim_pts[:, 0] / pan_im.shape[1]
    ry = 0.59 + 0.45 * (1.0 - rim_pts[:, 1] / pan_im.shape[0])
    bg.plot(rx, ry, "o-", color="#FEF08A", mec=INK, mew=0.4, ms=3.0, lw=1.2, zorder=6)

    bg.text(3.09, 0.47, "3D Bilateral Graph", fontsize=5.35, color=TEAL, fontweight="bold", ha="center", zorder=5)
    bg.text(4.13, 0.47, "Stereo Sizing", fontsize=5.35, color=BLUE, fontweight="bold", ha="center", zorder=5)
    bg.text(3.615, 0.315, r"$(L_{\mathrm{bilat}}{+}\lambda_a I{+}\lambda_c D_c)\Delta=\lambda_c D_c\delta,\;\tilde{\lambda}_z=\lambda_z(1{-}\gamma)$",
            fontsize=5.15, color=INK, ha="center", zorder=5)
    bg.text(3.615, 0.17, r"Cross-frame $\hat{s}_0$ & $m(u,v)=\exp(c_1\tilde{u}{+}c_2\tilde{v})$",
            fontsize=5.3, color=TEAL, fontweight="bold", ha="center", zorder=5)

    # --- b3: Standalone Check-Frame Observability Diagnostic (Medical Crops + SNR + MDS Formula) ---
    for k, v in enumerate(ex["views"]):
        im = frame(v["frame"])
        ox, oy = v["observed"]
        lf = int(np.clip(round(ox) - 42, 0, im.shape[1] - 84))
        tp = int(np.clip(round(oy) - 28, 0, im.shape[0] - 56))
        crop = im[tp:tp + 56, lf:lf + 84]
        x_c = 4.96 + 0.71 * k
        thumb(bg, crop, x_c, 1.09, 0.65, 0.42, BLUE, z=3)
        px_x = x_c + 0.65 * (ox - lf) / 84.0
        px_y = 1.09 + 0.42 * (1.0 - (oy - tp) / 56.0)
        bg.add_patch(Circle((px_x, px_y), 0.072, fc="none", ec=RUST, lw=0.85, ls="--", zorder=6))
        bg.plot([px_x], [px_y], marker="+", color="#FEF08A", ms=4.8, mew=1.0, zorder=7)
        bg.text(x_c + 0.325, 0.99, f"Check F{v['frame']}", fontsize=5.35, color=INK, fontweight="bold", ha="center", zorder=5)

    bx = fig.add_axes([5.08 / W, 0.54 / H, 0.72 / W, 0.36 / H])
    bx.set_facecolor("none")
    bx.bar([0, 1], [0.048, 1.42], color=[RUST, BLUE], width=0.50, zorder=3)
    bx.set_xticks([0, 1]); bx.set_xticklabels([r"$\Delta u$", r"$e_0$"], fontsize=5.6)
    bx.set_yticks([0, 1]); bx.set_yticklabels(["0", "1px"], fontsize=5.1)
    bx.tick_params(length=1.4, pad=1.4)
    bx.set_ylim(0, 1.88)
    bx.text(0.50, 1.50, "SNR 0.041", fontsize=5.3, color=RUST, fontweight="bold", ha="center")

    bg.add_patch(FancyBboxPatch((5.89, 0.49), 1.15, 0.43, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#FFF7ED", ec=RUST, lw=0.7, ls="--", zorder=2))
    bg.text(6.465, 0.79, "Pose-Error Trap", fontsize=5.7, color=RUST, fontweight="bold", ha="center", zorder=5)
    bg.text(6.465, 0.59, r"$\Delta u \ll e_0$ rewards drift", fontsize=5.3, color=INK, ha="center", zorder=5)

    bg.add_patch(FancyBboxPatch((4.95, 0.11), 2.10, 0.31, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="white", ec=BLUE, lw=0.8, zorder=2))
    bg.text(6.00, 0.30, "Anchor-PnP + MDS Audit", fontsize=5.65, color=BLUE, fontweight="bold", ha="center", zorder=5)
    bg.text(6.00, 0.16, r"$\Delta u_j \geq 0.20\;\mathrm{px},\;\mathrm{SNR}_j \geq 0.12,\;\cos\theta_j \geq 0.45$", fontsize=5.15, color=INK, ha="center", zorder=5)

    save(fig, "01_overview")


# ----------------------------------------------------------------------------- Fig. 2
def rigid():
    rg = json.loads((ROOT / "runs/c3vd_tmi_study/study_summary.json").read_text())["sequences"]
    ids = list(rg)
    names = {"cecum_t1_a": "Cecum\nT1-a", "cecum_t2_a": "Cecum\nT2-a", "trans_t1_a": "Transverse\nT1-a",
             "trans_t2_b": "Transverse\nT2-b", "sigmoid_t3_b": "Sigmoid\nT3-b"}
    x = np.arange(len(ids))
    fig, axes = plt.subplots(2, 1, figsize=(3.48, 2.80), layout="constrained")
    gain = [r["factorial_effects"]["joint_gain_mm"] for r in rg.values()]
    axes[0].vlines(x, 0, gain, color="#B8CFD9", lw=1.5)
    axes[0].scatter(x, gain, color=BLUE, s=22, zorder=3)
    axes[0].axhline(0, color=GRAY, lw=0.6)
    axes[0].set(xticks=[], ylabel="Depth MAE\nreduction (mm)")
    axes[0].set_title("a  Joint pose\u2013depth refinement vs. initialization", loc="left", fontsize=7.0, fontweight="bold")
    for k, off, mk, col, lab in [
        ("unchecked", -0.08, "o", BLUE, "Virtual stereo, unchecked"),
        ("checked", 0.08, "s", RUST, "Virtual stereo, track-verified"),
    ]:
        axes[1].scatter(x + off, [r["paired"]["real_mvs_fused_vs_virtual_" + k]["gain_mm"] for r in rg.values()], s=14, c=col, marker=mk, label=lab, zorder=3)
    axes[1].axhline(0, color=GRAY, lw=0.7)
    axes[1].set(xticks=x, xticklabels=[names.get(s, s) for s in ids], ylabel="Gain over acquired\nfusion (mm)")
    axes[1].set_title("b  Virtual-view update vs. acquired-frame fusion", loc="left", fontsize=7.0, fontweight="bold")
    axes[1].set_ylim(-0.20, 0.04)
    axes[1].legend(frameon=False, loc="lower right", fontsize=5.6, ncol=1)
    axes[1].tick_params(axis="x", labelsize=5.8)
    save(fig, "02_rigid")


# ----------------------------------------------------------------------------- Fig. 3
def attribution():
    snr = json.loads((ROOT / "runs/verification_snr/summary.json").read_text())["pooled"]
    act = json.loads((ROOT / "runs/writeback_actuator/summary.json").read_text())["endoegosim"]
    fig = plt.figure(figsize=(3.48, 3.32))
    ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.18, 1.02]})
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.11, top=0.92, hspace=0.82)
    arms = [
        ("est_pose_est_field", "Estimated pose,\nestimated motion\n(deployed)"),
        ("gt_pose_est_field", "Reference pose,\nestimated motion"),
        ("est_pose_gt_field", "Estimated pose,\nreference motion"),
        ("gt_pose_gt_field", "Reference pose\nand motion"),
        ("gt_all_ideal_track", "Reference pose,\nmotion, noiseless\ntracks"),
    ]
    y = np.arange(len(arms))
    hp = [snr[k]["helpful"] for k, _ in arms]
    hm = [-snr[k]["harmful"] for k, _ in arms]
    ax1.barh(y, hp, height=0.58, color=TEAL, label="Helpful (>0.5 mm)")
    ax1.barh(y, hm, height=0.58, color=RUST, label="Harmful (>0.5 mm)")
    ax1.axvline(0, color="#495057", lw=0.7)
    for i, (k, _) in enumerate(arms):
        r = snr[k]
        h, b = r["helpful"], r["harmful"]
        s = r["median_snr"]
        if h >= 20:
            ax1.text(h - 2.0, i, f"+{h}", va="center", ha="right", fontsize=5.8, color="white", fontweight="bold")
            tag = f"{100*r['precision_hh']:.0f}%  |  SNR {s:.2f}"
        elif h > 0:
            tag = f"+{h}  ({100*r['precision_hh']:.0f}%  |  SNR {s:.2f})"
        else:
            tag = f"SNR {s:.2f}"
        ax1.text(max(h, 0) + 3.0, i, tag, va="center", ha="left", fontsize=5.8, color="#2b3035")
        if b > 0:
            ax1.text(-b - 2.5, i, f"\u2212{b}", va="center", ha="right", fontsize=5.8, color="#8f4510")
    ax1.set_yticks(y)
    ax1.set_yticklabels([l for _, l in arms], fontsize=5.6)
    ax1.invert_yaxis()
    ax1.set_xlim(-92, 190)
    ax1.set_xlabel("Accepted updates (harmful / helpful)", fontsize=6.4)
    ax1.tick_params(length=2, labelsize=6.0)
    ax1.legend(fontsize=5.8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.38, -0.31), handletextpad=0.3)
    ax1.text(-0.42, 1.10, "a", transform=ax1.transAxes, fontweight="bold", fontsize=9)
    ax1.text(-0.30, 1.10, "Error attribution of the check frame", transform=ax1.transAxes, fontweight="bold", fontsize=7.2)

    clips = [("seq_00900187", "S187\n(k = 34)"), ("seq_00900346", "S346\n(k = 20)"), ("seq_00900669", "S669\n(k = 2)")]
    xx = np.arange(len(clips))
    w = 0.19
    series = [
        ("oracle_soft_single", "Reference-selected, single surfel", "#7db7b0", -1.5 * w),
        ("oracle_region_decoupled", "Reference-selected, decoupled", BLUE, -0.5 * w),
        ("deployed_soft_single", "Gate-selected, single surfel", "#e0a978", 0.5 * w),
        ("deployed_region_decoupled", "Gate-selected, decoupled", RUST, 1.5 * w),
    ]
    for key, label, color, off in series:
        ax2.bar(xx + off, [act[c]["arms"][key]["footprint_gain_mm"] for c, _ in clips], width=w, color=color, label=label, zorder=3)
    ax2.axhline(0, color="#495057", lw=0.7)
    ax2.set_xticks(xx)
    ax2.set_xticklabels([l for _, l in clips], fontsize=6.0)
    ax2.set_ylabel("Footprint MAE\ngain (mm)", fontsize=6.4)
    ax2.set_ylim(-0.32, 3.4)
    ax2.tick_params(length=2, labelsize=6.0)
    ax2.legend(fontsize=5.3, frameon=False, loc="upper left", ncol=1, handletextpad=0.3)
    ax2.text(-0.42, 1.10, "b", transform=ax2.transAxes, fontweight="bold", fontsize=9)
    ax2.text(-0.30, 1.10, "Write-back decoupling (updated footprint)", transform=ax2.transAxes, fontweight="bold", fontsize=7.2)
    save(fig, "03_attribution")


# ----------------------------------------------------------------------------- Fig. 4
def convergence():
    scores = json.loads((ROOT / "runs/convergence/scores.json").read_text())
    SEEDS = (14, 27, 53)
    ARMS = ("endo4", "track", "verified")
    STEPS = (36, 108, 360, 720)
    rows = []
    for cl in scores["clips"]:
        by_key = {(s["seed"], s["arm"], s["step"]): s["mae_mm"] for s in cl["scores"]}
        rows.append([[[by_key[sd, arm, st] for st in STEPS] for arm in ARMS] for sd in SEEDS])
    data = np.asarray(rows)  # (6, 3, 3, 4)
    seed_effect = np.median(data[:, :, 0, :] - data[:, :, 2, :], axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(3.48, 2.90), sharex=True, constrained_layout=True)
    for i, (lab, col, ls, mk) in enumerate([
        ("Endo-4DGS", BLUE, "-", "o"),
        ("Fit + motion only", GRAY, "--", "s"),
        ("TVR (virtual verified)", TEAL, "-", "+"),
    ]):
        curves = data[:, :, i, :].mean(axis=0)
        axes[0].fill_between(STEPS, curves.min(axis=0), curves.max(axis=0), color=col, alpha=0.15)
        axes[0].plot(STEPS, curves.mean(axis=0), linestyle=ls, marker=mk, ms=3.8, lw=1.15, label=lab, color=col, mfc="none")
    axes[0].legend(fontsize=5.8, frameon=False, loc="upper left")
    axes[0].set_ylabel("Mean depth MAE (mm)", fontsize=6.6)
    axes[0].set_title("a  Surface error across fitting budgets (3 seeds)", loc="left", fontsize=7.0, fontweight="bold")
    axes[1].axhline(0, color=GRAY, lw=0.7)
    for sd, line, col, mk in zip(SEEDS, seed_effect, (BLUE, RUST, TEAL), ("o", "s", "^")):
        axes[1].plot(STEPS, line, marker=mk, color=col, ms=3.2, label=f"Seed {sd}", lw=1.05)
    axes[1].set_ylabel("Median gain\nover Endo-4DGS (mm)", fontsize=6.6)
    axes[1].set_title("b  Per-seed paired median comparison", loc="left", fontsize=7.0, fontweight="bold")
    axes[1].legend(fontsize=5.6, ncol=3, frameon=False, loc="lower left")
    axes[1].set_xlabel("Fitting updates (log scale)", fontsize=6.6)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(STEPS, labels=[str(s) for s in STEPS])
        ax.minorticks_off()
        ax.tick_params(labelsize=6.0)
    save(fig, "04_convergence")


# ----------------------------------------------------------------------------- Fig. 5
def drends_sizing():
    drends = json.loads((ROOT / "runs/drends_physical/scores.json").read_text())["clips"]
    marks = json.loads((ROOT / "drends_landmarks.json").read_text())
    b4 = json.loads((PB / "b4_metric_init/scores.json").read_text())

    fig = plt.figure(figsize=(3.48, 2.86))
    grid = fig.add_gridspec(2, 4, height_ratios=[0.78, 1.32], left=0.14, right=0.98, top=0.90, bottom=0.14, hspace=0.52, wspace=0.10)
    fig.text(0.02, 0.945, "a", fontsize=9, weight="bold", color=INK)
    fig.text(0.08, 0.945, "DRENDS ex vivo ToF patches and tissue chords", fontsize=6.9, weight="bold", color=INK)

    for i, c in enumerate(drends):
        ax = fig.add_subplot(grid[0, i])
        s = c["sequence"]
        im = plt.imread(ROOT / "runs/drends_physical" / s / "input/color/000003.png")
        ax.imshow(im)
        ax.axis("off")
        ann = marks[s]["3"]
        pts = np.array(ann["chord"])
        ax.add_patch(Polygon(ann["polygon"], closed=True, facecolor="none", edgecolor="#B5EEED", lw=0.6))
        ax.plot(*pts.T, "o-", mfc="#FFE6A0", color="#FFE6A0", ms=2.2, lw=0.9)
        ax.set_title(s.split("_")[1], fontsize=6.2, pad=2)

    ax = fig.add_subplot(grid[1, :])
    arms = ["mono", "shaft", "stereo_scale", "stereo_shape", "b4_consistent_planar"]
    arm_labels = ["Mono\nscale", "Shaft\nanchor", "Stereo\nglobal", "TVR\nshape", "OAR R4\nplanar"]
    x = np.arange(len(arms))
    w = 0.25
    st = [b4["by_organ"]["Seq07_Stomach_Med"]["mae_mm"][a] for a in arms]
    pa = [b4["by_organ"]["Seq10_Pancreas_Med"]["mae_mm"][a] for a in arms]
    pl = [b4["mae_mm"][a] for a in arms]
    ax.bar(x - w, st, width=w, color="#85a6ba", label="Stomach (6 chords)", zorder=3)
    ax.bar(x, pa, width=w, color=RUST, label="Pancreas (4 chords)", zorder=3)
    ax.bar(x + w, pl, width=w, color=BLUE, label="Pooled mean (10)", zorder=3)
    ax.annotate("10.70\u21922.84 mm\n(\u221273%)", xy=(4.0, 3.0), xytext=(3.95, 10.6),
                fontsize=5.3, fontweight="bold", color=BLUE, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.85, shrinkA=1, shrinkB=2))
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=5.7)
    ax.set_ylabel("Held-out chord\nMAE (mm)", fontsize=6.3)
    ax.set_ylim(0, 14.8)
    ax.tick_params(length=2, labelsize=5.9)
    ax.legend(fontsize=5.2, frameon=False, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.6)
    ax.text(-0.15, 1.09, "b", transform=ax.transAxes, fontweight="bold", fontsize=9, color=INK)
    ax.text(0.0, 1.09, "Held-out tissue sizing: uncoupled warp vs. R4 planar", transform=ax.transAxes, fontweight="bold", fontsize=6.7, color=INK)
    save(fig, "05_drends_sizing")


# ----------------------------------------------------------------------------- Fig. 6
def oar_results():
    b5 = json.loads((PB / "b5_joint_ba/summary.json").read_text())
    b6 = json.loads((PB / "b6_extension/summary.json").read_text())
    b8 = json.loads((PB / "b8_public_frontend/summary.json").read_text())
    fig = plt.figure(figsize=(3.48, 3.05))
    ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.0, 1.12]})
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.14, top=0.91, hspace=0.72)
    dev = sorted(b5["clips"].keys())
    c2 = [c for c in b6["E2b_c3vdv2_c2_sigmoid"]["clips"] if c["status"] == "scored"]
    labels = ["S" + c[-3:] for c in dev] + [f"C{c['sequence'][-2:]}" for c in c2]
    gains = [b5["clips"][c]["surface_mae_mm"]["gain_full"] for c in dev] + [c["mae_mm"]["gain"] for c in c2]
    cols = [BLUE if i < len(dev) else TEAL for i in range(len(labels))]
    cols = [c if g >= -0.005 else RUST for c, g in zip(cols, gains)]
    x = np.arange(len(labels))
    ax1.bar(x, gains, color=cols, width=0.66, zorder=3)
    ax1.axvline(len(dev) - 0.5, color="#8b9294", ls="--", lw=0.75)
    ax1.axhline(0, color="#495057", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=5.8, rotation=22, ha="right")
    ax1.set_ylabel("Surface MAE gain\nover TVR (mm)", fontsize=6.3)
    ax1.tick_params(length=2, labelsize=6.0)
    ax1.text(0.03, 0.86, "Sim-Dev (6/6 non-negative)", transform=ax1.transAxes, fontsize=5.7, color=BLUE, fontweight="bold")
    ax1.text(0.57, 0.86, "C3VDv2 colon-2 (4/5)", transform=ax1.transAxes, fontsize=5.7, color=TEAL, fontweight="bold")
    ax1.text(-0.19, 1.10, "a", transform=ax1.transAxes, fontweight="bold", fontsize=9)
    ax1.text(0.0, 1.10, "Frozen OAR on development and unseen anatomy", transform=ax1.transAxes, fontweight="bold", fontsize=6.9)
    organs = [("Seq01_Colon_Med", "Colon"), ("Seq04_Intestine_Med", "Intestine"), ("Seq07_Stomach_Med", "Stomach"), ("Seq10_Pancreas_Med", "Pancreas")]
    e3r = b8["endo3r"]
    og = e3r["organs"]
    x2 = np.arange(len(organs) + 2)
    w = 0.25
    drn = b6["E3_drends_exvivo"]["mean_mae_mm"]
    st = [og[k]["static"]["mae_mm"] for k, _ in organs] + [e3r["mean_mae_mm"]["static"], drn["static"]]
    pa = [og[k]["phase_a"]["mae_mm"] for k, _ in organs] + [e3r["mean_mae_mm"]["phase_a"], drn["phase_a"]]
    pb = [og[k]["phase_b"]["mae_mm"] for k, _ in organs] + [e3r["mean_mae_mm"]["phase_b"], drn["phase_b"]]
    ax2.bar(x2 - w, st, width=w, color="#b8c2c7", label="Static prior", zorder=3)
    ax2.bar(x2, pa, width=w, color=RUST, label="TVR", zorder=3)
    ax2.bar(x2 + w, pb, width=w, color=BLUE, label="OAR", zorder=3)
    ax2.axvline(3.5, color="#8b9294", ls="--", lw=0.75)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in organs] + ["Mean\n(Endo3R)", "Mean\n(ResNet-18)"], fontsize=5.6)
    ax2.set_ylabel("ToF depth\nMAE (mm)", fontsize=6.3)
    ax2.set_ylim(0, 17)
    ax2.tick_params(length=2, labelsize=6.0)
    ax2.legend(fontsize=5.6, frameon=False, loc="upper left", ncol=3, handletextpad=0.3, columnspacing=0.6)
    ax2.text(-0.19, 1.10, "b", transform=ax2.transAxes, fontweight="bold", fontsize=9)
    ax2.text(0.0, 1.10, "DRENDS ex vivo: public Endo3R and our front end", transform=ax2.transAxes, fontweight="bold", fontsize=6.9)
    save(fig, "06_oar")


if __name__ == "__main__":
    import sys
    DEST.mkdir(parents=True, exist_ok=True)
    funcs = {"overview": overview, "rigid": rigid, "attribution": attribution, "convergence": convergence, "sizing": drends_sizing, "oar": oar_results}
    which = sys.argv[1:] or list(funcs)
    for w in which:
        funcs[w]()
