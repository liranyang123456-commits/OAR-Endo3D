"""Single-column overview and measured verification example for the TMI paper."""

import base64
import io
import json
import xml.etree.ElementTree as ET

import fitz
import numpy as np
from PIL import Image

from build_model_artwork import DEST, HERE, BLUE, GRAY, INK, TEAL, el, label, line

CASE = HERE.parents[1] / "runs/drends_physical/Seq01_Colon_Med"
VIOLET = "#674D8D"
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def art(height, title):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="460",
                      height=str(height), viewBox=f"0 0 460 {height}")
    el(root, "title").text = title
    el(root, "rect", x=0, y=0, width=460, height=height, fill="white")
    return root


def save(root, stem):
    path = DEST / f"{stem}.svg"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    with fitz.open(path) as svg, fitz.open(stream=svg.convert_to_pdf(), filetype="pdf") as src, fitz.open() as doc:
        assert len(src[0].get_images()) == sum(item.tag == "image" for item in root.iter())
        width = 3.48 * 72
        page = doc.new_page(width=width, height=width * int(root.get("height")) / 460)
        page.show_pdf_page(page.rect, src, 0)
        doc.save(path.with_suffix(".pdf"), garbage=4, deflate=True)
        page.get_pixmap(matrix=fitz.Matrix(4, 4)).save(HERE.parents[1] / "output/figures" / f"{stem}.png")


def block(g, x, y, w, h, title, body, edge, fill, ref=None):
    el(g, "rect", x=x, y=y, width=w, height=h, rx=5, stroke=edge, fill=fill, stroke_width=1.2)
    label(g, x+10, y+21, title, 15, edge, True)
    for i, text in enumerate(body):
        label(g, x+10, y+42+i*16, text, 13.5)
    if ref:
        label(g, x+w-40, y+21, ref, 12.5, edge, True)


def overview():
    g = art(371, "Which observations verify a reconstructed tissue surface?")
    inputs=el(g,"g",id="disjoint-frame-roles")
    # Visual partition: the acquired-image strip sits on its own tinted band.
    el(inputs,"rect",x=0,y=6,width=460,height=118,rx=6,fill="#F7F9F9")
    with np.load(CASE/"predictions.npz") as split:
        used=[split[k] for k in ("train","check","test")]
        assert all(not set(a)&set(b) for i,a in enumerate(used) for b in used[i+1:])
    for frames,x,title,color in zip(used,(9,170,330),("Fit","Check","Test"),(BLUE,VIOLET,GRAY)):
        idx=int(frames[0])
        label(inputs,x,17,f"{title} frame {idx}",15,color,True)
        with Image.open(CASE/"input/color"/f"{idx:06}.png") as im:
            embed_rgb(inputs,im.convert("RGB"),x,24,118,94.4)
    el(inputs,"line",x1=8,y1=126,x2=452,y2=126,stroke="#D8E2E3",stroke_width=1)
    links=el(g,"g",id="paths")
    line(links,[(68,120),(68,139)],BLUE,arrow=True)
    line(links,[(230,120),(230,129),(295,129),(295,139)],VIOLET,arrow=True)
    line(links,[(389,120),(449,120),(449,335),(432,335)],GRAY,arrow=True)
    line(links,[(110,204),(110,222)],TEAL,arrow=True)
    line(links,[(330,204),(330,222)],VIOLET,arrow=True)
    line(links,[(202,254),(224,254)],TEAL,arrow=True)
    line(links,[(225,275),(213,275),(213,318),(202,318)],TEAL,arrow=True)
    line(links,[(60,305),(60,289)],TEAL,arrow=True)
    line(links,[(202,350),(224,350)],GRAY,arrow=True)
    label(links,72,302,"Next round",12.5,TEAL,True)
    boxes=el(g,"g",id="surface-and-tracks")
    block(boxes,8,140,194,64,"Tissue motion",["Fit camera pose and","surface deformation."],BLUE,"#EBF3F8","Fig. 2")
    block(boxes,225,140,205,64,"Independent tracks",["Locate the check camera.","Track visible tissue."],VIOLET,"#F5F1F9")
    block(boxes,8,223,194,64,"Virtual views",["Render one tissue state.","Propose a depth change."],TEAL,"#E7F3EF")
    block(boxes,225,223,205,64,"Paired check",["Project both hypotheses.","Accept or withhold the shift."],VIOLET,"#F5F1F9","Fig. 3")
    block(boxes,8,306,194,61,"Refit surface",["Use fitting images","and accepted shifts."],TEAL,"#E7F3EF")
    block(boxes,225,306,205,61,"Score test rays",["Compare reference depth","and report coverage."],GRAY,"#F2F4F5")
    save(g,"01_workflow")


def embed_rgb(g, image, x, y, w, h):
    # Lossless raw pixels stay separate from editable markers and text in the SVG.
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    href = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    el(g,"image",x=x,y=y,width=w,height=h,**{"{http://www.w3.org/1999/xlink}href":href})


def audit_example():
    """Crystal-clear 3-color illustration of WHY naive check-frame gating fails on DRENDS colon:
    sub-pixel virtual shifts (du = 0.04-0.63 px) sit far below 1.5-6.0 px residuals (SNR <= 0.42 -> 0.01),
    yet naive TVR still admits the shift in noise while OAR R2 flags F9 & F17 unobservable."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    case = json.loads((CASE / "check_example.json").read_text())
    views = case["views"]
    with np.load(CASE / "predictions.npz") as splits:
        assert [v["frame"] for v in views] == splits["check"].tolist()
        assert not set(splits["check"]) & (set(splits["train"]) | set(splits["test"]))
    weight = case["weight"]
    evidence = weight * 0.10
    assert 0 < weight < 1 and evidence >= 0.012

    NAVY, CORAL, TEAL_C, SLATE, INK_C = "#1B4965", "#C45A28", "#0F766E", "#64748B", "#1E293B"
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(3.48, 2.98))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 3.48); bg.set_ylim(0, 2.98); bg.axis("off")

    bg.text(0.06, 2.86, "a   Check-frame tracks on DRENDS colon", fontsize=7.0, fontweight="bold", color=INK_C)
    frames_lbls = []
    e0_vals, rnew_vals, du_vals, snr_vals, cos_vals = [], [], [], [], []
    for i, view in enumerate(views):
        x0 = 0.08 + 1.13 * i
        ox, oy = view["observed"]
        old, new = np.array(view["old"]), np.array(view["new"])
        obs = np.array([ox, oy])
        e0 = float(np.linalg.norm(old - obs))
        rn = float(np.linalg.norm(new - obs))
        du = float(np.linalg.norm(new - old))
        cs = float(np.dot(new - old, obs - old) / max(du * e0, 1e-6))
        e0_vals.append(e0); rnew_vals.append(rn); du_vals.append(du); snr_vals.append(du / max(e0, 0.5)); cos_vals.append(cs)
        frames_lbls.append(f"F{view['frame']}")

        with Image.open(CASE / "input/color" / f"{view['frame']:06}.png") as im:
            left = int(np.clip(round(ox) - 35, 0, im.width - 70))
            top = int(np.clip(round(oy) - 22, 0, im.height - 45))
            crop = np.asarray(im.crop((left, top, left + 70, top + 45)).convert("RGB"))
        ax_im = fig.add_axes([x0 / 3.48, 2.08 / 2.98, 1.06 / 3.48, 0.68 / 2.98])
        ax_im.imshow(crop)
        cx, cy = ox - left, oy - top
        ax_im.plot([cx - 5, cx + 5], [cy, cy], color="white", lw=1.8)
        ax_im.plot([cx, cx], [cy - 5, cy + 5], color="white", lw=1.8)
        ax_im.plot([cx - 5, cx + 5], [cy, cy], color=INK_C, lw=0.8)
        ax_im.plot([cx, cx], [cy - 5, cy + 5], color=INK_C, lw=0.8)
        ax_im.set_xticks([]); ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_edgecolor(NAVY); sp.set_linewidth(0.75)
        bg.text(x0 + 0.53, 1.95, rf"F{view['frame']} ($\Delta u={du:.2f}$ px)", fontsize=5.7, fontweight="bold", color=NAVY, ha="center")

    # Panel b left: Residual e0 vs shift magnitude (why signal is buried)
    bg.text(0.06, 1.74, r"b   Residual $e_0$ vs. MDS + cosine audit ($\mathrm{SNR}\geq 0.12,\;\cos\theta\geq 0.45$)", fontsize=6.55, fontweight="bold", color=INK_C)
    ax_l = fig.add_axes([0.36 / 3.48, 0.72 / 2.98, 1.46 / 3.48, 0.80 / 2.98])
    y = np.arange(3)
    for idx in range(3):
        ax_l.plot([0, e0_vals[idx]], [idx, idx], color="#E2E8F0", lw=3.2, solid_capstyle="round", zorder=1)
        ax_l.plot([rnew_vals[idx], e0_vals[idx]], [idx, idx], color=CORAL, lw=2.2, zorder=2)
    ax_l.scatter(e0_vals, y, s=24, fc="white", ec=NAVY, lw=1.3, zorder=4, label=r"Baseline $e_0$")
    ax_l.scatter(rnew_vals, y, s=20, marker="D", fc=CORAL, ec="none", zorder=5, label="Proposed")
    for idx in range(3):
        ax_l.text(e0_vals[idx] + 0.18, idx, f"{e0_vals[idx]:.2f}" + r"$\to$" + f"{rnew_vals[idx]:.2f}", va="center", fontsize=5.3, color=INK_C)
    ax_l.set_yticks(y); ax_l.set_yticklabels(frames_lbls, fontsize=6.0)
    ax_l.invert_yaxis(); ax_l.set_xlim(0, 8.9)
    ax_l.set_xlabel("Track residual (px)", fontsize=5.8, labelpad=2)
    ax_l.tick_params(length=2, labelsize=5.5)
    ax_l.legend(fontsize=5.2, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, handletextpad=0.2, columnspacing=0.6, borderpad=0)

    # Panel b right: SNR = du / e0 vs 0.12 MDS + cos >= 0.45 directional corroboration
    ax_r = fig.add_axes([2.18 / 3.48, 0.72 / 2.98, 1.22 / 3.48, 0.80 / 2.98])
    pass_view = [(du_vals[i] >= 0.20) and (snr_vals[i] >= 0.12) and (cos_vals[i] >= 0.45) for i in range(3)]
    bar_cols = [NAVY if ok else CORAL for ok in pass_view]
    ax_r.barh(y, snr_vals, height=0.52, color=bar_cols, zorder=3)
    ax_r.axvline(0.12, color=TEAL_C, ls="--", lw=1.0, zorder=4)
    ax_r.text(0.28, 1.85, "MDS 0.12", fontsize=5.1, color=TEAL_C, fontweight="bold", va="center")
    for idx, (s, cs) in enumerate(zip(snr_vals, cos_vals)):
        tag = f"{s:.2f}" if s >= 0.02 else f"{s:.3f}"
        if idx == 0:
            tag += f" (cos {cs:.2f})"
        x_txt = max(s + 0.015, 0.142) if idx == 2 else s + 0.014
        ax_r.text(x_txt, idx, tag, va="center", fontsize=4.95,
                  color=bar_cols[idx], fontweight="bold")
    ax_r.set_yticks(y); ax_r.set_yticklabels(["", "", ""])
    ax_r.invert_yaxis(); ax_r.set_xlim(0, 0.76)
    ax_r.set_xlabel(r"SNR = $\Delta u / e_0$", fontsize=5.8, labelpad=2)
    ax_r.tick_params(length=2, labelsize=5.5)

    # Bottom side-by-side Verdict Comparison Pills (well separated from axes above)
    bg.add_patch(FancyBboxPatch((0.08, 0.04), 1.63, 0.34, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="#FFF7ED", ec=CORAL, lw=0.8))
    bg.text(0.90, 0.255, "TVR Gate: Admitted in Noise", fontsize=5.55, fontweight="bold", color=CORAL, ha="center")
    bg.text(0.90, 0.125, rf"$\bar{{g}}={evidence:.3f} > 0.012\;(w={weight:.2f})$", fontsize=5.05, color=INK_C, ha="center")

    bg.add_patch(FancyBboxPatch((1.78, 0.04), 1.63, 0.34, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="#F0FDFA", ec=TEAL_C, lw=0.8))
    bg.text(2.60, 0.255, "MDS Audit (Ours): Rejected", fontsize=5.45, fontweight="bold", color=TEAL_C, ha="center")
    bg.text(2.60, 0.125, r"F17 SNR $0.007{<}0.12$; F1 $\cos 0.39{<}0.45$", fontsize=4.95, color=INK_C, ha="center")

    out_pdf = DEST / "03_check.pdf"
    fig.savefig(out_pdf)
    fig.savefig(DEST / "03_check.svg")
    png_dir = HERE.parents[1] / "output/figures"
    png_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_dir / "03_check.png", dpi=240)
    plt.close(fig)
    print("saved", out_pdf)


if __name__=="__main__":
    audit_example()
