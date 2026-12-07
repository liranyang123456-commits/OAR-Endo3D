"""Draw the dynamic reconstruction model from the archived 00900346 example."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import xml.etree.ElementTree as ET

import cv2
import fitz
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEST = HERE / "figures/column"
RUN = HERE.parents[1] / "runs/persistent_material_study/seq_00900346"
ARCHIVE = Path(os.environ.get("ENDOEGOSIM_TEST", "D:/ego_motiion_Camera/sim_data_abs/test"))
PLOT = Path(os.environ.get("PLOTNEURALNET", "E:/PlotNeuralNet-master"))
INK, BLUE, TEAL = "#193545", "#30668C", "#096C63"
FAINT, GRAY = "#C6D5D9", "#455D68"


def el(g, tag, **attrs):
    return ET.SubElement(g, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def label(g, x, y, words, size=13.5, color=INK, bold=False, center=False):
    el(g, "text", x=x, y=y, font_family="Arial", font_size=size,
       font_weight="bold" if bold else "normal", text_anchor="middle" if center else "start",
       fill=color).text = words


def line(g, points, color=GRAY, width=1.45, arrow=False):
    el(g, "polyline", points=" ".join(f"{x},{y}" for x, y in points), fill="none",
       stroke=color, stroke_width=width, stroke_linejoin="round")
    if arrow:
        tip = np.array(points[-1])
        direction = tip - points[-2]
        direction = direction / np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        triangle = [tip, tip - 6*direction + 3*normal, tip - 6*direction - 3*normal]
        el(g, "polygon", points=" ".join(f"{x:.2f},{y:.2f}" for x,y in triangle), fill=color)


def heading(g, y, index, title):
    label(g, 6, y, index, 18, TEAL, True)
    label(g, 30, y, title, 17, INK, True)


def thumbnail(g, image, x, y, w, h):
    # Overlapping luminance contours avoid hairline seams in vector PDF readers.
    small = cv2.resize(image,(96,72),interpolation=cv2.INTER_AREA)
    light = cv2.cvtColor(small,cv2.COLOR_RGB2LAB)[:,:,0]
    cuts = np.unique(np.percentile(light,np.linspace(0,100,25)).astype(int))
    layer = el(g, "g", transform=f"translate({x} {y}) scale({w/95} {h/71})")
    for low,high in zip(cuts,np.r_[cuts[1:],256]):
        members=(light>=low)&(light<high)
        if not members.any():
            continue
        color = "#%02x%02x%02x" % tuple(np.median(small[members],axis=0).astype(int))
        contours,_ = cv2.findContours(np.uint8(light>=low),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        pieces=[]
        for contour in contours:
            points=cv2.approxPolyDP(contour,.45,True).reshape(-1,2)
            if len(points)>=3:
                pieces.append("M"+"L".join(f"{u},{v}" for u,v in points)+"Z")
        el(layer,"path",d=" ".join(pieces),fill=color,fill_rule="evenodd")
    el(g, "rect", x=x, y=y, width=w, height=h, fill="none", stroke=INK, stroke_width=".9")


def tensor_blocks(parent):
    """Use the user's actual PlotNeuralNet Box pic; retain its native path geometry."""
    tex = r"""\documentclass{article}
\usepackage{tikz}
\usetikzlibrary{quotes,arrows.meta,positioning}
\usepackage{Box}
\pagestyle{empty}
\begin{document}\noindent\begin{tikzpicture}
\pic[draw=blue!50!black,line width=.45pt] at (0,0,0) {Box={name=A,fill=cyan!16!white,
  width={2,2},height=12,depth=10,scale=.13,opacity=1,xlabel={{"",""}}}};
\end{tikzpicture}\end{document}"""
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "block.tex").write_text(tex, encoding="ascii")
        env = dict(os.environ, TEXINPUTS=str(PLOT / "layers")+os.pathsep+os.environ.get("TEXINPUTS",""))
        subprocess.run(["pdflatex","-halt-on-error","-no-shell-escape","-interaction=batchmode","block.tex"],
                       cwd=d, env=env, check=True, stdout=subprocess.DEVNULL)
        with fitz.open(d / "block.pdf") as doc:
            paths = doc[0].get_drawings()
    filled = [p for p in paths if p["fill"] is not None]
    bounds = fitz.Rect(filled[0]["rect"])
    for p in filled:
        bounds |= p["rect"]
    for cx, cy, width, height in [(126,61,31,38),(190,61,28,27)]:
        g = el(parent,"g",transform=f"translate({cx-width/2} {cy-height/2}) scale({width/bounds.width} {height/bounds.height}) translate({-bounds.x0} {-bounds.y0})")
        for i,p in enumerate(filled):
            commands, previous = [], None
            for item in p["items"]:
                if item[0] in ("re", "qu"):
                    shape = item[1]
                    corners = (shape.tl,shape.tr,shape.br,shape.bl) if item[0]=="re" else (shape.ul,shape.ur,shape.lr,shape.ll)
                    commands.append("M"+" L".join(f"{v.x:.3f} {v.y:.3f}" for v in corners)+" Z")
                    previous=None
                    continue
                if item[0] != "l":
                    raise ValueError(f"Unexpected tensor path primitive {item}")
                a,b = item[1:]
                if a != previous:
                    commands.append(f"M{a.x:.3f} {a.y:.3f}")
                commands.append(f"L{b.x:.3f} {b.y:.3f}")
                previous=b
            el(g,"path",d=" ".join(commands)+" Z",fill=["#B6D2E5","#B6D2E5","#77A6C5"][min(i,2)],
               stroke=BLUE,stroke_width=1)


def reference_surface(g):
    means = np.load(RUN/"track_surfels.npz")["means"][::5]
    x,y,z = means.T
    projected = np.stack([x+.16*z, .32*y-.22*z], axis=1)
    lo,hi=np.percentile(projected,[2,98],axis=0)
    uv=(projected-lo)/(hi-lo)
    for i in np.argsort(-z):
        u,v=uv[i]
        if 0<=u<=1 and 0<=v<=1:
            mix=np.clip((z[i]-17)/95,0,1)
            rgb=(np.array([25,112,101])*(1-mix)+np.array([205,229,215])*mix).astype(int)
            el(g,"ellipse",cx=f"{14+u*96:.2f}",cy=f"{309+v*42:.2f}",rx="1.7",ry=".85",
               fill="#%02x%02x%02x" % tuple(rgb))


def build():
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="460",height="385",viewBox="0 0 460 385")
    el(svg,"title").text="Camera and tissue motion in dynamic surface reconstruction"
    el(svg,"rect",x=0,y=0,width=460,height=385,fill="white")
    a=el(svg,"g",id="pair-encoder")
    heading(a,19,"a","Frozen EgoLite pair encoder")
    train=np.load(RUN/"displacement.npz")["fit"]
    for idx,(x,y) in zip(train[:2],[(7,37),(17,47)]):
        frame=ARCHIVE/"seq_00900346"/"color"/f"{idx:06}.png"
        with Image.open(frame) as im:
            thumbnail(a,np.array(im.convert("RGB")),x,y,60,43)
    label(a,43,109,"Fit RGB pair",center=True)
    line(a,[(81,62),(105,62)],BLUE,arrow=True)
    tensor_blocks(a)
    line(a,[(145,61),(172,61)],BLUE,arrow=True)
    label(a,126,102,"1/8",center=True)
    label(a,191,102,"1/16",center=True)
    label(a,159,122,"ResNet-18",13.5,BLUE,True,True)
    line(a,[(129,40),(129,31),(213,31),(213,54),(230,54)],BLUE,arrow=True)
    line(a,[(207,65),(230,65)],BLUE,arrow=True)
    el(a,"rect",x=231,y=40,width=86,height=45,rx=4,fill="#EAF2F8",stroke=BLUE)
    label(a,274,58,"Fuse scales",13.5,BLUE,True,True)
    label(a,274,76,"Warp pair",13.5,BLUE,False,True)
    line(a,[(318,62),(339,62)],BLUE,arrow=True)
    label(a,345,48,"Pose seed",14,INK,True)
    label(a,345,68,"Depth prior")
    label(a,345,88,"Anchor weights")
    line(a,[(5,133),(455,133)],FAINT,1)

    b=el(svg,"g",id="motion-decomposition")
    heading(b,154,"b","Estimate camera and tissue motion")
    label(b,12,180,"Fit RGB pair",13.5,GRAY)
    label(b,12,203,"RAFT-Small",15,TEAL,True)
    label(b,12,221,"Image tracks",13.5)
    label(b,233,180,"EgoLite priors + tracks",13.5,GRAY)
    label(b,233,203,"Anchor-weighted pose fit",15,BLUE,True)
    label(b,233,221,"Static-point projection",13.5)
    line(b,[(86,229),(86,253),(122,253)],TEAL,arrow=True)
    line(b,[(318,229),(318,253),(290,253)],BLUE,arrow=True)
    el(b,"rect",x=124,y=235,width=164,height=38,rx=4,fill="#E4F2ED",stroke=TEAL)
    label(b,206,251,"Subtract camera motion",13.5,TEAL,True,True)
    label(b,206,267,"Lift residuals with depth",13.5,TEAL,False,True)
    line(b,[(206,274),(206,305)],TEAL,arrow=True)
    line(b,[(424,210),(444,210),(444,288),(333,288),(333,307)],BLUE,arrow=True)

    c=el(svg,"g",id="surfel-renderer")
    heading(c,298,"c","Render the surface")
    reference_surface(c)
    line(c,[(109,332),(133,332)],TEAL,arrow=True)
    label(c,141,326,"Apply 3D",14,TEAL,True)
    label(c,141,345,"tissue offsets",13.5)
    line(c,[(225,332),(247,332)],TEAL,arrow=True)
    el(c,"rect",x=249,y=309,width=101,height=46,rx=4,fill="#EBF2F3",stroke=GRAY)
    label(c,299,329,"2D Gaussian",14,INK,True,True)
    label(c,299,346,"splatting",13.5,INK,False,True)
    line(c,[(351,332),(374,332)],GRAY,arrow=True)
    depth=np.load(RUN/"evaluation_rays.npz")["track"][0]
    valid=(depth>0)&np.isfinite(depth)
    low,high=np.percentile(depth[valid],[2,98])
    lum=np.uint8(np.clip((depth-low)/(high-low),0,1)*255)
    img=cv2.cvtColor(cv2.applyColorMap(lum,cv2.COLORMAP_CIVIDIS),cv2.COLOR_BGR2RGB)
    img[~valid]=0
    thumbnail(c,img,377,309,73,46)
    label(c,62,374,"Shared surfels",13.5,INK,False,True)
    label(c,333,283,"Camera pose",13,BLUE,True,True)
    label(c,412,374,"Depth",13.5,INK,False,True)
    DEST.mkdir(exist_ok=True,parents=True)
    art=DEST/"02_model.svg"
    ET.indent(svg)
    ET.ElementTree(svg).write(art,encoding="utf-8",xml_declaration=True)
    with fitz.open(art) as image, fitz.open(stream=image.convert_to_pdf(),filetype="pdf") as src, fitz.open() as doc:
        w=3.48*72
        page=doc.new_page(width=w,height=w*385/460)
        page.show_pdf_page(page.rect,src,0)
        doc.save(art.with_suffix(".pdf"),deflate=True,garbage=4)


if __name__=="__main__":
    build()

