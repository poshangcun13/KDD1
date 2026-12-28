"""Standalone Figure 1 for Identical Retrieval Rankings Can Hide Opposite Label Transfer.
Run in this directory with Python 3, NumPy, Pillow, PyMuPDF, installed Times New Roman
and Chrome/Edge. Requires coordinates.json and photos.
SVG is the master with editable text. The PDF has embedded fonts, vector paths and original photographs.
"""

from pathlib import Path
from math import sin, cos, pi, hypot
import shutil, os, subprocess, tempfile, html, re, json, base64, hashlib
import numpy as np
from PIL import ImageFont
import pymupdf as fitz
from functools import lru_cache

root = Path(__file__).resolve().parent
work = root / "build"
data = json.loads((root / "coordinates.json").read_text("utf-8"))
W, H = 1728, 1024
stem = root.parents[1] / "artifacts/figures/framework"
ink = "#101418"
gray = "#666c71"
light = "#aeb5bb"
paper = "#ffffff"
panel = "#fcfcfc"
blue = "#3575b0"
blue2 = "#7aadd6"
blues = ["#98b8de", "#8ba2bf", "#bacadb", "#d7e1ec", "#eaf2f8"]
op = "#c6dff4"
cool = "#ddebf9"
violet = "#dae0f0"
green = "#427e30"
mint = "#e0f1cf"
leaf = "#97ca76"
orange = "#c86111"
yellow = "#fff0bf"
gold = "#ffc556"
peach = "#ffe1bd"
teal = "#107977"
turquoise = "#addfd9"
out = []
add = out.append


def num(a):
    return f"{a:.3f}".rstrip("0").rstrip(".")


def start(i=None, tf=None, more=""):
    add("<g" + (f' id="{i}"' if i else "") + (f' transform="{tf}"' if tf else "") + more + ">")


def end():
    add("</g>")


def st(fill, stroke, width, dash=""):
    return f' fill="{fill}" stroke="{stroke}" stroke-width="{num(width)}"' + (
        f' stroke-dasharray="{dash}"' if dash else ""
    )


def line(x, y, X, Y, c=ink, l=1.9, dash=""):
    add(f'<path d="M{num(x)} {num(y)} L{num(X)} {num(Y)}"' + st("none", c, l, dash) + "/>")


def path(s, f="none", c=ink, l=1.8, dash=""):
    add(f'<path d="{s}"' + st(f, c, l, dash) + "/>")


def pts(a, fill="none", color=ink, l=1.9, dash="", closed=False):
    path(
        "M" + " L".join(num(x) + " " + num(y) for x, y in a) + (" Z" if closed else ""),
        fill,
        color,
        l,
        dash,
    )


def polygon(a, f, c=ink, l=1.7):
    pts(a, f, c, l, closed=True)


def rect(x, y, w, h, f=paper, c=ink, l=1.7, r=0, dash=""):
    add(
        f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{num(r)}"'
        + st(f, c, l, dash)
        + "/>"
    )


def dot(x, y, r, f=ink, c=ink, l=1.5):
    add(f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}"' + st(f, c, l) + "/>")


def ell(x, y, rx, ry, f=paper, c=ink, l=1.5):
    add(f'<ellipse cx="{num(x)}" cy="{num(y)}" rx="{num(rx)}" ry="{num(ry)}"' + st(f, c, l) + "/>")


def arrow(x, y, X, Y, c=ink, l=2.1, hl=10, hw=9, dash=""):
    u = (X - x) / hypot(Y - y, X - x)
    v = (Y - y) / hypot(Y - y, X - x)
    h = hw / 2
    line(x, y, X - u * (hl - 1.2), Y - v * (hl - 1.2), c, l, dash)
    polygon(
        [
            (X, Y),
            (X - u * hl + h * v, Y - v * hl - h * u),
            (X - u * hl - h * v, Y - v * hl + h * u),
        ],
        c,
        "none",
        0,
    )


def route(a, c=ink, l=2, hl=10, hw=9, dash=""):
    if len(a) > 2:
        pts(a[:-1], "none", c, l, dash)
    arrow(*a[-2], *a[-1], c, l, hl, hw, dash)


def link(x, y, X, Y, c=ink, l=2):
    arrow((x + X) / 2, (y + Y) / 2, x, y, c, l, 11, 11)
    arrow((x + X) / 2, (y + Y) / 2, X, Y, c, l, 11, 11)


@lru_cache(maxsize=100)
def font(sz, b=False, it=False):
    name = "times" + ("bi" if b and it else "bd" if b else "i" if it else "") + ".ttf"
    return ImageFont.truetype(
        str(Path(os.environ.get("FIGURE_FONT_DIR", "")) / name), round(4 * sz)
    )


def chunks(s, sz, b=False, it=False):
    a = []
    sl = it
    for part in re.split(r"(~|[_^]\{[^}]*\})", s):
        if not part:
            continue
        if part == "~":
            sl = not sl
            continue
        shift = 0
        size = sz
        if part.startswith(("_{", "^{")):
            shift = (-0.39 if part[0] == "^" else 0.235) * sz
            part = part[2:-1]
            size = 0.71 * sz
        a.append((part, size, shift, sl))
    return a


def length(s, sz, b=False, it=False):
    return sum(font(size, b, sl).getlength(part) / 4 for part, size, _, sl in chunks(s, sz, b, it))


def txt(x, y, s, sz=21, b=False, it=False, anc="middle", color=ink, rot=0, mw=None):
    s = str(s)
    if mw and length(s, sz, b, it) > mw:
        sz = sz * mw / length(s, sz, b, it)
    a = chunks(s, sz, b, it)
    style = f' font-size="{num(sz)}" text-anchor="{anc}" fill="{color}"' + (
        ' font-weight="bold"' if b else ""
    )
    tf = f' transform="rotate({rot} {x} {y})"' if rot else ""
    ss = f'<text x="{num(x)}" y="{num(y)}"' + style + tf + ">"
    dy = 0
    for part, size, shift, sl in a:
        attr = (
            (' font-style="italic"' if sl else "")
            + (f' font-size="{num(size)}"' if size != sz else "")
            + (f' dy="{num(shift - dy)}"' if shift != dy else "")
        )
        ss += "<tspan" + attr + ">" + html.escape(part) + "</tspan>"
        dy = shift
    add(ss + "</text>")


def left(x, y, s, sz=21, b=False, **kw):
    txt(x, y, s, sz, b, anc="start", **kw)


def right(x, y, s, sz=21, b=False, **kw):
    txt(x, y, s, sz, b, anc="end", **kw)


def box(x, y, w, h, s, sz=22, f=op, b=False, r=0, l=1.65):
    rect(x, y, w, h, f, ink, l, r)
    txt(x + w / 2, y + h / 2 + 0.33 * sz, s, sz, b, mw=w - 10)


def module(x, y, w, h, title, sz=24):
    rect(x, y, w, h, panel, gray, 1.85, 16, "9 5")
    left(x + 13, y + 28, title, sz, True, mw=w - 26)


def strip(x, y, w, h, colors, l=1.6):
    n = len(colors)
    for i, c in enumerate(colors):
        rect(x + i * w / n, y, w / n, h, c, "none", 0)
    rect(x, y, w, h, "none", ink, l)
    for i in range(1, n):
        line(x + i * w / n, y, x + i * w / n, y + h, ink, l)


def beads(x, y, cols, r=7, g=20):
    for i, c in enumerate(cols):
        dot(x + i * g, y, r, c, ink, 1.65)


def split(x, y, X, Y):
    line(x, y, X, Y, "#858b92", 1.4, "6 5")


def export():
    master = stem.with_suffix(".svg")
    svg = "\n".join(out) + "\n"
    master.write_text(svg, encoding="utf-8")
    from xml.etree import ElementTree as ET

    ET.fromstring(svg)
    htmlpath = work / "print.html"
    htmlpath.write_text(
        f'<!doctype html><html><head><meta charset="utf-8"><title>Identical retrieval rankings and opposite label transfer</title><style>@page{{size:{W}px {H}px;margin:0}}*{{margin:0;padding:0}}html,body{{width:{W}px;height:{H}px}}svg{{display:block}}</style></head><body>'
        + svg
        + "</body></html>",
        encoding="utf-8",
    )
    dest = work / "print.pdf"
    chrome = os.environ.get("FIGURE_BROWSER") or next(
        (
            p
            for name in ("chrome", "chromium", "google-chrome", "msedge")
            if (p := shutil.which(name))
        ),
        None,
    )
    if not chrome:
        raise RuntimeError("Set FIGURE_BROWSER to a Chrome, Edge or Chromium executable.")
    with tempfile.TemporaryDirectory(prefix="figure1_", ignore_cleanup_errors=True) as profile:
        if dest.exists():
            dest.unlink()
        proc = subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-extensions",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--user-data-dir=" + profile,
                "--print-to-pdf=" + str(dest),
                htmlpath.as_uri(),
            ],
            capture_output=True,
            timeout=40,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if not dest.exists():
            raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-1400:])
    doc = fitz.open(dest)
    assert len(doc) == 1
    p = doc[0]
    assert len(p.get_images()) >= 6 and abs(p.rect.width - W * 0.75) < 1.1
    p.get_pixmap(matrix=fitz.Matrix(4, 4), alpha=False).save(stem.with_suffix(".png"))

    # Retain the original two-column dimensions and embedded fonts.
    pdf = fitz.open()
    pw = 6.75 * 72
    page = pdf.new_page(width=pw, height=pw * H / W)
    page.show_pdf_page(page.rect, doc, 0)
    pdf.set_metadata(
        {"title": "Identical retrieval rankings and opposite label transfer", "subject": "Figure 1"}
    )
    pdf.save(stem.with_suffix(".pdf"), garbage=4, deflate=True)
    pdf.close()
    doc.close()
    dest.unlink()


def base():
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Times New Roman, Times, serif" xml:space="preserve" stroke-linejoin="round">'
    )
    add(
        "<title>Identical retrieval rankings and opposite label transfer</title><desc>Fixed CLIP retrieval scores can coexist with reversed choices on disjoint labels. The second panel shows a frozen EEG readout, paired accuracy differences, fixed probes, and certification under bounded error.</desc>"
    )
    rect(0, 0, W, H, paper, "none", 0)
    start("overview")
    for a, b, s in [
        (14, 592, "Fixed-gallery retrieval"),
        (592, 1153, "Label geometry"),
        (1153, 1713, "Disjoint label transfer"),
    ]:
        cx = (a + b) / 2
        w = length(s, 25, True) / 2 + 20
        arrow(cx - w, 21, a + 1, 21, ink, 3.5, 14, 14)
        arrow(cx + w, 21, b - 1, 21, ink, 3.5, 14, 14)
        txt(cx, 29, s, 25, True)
    for x in [14, 592, 1153, 1713]:
        line(x, 7, x, 39, ink, 3.6)
    for a, b, f in [(14, 592, "#dedbda"), (592, 1153, "#d9e8f8"), (1153, 1713, "#e6f1db")]:
        path(
            f"M{a} 36 H{b} C{b - 9} 36 {b - 9} 81 {b} 81 H{a} C{a - 9} 81 {a - 9} 36 {a} 36 Z",
            f,
            ink,
            1.8,
        )
    ell(1713, 58.5, 6.6, 22.5, "#f3f8ef", ink, 1.85)
    txt(303, 67, "~T~′~V~′^{T} = ~TV~^{T}", 27)
    txt(872, 67, "~H~_{±} = ~F~ ± ~c~(~G~ − ~F~)", 27)
    txt(1433, 67, "~m~_{±} = ±~c m~,    ~c~ > 0", 27)
    line(592, 81, 10, 106, ink, 2.1)
    line(1153, 81, 1717, 106, ink, 2.1)
    polygon(
        [(40, 107), (65, 107), (65, 997), (77, 997), (52.5, 1019), (28, 997), (40, 997)],
        "#dce9f7",
        ink,
        2,
    )
    for a, b, s in [(106, 557, "Construction"), (570, 998, "Evaluation")]:
        y = (a + b) / 2
        gap = length(s, 24, True) / 2 + 17
        txt(27, y, s, 24, True, rot=-90)
        arrow(19, y - gap, 19, a + 2, ink, 3.3, 14, 14)
        arrow(19, y + gap, 19, b - 2, ink, 3.3, 14, 14)
        for yy in [a, b]:
            line(5, yy, 69 if yy != 998 else 36, yy, ink, 2.8)
    rect(80, 106, 1637, 451, paper, ink, 2.05)
    rect(80, 570, 1637, 446, paper, ink, 2.05)
    end()


def main():
    work.mkdir(exist_ok=True)
    out.clear()
    base()
    draw()
    add("</svg>")
    export()


# Place the original, unmodified 500 x 500 JPEGs directly in the SVG.
# Standalone images are embedded in the XML so there are no external references.
photo_dir = root / "photos"
manifest = json.loads((photo_dir / "manifest.json").read_text("utf-8"))


@lru_cache(maxsize=None)
def source_jpeg(label):
    info = manifest[label]
    raw = (photo_dir / info["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["sha256"]
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def photo(x, y, w, label):
    x0, y0 = x - w / 2, y - w / 2
    start(more=f' data-stimulus="{label}"')
    add(f"<title>THINGS-EEG2 — {html.escape(manifest[label]['member'])}</title>")
    add(
        f'<image x="{num(x0)}" y="{num(y0)}" width="{num(w)}" height="{num(w)}" preserveAspectRatio="xMidYMid meet" xlink:href="{source_jpeg(label)}"/>'
    )
    rect(x0, y0, w, w, "none", ink, 1.2 if w < 40 else 1.55)
    end()


def label_rows():
    # Vector transcription of the supplied pictogram, not measured model entries.
    # Marker locations follow the reference (1,2), (3,5), (5,3), in one-based row/column order.
    start("label-row-pictogram")
    add("<title>Label rows L (schematic)</title>")
    levels = [
        [188, 41, 231, 234, 185, 139],
        [220, 183, 175, 144, 219, 179],
        [234, 178, 158, 197, 41, 128],
        [143, 151, 192, 165, 153, 233],
        [215, 165, 35, 142, 150, 144],
    ]
    x0 = 619
    y0 = 193
    step = 14
    for i, row in enumerate(levels):
        for j, g in enumerate(row):
            col = "#" + f"{g:02x}" * 3
            x = x0 + j * step
            y = y0 + i * step
            rect(x, y, step, step, col, "none", 0)
            if (i, j) in [(0, 1), (2, 4), (4, 2)]:
                rect(x + 1.8, y + 1.8, 10.4, 10.4, col, paper, 1.45)
    for j in range(1, 6):
        line(x0 + step * j, y0, x0 + step * j, y0 + 5 * step, ink, 1.1)
    for i in range(1, 5):
        line(x0, y0 + i * step, x0 + 6 * step, y0 + i * step, ink, 1.1)
    rect(x0, y0, 6 * step, 5 * step, "none", ink, 1.55)
    end()


def encoder(x, y, label):
    polygon([(x, y - 30), (x + 90, y - 20), (x + 90, y + 20), (x, y + 30)], violet, ink, 1.8)
    txt(x + 44, y - 3, label, 19, True)
    txt(x + 44, y + 15, "encoder", 18)


def headerA():
    start("construction-legend")
    left(93, 136, "(a) Identical retrieval rankings, opposite label choices", 27, True)
    strip(775, 117, 77, 19, ["#b4d5eb", "#dceaf6", "#8fbddd", "#c7deef"])
    left(864, 134, "Text features", 21)
    beads(1017, 126, blues, 8, 19)
    left(1108, 134, "Image features", 21)
    for x, word, c in [(1266, "Positive edit", green), (1480, "Reverse edit", orange)]:
        line(x, 126, x + 52, 126, c, 3.7)
        for off in (8, 44):
            dot(x + off, 126, 6.2, c, paper, 1.1)
        left(x + 63, 134, word, 21)
    end()


def fixed():
    start("fixed-gallery-retrieval")
    module(92, 149, 496, 396, "Dual maps with unit gallery norms")
    right(573, 177, "ViT-B/32", 20, it=True)
    for i in [2, 1, 0]:
        rect(105 + 5 * i, 201 - 5 * i, 107, 51, paper, ink, 1.4, 4)
    txt(159, 221, "a photo of", 20, it=True)
    txt(159, 242, "cat", 21, True)
    for x, y, w, an in [
        (125, 281, 40, "cheetah"),
        (158, 291, 40, "panther"),
        (195, 301, 44, "cat"),
    ]:
        photo(x, y, w, an)
    for i, (y, label) in enumerate([(224, "Text"), (294, "Image")]):
        arrow(221, y, 244, y)
        encoder(244, y, label)
        arrow(334, y, 355, y)
        if i == 0:
            strip(355, 214, 78, 20, ["#b4d5eb", "#dceaf6", "#8fbddd", "#c7deef"])
        else:
            beads(362, y, blues, 7.4, 16.7)
        arrow(434, y, 461, y)
        box(461, y - 23, 112, 46, "~T~′ = ~TA~" if not i else "~V~′ = ~VA~^{−T}", 22)
    txt(386, 206, "T", 21, it=True)
    txt(394, 276, "V", 21, it=True)
    split(104, 333, 577, 333)
    txt(205, 359, "Image–text cosine", 21, True)
    txt(446, 359, "Top images for “cat”", 21, True)
    x = 161
    y = 491
    w = 127
    h = 111
    tr = lambda s: (s - 0.08) / 0.29
    for u in (0.1, 0.2, 0.3):
        Y = y - h * tr(u)
        X = x + w * tr(u)
        line(X, y, X, y + 5, ink, 1.3)
        txt(X, y + 22, f"{u:.1f}", 17)
        line(x - 5, Y, x, Y, ink, 1.3)
        right(x - 8, Y + 5, f"{u:.1f}", 17)
    arrow(x, y, x, y - h - 9, ink, 1.6, 8, 8)
    arrow(x, y, x + w + 10, y, ink, 1.6, 8, 8)
    line(x, y, x + w, y - h, blue, 1.4)
    for a, b in zip(data["cosines"], data["minus"]["cosines"]):
        dot(x + w * tr(a), y - h * tr(b), 2.65, blue, "none", 0)
    txt(119, 433, "Edited", 19, rot=-90)
    txt(222, 535, "Original", 19)
    split(309, 375, 309, 532)
    for i, (nm, sc) in enumerate(zip(data["query_labels"], data["query_scores"])):
        yy = 390 + i * 36
        if i == 0:
            rect(321, 372, 251, 36, "#eaf3e4", "none", 0, 4)
        left(329, yy + 7, f"{i + 1}", 20, i == 0)
        photo(370, yy, 31, nm)
        left(397, yy + 6, nm, 20, i == 0)
        right(561, yy + 6, f"{sc:.4f}", 20, i == 0)
    txt(446, 534, "Same order for both edits", 19, True)
    end()


def kernel():
    start("matched-label-geometry")
    module(606, 149, 518, 396, "Matched edits of label similarities")
    right(1109, 177, "~c~ = " + format(data["plus"]["c"], ".5f"), 20)
    label_rows()
    arrow(704, 228, 743, 228)
    box(743, 204, 122, 48, "~G~ = ~LL~^{T}", 23)
    arrow(865, 228, 902, 228)
    rect(902, 193, 205, 70, "#edf3fb", ink, 1.7)
    txt(1004, 221, "~F~_{ii} = 1,   ~F~_{ij} = ~μ~", 22)
    txt(1004, 248, "~μ~ = mean of ~G~_{ij},   ~i~ ≠ ~j~", 19, mw=192)
    txt(664, 283, "Label rows ~L~", 19)
    line(956, 263, 956, 276, ink, 2)
    for xx in (746, 1000):
        route([(956, 276), (xx, 276), (xx, 294)], ink, 1.9, 9, 9)
    for x, sgn, tone in [(746, "+", mint), (1000, "−", peach)]:
        box(x - 108, 294, 216, 39, "~H~_{" + sgn + "} = ~F~ " + sgn + " ~c~(~G~ − ~F~)", 22, tone)
    pair_geometry()
    end()


def pair_rows():
    # Read the same 2 x 2 text similarities that determine the neighboring transfer example.
    n = data["rank_count"]
    a, b = data["labels"][:2], data["labels"][2:]
    rows = []
    for i, l1 in enumerate(a):
        for j, l2 in enumerate(b):
            r = data["original_rank"][i][j]
            val = data["original_link"][i][j]
            rec = dict(first=l1, second=l2, g=val, r=r)
            for mode, sgn in [("plus", 1), ("minus", -1)]:
                m = data[mode]
                rk = m["rank"][i][j]
                assert rk == (r if sgn > 0 else n + 1 - r)
                delta = m["link"][i][j] - data["mu"]
                assert abs(delta - sgn * m["c"] * (val - data["mu"])) < 1e-12
                rec[mode] = (rk, delta)
            rows.append(rec)
    return sorted(rows, key=lambda v: v["r"])


def glyph(x, y, k, col):
    if k == 0:
        dot(x, y, 5.3, col, ink, 1.3)
    if k == 1:
        polygon([(x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)], col, ink, 1.3)
    if k == 2:
        polygon([(x, y - 6.2), (x + 6, y + 4.8), (x - 6, y + 4.8)], col, ink, 1.3)
    if k == 3:
        rect(x - 4.8, y - 4.8, 9.6, 9.6, col, ink, 1.25, 1)


def pair_geometry():
    start("rank-preserving-and-reversing-edits")
    add("<title>Four disjoint pairs, ranked among all 7,140 different label pairs</title>")
    rows = pair_rows()
    yy = [384, 419, 454, 489]
    n = data["rank_count"]
    # Center column is shared, and the two endpoints sort the same pairs independently.
    rect(795, 342, 140, 165, "#f0f5fb", "#96a9ba", 1.2, 8)
    txt(865, 361, "Original ~G~", 19.5, True)
    for i, (row, y) in enumerate(zip(rows, yy)):
        if i:
            line(811, y - 17.5, 919, y - 17.5, "#c7d3dd", 1)
        photo(820, y, 26, row["first"])
        line(833, y, 843, y, ink, 1.75)
        photo(856, y, 26, row["second"])
        txt(899, y + 6, f"{row['g']:.4f}", 18, False)
    for mode, sgn, col, lightcol, x0, x1, cx, bar in [
        ("plus", "+", green, leaf, 795, 732, 702, 646),
        ("minus", "−", orange, "#ffb968", 935, 998, 1028, 1084),
    ]:
        start("rank-paths-" + mode)
        order = sorted(range(4), key=lambda k: rows[k][mode][0])
        pal = (
            ["#3c7b32", "#72a553", "#9ec97c", "#bedea4"]
            if mode == "plus"
            else ["#b55214", "#de7022", "#f49946", "#f7bb77"]
        )
        txt(bar - 2 if mode == "plus" else bar + 2, 361, "~H~_{" + sgn + "} − ~μ~", 17.5, True)
        txt(cx, 361, "Rank", 18, True)
        mid = (x0 + x1) / 2
        side = -1 if mode == "plus" else 1
        arrow(mid - 20 * side, 355, mid + 20 * side, 355, col, 2.2, 10, 10)
        line(bar, 370, bar, 503, "#566368", 1.5)
        for i in [3, 0, 2, 1]:
            row = rows[i]
            y = yy[i]
            Y = yy[order.index(i)]
            if mode == "plus":
                pathd = f"M{x0} {y} H{x1}"
            else:
                # Smooth, separated crossovers. Each ribbon tracks only one pair.
                dx = [24, 44, 44, 24][i]
                pathd = f"M{x0} {y} C{x0 + dx} {y} {x1 - [44, 20, 20, 44][i]} {Y} {x1} {Y}"
            path(pathd, "none", panel, 7.3)
            path(pathd, "none", pal[i], 4.45)
        for i, row in enumerate(rows):
            y = yy[i]
            Y = yy[order.index(i)]
            glyph(x0, y, i, pal[i])
            glyph(x1, Y, i, pal[i])
            rank, delta = row[mode]
            txt(cx, Y + 6, f"{rank:,}", 17.5)
            w = delta * 2380
            rect(min(bar, bar + w), Y - 7, abs(w), 14, lightcol, ink, 1.25)
        end()
    line(619, 512, 1110, 512, "#b4bfc6", 1.1)
    txt(684, 534, "~r~_{+} = ~r~", 21, True, color=green)
    txt(857, 534, "Rank ~r~ among 7,140 pairs", 18, True)
    txt(1040, 534, "~r~_{−} = 7,141 − ~r~", 20, True, color=orange)
    end()


def decompose(mode):
    # The illustrated weights sum to one. Work in coordinates centered at the
    # off-diagonal mean so all four contributions can be compared directly.
    w = np.asarray(data["mixture"], dtype=float)
    e = data[mode]
    sub = np.asarray(e["link"], dtype=float)
    mu = float(data["mu"])
    B = w[:, None] * (sub - mu)
    assert sub.shape == (2, 2) and abs(w.sum() - 1) < 1e-14
    scores = mu + B.sum(axis=0)
    terms = B[:, 0] - B[:, 1]
    margin = terms.sum()
    np.testing.assert_allclose(scores, e["scores"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(scores, w @ sub, atol=1e-13, rtol=0)
    assert abs(margin - (scores[0] - scores[1])) < 1e-13
    sign = 1 if mode == "plus" else -1
    assert abs(margin - sign * e["c"] * (data["orig"][0] - data["orig"][1])) < 1e-13
    return B, scores, terms, margin


def weighted_path(y, mode):
    up = mode == "plus"
    c = green if up else orange
    shade = mint if up else peach
    sign = "+" if up else "−"
    palette = (
        ["#3c7b32", "#72a553", "#9ec97c", "#bedea4"]
        if up
        else ["#b55214", "#de7022", "#f49946", "#f7bb77"]
    )
    terms, scores, parts, gap = decompose(mode)
    winner = int(np.argmax(scores))
    start("weighted-path-" + mode)
    add("<title>From four weighted similarities to the two candidate scores</title>")
    # Each of the two training labels contributes to both test candidates.
    YY = [y - 36, y - 12, y + 12, y + 36]
    centers = [y - 24, y + 24]
    for k, pos in enumerate(centers):
        nm = data["labels"][k]
        photo(1176, pos, 37, nm)
        txt(1224, pos - 4, nm, 18, True)
        box(
            1201, pos + 2, 46, 19, "×" + format(data["mixture"][k], ".1f"), 17, cool, False, 3, 1.15
        )
        line(1248, pos, 1255, pos, ink, 1.6)
        line(1255, pos - 12, 1255, pos + 12, ink, 1.6)
        for j in range(2):
            yy = YY[k * 2 + j]
            arrow(1255, yy, 1269, yy, ink, 1.55, 6.5, 6.5)
    # Thin and thick signs share a common, zero-centered length scale.
    xbase = 1311
    line(xbase, y - 46, xbase, y + 46, "#6d7580", 1.3)
    for i, (v, yy, k) in enumerate(zip(terms.flat, YY, [0, 1, 3, 2])):
        glyph(1276, yy, k, palette[k])
        span = v * 2940
        line(xbase - 27, yy, xbase + 27, yy, "#dae0e6", 1)
        rect(
            min(xbase, xbase + span), yy - 5.5, abs(span), 11, leaf if up else "#ffb063", ink, 1.05
        )
        right(1399, yy + 6, ("+" if v >= 0 else "−") + format(abs(v) * 1000, ".3f"), 17.5)
    # The circle and square meet at panther, the diamond and triangle at ladle.
    centers = [y - 26, y + 26]
    for i in [0, 3, 1, 2]:
        j = i % 2
        yy = YY[i]
        target = centers[j] + (-5 if i < 2 else 5)
        k = [0, 1, 3, 2][i]
        d = f"M1404 {yy} C1423 {yy} 1429 {target} 1447 {target}"
        path(d, "none", panel, 6.3)
        path(d, "none", palette[k], 3.4)
        arrow(1442, target, 1452, target, ink, 1.5, 7, 7)
    for j, pos in enumerate(centers):
        dot(1462, pos, 11.5, paper, ink, 1.6)
        line(1455, pos, 1469, pos, ink, 1.85)
        line(1462, pos - 7, 1462, pos + 7, ink, 1.85)
        arrow(1474, pos, 1494, pos, ink, 1.7, 7, 7)
        arrow(
            1462,
            y + (-7 if j == 0 else 8),
            1462,
            y + (-15 if j == 0 else 15),
            "#315d83",
            1.5,
            5.5,
            6.8,
        )
        if winner == j:
            rect(1494, pos - 20, 83, 40, shade, "none", 0, 4)
        txt(1535, pos - 3, data["labels"][2 + j], 18.5, j == winner)
        txt(1535, pos + 16, format(scores[j], ".5f"), 18.5, j == winner)
        route([(1578, pos), (1595, pos), (1595, y + (-12 if j == 0 else 12))], ink, 1.7, 7, 7)
    txt(1462, y + 4, "μ", 18, True, it=True, color="#315d83")
    dot(1595, y, 12.5, cool, ink, 1.6)
    line(1588, y, 1602, y, ink, 2)
    arrow(1608, y, 1624, y, c, 2.3, 8, 8)
    photo(1656, y - 14, 58, data["labels"][2 + winner])
    box(1615, y + 18, 82, 25, data["labels"][2 + winner], 19.5, shade, True, 4, 1.35)
    # One row for the signed contribution of each training item to the margin.
    baseline = y + 64
    rect(1157, baseline - 15, 535, 28, "#eff6e8" if up else "#fff1e4", "none", 0, 4)
    txt(1196, baseline + 6, "~m~_{" + sign + "} =", 21, True, color=c)
    txt(
        1297,
        baseline + 6,
        ("+" if parts[0] > 0 else "−") + format(abs(parts[0]), ".5f") + " (~cat~)",
        19,
    )
    txt(1375, baseline + 6, "+" if parts[1] > 0 else "−", 21, True)
    txt(1464, baseline + 6, format(abs(parts[1]), ".5f") + " (~spoon~)", 19)
    txt(1552, baseline + 6, "=", 21)
    txt(1624, baseline + 6, sign + format(abs(gap), ".5f"), 22, True, color=c)
    end()


def transfer():
    start("disjoint-transfer-example")
    module(1142, 149, 563, 396, "Disjoint transfer example")
    right(1690, 176, "~m~ = ~s~_{panther} − ~s~_{ladle}", 22)
    rect(1157, 187, 140, 46, cool, ink, 1.65)
    txt(1227, 206, "~w~ = (0.8, 0.2)", 19.5)
    txt(1227, 226, "~μ~ = " + format(data["mu"], ".5f"), 18)
    arrow(1297, 211, 1320, 211)
    box(1320, 187, 197, 46, "~b~_{ij} = ~w~_{i} [(~H~_{±})_{ij} − ~μ~]", 21, op)
    arrow(1517, 211, 1540, 211)
    box(1540, 187, 152, 46, "~s~_{j} = ~μ~ + Σ_{i} ~b~_{ij}", 21, op)
    txt(1204, 255, "Train ~I~", 20, True)
    txt(1338, 255, "10^{3} ~b~_{ij}", 20, True)
    txt(1534, 255, "Scores ~s~_{j}", 20, True)
    txt(1656, 255, "Winner", 20, True)
    split(1156, 399, 1692, 399)
    weighted_path(315, "plus")
    weighted_path(458, "minus")
    end()
    start("construction-links")
    route([(418, 214), (418, 189), (597, 189), (597, 228), (619, 228)], ink, 1.9, 9, 9)
    for yy, s, c in [(318, "+", green), (453, "−", orange)]:
        rect(1119, yy - 28, 30, 43, panel, "none", 0)
        txt(1133, yy - 6, "~H~_{" + s + "}", 19, True, color=c)
        arrow(1115, yy + 6, 1151, yy + 6, c, 2.2, 9, 10)
    end()


def lock(x, y, sc=1):
    start(tf=f"translate({x} {y}) scale({sc})")
    path("M-7 -3 V-7 A7 7 0 0 1 7 -7 V-3", "none", ink, 2.7)
    rect(-10, -4, 20, 16, "#f9d578", ink, 1.7, 2.2)
    dot(0, 2, 2.3, ink, "none", 0)
    line(0, 2, 0, 7, ink, 2)
    end()


def interval(x, y, d, col, sz=5):
    line(x - d, y, x + d, y, ink, 1.8)
    for xx in [x - d, x + d]:
        line(xx, y - 5, xx, y + 5, ink, 1.65)
    dot(x, y, sz, col, ink, 1.2)


def headerB():
    start("eeg-legend")
    left(93, 601, "(b) Visual EEG transfer and decision guarantees", 27, True)
    lock(710, 592, 0.95)
    left(734, 599, "Fixed weights", 21)
    dot(918, 590, 8, "#a9c9e9", ink, 1.65)
    left(938, 598, "Training label", 21)
    dot(1119, 590, 8, "#ffe39b", ink, 1.65)
    left(1139, 598, "Candidate", 21)
    line(1280, 591, 1328, 591, ink, 2.6)
    left(1340, 598, "Matched", 21)
    line(1473, 591, 1521, 591, gray, 2, "6 4")
    left(1533, 598, "Swapped", 21)
    end()


def scalp(x, y):
    start("posterior-channels", tf=f"translate({x} {y})")
    path(
        "M-13 -50 L0 -66 L13 -50 M-53 -11 C-67 -21 -65 19 -53 15 M53 -11 C67 -21 65 19 53 15",
        "#fcfaf6",
        ink,
        2,
    )
    dot(0, 0, 55, "#f7f9fb", ink, 1.95)
    path("M-51 17 Q0 5 51 17 C38 64 -38 64 -51 17Z", "#dbeafa", "none", 0)
    for y0, n, span in [(-43, 3, 16), (-31, 5, 32), (-17, 7, 43), (-2, 7, 48), (11, 7, 46)]:
        for i, xx in enumerate(np.linspace(-span, span, n)):
            yy = y0 + np.sign(-y0) * 4 * (xx / span) ** 2
            dot(xx, yy, 2.25, "#a8afb7", "#6d7884", 0.6)
    for y0, n, span in [(23, 9, 42), (34, 5, 33), (45, 3, 15)]:
        for xx in np.linspace(-span, span, n):
            yy = y0 - 3 * (xx / span) ** 2
            col = "#3a86b8" if abs(xx) > 0.01 else {23: green, 34: orange, 45: blue}[y0]
            dot(xx, yy, 3.8 if abs(xx) > 0.01 else 4.6, col, ink, 1.2)
    end()


def eeg():
    start("fixed-eeg-readout")
    module(92, 614, 427, 391, "Fixed EEG readout")
    right(505, 642, "Cat trials (T)", 20, it=True)
    scalp(173, 720)
    arrow(239, 720, 258, 720)
    x = 304
    w = 195
    for i in range(8):
        if i % 2 == 0:
            rect(x + i * w / 8, 665, w / 8, 109, "#eaf1f8", "none", 0)
    for i in range(9):
        line(x + i * w / 8, 665, x + i * w / 8, 774, "#a8b1b8", 1.1, "3 3")
    for j, (arr, col, lab) in enumerate(
        zip(data["signals"], (green, orange, blue), ("Pz", "POz", "Oz"))
    ):
        y = 681 + j * 38
        right(299, y + 6, lab, 18, it=True)
        line(x, y, x + w, y, "#b2bdc8", 0.9)
        # Same time scale, peak-normalized traces for the three named channels.
        pts(
            [(x + i * w / 319, y - v / max(map(abs, arr)) * 17) for i, v in enumerate(arr)],
            "none",
            col,
            1.65,
        )
    txt(175, 801, "17 electrodes", 20)
    txt(401, 801, "8 bins, 80–400 ms", 20)
    link(304, 780, 499, 780, ink, 1.4)
    split(106, 815, 506, 815)
    rect(108, 846, 115, 60, cool)
    txt(165, 870, "Item means", 19, True)
    txt(165, 895, "17 × 8", 21)
    arrow(223, 876, 249, 876)
    rect(249, 846, 83, 60, violet)
    txt(290, 870, "Ridge", 20, True)
    txt(290, 894, "~λ~ = 1", 20)
    arrow(332, 876, 355, 876)
    vals = np.array(data["weights"])
    vmax = max(abs(vals))
    for j, v in enumerate(vals):
        x = 358 + 144 * j / len(vals)
        line(x, 875, x, 875 - v / vmax * 42, blue if v > 0 else orange, 1.52)
    line(355, 875, 503, 875, ink, 1.45)
    txt(428, 922, "Weights ~w~", 20)
    route([(391, 808), (391, 829), (166, 829), (166, 846)], ink, 1.75, 9, 9)
    arrow(403, 925, 403, 944, ink, 1.9, 9, 9)
    box(262, 944, 188, 41, "~s~ = ~wK~_{I,J}", 23, op)
    lock(132, 965, 1.0)
    txt(195, 971, "Fixed ~w~", 21)
    arrow(234, 964, 262, 964)
    end()


def pair_match(x, y):
    for j in [-1, 1]:
        line(x, y + 23 * j, x + 57, y - 23 * j, gray, 1.95, "5 4")
    for k in range(2):
        yy = y - 23 + k * 46
        line(x, yy, x + 57, yy, ink, 2.7)
        dot(x, yy, 8.2, turquoise, ink, 1.7)
        dot(x + 57, yy, 8.2, "#ffe39b", ink, 1.7)
        right(x - 15, yy + 6, "~x~_{" + str(k + 1) + "}", 19)
        left(x + 71, yy + 6, "~y~_{" + str(k + 1) + "}", 19)


def phrasings():
    start("alternative-phrasings")
    module(550, 614, 1155, 190, "Transfer to alternative phrasings")
    # The two phrasings are evaluated separately and their pair accuracies averaged.
    box(565, 661, 198, 37, "~cat~", 21, paper, False, 4)
    box(565, 716, 198, 37, "~a picture showing cat~", 20, paper, False, 4)
    for yy in [679.5, 734.5]:
        line(763, yy, 780, yy, ink, 1.85)
    line(780, 679.5, 780, 734.5, ink, 1.85)
    arrow(780, 707, 803, 707)
    rect(803, 666, 82, 82, op, ink, 1.75)
    txt(844, 697, "CLIP", 20, True)
    txt(844, 725, "~K~_{±}", 23)
    arrow(885, 707, 910, 707)
    pair_match(947, 707)
    txt(665, 783, "Two phrasings", 20)
    txt(844, 783, "Label kernel", 19)
    txt(977, 783, "Pair matching", 19)
    arrow(1041, 707, 1071, 707)
    split(1060, 630, 1060, 690)
    split(1060, 724, 1060, 791)
    decision_tree()
    end()


def decision_tree():
    # Matched and swapped assignments share scores for one person, phrase, edit and test pair.
    start("paired-assignment-circuit")
    txt(1155, 642, "Pair margin", 21, True)
    line(1071, 707, 1078, 707, ink, 1.9)
    dot(1078, 707, 3.7, ink, "none", 0)
    for upper in [True, False]:
        y = 677 if upper else 737
        tone, edge, style = (cool, ink, "") if upper else ("#f2f2f6", "#576371", "4 3")
        vals = ["11", "22"] if upper else ["12", "21"]
        line(1078, 707, 1078, y + (-14 if upper else 14), edge, 1.65, style)
        for k, ij in enumerate(vals):
            yy = y + (-14 if k == 0 else 14)
            arrow(1078, yy, 1093, yy, edge, 1.6, 6, 7, style)
            rect(1093, yy - 12, 44, 24, tone, edge, 1.5, 4, style)
            txt(1115, yy + 3.5, "~s~_{" + ij + "}", 20)
            arrow(1137, yy, 1159, y + (-5 if k == 0 else 5), edge, 1.65, 6.5, 6.5, style)
        dot(1172, y, 14, tone, ink, 1.65)
        line(1164, y, 1180, y, ink, 1.8)
        line(1172, y - 8, 1172, y + 8, ink, 1.8)
        route([(1186, y), (1210, y), (1210, 707 + (-14 if upper else 14))], edge, 1.7, 7, 7, style)
    dot(1210, 707, 14, paper, ink, 1.9)
    line(1202, 707, 1218, 707, ink, 2)
    arrow(1224, 707, 1248, 707, ink, 2, 8, 8)
    txt(1237, 696, "~d~", 19)
    txt(1156, 785, "Matched − swapped", 18)
    end()
    start("credit-for-one-pair")
    txt(1295, 642, "Pair credit", 21, True)
    rect(1248, 655, 96, 104, "#edf4fb", "#8496a6", 1.25, 8)
    arrow(1270, 742, 1270, 663, ink, 1.5, 7, 7)
    arrow(1267, 742, 1337, 742, ink, 1.5, 7, 7)
    line(1302, 677, 1302, 742, "#7f8fa0", 1.2, "3 3")
    line(1270, 709, 1302, 709, "#7f8fa0", 1.2, "3 3")
    line(1272, 742, 1302, 742, blue, 3.4)
    line(1302, 677, 1332, 677, blue, 3.4)
    for y in [677, 742]:
        dot(1302, y, 4.25, paper, blue, 2)
    dot(1302, 709.5, 4.6, blue, ink, 1.2)
    for y, t in [(677, "1"), (710, "½"), (742, "0")]:
        txt(1259, y + 5, t, 17.5)
    txt(1331, 734, "~d~", 18)
    txt(1296, 785, "Tie = ½", 20)
    end()
    aggregation()


def aggregation():
    start("within-person-edit-contrast")
    txt(1451, 642, "Per participant", 21, True)
    line(1344, 707, 1358, 707, ink, 1.9)
    for j, (y, tone, edge, tag) in enumerate([(677, mint, green, "+"), (737, peach, orange, "−")]):
        line(1358, 707, 1358, y + (-14 if j == 0 else 14), edge, 1.9)
        for i in [0, 1]:
            yy = y - 14 + 28 * i
            arrow(1358, yy, 1374, yy, edge, 1.85, 7, 7)
            rect(1374, yy - 12, 49, 24, tone, ink, 1.35, 4)
            txt(1398.5, yy + 3, "~a~_{" + tag + "," + str(i + 1) + "}", 20.5)
            arrow(1423, yy, 1442, yy, edge, 1.85, 7, 7)
        polygon([(1442, y - 25), (1498, y - 15), (1498, y + 15), (1442, y + 25)], tone, ink, 1.6)
        txt(1469, y + 6, "Mean", 18, True, mw=47)
        route([(1498, y), (1531, y), (1531, 707 + (-14 if j == 0 else 14))], edge, 2.2, 7, 7)
    dot(1358, 707, 3.7, ink, "none", 0)
    dot(1531, 707, 14, paper, ink, 1.9)
    line(1524, 707, 1538, 707, ink, 2.1)
    txt(1448, 785, "Two phrasings per edit", 18.3)
    end()
    start("cohort-average-gaps")
    txt(1633, 642, "Mean Δ (pp)", 20, True)
    line(1545, 707, 1561, 707, ink, 1.95)
    line(1561, 663, 1561, 757, ink, 1.95)
    dot(1561, 707, 3.6, ink, "none", 0)
    for i, row in enumerate(data["cohort"]):
        x = 1637
        y = [663, 707, 757][i]
        arrow(1561, y, 1578, y, ink, 1.9, 7.5, 7.5)
        rect(1578, y - 11, 116, 23, "#e5eff9", ink, 1.35, 4)
        txt(1595, y + 6, row["key"], 18.5, True)
        line(1612, y - 11, 1612, y + 12, ink, 1.2)
        txt(1653, y + 6, f"+{row['gap']:.2f}", 19, True, color="#1e3c57")
        txt(x, y + 27, ["THINGS-EEG2", "Alljoined", "ORHA"][i], 16.5, mw=116)
    end()


def results(x, y, key, fill, txthead):
    rect(x, y, 198, 30, "#e8eff7", "none", 0)
    txt(x + 99, y + 22, txthead, 19, True)
    for i, row in enumerate(data["cohort"]):
        ty = y + 52 + i * 35
        v = row[key]
        txt(x + 10, ty + 6, row["key"], 19, True)
        rect(x + 29, ty - 8, 102, 16, "#f4f5f5", "#85919d", 1.1)
        rect(x + 29, ty - 8, 1.02 * v, 16, fill, ink, 1.25)
        right(x + 193, ty + 6, f"{v:.2f}", 19, True)


def probes():
    start("fixed-mixture-audit")
    module(550, 820, 568, 185, "Preserving 320 mixture scores")
    txt(645, 877, "5 × 64 probes", 20, True)
    for j in range(5):
        y = 891 + j * 16.2
        cols = [blue2, leaf, "#e7b84f", "#b8acd7", "#df917a"]
        line(577, y, 711, y, "#a6adb7", 1.3)
        for k in list(range(4)) + [7, 8]:
            dot(577 + 16.5 * k, y, 5.3, cols[j], ink, 1.05)
        for k in [4.5, 5, 5.5]:
            dot(577 + k * 16.5, y, 1.6, ink, "none", 0)
    arrow(717, 924, 744, 924)
    rect(744, 883, 121, 81, cool, ink, 1.6)
    txt(804, 912, "𝒫 (Δ) = 0", 21)
    txt(804, 945, "ℒ (Δ) ≠ 0", 21)
    arrow(865, 924, 901, 924)
    txt(718, 990, "Reference margins scaled by 0.02", 19)
    results(903, 856, "changed", "#f3b77f", "Top-1 changed (%)")
    end()


def certificate():
    start("bounded-error-certificate")
    module(1135, 820, 570, 185, "Certifying the original winner")
    txt(1215, 878, "Cross-fold pairs", 19, True)
    x = 1183
    X = 1247
    for i in range(4):
        for j in range(3):
            line(x, 895 + i * 23, X, 895 + 34.5 * j, ["#507eb3", "#9ba7ad", "#94b69c"][j], 1.35)
    for i in range(4):
        dot(x, 895 + i * 23, 6.7, "#a9c9e9")
    for j in range(3):
        dot(X, 895 + j * 34.5, 6.7, "#ffe39b")
    right(x - 16, 937, "I", 22, it=True)
    left(X + 16, 937, "J", 22, it=True)
    arrow(1287, 929, 1315, 929)
    box(1321, 856, 142, 33, "~ε~ = 10^{−5}", 21, cool)
    interval(1413, 912, 21, leaf, 5.5)
    interval(1343, 942, 21, "#ffb969", 5.5)
    line(1378, 897, 1378, 956, gray, 1.3, "4 4")
    path("M1444 912 L1451 919 L1465 901", "none", green, 3.8)
    arrow(1469, 929, 1488, 929)
    txt(1392, 986, "~wC~ ± |~w~|~R~", 21)
    txt(1215, 989, "16 edits", 19)
    right(1371, 917, "Top", 18, it=True)
    left(1388, 949, "Rival", 18, it=True)
    results(1489, 856, "certified", "#8dcec5", "Certified (%)")
    end()


def draw():
    headerA()
    fixed()
    kernel()
    transfer()
    headerB()
    eeg()
    phrasings()
    probes()
    certificate()
    start("readout-links")
    route([(450, 964), (534, 964), (534, 812), (976, 812), (976, 788)], ink, 1.95)
    arrow(534, 924, 569, 924)
    dot(534, 924, 4, ink, "none", 0)
    end()


if __name__ == "__main__":
    main()
