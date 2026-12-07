#!/usr/bin/env python3
"""Generator deck presentasi UAS kelas PharmaGNN (15 menit, 17 slide, 4 pembicara).

Semua angka hasil diambil langsung saat runtime dari `presentation/uas/numbers_map.py`
dan struktur demo dari `presentation/uas/demo_data.json` (tanpa hardcode angka hasil).
Speaker notes di setiap slide PPTX dan `NASKAH_PRESENTASI.md` dihasilkan dari satu
sumber kebenaran yang sama.

Jalankan dengan system python3 (python-pptx 1.0.2):
    python3 presentation/uas_kelas/build_kelas_deck.py
"""
import hashlib
import math
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "presentation" / "uas"))
import numbers_map  # noqa: E402

N = numbers_map.build()
DEMO = numbers_map.load("presentation/uas/demo_data.json")

OUT = HERE / "PharmaGNN_UAS_Presentasi.pptx"
SCRIPT = HERE / "NASKAH_PRESENTASI.md"
POSTER = ROOT / "presentation" / "uts" / "demo_poster.png"

# Palet utama mengikuti gaya presentation/uts/build_uts_deck.py (cream + rust)
# dengan kontras tinggi untuk proyektor kelas.
CANVAS = RGBColor(0xFB, 0xF8, 0xF2)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xF3, 0xEC, 0xE1)
TINT_SOFT = RGBColor(0xF7, 0xF2, 0xEA)
INK = RGBColor(0x1F, 0x1B, 0x16)
MUTED = RGBColor(0x5B, 0x52, 0x49)
LINE = RGBColor(0xE0, 0xD7, 0xC8)
RUST = RGBColor(0xB4, 0x47, 0x2A)
RUST_LIGHT = RGBColor(0xFA, 0xEB, 0xE6)
GREEN = RGBColor(0x2F, 0x6B, 0x4F)
GREEN_LIGHT = RGBColor(0xEA, 0xF3, 0xEE)
STONE = RGBColor(0x9C, 0x91, 0x84)

# Tiga warna split + abu-abu 'dibuang' — konsisten di seluruh slide split & legend.
TRAIN = RGBColor(0x28, 0x5E, 0x82)
TRAIN_LIGHT = RGBColor(0xEB, 0xF3, 0xF8)
VAL = RGBColor(0xC6, 0x88, 0x1E)
VAL_LIGHT = RGBColor(0xFB, 0xF3, 0xE2)
TEST = RGBColor(0xB4, 0x47, 0x2A)
DROP = RGBColor(0xD8, 0xD3, 0xCB)
DROP_MARK = RGBColor(0x78, 0x71, 0x68)

HEAD = "Georgia"
BODY = "Calibri"
MONO = "Courier New"

W, H = Inches(13.333), Inches(7.5)
MX = Inches(0.65)
CW = W - MX * 2  # 12.033 in

DRUG_LETTERS = "ABCDEFGHIJ"
TEAM = [
    ("Amanda Aliyah", "00000135964"),
    ("Aisha Reissani Sopyan", "00000136172"),
    ("Kenny Valent Winalda Sembiring", "00000136177"),
    ("Vaurolla Az Zahra", "00000139045"),
]

# Shortcut akses angka dari N (semua live dari JSON repo)
SRC = N["src"]
EDA = N["eda"]
SPL = N["splits"]
COLD, SCAF, RAND = SPL["cold_start"], SPL["scaffold"], SPL["random"]
XGB = N["xgb"]
WELCH = N["welch"]
WELCH_CRIT = N["welch_crit"]
DEGREE_ONLY = N["shortcut"]["degree_only_auroc"]["original_table"]
ENS = N["ensemble"]["cold_start"]
CAL = N["calibration"]
EXT = N["external"]
MC_COLD = N["multiclass"]["cold_start"]
MC_RAND = N["multiclass"]["random"]
MM = N["multimodal"]
MM_ABL = MM["ablation"]
ONNX_MS = N["onnx"]["cold_start"]
N_PAIRS_ALL = EDA["drugs"] * (EDA["drugs"] - 1) // 2

# Estimasi kecepatan bicara kelas bahasa Indonesia (kata/menit, memperhitungkan
# pengucapan angka desimal & ribuan) + jeda tunjuk diagram dan pergantian pembicara
WPM = 110
SLIDE_PAUSE_SEC = 6
HANDOFF_PAUSE_SEC = 8

TOTAL_SLIDES = 17
SLIDE_META = {}


# ----------------------------------------------------------------- formatting
def fnum(val, digits=4):
    """Format desimal bergaya Indonesia (koma)."""
    return f"{val:.{digits}f}".replace(".", ",")


def fint(val):
    """Format ribuan bergaya Indonesia (titik)."""
    return f"{int(round(val)):,}".replace(",", ".")


# ----------------------------------------------------------------- primitives
def text(slide, x, y, w, h, runs, size=18, color=INK, font=BODY, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.12):
    """Tambah text box. `runs` bisa str atau list paragraf (str atau (str, dict))."""
    box = slide.shapes.add_textbox(int(x), int(y), int(w), int(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs.split("\n") if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        content, opts = (para, {}) if isinstance(para, str) else para
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", align)
        p.line_spacing = opts.get("spacing", spacing)
        p.space_after = Pt(opts.get("after", 4))
        r = p.add_run()
        r.text = content
        f = r.font
        f.name = opts.get("font", font)
        f.size = Pt(opts.get("size", size))
        f.bold = opts.get("bold", bold)
        f.color.rgb = opts.get("color", color)
    return box


def rect(slide, x, y, w, h, fill=CARD, line=LINE, shape=MSO_SHAPE.RECTANGLE,
         line_w=0.75, radius=None):
    """Tambah bentuk persegi / rounded / oval tanpa bayangan."""
    s = slide.shapes.add_shape(shape, int(x), int(y), int(w), int(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    if radius is not None and len(s.adjustments) > 0:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    return s


def card(slide, x, y, w, h, label, value, caption, accent=RUST, value_size=36):
    """Kartu angka gaya presentation/uts/build_uts_deck.py dengan garis aksen kiri."""
    rect(slide, x, y, w, h, fill=CARD, line=LINE, line_w=0.9)
    rect(slide, x, y, Inches(0.08), h, fill=accent, line=None)
    text(slide, x + Inches(0.28), y + Inches(0.20), w - Inches(0.45), Inches(0.32),
         label.upper(), size=12, color=MUTED, bold=True)
    text(slide, x + Inches(0.28), y + Inches(0.55), w - Inches(0.45), Inches(0.85),
         value, size=value_size, font=HEAD, color=accent)
    text(slide, x + Inches(0.28), y + Inches(1.42), w - Inches(0.45), h - Inches(1.55),
         caption, size=18, color=INK, spacing=1.15)


def pill(slide, x, y, w, h, label, fill, color=CARD, size=15, bold=True,
         line=None, line_w=1.2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.14):
    """Kotak berlabel tengah."""
    s = rect(slide, x, y, w, h, fill=fill, line=line, shape=shape,
             line_w=line_w, radius=radius if shape == MSO_SHAPE.ROUNDED_RECTANGLE else None)
    text(slide, x + Inches(0.06), y + Inches(0.02), w - Inches(0.12), h - Inches(0.04),
         label, size=size, color=color, bold=bold,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.08)
    return s


def line(slide, x1, y1, x2, y2, color=INK, width=2.0):
    """Garis lurus antar dua titik."""
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, int(x1), int(y1), int(x2), int(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    c.shadow.inherit = False
    return c


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=2.2):
    """Panah lurus dari (x1, y1) ke (x2, y2)."""
    c = line(slide, x1, y1, x2, y2, color=color, width=width)
    ln = c.line._get_or_add_ln()
    end = ln.makeelement(
        "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
        {"type": "triangle", "w": "med", "len": "med"},
    )
    ln.append(end)
    return c


def double_arrow(slide, x1, y1, x2, y2, color=RUST, width=2.2):
    """Panah dua arah."""
    c = arrow(slide, x1, y1, x2, y2, color=color, width=width)
    ln = c.line._get_or_add_ln()
    head = ln.makeelement(
        "{http://schemas.openxmlformats.org/drawingml/2006/main}headEnd",
        {"type": "triangle", "w": "med", "len": "med"},
    )
    ln.append(head)
    return c


def new_slide(prs, idx, speaker, eyebrow, title, source=None):
    """Buat slide konten dengan header, lencana pembicara, dan footer sumber."""
    SLIDE_META[idx] = (title, speaker)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=CANVAS, line=None)
    # Eyebrow kiri atas + lencana pembicara kanan atas
    text(s, MX, Inches(0.34), Inches(9.4), Inches(0.28), eyebrow.upper(),
         size=12, color=RUST, bold=True)
    pill(s, W - MX - Inches(2.15), Inches(0.28), Inches(2.15), Inches(0.36),
         f"Pembicara · {speaker}", fill=TINT, color=INK, size=12, bold=True,
         line=LINE, line_w=0.75, radius=0.4)
    # Judul utama >= 32 pt
    text(s, MX, Inches(0.66), CW, Inches(0.76), title, size=32, font=HEAD,
         color=INK, spacing=1.06)
    rect(s, MX, Inches(1.44), CW, Inches(0.015), fill=LINE, line=None)
    # Footer bawah dengan path sumber dari N["src"]
    foot = "PharmaGNN · UAS IF542"
    if source:
        foot += f"   |   Sumber: {source}"
    long_foot = len(foot) > 125
    text(s, MX, Inches(6.95) if long_foot else Inches(7.04), Inches(10.85),
         Inches(0.42) if long_foot else Inches(0.26), foot,
         size=9.5 if long_foot else 10.5, color=MUTED, spacing=1.04)
    text(s, W - MX - Inches(1.0), Inches(7.04), Inches(1.0), Inches(0.26),
         f"{idx} / {TOTAL_SLIDES}", size=10.5, color=MUTED, bold=True,
         align=PP_ALIGN.RIGHT)
    return s


# ----------------------------------------------------------------- diagram helpers
def draw_aspirin_graph(slide, x, y, w, h, mol_data, atom_dia_in=0.38):
    """Gambar graf 2D Aspirin asli dari koordinat RDKit di demo_data.json."""
    atoms = mol_data["atoms"]
    bonds = mol_data["bonds"]
    xs = [a["x"] for a in atoms]
    ys = [a["y"] for a in atoms]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad = Inches(atom_dia_in * 0.85)
    usable_w = max(w - pad * 2, Inches(0.5))
    usable_h = max(h - pad * 2, Inches(0.5))
    span_x = max(max_x - min_x, 1e-3)
    span_y = max(max_y - min_y, 1e-3)
    scale = min(usable_w / span_x, usable_h / span_y)
    ox = x + (w - span_x * scale) / 2
    oy = y + (h - span_y * scale) / 2

    pts = []
    for a in atoms:
        px = ox + (a["x"] - min_x) * scale
        py = oy + (max_y - a["y"]) * scale  # balik sumbu Y untuk layar
        pts.append((px, py, a["el"]))

    # Gambar ikatan terlebih dahulu (DOUBLE = dua garis sejajar)
    offset = Inches(0.045)
    for i, j, btype in bonds:
        x1, y1, _ = pts[i]
        x2, y2, _ = pts[j]
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / dist * offset, dx / dist * offset
        if btype == "DOUBLE":
            line(slide, x1 + nx, y1 + ny, x2 + nx, y2 + ny, color=MUTED, width=2.0)
            line(slide, x1 - nx, y1 - ny, x2 - nx, y2 - ny, color=MUTED, width=2.0)
        elif btype == "AROMATIC":
            line(slide, x1, y1, x2, y2, color=TRAIN, width=2.4)
        else:
            line(slide, x1, y1, x2, y2, color=MUTED, width=2.0)

    # Gambar titik atom di atas garis
    d = Inches(atom_dia_in)
    for px, py, el in pts:
        fill = RUST if el == "O" else TRAIN
        pill(slide, px - d / 2, py - d / 2, d, d, el, fill=fill, color=CARD,
             size=13, bold=True, shape=MSO_SHAPE.OVAL, line=CARD, line_w=1.2)


def draw_ring_skeleton(slide, cx, cy, r, kind, color):
    """Gambar 4 variasi kerangka cincin molekul (Bemis-Murcko) yang jelas berbeda."""
    def poly(center_x, center_y, radius, sides, start_deg=30):
        verts = [
            (center_x + radius * math.cos(math.radians(start_deg + 360 / sides * k)),
             center_y + radius * math.sin(math.radians(start_deg + 360 / sides * k)))
            for k in range(sides + 1)
        ]
        for (x1, y1), (x2, y2) in zip(verts, verts[1:]):
            line(slide, x1, y1, x2, y2, color=color, width=2.6)

    if kind == 0:
        # Cincin benzena tunggal + lingkaran aromatik dalam
        poly(cx, cy, r, 6, start_deg=30)
        d = r * 0.95
        rect(slide, cx - d / 2, cy - d / 2, d, d, fill=None, line=color,
             shape=MSO_SHAPE.OVAL, line_w=1.5)
    elif kind == 1:
        # Dua cincin heksagon menyatu (naftalena)
        dx = r * math.cos(math.radians(30))
        poly(cx - dx * 0.96, cy, r * 0.88, 6, start_deg=30)
        poly(cx + dx * 0.96, cy, r * 0.88, 6, start_deg=30)
    elif kind == 2:
        # Heksagon + pentagon menyatu (indol)
        poly(cx - r * 0.58, cy, r * 0.84, 6, start_deg=30)
        poly(cx + r * 0.78, cy, r * 0.72, 5, start_deg=-18)
    else:
        # Dua cincin terhubung jembatan (bifenil)
        poly(cx - r * 1.12, cy, r * 0.76, 6, start_deg=0)
        poly(cx + r * 1.12, cy, r * 0.76, 6, start_deg=0)
        line(slide, cx - r * 0.36, cy, cx + r * 0.36, cy, color=color, width=2.8)


def draw_split_legend(slide, x, y, items, cols=2, col_w=Inches(2.95), row_h=Inches(0.38)):
    """Legend warna split konsisten (12.5 pt, kotak warna + teks)."""
    for idx, (lab, col, mark) in enumerate(items):
        r, c = divmod(idx, cols)
        lx = x + col_w * c
        ly = y + row_h * r
        rect(slide, lx, ly + Inches(0.05), Inches(0.26), Inches(0.26), fill=col, line=None)
        if mark:
            text(slide, lx, ly + Inches(0.04), Inches(0.26), Inches(0.26), mark,
                 size=12, color=DROP_MARK, bold=True, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
        text(slide, lx + Inches(0.36), ly, col_w - Inches(0.42), Inches(0.34),
             lab, size=13, color=INK, bold=(col == TEST), anchor=MSO_ANCHOR.MIDDLE)


LEGEND_3 = [
    ("Latih (train)", TRAIN, None),
    ("Validasi (val)", VAL, None),
    ("Uji (test)", TEST, None),
]
LEGEND_4 = LEGEND_3 + [("Dibuang (nyebrang)", DROP, "×")]


def random_pair_color(i, j):
    """Hash simetris per pasangan (~80:10:10 train/val/test) meniru src/dataset.py."""
    a, b = min(i, j), max(i, j)
    key = f"s39|{DRUG_LETTERS[a]}|{DRUG_LETTERS[b]}"
    bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 10
    if bucket == 9:
        return TEST
    if bucket == 8:
        return VAL
    return TRAIN


COLD_GROUP = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2]  # A-F latih, G-H val, I-J uji


def cold_pair_color(i, j):
    """Sesuai src/dataset.py: pasangan valid hanya jika KEDUA obat di grup sama."""
    gi, gj = COLD_GROUP[i], COLD_GROUP[j]
    if gi != gj:
        return DROP
    return (TRAIN, VAL, TEST)[gi]


def draw_pair_grid(slide, x, y, cell, color_of, group_spans=None,
                   highlight_row=None, family_cuts=None):
    """Grid simetris 10x10 obat x obat (diagonal = obat dengan dirinya sendiri)."""
    n = len(DRUG_LETTERS)
    hdr_offset = Inches(0.30) if group_spans else 0
    gx = x + hdr_offset
    gy = y + hdr_offset

    # Pita kelompok pada sumbu atas & kiri (untuk cold-start / scaffold)
    if group_spans:
        for start, end, lab, col in group_spans:
            span = cell * (end - start)
            # Pita atas
            pill(slide, gx + cell * (start + 1) + Inches(0.02), y,
                 span - Inches(0.04), Inches(0.26), lab, fill=col, color=CARD,
                 size=12, bold=True, shape=MSO_SHAPE.RECTANGLE)
            # Pita kiri (label singkat)
            short_lab = lab.split()[0]
            pill(slide, x, gy + cell * (start + 1) + Inches(0.02),
                 Inches(0.26), span - Inches(0.04), "", fill=col, color=CARD,
                 size=12, shape=MSO_SHAPE.RECTANGLE)
            _ = short_lab

    # Label huruf obat A..J di baris & kolom
    for k, ch in enumerate(DRUG_LETTERS):
        is_hl = (highlight_row is not None and k == highlight_row)
        txt_col = RUST if is_hl else MUTED
        text(slide, gx + cell * (k + 1), gy, cell, cell, ch, size=12.5,
             bold=True, color=txt_col, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(slide, gx, gy + cell * (k + 1), cell, cell, ch, size=12.5,
             bold=True, color=txt_col, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Sel 10x10
    for i in range(n):
        for j in range(n):
            cx = gx + cell * (j + 1)
            cy = gy + cell * (i + 1)
            if i == j:
                rect(slide, cx, cy, cell, cell, fill=TINT_SOFT, line=CANVAS, line_w=1.0)
                text(slide, cx, cy, cell, cell, "–", size=12, color=STONE,
                     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            else:
                col = color_of(i, j)
                rect(slide, cx, cy, cell, cell, fill=col, line=CANVAS, line_w=1.0)
                if col == DROP:
                    text(slide, cx, cy, cell, cell, "×", size=12, color=DROP_MARK,
                         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Garis pemisah antar-keluarga kerangka (untuk slide scaffold)
    if family_cuts:
        grid_left = gx + cell
        grid_top = gy + cell
        grid_len = cell * n
        for cut in family_cuts:
            pos_x = grid_left + cell * cut
            pos_y = grid_top + cell * cut
            line(slide, pos_x, grid_top, pos_x, grid_top + grid_len, color=INK, width=1.8)
            line(slide, grid_left, pos_y, grid_left + grid_len, pos_y, color=INK, width=1.8)

    # Bingkai tebal menyorot baris A (Warfarin) pada random split
    if highlight_row is not None:
        rect(slide, gx + cell, gy + cell * (highlight_row + 1),
             cell * n, cell, fill=None, line=INK, line_w=2.8)


def draw_hbar_rows(slide, x, y, label_w, bar_max_w, rows, lo=0.0, hi=1.0,
                   row_h=Inches(0.56), digits=4, ref_val=None, ref_label=None,
                   label_size=14):
    """Daftar batang horizontal bersih dengan nilai angka di kanan."""
    bar_x = x + label_w + Inches(0.14)
    for idx, item in enumerate(rows):
        lab, val, col = item[0], item[1], item[2]
        sub = item[3] if len(item) > 3 else None
        val_txt = item[4] if len(item) > 4 else fnum(val, digits)
        yy = y + row_h * idx
        if sub:
            text(slide, x, yy + Inches(0.02), label_w, row_h * 0.44, lab, size=label_size,
                 bold=True, color=INK, anchor=MSO_ANCHOR.BOTTOM)
            text(slide, x, yy + row_h * 0.48, label_w, row_h * 0.50, sub, size=12,
                 color=MUTED, anchor=MSO_ANCHOR.TOP, spacing=1.05)
        else:
            text(slide, x, yy, label_w, row_h, lab, size=label_size, color=INK,
                 bold=(col == RUST), anchor=MSO_ANCHOR.MIDDLE)
        frac = max(0.02, min(1.0, (val - lo) / (hi - lo)))
        bw = max(int(bar_max_w * frac), Inches(0.10))
        bh = Inches(0.32)
        rect(slide, bar_x, yy + (row_h - bh) / 2, bw, bh, fill=col, line=None)
        text(slide, bar_x + bw + Inches(0.10), yy, Inches(1.15), row_h,
             val_txt, size=14.5, bold=True,
             color=col if col != STONE else INK, anchor=MSO_ANCHOR.MIDDLE)
    if ref_val is not None:
        rx = bar_x + int(bar_max_w * (ref_val - lo) / (hi - lo))
        line(slide, rx, y - Inches(0.06), rx, y + row_h * len(rows) + Inches(0.04),
             color=MUTED, width=1.4)
        text(slide, rx - Inches(0.65), y + row_h * len(rows) + Inches(0.05),
             Inches(1.30), Inches(0.26), ref_label or fnum(ref_val, 2),
             size=12, color=MUTED, bold=True, align=PP_ALIGN.CENTER)


def draw_hub_diagram(slide, x, y, w, h):
    """Diagram jaringan kecil: obat populer (hub) vs obat jarang."""
    rect(slide, x, y, w, h, fill=CARD, line=LINE, line_w=0.9)
    rect(slide, x, y, w, Inches(0.07), fill=VAL, line=None)
    text(slide, x + Inches(0.24), y + Inches(0.20), w - Inches(0.48), Inches(0.32),
         "CARA CURANG TANPA MELIHAT KIMIA", size=12, color=VAL, bold=True)

    # Bagian atas: obat populer (banyak tetangga)
    cx, cy = x + Inches(1.15), y + Inches(1.42)
    r = Inches(0.76)
    for k in range(6):
        ang = math.radians(k * 60 + 15)
        nx = cx + r * math.cos(ang)
        ny = cy + r * math.sin(ang)
        line(slide, cx, cy, nx, ny, color=RUST, width=1.8)
        rect(slide, nx - Inches(0.11), ny - Inches(0.11), Inches(0.22), Inches(0.22),
             fill=TINT, line=RUST, shape=MSO_SHAPE.OVAL, line_w=1.2)
    pill(slide, cx - Inches(0.30), cy - Inches(0.30), Inches(0.60), Inches(0.60),
         "Hub", fill=RUST, color=CARD, size=12.5, bold=True, shape=MSO_SHAPE.OVAL)
    text(slide, x + Inches(2.15), y + Inches(0.86), w - Inches(2.35), Inches(1.15), [
        ("Obat populer", {"size": 16, "bold": True, "color": RUST, "after": 2}),
        ("Punya banyak pasangan → tebak \"YA, berinteraksi\"", {"size": 14, "color": INK}),
    ], anchor=MSO_ANCHOR.MIDDLE)

    rect(slide, x + Inches(0.24), y + Inches(2.42), w - Inches(0.48), Inches(0.015),
         fill=LINE, line=None)

    # Bagian bawah: obat jarang (1 tetangga)
    cx2, cy2 = x + Inches(1.15), y + Inches(3.05)
    nx2, ny2 = cx2 + Inches(0.76), cy2 - Inches(0.18)
    line(slide, cx2, cy2, nx2, ny2, color=STONE, width=1.8)
    rect(slide, nx2 - Inches(0.11), ny2 - Inches(0.11), Inches(0.22), Inches(0.22),
         fill=TINT, line=STONE, shape=MSO_SHAPE.OVAL, line_w=1.2)
    pill(slide, cx2 - Inches(0.38), cy2 - Inches(0.38), Inches(0.76), Inches(0.76),
         "Jarang", fill=STONE, color=CARD, size=12, bold=True, shape=MSO_SHAPE.OVAL)
    text(slide, x + Inches(2.15), y + Inches(2.58), w - Inches(2.35), Inches(1.0), [
        ("Obat jarang", {"size": 16, "bold": True, "color": MUTED, "after": 2}),
        ("Sedikit pasangan → tebak \"TIDAK\"", {"size": 14, "color": INK}),
    ], anchor=MSO_ANCHOR.MIDDLE)

    # Kesimpulan bawah kartu
    rect(slide, x + Inches(0.20), y + h - Inches(1.08), w - Inches(0.40), Inches(0.88),
         fill=TINT, line=None)
    text(slide, x + Inches(0.34), y + h - Inches(1.04), w - Inches(0.68), Inches(0.80),
         "Di random split, obat populer muncul di latih & uji — cukup hitung koneksinya.",
         size=13.5, color=INK, anchor=MSO_ANCHOR.MIDDLE)


# ----------------------------------------------------------------- 17 slides
def s01_cover(prs, idx):
    SLIDE_META[idx] = ("PharmaGNN — Memprediksi interaksi obat dari struktur kimia", "Amanda")
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=CANVAS, line=None)
    rect(s, 0, 0, Inches(0.28), H, fill=RUST, line=None)
    pill(s, W - MX - Inches(2.15), Inches(0.32), Inches(2.15), Inches(0.36),
         "Pembicara · Amanda", fill=TINT, color=INK, size=12, bold=True,
         line=LINE, line_w=0.75, radius=0.4)

    text(s, Inches(0.82), Inches(0.75), Inches(9.5), Inches(0.32),
         "PRESENTASI UAS · IF542 DEEP LEARNING · UNIVERSITAS MULTIMEDIA NUSANTARA",
         size=12, color=RUST, bold=True)
    text(s, Inches(0.82), Inches(1.30), Inches(7.4), Inches(1.15),
         "PharmaGNN", size=62, font=HEAD, color=INK)
    text(s, Inches(0.82), Inches(2.52), Inches(7.3), Inches(1.35),
         "Memprediksi interaksi dua obat\nhanya dari struktur kimianya",
         size=25, font=HEAD, color=MUTED, spacing=1.20)

    # Panel visual kanan: graf Aspirin nyata
    gx, gy, gw, gh = Inches(8.45), Inches(1.18), Inches(4.23), Inches(3.15)
    rect(s, gx, gy, gw, gh, fill=CARD, line=LINE, line_w=1.0)
    rect(s, gx, gy, gw, Inches(0.06), fill=RUST, line=None)
    draw_aspirin_graph(s, gx + Inches(0.18), gy + Inches(0.18),
                       gw - Inches(0.36), gh - Inches(0.68),
                       DEMO["molecules"][1], atom_dia_in=0.34)
    text(s, gx + Inches(0.15), gy + gh - Inches(0.45), gw - Inches(0.30), Inches(0.35),
         "Struktur kimia → Graf atom → Peluang interaksi",
         size=12.5, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Baris 4 anggota tim
    for i, (name, nim) in enumerate(TEAM):
        tx = Inches(0.82) + Inches(3.00) * i
        rect(s, tx, Inches(4.68), Inches(2.78), Inches(0.04), fill=RUST if i == 0 else LINE, line=None)
        text(s, tx, Inches(4.82), Inches(2.78), Inches(0.65), name, size=15.5, bold=True, color=INK)
        text(s, tx, Inches(5.48), Inches(2.78), Inches(0.30), nim, size=12.5, color=MUTED)

    # Dosen pengampu + repo
    text(s, Inches(0.82), Inches(6.22), Inches(11.5), Inches(0.70), [
        ("Dosen Pengampu: Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.", {"size": 15, "bold": True}),
        ("github.com/KennyUMN/molecular-gnn-ddi", {"size": 13, "color": MUTED}),
    ])
    return s


def s02_problem(prs, idx):
    s = new_slide(prs, idx, "Amanda", "Masalah · Polifarmasi",
                  "Banyak obat sekaligus memicu risiko interaksi tak terduga",
                  source=SRC["eda"])
    # Diagram contoh konkret Warfarin + Aspirin -> Perdarahan
    rect(s, MX, Inches(1.70), CW, Inches(1.85), fill=CARD, line=LINE, line_w=1.0)
    text(s, MX + Inches(0.30), Inches(1.84), Inches(6.0), Inches(0.28),
         "CONTOH NYATA POLIFARMASI", size=12, color=RUST, bold=True)
    pill(s, MX + Inches(0.30), Inches(2.24), Inches(2.90), Inches(1.05),
         "Warfarin\npengencer darah", fill=TRAIN, color=CARD, size=17)
    text(s, MX + Inches(3.26), Inches(2.24), Inches(0.65), Inches(1.05), "+",
         size=38, color=MUTED, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    pill(s, MX + Inches(3.96), Inches(2.24), Inches(2.90), Inches(1.05),
         "Aspirin\npereda nyeri", fill=TRAIN, color=CARD, size=17)
    arrow(s, MX + Inches(7.05), Inches(2.76), MX + Inches(7.92), Inches(2.76), color=RUST, width=3.2)
    pill(s, MX + Inches(8.08), Inches(2.24), Inches(3.65), Inches(1.05),
         "Risiko perdarahan hebat\n(interaksi obat berbahaya)",
         fill=RUST_LIGHT, color=RUST, size=16.5, line=RUST, line_w=1.8)

    # 3 kartu dampak skala kombinasi
    cw = Inches(3.80)
    gap = Inches(0.316)
    card(s, MX, Inches(3.95), cw, Inches(2.65),
         "Obat di dataset", fint(EDA["drugs"]),
         "obat unik di DrugBank", accent=RUST, value_size=42)
    card(s, MX + cw + gap, Inches(3.95), cw, Inches(2.65),
         "Kombinasi pasangan", f"≈ {fnum(N_PAIRS_ALL / 1e6, 2)} juta",
         f"pasangan mungkin ({fint(EDA['drugs'])} × {fint(EDA['drugs'] - 1)} / 2)",
         accent=VAL, value_size=40)
    card(s, MX + (cw + gap) * 2, Inches(3.95), cw, Inches(2.65),
         "Uji laboratorium", "Mustahil",
         "semuanya diuji satu per satu — butuh skrining cepat",
         accent=TRAIN, value_size=38)
    return s


def s03_idea(prs, idx):
    s = new_slide(prs, idx, "Amanda", "Ide utama · Representasi molekul",
                  "Obat diubah menjadi graf: atom = titik, ikatan = garis",
                  source=SRC["eda"])
    # 3 panel alur visual: Obat -> SMILES -> Graf Aspirin 2D
    y_top, bh = Inches(1.72), Inches(3.52)

    # Panel 1: Nama Obat
    p1x, p1w = MX, Inches(2.25)
    rect(s, p1x, y_top, p1w, bh, fill=CARD, line=LINE, line_w=0.9)
    text(s, p1x + Inches(0.20), y_top + Inches(0.18), p1w - Inches(0.40), Inches(0.30),
         "1 · NAMA OBAT", size=12, color=MUTED, bold=True)
    pill(s, p1x + Inches(0.22), y_top + Inches(1.15), p1w - Inches(0.44), Inches(0.95),
         "Aspirin", fill=TRAIN, color=CARD, size=22)
    text(s, p1x + Inches(0.18), y_top + Inches(2.35), p1w - Inches(0.36), Inches(0.75),
         "Obat umum pereda nyeri", size=15, color=MUTED, align=PP_ALIGN.CENTER)

    arrow(s, p1x + p1w + Inches(0.08), y_top + bh / 2,
          p1x + p1w + Inches(0.50), y_top + bh / 2, color=RUST, width=2.8)

    # Panel 2: SMILES
    p2x, p2w = p1x + p1w + Inches(0.58), Inches(3.52)
    rect(s, p2x, y_top, p2w, bh, fill=CARD, line=LINE, line_w=0.9)
    text(s, p2x + Inches(0.20), y_top + Inches(0.18), p2w - Inches(0.40), Inches(0.30),
         "2 · TEKS SMILES", size=12, color=MUTED, bold=True)
    rect(s, p2x + Inches(0.16), y_top + Inches(1.10), p2w - Inches(0.32), Inches(1.05),
         fill=TINT, line=LINE, line_w=0.9)
    text(s, p2x + Inches(0.20), y_top + Inches(1.12), p2w - Inches(0.40), Inches(1.00),
         DEMO["smiles"][1], size=12.5, font=MONO, bold=True, color=INK,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, p2x + Inches(0.20), y_top + Inches(2.35), p2w - Inches(0.40), Inches(0.75),
         "1 baris teks yang menulis urutan atom & cincin", size=15, color=MUTED,
         align=PP_ALIGN.CENTER)

    arrow(s, p2x + p2w + Inches(0.08), y_top + bh / 2,
          p2x + p2w + Inches(0.62), y_top + bh / 2, color=RUST, width=2.8)
    text(s, p2x + p2w + Inches(0.02), y_top + bh / 2 - Inches(0.44), Inches(0.66), Inches(0.32),
         "RDKit", size=12.5, color=RUST, bold=True, align=PP_ALIGN.CENTER)

    # Panel 3: Graf Aspirin asli
    p3x, p3w = p2x + p2w + Inches(0.70), Inches(4.98)
    rect(s, p3x, y_top, p3w, bh, fill=CARD, line=RUST, line_w=1.4)
    text(s, p3x + Inches(0.22), y_top + Inches(0.18), p3w - Inches(0.44), Inches(0.30),
         "3 · GRAF MOLEKUL (ASPIRIN)", size=12, color=RUST, bold=True)
    draw_aspirin_graph(s, p3x + Inches(0.16), y_top + Inches(0.46),
                       p3w - Inches(0.32), Inches(2.42),
                       DEMO["molecules"][1], atom_dia_in=0.36)
    # Mini legend bawah graf
    ly = y_top + bh - Inches(0.48)
    pill(s, p3x + Inches(0.30), ly, Inches(0.28), Inches(0.28), "C", TRAIN, size=12, shape=MSO_SHAPE.OVAL)
    text(s, p3x + Inches(0.65), ly - Inches(0.02), Inches(1.20), Inches(0.32), "Karbon",
         size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    pill(s, p3x + Inches(1.90), ly, Inches(0.28), Inches(0.28), "O", RUST, size=12, shape=MSO_SHAPE.OVAL)
    text(s, p3x + Inches(2.25), ly - Inches(0.02), Inches(1.15), Inches(0.32), "Oksigen",
         size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    line(s, p3x + Inches(3.45), ly + Inches(0.14), p3x + Inches(3.82), ly + Inches(0.14),
         color=MUTED, width=2.4)
    text(s, p3x + Inches(3.92), ly - Inches(0.02), Inches(0.95), Inches(0.32), "Ikatan",
         size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # Banner inti bawah (teks >= 18 pt, <= 20 kata)
    rect(s, MX, Inches(5.55), CW, Inches(1.12), fill=TINT, line=None)
    rect(s, MX, Inches(5.55), Inches(0.09), Inches(1.12), fill=RUST, line=None)
    text(s, MX + Inches(0.34), Inches(5.55), CW - Inches(0.55), Inches(1.12),
         "Tiap atom membawa 24 fitur kimia (unsur, muatan, cincin). "
         "Model belajar dari bentuk graf, bukan nama obat.",
         size=19, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    return s


def s04_data(prs, idx):
    s = new_slide(prs, idx, "Amanda", "Data · DrugBank via TDC",
                  f"{fint(EDA['pairs'])} pasangan obat: separuh positif, separuh pembanding",
                  source=SRC["eda"])
    # Visual 50:50 bar lebar penuh
    bar_y, bar_h = Inches(1.78), Inches(1.48)
    half = int(CW * EDA["pos"] / EDA["pairs"])
    rect(s, MX, bar_y, half, bar_h, fill=RUST, line=CANVAS, line_w=2.0)
    text(s, MX + Inches(0.25), bar_y + Inches(0.14), half - Inches(0.50), bar_h - Inches(0.28), [
        (f"{fint(EDA['pos'])} positif (50%)", {"size": 26, "font": HEAD, "bold": True, "color": CARD, "after": 4}),
        ("Pasangan tercatat berinteraksi di DrugBank", {"size": 15.5, "color": CARD}),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    rect(s, MX + half, bar_y, CW - half, bar_h, fill=STONE, line=CANVAS, line_w=2.0)
    text(s, MX + half + Inches(0.25), bar_y + Inches(0.14),
         CW - half - Inches(0.50), bar_h - Inches(0.28), [
        (f"{fint(EDA['neg'])} negatif (50%)", {"size": 26, "font": HEAD, "bold": True, "color": CARD, "after": 4}),
        ("Pasangan acak sintetis sebagai pembanding", {"size": 15.5, "color": CARD}),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    text(s, MX, Inches(3.40), CW, Inches(0.45),
         "Seimbang 50 : 50 supaya model tidak bisa curang menebak satu kelas terus.",
         size=18.5, color=INK, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # 3 kartu ringkas EDA
    cw = Inches(3.80)
    gap = Inches(0.316)
    es = EDA["element_share"]
    card(s, MX, Inches(4.12), cw, Inches(2.48),
         "Obat unik", fint(EDA["drugs"]),
         "molekul obat dari DrugBank", accent=TRAIN, value_size=40)
    card(s, MX + cw + gap, Inches(4.12), cw, Inches(2.48),
         "Ukuran median obat", f"{int(EDA['heavy_atoms_median'])} atom",
         "atom berat per molekul", accent=RUST, value_size=40)
    card(s, MX + (cw + gap) * 2, Inches(4.12), cw, Inches(2.48),
         "Unsur dominan", f"{fnum(es['C'], 0)}% C",
         f"diikuti O {fnum(es['O'], 0)}% dan N {fnum(es['N'], 0)}%",
         accent=VAL, value_size=40)
    return s


def s05_why_split(prs, idx):
    s = new_slide(prs, idx, "Aisha", "Cara menguji · Analogi ujian",
                  "Nilai ujian tinggi belum tentu paham — bisa saja hafal")
    # 2 kartu kontras: Ujian bocor vs Ujian jujur
    cw = Inches(5.78)
    gap = Inches(0.47)
    y_top, ch = Inches(1.75), Inches(2.65)

    # Kartu kiri: Ujian Bocor
    rect(s, MX, y_top, cw, ch, fill=CARD, line=LINE, line_w=1.0)
    rect(s, MX, y_top, cw, Inches(0.08), fill=RUST, line=None)
    text(s, MX + Inches(0.30), y_top + Inches(0.22), cw - Inches(0.60), Inches(0.34),
         "UJIAN BOCOR (DATA TERBUKA)", size=12.5, color=RUST, bold=True)
    pill(s, MX + Inches(0.30), y_top + Inches(0.74), Inches(1.65), Inches(0.76),
         "Soal latihan", fill=TRAIN, color=CARD, size=15)
    text(s, MX + Inches(1.98), y_top + Inches(0.74), Inches(0.50), Inches(0.76), "≈",
         size=28, color=RUST, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    pill(s, MX + Inches(2.50), y_top + Inches(0.74), Inches(1.50), Inches(0.76),
         "Soal ujian", fill=RUST, color=CARD, size=15)
    arrow(s, MX + Inches(4.06), y_top + Inches(1.12), MX + Inches(4.42), y_top + Inches(1.12),
          color=RUST, width=2.4)
    pill(s, MX + Inches(4.46), y_top + Inches(0.74), Inches(1.06), Inches(0.76),
         "100?", fill=RUST_LIGHT, color=RUST, size=18, line=RUST, line_w=1.4)
    text(s, MX + Inches(0.30), y_top + Inches(1.72), cw - Inches(0.60), Inches(0.78),
         "Skor tinggi bisa karena hafal, bukan paham pola.",
         size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # Kartu kanan: Ujian Jujur
    rx = MX + cw + gap
    rect(s, rx, y_top, cw, ch, fill=CARD, line=LINE, line_w=1.0)
    rect(s, rx, y_top, cw, Inches(0.08), fill=GREEN, line=None)
    text(s, rx + Inches(0.30), y_top + Inches(0.22), cw - Inches(0.60), Inches(0.34),
         "UJIAN JUJUR (SOAL BARU)", size=12.5, color=GREEN, bold=True)
    pill(s, rx + Inches(0.30), y_top + Inches(0.74), Inches(1.65), Inches(0.76),
         "Soal latihan", fill=TRAIN, color=CARD, size=15)
    text(s, rx + Inches(1.98), y_top + Inches(0.74), Inches(0.50), Inches(0.76), "≠",
         size=28, color=GREEN, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    pill(s, rx + Inches(2.50), y_top + Inches(0.74), Inches(1.50), Inches(0.76),
         "Soal baru", fill=GREEN, color=CARD, size=15)
    arrow(s, rx + Inches(4.06), y_top + Inches(1.12), rx + Inches(4.42), y_top + Inches(1.12),
          color=GREEN, width=2.4)
    pill(s, rx + Inches(4.46), y_top + Inches(0.74), Inches(1.06), Inches(0.76),
         "Jujur", fill=GREEN_LIGHT, color=GREEN, size=16, line=GREEN, line_w=1.4)
    text(s, rx + Inches(0.30), y_top + Inches(1.72), cw - Inches(0.60), Inches(0.78),
         "Menguji apakah model benar-benar membaca kimia.",
         size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # Pita bawah: 3 tingkat split
    rect(s, MX, Inches(4.72), CW, Inches(1.95), fill=TINT, line=None)
    text(s, MX + Inches(0.32), Inches(4.88), CW - Inches(0.64), Inches(0.32),
         "TIGA CARA MEMBAGI DATA (SPLIT) — DARI MUDAH KE SULIT",
         size=12.5, color=RUST, bold=True)
    steps = [
        ("1 · Random split", "Obat boleh diulang di uji", STONE),
        ("2 · Cold-start split", "Obat uji belum pernah dilihat", TEST),
        ("3 · Scaffold split", "Keluarga molekul belum dilihat", VAL),
    ]
    sw = Inches(3.55)
    sgap = Inches(0.45)
    for i, (head, sub, col) in enumerate(steps):
        sx = MX + Inches(0.32) + (sw + sgap) * i
        pill(s, sx, Inches(5.32), sw, Inches(1.08), f"{head}\n{sub}",
             fill=col, color=CARD, size=16)
        if i < 2:
            arrow(s, sx + sw + Inches(0.06), Inches(5.86),
                  sx + sw + sgap - Inches(0.06), Inches(5.86), color=MUTED, width=2.5)
    return s


def s06_random(prs, idx):
    s = new_slide(prs, idx, "Aisha", "Split 1 · Random split",
                  "Random split: pasangan obat diacak ke seluruh tabel",
                  source="src/dataset.py::split_dataset")
    # Pastikan baris A benar-benar memuat Latih, Val, DAN Uji secara visual
    row0_colors = {random_pair_color(0, j) for j in range(1, len(DRUG_LETTERS))}
    assert row0_colors == {TRAIN, VAL, TEST}, f"Row A missing split colors: {row0_colors}"
    # Grid 10x10 di kiri dengan sorotan baris A (Warfarin)
    cell = Inches(0.425)
    draw_pair_grid(s, MX, Inches(1.66), cell, random_pair_color, highlight_row=0)
    text(s, MX, Inches(6.46), Inches(5.2), Inches(0.36),
         "Tiap kotak = 1 pasangan obat  ·  diagonal \"–\" = obat dgn dirinya sendiri",
         size=12, color=MUTED)

    # Penjelasan + legend di kanan
    rx = Inches(5.85)
    rw = W - MX - rx
    draw_split_legend(s, rx, Inches(1.72), LEGEND_3, cols=3, col_w=Inches(2.26))

    # Sorotan kartu baris A
    rect(s, rx, Inches(2.38), rw, Inches(4.02), fill=CARD, line=LINE, line_w=1.0)
    rect(s, rx, Inches(2.38), Inches(0.09), Inches(4.02), fill=RUST, line=None)
    text(s, rx + Inches(0.34), Inches(2.60), rw - Inches(0.56), Inches(0.42),
         "Lihat baris A (misal Warfarin):", size=20, font=HEAD, bold=True, color=RUST)
    text(s, rx + Inches(0.34), Inches(3.16), rw - Inches(0.56), Inches(1.90), [
        ("•  Obat A muncul di kotak latih (biru), val (kuning), DAN uji (merah).",
         {"size": 18, "after": 12}),
        ("•  Model bisa menghafal profil obat A tanpa paham struktur kimianya.",
         {"size": 18, "after": 8}),
    ])
    pill(s, rx + Inches(0.34), Inches(5.25), rw - Inches(0.64), Inches(0.88),
         "Analogi: ujian memakai soal latihan yang diacak.",
         fill=RUST_LIGHT, color=RUST, size=17.5, line=RUST, line_w=1.3)
    return s


def s07_cold_start(prs, idx):
    s = new_slide(prs, idx, "Aisha", "Split 2 · Cold-start split",
                  "Cold-start: bagi OBAT dulu, pasangan nyebrang DIBUANG",
                  source=f"{SRC['splits']}, src/dataset.py")
    # Grid 10x10 dengan pita kelompok A-F (Latih), G-H (Val), I-J (Uji)
    cell = Inches(0.415)
    spans = [(0, 6, "Latih (A–F)", TRAIN), (6, 8, "Val", VAL), (8, 10, "Uji", TEST)]
    draw_pair_grid(s, MX, Inches(1.60), cell, cold_pair_color, group_spans=spans)
    text(s, MX, Inches(6.56), Inches(5.6), Inches(0.34),
         "Blok diagonal = Latih×Latih, Val×Val, Uji×Uji  ·  Blok silang (×) = dibuang",
         size=12, color=MUTED)

    # Kanan: legend 4 warna + aturan + perbandingan ukuran data
    rx = Inches(5.92)
    rw = W - MX - rx
    draw_split_legend(s, rx, Inches(1.62), LEGEND_4, cols=2, col_w=Inches(3.38))

    # Aturan inti
    rect(s, rx, Inches(2.56), rw, Inches(1.88), fill=RUST_LIGHT, line=RUST, line_w=1.3)
    text(s, rx + Inches(0.28), Inches(2.68), rw - Inches(0.56), Inches(1.64), [
        ("Pasangan masuk UJI hanya jika KEDUA obatnya obat uji.",
         {"size": 19, "bold": True, "color": RUST, "after": 8}),
        ("Pasangan nyebrang (1 latih + 1 uji) dibuang agar tidak ada obat bocor.",
         {"size": 18, "color": INK}),
    ], anchor=MSO_ANCHOR.MIDDLE)

    # Batang ukuran baris nyata dari N["splits"]["cold_start"]
    rect(s, rx, Inches(4.64), rw, Inches(2.04), fill=CARD, line=LINE, line_w=0.9)
    text(s, rx + Inches(0.26), Inches(4.78), rw - Inches(0.52), Inches(0.28),
         "DAMPAKNYA: DATA UJI JADI KECIL (COLD-START)", size=12, color=MUTED, bold=True)
    bar_max = Inches(3.85)
    rows_bar = [
        ("Latih", COLD["train_rows"], TRAIN),
        ("Uji", COLD["test_rows"], TEST),
    ]
    for i, (lab, cnt, col) in enumerate(rows_bar):
        yy = Inches(5.16) + Inches(0.50) * i
        text(s, rx + Inches(0.26), yy, Inches(0.75), Inches(0.40), lab,
             size=15, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        bw = max(int(bar_max * cnt / COLD["train_rows"]), Inches(0.12))
        rect(s, rx + Inches(1.06), yy + Inches(0.06), bw, Inches(0.28), fill=col, line=None)
        text(s, rx + Inches(1.18) + bw, yy, Inches(1.90), Inches(0.40),
             f"{fint(cnt)} baris", size=14.5, bold=True,
             color=col, anchor=MSO_ANCHOR.MIDDLE)
    text(s, rx + Inches(0.26), Inches(6.22), rw - Inches(0.52), Inches(0.36),
         "Analogi: ujian dengan pasien / obat yang belum pernah ditemui.",
         size=14, color=MUTED, bold=True)
    return s


def s08_scaffold(prs, idx):
    s = new_slide(prs, idx, "Aisha", "Split 3 · Scaffold split",
                  "Scaffold split: bagi per keluarga kerangka molekul",
                  source=f"{SRC['splits']}, src/dataset.py")
    # Kiri: 4 kartu keluarga kerangka (ikon cincin berbeda) -> grup split
    lx, lw = MX, Inches(5.55)
    text(s, lx, Inches(1.60), lw, Inches(0.32),
         "KELOMPOKKAN OBAT BERDASARKAN KERANGKA (BEMIS-MURCKO)",
         size=12, color=MUTED, bold=True)
    families = [
        ("Kerangka 1", "Obat A, B, C", "LATIH", TRAIN, 0),
        ("Kerangka 2", "Obat D, E, F", "LATIH", TRAIN, 1),
        ("Kerangka 3", "Obat G, H", "VAL", VAL, 2),
        ("Kerangka 4", "Obat I, J", "UJI", TEST, 3),
    ]
    for i, (fname, drugs, side, col, kind) in enumerate(families):
        fy = Inches(2.00) + Inches(1.06) * i
        rect(s, lx, fy, lw, Inches(0.94), fill=CARD, line=col, line_w=1.4)
        draw_ring_skeleton(s, lx + Inches(0.78), fy + Inches(0.47), Inches(0.29), kind, col)
        text(s, lx + Inches(1.56), fy + Inches(0.10), Inches(2.15), Inches(0.42),
             fname, size=16.5, bold=True, color=INK)
        text(s, lx + Inches(1.56), fy + Inches(0.49), Inches(2.15), Inches(0.36),
             drugs, size=14.5, color=MUTED)
        arrow(s, lx + Inches(3.75), fy + Inches(0.47),
              lx + Inches(4.15), fy + Inches(0.47), color=col, width=2.2)
        pill(s, lx + Inches(4.22), fy + Inches(0.20), Inches(1.16), Inches(0.54),
             side, fill=col, color=CARD, size=14)

    text(s, lx, Inches(6.30), lw, Inches(0.50),
         "Satu kerangka utuh masuk sisi yang sama — tidak boleh pecah.",
         size=18, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    # Kanan: Grid 10x10 dengan sekat keluarga kerangka + legend + analogi
    rx = Inches(6.55)
    cell = Inches(0.355)
    spans = [(0, 3, "K1", TRAIN), (3, 6, "K2", TRAIN), (6, 8, "K3", VAL), (8, 10, "K4", TEST)]
    draw_pair_grid(s, rx, Inches(1.60), cell, cold_pair_color,
                   group_spans=spans, family_cuts=(3, 6, 8))

    # Legend vertikal ringkas di kanan grid
    leg_x = rx + Inches(4.35)
    text(s, leg_x, Inches(1.92), Inches(1.80), Inches(0.30), "WARNA GRID",
         size=12, color=MUTED, bold=True)
    for i, (lab, col, mark) in enumerate([
        ("Latih", TRAIN, None), ("Val", VAL, None),
        ("Uji", TEST, None), ("Dibuang", DROP, "×"),
    ]):
        ly = Inches(2.30) + Inches(0.42) * i
        rect(s, leg_x, ly + Inches(0.04), Inches(0.24), Inches(0.24), fill=col, line=None)
        if mark:
            text(s, leg_x, ly + Inches(0.03), Inches(0.24), Inches(0.24), mark,
                 size=12, color=DROP_MARK, bold=True, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
        text(s, leg_x + Inches(0.34), ly, Inches(1.45), Inches(0.32), lab,
             size=13.5, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    text(s, leg_x, Inches(4.15), Inches(1.85), Inches(1.45), [
        ("DATA SCAFFOLD", {"size": 12, "bold": True, "color": MUTED, "after": 4}),
        (f"Latih: {fint(SCAF['train_rows'])}", {"size": 13.5, "bold": True, "color": TRAIN, "after": 4}),
        (f"Uji: {fint(SCAF['test_rows'])}", {"size": 13.5, "bold": True, "color": TEST, "after": 2}),
        ("baris pasangan", {"size": 12, "color": MUTED}),
    ], spacing=1.12)

    pill(s, rx, Inches(5.98), W - MX - rx, Inches(0.80),
         "Analogi: ujian dengan \"keluarga\" molekul yang belum pernah dilihat.",
         fill=VAL_LIGHT, color=INK, size=15.5, bold=True, line=VAL, line_w=1.4)
    return s


def s09_split_summary(prs, idx):
    s = new_slide(prs, idx, "Aisha", "Ringkasan · 3 cara split",
                  "Tiga cara menguji, tiga tingkat kesulitan",
                  source=SRC["splits"])
    cols = [
        ("Aspek", Inches(2.38), TINT, INK),
        ("Random", Inches(3.15), STONE, CARD),
        ("Cold-start ★", Inches(3.25), TEST, CARD),
        ("Scaffold", Inches(3.25), VAL, CARD),
    ]
    rows = [
        ("Apa yang dibagi",
         "Pasangan obat (acak)",
         "Entitas obat (0 tumpang tindih)",
         "Kerangka molekul (Murcko)"),
        ("Apa yang dites",
         "Obat lama, pasangan baru",
         "Pasangan dari 2 obat baru",
         "Keluarga molekul baru"),
        ("Analogi ujian",
         "Soal latihan yang diacak",
         "Pasien / obat belum ditemui",
         "\"Keluarga\" molekul baru"),
        ("Baris data uji",
         f"{fint(RAND['test_rows'])} baris ({RAND['n']} seed)",
         f"{fint(COLD['test_rows'])} baris ({COLD['n']} seed)",
         f"{fint(SCAF['test_rows'])} baris ({SCAF['n']} seed)"),
        ("AUROC kami",
         f"{fnum(RAND['auroc'])} ± {fnum(RAND['auroc_sd'])}",
         f"{fnum(COLD['auroc'])} ± {fnum(COLD['auroc_sd'])}",
         f"{fnum(SCAF['auroc'])} ± {fnum(SCAF['auroc_sd'])}"),
    ]

    # Header tabel
    y = Inches(1.72)
    x = MX
    for lab, w, bg, fg in cols:
        pill(s, x, y, w - Inches(0.08), Inches(0.60), lab, fill=bg, color=fg,
             size=18, bold=True, shape=MSO_SHAPE.RECTANGLE)
        x += w

    # Baris isi
    for r_idx, rvals in enumerate(rows):
        ry = Inches(2.40) + Inches(0.76) * r_idx
        is_last = (r_idx == len(rows) - 1)
        rh = Inches(0.84) if is_last else Inches(0.68)
        x = MX
        for c_idx, (val, (_, w, _, _)) in enumerate(zip(rvals, cols)):
            if c_idx == 0:
                bg, bdr, bw = TINT, LINE, 0.75
            elif c_idx == 2:
                bg, bdr, bw = (RUST_LIGHT if is_last else CARD), TEST, (1.8 if is_last else 1.2)
            else:
                bg, bdr, bw = CARD, LINE, 0.75
            rect(s, x, ry, w - Inches(0.08), rh, fill=bg, line=bdr, line_w=bw)
            fsize = 19 if (is_last and c_idx > 0) else (16 if c_idx == 0 else 15.5)
            tcol = RUST if (is_last and c_idx == 2) else INK
            text(s, x + Inches(0.14), ry, w - Inches(0.36), rh, val,
                 size=fsize, font=HEAD if (is_last and c_idx > 0) else BODY,
                 bold=(c_idx == 0 or is_last or c_idx == 2 and is_last),
                 color=tcol,
                 align=PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
            x += w

    # Kesimpulan bawah (<= 16 kata, >= 18 pt)
    text(s, MX, Inches(6.36), CW, Inches(0.46),
         "★ Patokan utama kami adalah cold-start (rata-rata 5 seed) — bukan random split.",
         size=18.5, color=RUST, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    return s


def s10_arch(prs, idx):
    s = new_slide(prs, idx, "Kenny", "Cara kerja model · Stage 1 PharmaGNN",
                  "Enam langkah dari dua graf molekul ke satu peluang",
                  source="presentation/uas/demo_data.json")
    steps = [
        ("1", "Graf atom", "SMILES → titik & garis (24 fitur)"),
        ("2", "Atom ngobrol", "GATv2 × 3 lapis: baca tetangga"),
        ("3", "4 gugus", "Ringkas tiap obat jadi 4 bagian"),
        ("4", "Saling lirik", "Cross-attention gugus A ↔ B"),
        ("5", "Gabung simetris", "A ⊙ B dan |A − B|"),
        ("6", "Peluang 0–1", "Skor risiko interaksi"),
    ]
    bw, gap = Inches(1.80), Inches(0.246)
    y_box, bh = Inches(2.42), Inches(2.90)
    span3 = bw * 3 + gap * 2

    # Kurung fase atas: Terpisah (Siamese) vs Bertemu
    rect(s, MX, Inches(2.00), span3, Inches(0.05), fill=TRAIN, line=None)
    text(s, MX, Inches(1.62), span3, Inches(0.36),
         "Obat A & B diproses terpisah (bobot sama)", size=14.5, color=TRAIN,
         bold=True, align=PP_ALIGN.CENTER)

    x_phase2 = MX + (bw + gap) * 3
    rect(s, x_phase2, Inches(2.00), span3, Inches(0.05), fill=RUST, line=None)
    text(s, x_phase2, Inches(1.62), span3, Inches(0.36),
         "Di sini kedua obat baru bertemu", size=14.5, color=RUST,
         bold=True, align=PP_ALIGN.CENTER)

    # 6 kartu langkah
    for i, (num_s, head, desc) in enumerate(steps):
        sx = MX + (bw + gap) * i
        col = TRAIN if i < 3 else RUST
        rect(s, sx, y_box, bw, bh, fill=CARD, line=col, line_w=1.8)
        pill(s, sx + bw / 2 - Inches(0.30), y_box - Inches(0.30),
             Inches(0.60), Inches(0.60), num_s, fill=col, color=CARD,
             size=18, bold=True, shape=MSO_SHAPE.OVAL)
        text(s, sx + Inches(0.10), y_box + Inches(0.46), bw - Inches(0.20), Inches(0.68),
             head, size=17.5, bold=True, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, sx + Inches(0.12), y_box + Inches(1.22), bw - Inches(0.24), Inches(1.50),
             desc, size=14.5, color=MUTED, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.TOP, spacing=1.18)
        if i < len(steps) - 1:
            arrow(s, sx + bw + Inches(0.03), y_box + bh / 2,
                  sx + bw + gap - Inches(0.03), y_box + bh / 2,
                  color=MUTED, width=2.2)

    # Strip bawah
    rect(s, MX, Inches(5.65), CW, Inches(1.02), fill=TINT, line=None)
    rect(s, MX, Inches(5.65), Inches(0.09), Inches(1.02), fill=RUST, line=None)
    text(s, MX + Inches(0.34), Inches(5.65), CW - Inches(0.55), Inches(1.02),
         f"Model ringan: {fint(DEMO['params']['total'])} parameter. "
         f"Contoh Warfarin + Aspirin → peluang {fnum(DEMO['prob'], 3)}.",
         size=19, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    return s


def s11_symmetry(prs, idx):
    s = new_slide(prs, idx, "Kenny", "Sifat model · Simetri urutan",
                  "Simetri: f(A, B) = f(B, A), tukar urutan hasilnya sama",
                  source="presentation/uas/demo_data.json")
    prob = fnum(DEMO["prob"], 3)
    # 2 jalur paralel Warfarin+Aspirin vs Aspirin+Warfarin
    tracks = [
        ("Warfarin", TRAIN, "Aspirin", VAL, Inches(1.80)),
        ("Aspirin", VAL, "Warfarin", TRAIN, Inches(3.32)),
    ]
    for a, ca, b, cb, ty in tracks:
        pill(s, MX, ty, Inches(2.25), Inches(0.96), a, fill=ca, color=CARD, size=19)
        text(s, MX + Inches(2.28), ty, Inches(0.56), Inches(0.96), "+",
             size=32, color=MUTED, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        pill(s, MX + Inches(2.88), ty, Inches(2.25), Inches(0.96), b, fill=cb, color=CARD, size=19)
        arrow(s, MX + Inches(5.22), ty + Inches(0.48), MX + Inches(5.84), ty + Inches(0.48),
              color=MUTED, width=2.6)
        pill(s, MX + Inches(5.92), ty, Inches(1.75), Inches(0.96), "PharmaGNN",
             fill=TINT, color=INK, size=15.5, line=LINE, line_w=1.2)
        arrow(s, MX + Inches(7.75), ty + Inches(0.48), MX + Inches(8.35), ty + Inches(0.48),
              color=RUST, width=2.8)
        pill(s, MX + Inches(8.42), ty, Inches(1.55), Inches(0.96), prob,
             fill=RUST, color=CARD, size=26)

    # Panah tukar urutan antar jalur
    double_arrow(s, MX + Inches(1.12), Inches(2.80), MX + Inches(1.12), Inches(3.28), color=RUST, width=2.2)
    double_arrow(s, MX + Inches(4.00), Inches(2.80), MX + Inches(4.00), Inches(3.28), color=RUST, width=2.2)
    text(s, MX + Inches(1.75), Inches(2.86), Inches(1.62), Inches(0.36), "tukar urutan",
         size=13, color=RUST, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Lencana SAMA PERSIS di kanan
    rect(s, MX + Inches(10.18), Inches(1.88), Inches(1.85), Inches(2.32),
         fill=RUST_LIGHT, line=RUST, line_w=1.6)
    text(s, MX + Inches(10.24), Inches(1.98), Inches(1.73), Inches(2.12), [
        ("=", {"size": 36, "font": HEAD, "bold": True, "color": RUST, "after": 2}),
        ("SAMA PERSIS", {"size": 16, "bold": True, "color": RUST, "after": 6}),
        ("f(A, B) = f(B, A)", {"size": 14, "color": INK, "bold": True}),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Kartu penjelasan bawah + bukti angka mini
    rect(s, MX, Inches(4.78), CW, Inches(1.92), fill=CARD, line=LINE, line_w=1.0)
    rect(s, MX, Inches(4.78), Inches(0.09), Inches(1.92), fill=TRAIN, line=None)
    text(s, MX + Inches(0.35), Inches(4.92), Inches(6.75), Inches(1.64), [
        ("Dijamin oleh rumus, bukan kebetulan:", {"size": 19, "bold": True, "color": INK, "after": 8}),
        ("Gabungan memakai perkalian (A\u00A0⊙\u00A0B) dan selisih mutlak |A\u00A0−\u00A0B| — keduanya tahan dibalik.",
         {"size": 18, "color": MUTED}),
    ], anchor=MSO_ANCHOR.MIDDLE)

    # Kotak contoh angka 3 dan 7
    rect(s, MX + Inches(7.35), Inches(4.98), Inches(4.42), Inches(1.52),
         fill=TINT, line=LINE, line_w=0.9)
    text(s, MX + Inches(7.58), Inches(5.04), Inches(3.96), Inches(1.40), [
        ("Contoh sederhana (A = 3, B = 7):", {"size": 14, "bold": True, "color": RUST, "after": 6}),
        ("3 × 7  =  7 × 3  =  21", {"size": 17, "font": MONO, "bold": True, "color": INK, "after": 4}),
        ("|3 − 7|  =  |7 − 3|  =  4", {"size": 17, "font": MONO, "bold": True, "color": INK}),
    ], anchor=MSO_ANCHOR.MIDDLE)
    return s


def s12_results(prs, idx):
    s = new_slide(prs, idx, "Kenny", "Hasil utama · Perbandingan AUROC",
                  "Makin jujur cara menguji, makin turun skor AUROC",
                  source=f"{SRC['splits']}, {SRC['xgb']}")
    # Grafik batang vertikal (0,50 -> 1,00) + garis grid + whisker +- SD
    plot_x = MX + Inches(0.82)
    plot_w = Inches(7.35)
    base_y = Inches(5.85)
    plot_h = Inches(3.85)
    lo, hi = 0.50, 1.00

    # Grid horizontal 0.5 .. 1.0
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        ty = base_y - int(plot_h * (tick - lo) / (hi - lo))
        is_base = (tick == 0.5)
        line(s, plot_x, ty, plot_x + plot_w, ty,
             color=INK if is_base else LINE, width=1.6 if is_base else 0.9)
        text(s, MX - Inches(0.05), ty - Inches(0.16), Inches(0.76), Inches(0.32),
             fnum(tick, 2), size=12.5, color=INK if is_base else MUTED,
             bold=is_base, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

    # 3 grup batang
    groups = [
        ("Cold-start\n(obat baru, 5 seed)",
         (COLD["auroc"], COLD["auroc_sd"]),
         (XGB["cold_start"]["auroc"], XGB["cold_start"]["sd"])),
        ("Scaffold\n(kerangka baru, 5 seed)",
         (SCAF["auroc"], SCAF["auroc_sd"]),
         (XGB["scaffold"]["auroc"], XGB["scaffold"]["sd"])),
        ("Random\n(obat lama, 3 seed)",
         (RAND["auroc"], RAND["auroc_sd"]),
         None),
    ]
    bar_w = Inches(0.86)
    inner_gap = Inches(0.14)
    for g_idx, (glab, gnn_v, xgb_v) in enumerate(groups):
        gx = plot_x + Inches(0.40) + Inches(2.38) * g_idx
        # Batang PharmaGNN
        val, sd = gnn_v
        bh = int(plot_h * (val - lo) / (hi - lo))
        bx = gx if xgb_v is not None else gx + Inches(0.48)
        rect(s, bx, base_y - bh, bar_w, bh, fill=RUST, line=None)
        # Error bar +- SD
        sd_px = int(plot_h * sd / (hi - lo))
        cx = bx + bar_w / 2
        if sd_px >= Inches(0.04):
            y_hi = max(base_y - plot_h, base_y - bh - sd_px)
            y_lo = min(base_y, base_y - bh + sd_px)
            line(s, cx, y_hi, cx, y_lo, color=INK, width=1.5)
            line(s, cx - Inches(0.10), y_hi, cx + Inches(0.10), y_hi, color=INK, width=1.5)
            line(s, cx - Inches(0.10), y_lo, cx + Inches(0.10), y_lo, color=INK, width=1.5)
            lbl_y = y_hi - Inches(0.32)
        else:
            lbl_y = base_y - bh - Inches(0.28)
        text(s, bx - Inches(0.16), lbl_y, bar_w + Inches(0.32), Inches(0.26),
             fnum(val, 4), size=13.5, bold=True, color=RUST,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)

        # Batang XGBoost (kosong pada Random sesuai brief)
        if xgb_v is not None:
            xval, xsd = xgb_v
            xbh = int(plot_h * (xval - lo) / (hi - lo))
            xbx = gx + bar_w + inner_gap
            rect(s, xbx, base_y - xbh, bar_w, xbh, fill=STONE, line=None)
            xsd_px = int(plot_h * xsd / (hi - lo))
            xcx = xbx + bar_w / 2
            if xsd_px >= Inches(0.03):
                xy_hi = base_y - xbh - xsd_px
                xy_lo = base_y - xbh + xsd_px
                line(s, xcx, xy_hi, xcx, xy_lo, color=INK, width=1.4)
                line(s, xcx - Inches(0.08), xy_hi, xcx + Inches(0.08), xy_hi, color=INK, width=1.4)
                line(s, xcx - Inches(0.08), xy_lo, xcx + Inches(0.08), xy_lo, color=INK, width=1.4)
                xlbl_y = xy_hi - Inches(0.32)
            else:
                xlbl_y = base_y - xbh - Inches(0.28)
            text(s, xbx - Inches(0.16), xlbl_y, bar_w + Inches(0.32), Inches(0.26),
                 fnum(xval, 4), size=13.5, bold=True, color=MUTED,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)

        # Label grup sumbu X
        text(s, gx - Inches(0.18), base_y + Inches(0.10), Inches(2.22), Inches(0.75),
             glab, size=13.5, color=INK, bold=(g_idx == 0), align=PP_ALIGN.CENTER)

    # Panel kanan: Legend + Cara baca AUROC
    rx = Inches(9.12)
    rw = W - MX - rx
    rect(s, rx, Inches(1.78), rw, Inches(1.18), fill=CARD, line=LINE, line_w=0.9)
    for i, (lab, col) in enumerate([("PharmaGNN (kami)", RUST), ("ECFP4 + XGBoost", STONE)]):
        ly = Inches(1.96) + Inches(0.46) * i
        rect(s, rx + Inches(0.24), ly + Inches(0.06), Inches(0.28), Inches(0.26), fill=col, line=None)
        text(s, rx + Inches(0.64), ly, rw - Inches(0.84), Inches(0.38), lab,
             size=15, bold=(i == 0), color=INK, anchor=MSO_ANCHOR.MIDDLE)

    rect(s, rx, Inches(3.18), rw, Inches(2.38), fill=TINT, line=None)
    rect(s, rx, Inches(3.18), Inches(0.08), Inches(2.38), fill=RUST, line=None)
    text(s, rx + Inches(0.28), Inches(3.34), rw - Inches(0.44), Inches(0.30),
         "CARA BACA AUROC", size=12.5, color=RUST, bold=True)
    text(s, rx + Inches(0.28), Inches(3.74), rw - Inches(0.44), Inches(1.68), [
        ("0,50 = tebak lempar koin", {"size": 18, "bold": True, "color": INK, "after": 10}),
        ("1,00 = selalu benar membedakan", {"size": 18, "bold": True, "color": RUST, "after": 10}),
        ("Garis tipis = variasi antar-seed (± SD).", {"size": 14, "color": MUTED}),
    ])

    text(s, rx, Inches(5.78), rw, Inches(0.90),
         "XGBoost tidak dijalankan ulang di random split (fokus uji kami di obat baru).",
         size=13.5, color=MUTED)
    return s


def s13_shortcut(prs, idx):
    s = new_slide(prs, idx, "Kenny", "Jebakan evaluasi · Shortcut popularitas",
                  f"Kenapa {fnum(RAND['auroc'])} menipu? Hitung popularitas saja {fnum(DEGREE_ONLY)}",
                  source=f"{SRC['shortcut']}, {SRC['splits']}")
    # Kiri: diagram hub obat populer vs jarang
    draw_hub_diagram(s, MX, Inches(1.72), Inches(4.55), Inches(4.92))

    # Kanan: perbandingan batang horizontal + label wajib sesuai brief
    rx = Inches(5.50)
    rw = W - MX - rx
    rect(s, rx, Inches(1.72), rw, Inches(3.45), fill=CARD, line=LINE, line_w=0.9)
    text(s, rx + Inches(0.28), Inches(1.88), rw - Inches(0.56), Inches(0.32),
         "PERBANDINGAN AUROC (SKALA 0,50 – 1,00)", size=12, color=MUTED, bold=True)

    rows = [
        ("PharmaGNN · Random split", RAND["auroc"], STONE,
         "Obat yang sama ada di latih & uji"),
        ("Baseline hitung-popularitas obat", DEGREE_ONLY, VAL,
         "tanpa melihat struktur kimia, dihitung di seluruh tabel"),
        ("PharmaGNN · Cold-start", COLD["auroc"], RUST,
         "Angka jujur untuk obat yang benar-benar baru"),
    ]
    draw_hbar_rows(s, rx + Inches(0.28), Inches(2.28), Inches(3.32), Inches(2.40),
                   rows, lo=0.50, hi=1.00, row_h=Inches(0.94), digits=4, label_size=14.5)

    # Banner kesimpulan bawah kanan
    rect(s, rx, Inches(5.40), rw, Inches(1.24), fill=RUST_LIGHT, line=RUST, line_w=1.4)
    text(s, rx + Inches(0.30), Inches(5.46), rw - Inches(0.60), Inches(1.12), [
        (f"Skor {fnum(RAND['auroc'])} tercampur hafalan popularitas obat.",
         {"size": 18.5, "bold": True, "color": INK, "after": 4}),
        (f"Angka yang jujur untuk obat baru = {fnum(COLD['auroc'])} (cold-start).",
         {"size": 18.5, "bold": True, "color": RUST}),
    ], anchor=MSO_ANCHOR.MIDDLE)
    return s


def s14_limits(prs, idx):
    s = new_slide(
        prs, idx, "Vaurolla", "Jujur soal batas · Evaluasi kritis",
        "Tiga keterbatasan yang kami temukan",
        source=f"{SRC['splits']}, {SRC['ensemble']}, {SRC['twosides']}, {SRC['faers']}, {SRC['mimic']}, {SRC['calibration']}",
    )
    cw = Inches(3.82)
    gap = Inches(0.286)
    y_top, ch = Inches(1.72), Inches(4.98)

    # --- Kartu 1: Welch + Ensemble (checkpoint tunggal terpisah jelas!) ---
    c1x = MX
    rect(s, c1x, y_top, cw, ch, fill=CARD, line=LINE, line_w=1.0)
    rect(s, c1x, y_top, cw, Inches(0.08), fill=RUST, line=None)
    text(s, c1x + Inches(0.24), y_top + Inches(0.22), cw - Inches(0.48), Inches(0.48),
         "1 · Belum signifikan vs XGBoost", size=17, bold=True, color=INK)
    text(s, c1x + Inches(0.24), y_top + Inches(0.76), cw - Inches(0.48), Inches(0.72),
         f"+{fnum(WELCH['difference'])}", size=38, font=HEAD, color=RUST)
    text(s, c1x + Inches(0.24), y_top + Inches(1.52), cw - Inches(0.48), Inches(0.95),
         f"Selisih cold-start (5 seed):\nt = {fnum(WELCH['t'], 3)} < t kritis {fnum(WELCH_CRIT, 3)} → belum signifikan.",
         size=15, color=INK)

    # Kotak inset terpisah khusus bag 5 seed (TIDAK ditaruh sejajar 0,7340)
    rect(s, c1x + Inches(0.20), y_top + Inches(2.58), cw - Inches(0.40), Inches(2.18),
         fill=TRAIN_LIGHT, line=TRAIN, line_w=1.1)
    text(s, c1x + Inches(0.32), y_top + Inches(2.68), cw - Inches(0.64), Inches(0.30),
         "BAG 5 SEED (42–46)", size=11.5, color=TRAIN, bold=True)
    text(s, c1x + Inches(0.32), y_top + Inches(3.00), cw - Inches(0.64), Inches(1.66), [
        (f"Korelasi error {fnum(ENS['err_corr'], 2)} → kesalahan beda.", {"size": 14.5, "color": INK, "after": 6}),
        (f"GNN {fnum(ENS['gnn'])}  ·  XGB {fnum(ENS['xgb'])}", {"size": 13.5, "color": MUTED, "after": 6}),
        (f"Gabungan 50:50 → {fnum(ENS['blend'])}", {"size": 17.5, "bold": True, "color": TRAIN}),
    ])

    # --- Kartu 2: Validasi eksternal ~ 0.5 ---
    c2x = MX + cw + gap
    rect(s, c2x, y_top, cw, ch, fill=CARD, line=LINE, line_w=1.0)
    rect(s, c2x, y_top, cw, Inches(0.08), fill=VAL, line=None)
    text(s, c2x + Inches(0.24), y_top + Inches(0.22), cw - Inches(0.48), Inches(0.48),
         "2 · Validasi eksternal ≈ 0,5", size=17, bold=True, color=INK)
    text(s, c2x + Inches(0.24), y_top + Inches(0.76), cw - Inches(0.48), Inches(0.72),
         "≈ 0,50", size=38, font=HEAD, color=VAL)

    ext_rows = [
        ("TwoSides", EXT["twosides"], VAL),
        ("MIMIC", EXT["mimic"], STONE),
        ("FAERS", EXT["faers"], STONE),
    ]
    draw_hbar_rows(s, c2x + Inches(0.22), y_top + Inches(1.62), Inches(1.00), Inches(1.42),
                   ext_rows, lo=0.35, hi=0.70, row_h=Inches(0.50), digits=4,
                   ref_val=0.50, ref_label="0,50 (acak)", label_size=13.5)

    text(s, c2x + Inches(0.24), y_top + Inches(3.55), cw - Inches(0.48), Inches(1.25),
         "Label interaksi DrugBank ≠ kejadian efek samping nyata di pasien.",
         size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # --- Kartu 3: Kalibrasi ECE ---
    c3x = MX + (cw + gap) * 2
    rect(s, c3x, y_top, cw, ch, fill=CARD, line=LINE, line_w=1.0)
    rect(s, c3x, y_top, cw, Inches(0.08), fill=TRAIN, line=None)
    text(s, c3x + Inches(0.24), y_top + Inches(0.22), cw - Inches(0.48), Inches(0.48),
         "3 · Terlalu percaya diri (ECE)", size=17, bold=True, color=INK)
    text(s, c3x + Inches(0.24), y_top + Inches(0.76), cw - Inches(0.48), Inches(0.72),
         fnum(CAL["cold_start"]["ece"], 3), size=38, font=HEAD, color=TRAIN)

    cal_rows = [
        ("Random", CAL["random"]["ece"], GREEN, None, fnum(CAL["random"]["ece"], 4)),
        ("Cold-start", CAL["cold_start"]["ece"], RUST, None, fnum(CAL["cold_start"]["ece"], 3)),
    ]
    text(s, c3x + Inches(0.24), y_top + Inches(1.56), cw - Inches(0.48), Inches(0.28),
         "Error kalibrasi (makin kecil makin baik):", size=12.5, color=MUTED)
    draw_hbar_rows(s, c3x + Inches(0.22), y_top + Inches(1.92), Inches(1.05), Inches(1.38),
                   cal_rows, lo=0.0, hi=0.20, row_h=Inches(0.56), digits=4, label_size=13.5)

    text(s, c3x + Inches(0.24), y_top + Inches(3.55), cw - Inches(0.48), Inches(1.25),
         "Prediksi \"80%\" di obat baru belum tentu terjadi 80% di kenyataan.",
         size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    return s


def s15_extensions(prs, idx):
    s = new_slide(
        prs, idx, "Vaurolla", "Pengembangan · Dua arah lanjut",
        "Menebak jenis interaksi & menggabung data pasien",
        source=f"{SRC['mc_cold']}, {SRC['mc_rand']}, {SRC['mimic_mm_stats']}, {SRC['mimic_mm_res']}",
    )
    pw, gap = Inches(5.80), Inches(0.43)
    py, ph = Inches(1.72), Inches(4.05)

    # Panel kiri: Tipe interaksi (Multiclass)
    rect(s, MX, py, pw, ph, fill=CARD, line=LINE, line_w=1.0)
    rect(s, MX, py, pw, Inches(0.08), fill=TRAIN, line=None)
    text(s, MX + Inches(0.28), py + Inches(0.22), pw - Inches(0.56), Inches(0.42),
         "A · Menebak jenis interaksi (86 kelas)", size=20, bold=True, color=INK)
    text(s, MX + Inches(0.28), py + Inches(0.68), pw - Inches(0.56), Inches(0.36),
         "Cold-start — apakah jenis benar masuk tebakan teratas?", size=14, color=MUTED)

    mc_rows = [
        ("Top-1 (tebakan ke-1)", MC_COLD["top1"], STONE),
        ("Top-3 (3 teratas)", MC_COLD["top3"], RUST),
        ("Top-5 (5 teratas)", MC_COLD["top5"], TRAIN),
    ]
    draw_hbar_rows(s, MX + Inches(0.28), py + Inches(1.22), Inches(2.05), Inches(2.22),
                   mc_rows, lo=0.0, hi=1.0, row_h=Inches(0.64), digits=3, label_size=14.5)
    text(s, MX + Inches(0.28), py + ph - Inches(0.62), pw - Inches(0.56), Inches(0.46),
         f"Sebagai pembanding, pada random split top-1 mencapai {fnum(MC_RAND['top1'], 3)}.",
         size=13.5, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

    # Panel kanan: Fusi pasien MIMIC-IV
    rx = MX + pw + gap
    rect(s, rx, py, pw, ph, fill=CARD, line=LINE, line_w=1.0)
    rect(s, rx, py, pw, Inches(0.08), fill=RUST, line=None)
    text(s, rx + Inches(0.28), py + Inches(0.22), pw - Inches(0.56), Inches(0.42),
         "B · Fusi data pasien MIMIC-IV", size=20, bold=True, color=INK)
    text(s, rx + Inches(0.28), py + Inches(0.68), pw - Inches(0.56), Inches(0.36),
         f"{fint(MM['admissions'])} admisi · {fint(MM['total_patients'])} pasien (split per pasien)",
         size=14, color=MUTED)

    mm_rows = [
        ("Molekul saja", MM_ABL["mol_only"]["test_auroc_mean"], STONE),
        ("Pasien saja", MM_ABL["patient_only"]["test_auroc_mean"], TRAIN),
        ("Hybrid (gabungan)", MM_ABL["hybrid_gated"]["test_auroc_mean"], RUST),
    ]
    draw_hbar_rows(s, rx + Inches(0.28), py + Inches(1.22), Inches(1.95), Inches(2.22),
                   mm_rows, lo=0.50, hi=0.75, row_h=Inches(0.64), digits=4, label_size=14.5)
    text(s, rx + Inches(0.28), py + ph - Inches(0.62), pw - Inches(0.56), Inches(0.46),
         "AUROC risiko efek samping rawat inap — pasien uji terpisah penuh.",
         size=13.5, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

    # Banner kesimpulan bawah
    rect(s, MX, Inches(5.98), CW, Inches(0.80), fill=TINT, line=None)
    rect(s, MX, Inches(5.98), Inches(0.09), Inches(0.80), fill=RUST, line=None)
    text(s, MX + Inches(0.34), Inches(5.98), CW - Inches(0.54), Inches(0.80),
         "Gabungan struktur kimia + kondisi pasien mengalahkan masing-masing sendirian.",
         size=19, bold=True, color=RUST, anchor=MSO_ANCHOR.MIDDLE)
    return s


def s16_app(prs, idx):
    s = new_slide(prs, idx, "Vaurolla", "Aplikasi & demo · Prototipe cek obat",
                  "Dari model cepat di CPU ke aplikasi untuk orang awam",
                  source=SRC["onnx"])
    # Kiri: alur 3 tahap + kartu kecepatan + disclaimer
    stages = [
        ("Tahap 1 · GNN ONNX", "Peluang interaksi dari struktur kimia dua obat", TRAIN, None),
        ("Tahap 2 · Profil Pasien", "Penyesuaian usia, ginjal, & genotipe CYP", VAL,
         "Bobot dari literatur · BELUM divalidasi klinis"),
        ("Hasil untuk Awam", "Label Aman / Hati-hati / Bahaya + alasan singkat", INK, None),
    ]
    for i, (head, desc, col, warn) in enumerate(stages):
        sy = Inches(1.74) + Inches(1.20) * i
        pill(s, MX, sy, Inches(2.70), Inches(0.92), head, fill=col, color=CARD, size=16)
        if warn:
            text(s, MX + Inches(2.92), sy + Inches(0.02), Inches(5.20), Inches(0.44),
                 desc, size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)
            pill(s, MX + Inches(2.92), sy + Inches(0.50), Inches(4.55), Inches(0.38),
                 warn, fill=RUST_LIGHT, color=RUST, size=13, bold=True,
                 line=RUST, line_w=1.0, radius=0.3)
        else:
            text(s, MX + Inches(2.92), sy, Inches(5.20), Inches(0.92),
                 desc, size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        if i < 2:
            arrow(s, MX + Inches(1.35), sy + Inches(0.94),
                  MX + Inches(1.35), sy + Inches(1.18), color=MUTED, width=2.4)

    # Kartu latensi ONNX bawah kiri
    rect(s, MX, Inches(5.45), Inches(8.12), Inches(1.25), fill=TINT, line=None)
    rect(s, MX, Inches(5.45), Inches(0.09), Inches(1.25), fill=GREEN, line=None)
    text(s, MX + Inches(0.32), Inches(5.54), Inches(2.45), Inches(1.06),
         f"≈ {fnum(ONNX_MS, 2)} ms", size=34, font=HEAD, color=GREEN,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX + Inches(2.85), Inches(5.54), Inches(5.05), Inches(1.06),
         "per pasangan di CPU (ONNX, 1 thread). Prototipe edukasi, bukan pengganti dokter.",
         size=18, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    # Kanan: Poster demo aplikasi dalam bingkai ponsel rapi
    if POSTER.exists():
        ph = Inches(5.08)
        pw = int(ph * 824 / 1784)  # rasio aspek demo_poster.png (824x1784)
        px = Inches(9.78)
        py = Inches(1.66)
        rect(s, px - Inches(0.11), py - Inches(0.11),
             pw + Inches(0.22), ph + Inches(0.22),
             fill=INK, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        s.shapes.add_picture(str(POSTER), int(px), int(py), width=int(pw), height=int(ph))
    return s


def s17_closing(prs, idx):
    s = new_slide(prs, idx, "Vaurolla", "Kesimpulan · Pelajaran utama",
                  "Tiga pelajaran utama dari proyek PharmaGNN",
                  source=f"{SRC['splits']}, {SRC['mimic_mm_res']}")
    points = [
        ("Cara menguji menentukan arti angka",
         f"Random {fnum(RAND['auroc'])} mudah menipu; cold-start {fnum(COLD['auroc'])} jujur untuk obat baru.",
         RUST),
        ("GNN melengkapi baseline tradisional",
         "Belum unggul signifikan sendirian, tetapi gabungannya dengan XGBoost lebih kuat.",
         TRAIN),
        ("Konteks pasien adalah langkah berikutnya",
         f"Fusi struktur kimia + data MIMIC-IV naik dari {fnum(MM_ABL['mol_only']['test_auroc_mean'])} ke {fnum(MM_ABL['hybrid_gated']['test_auroc_mean'])}.",
         GREEN),
    ]
    for i, (head, body, col) in enumerate(points):
        py = Inches(1.75) + Inches(1.26) * i
        rect(s, MX, py, CW, Inches(1.10), fill=CARD, line=LINE, line_w=0.9)
        pill(s, MX + Inches(0.28), py + Inches(0.20), Inches(0.70), Inches(0.70),
             str(i + 1), fill=col, color=CARD, size=24, bold=True, shape=MSO_SHAPE.OVAL)
        text(s, MX + Inches(1.22), py + Inches(0.10), CW - Inches(1.50), Inches(0.44),
             head, size=20, bold=True, color=INK)
        text(s, MX + Inches(1.22), py + Inches(0.54), CW - Inches(1.50), Inches(0.48),
             body, size=18, color=MUTED)

    # Banner penutup Terima kasih / Tanya jawab
    rect(s, MX, Inches(5.68), CW, Inches(1.06), fill=RUST, line=None,
         shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    text(s, MX, Inches(5.74), CW, Inches(0.58), "Terima kasih · Tanya Jawab",
         size=30, font=HEAD, color=CARD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX, Inches(6.32), CW, Inches(0.36),
         "Amanda Aliyah  ·  Aisha Reissani Sopyan  ·  Kenny Valent Winalda Sembiring  ·  Vaurolla Az Zahra",
         size=13.5, color=RUST_LIGHT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    return s


SLIDE_BUILDERS = [
    s01_cover,
    s02_problem,
    s03_idea,
    s04_data,
    s05_why_split,
    s06_random,
    s07_cold_start,
    s08_scaffold,
    s09_split_summary,
    s10_arch,
    s11_symmetry,
    s12_results,
    s13_shortcut,
    s14_limits,
    s15_extensions,
    s16_app,
    s17_closing,
]


# ----------------------------------------------------------------- naskah lisan (~14 menit)
def build_notes():
    """Return list of (speaker, spoken_text) sejajar dengan SLIDE_BUILDERS.

    Dirancang untuk presentasi kelas 15 menit (total ≈ 14 menit, sisakan ~1 menit buffer),
    dibagi rata ke 4 pembicara (~3,5 menit per orang).
    """
    return [
        ("Amanda", (
            "Selamat pagi, Pak David dan teman-teman. Kami dari kelompok PharmaGNN: "
            "ada saya Amanda, lalu Aisha, Kenny, dan Vaurolla. Di presentasi UAS Deep Learning "
            "hari ini, kami ingin menjawab satu pertanyaan penting: bisakah komputer menebak "
            "apakah dua obat berbahaya diminum bersamaan, cukup dari struktur kimianya saja? "
            "Di kanan slide ini terlihat contoh graf molekul Aspirin yang dibaca model kami. "
            "Selama empat belas menit ke depan kami akan bahas masalah, cara uji yang jujur, "
            "cara kerja model, sampai batas dan aplikasinya. Mari mulai dari masalah nyatanya."
        )),
        ("Amanda", (
            "Banyak pasien, terutama lansia, rutin minum tiga sampai lima obat sekaligus setiap "
            "hari — kondisi ini disebut polifarmasi. Masalahnya, obat yang aman sendirian bisa "
            "berbahaya jika digabung. Contohnya di atas: Warfarin sebagai pengencer darah ditambah "
            "Aspirin pereda nyeri bisa memicu perdarahan hebat. "
            f"Di dataset kami saja ada {fint(EDA['drugs'])} obat unik. Jika semua dipasangkan dua-dua, "
            f"ada sekitar {fnum(N_PAIRS_ALL / 1e6, 2)} juta kemungkinan pasangan obat. Menguji jutaan "
            "kombinasi itu satu per satu di laboratorium jelas mustahil, sehingga kita membutuhkan "
            "alat skrining cepat berbasis deep learning."
        )),
        ("Amanda", (
            "Lalu bagaimana komputer membaca molekul obat? Pertama, dari nama obat seperti Aspirin, "
            "kimia punya format teks satu baris bernama SMILES di kotak tengah. Kedua, dengan RDKit, "
            "teks SMILES itu diubah menjadi graf molekul nyata di panel kanan: setiap atom menjadi "
            "titik — biru untuk karbon, merah untuk oksigen — dan setiap ikatan kimia menjadi garis. "
            "Setiap atom juga membawa 24 fitur kimia seperti unsur, muatan, jumlah tetangga, dan "
            "cincin. Intinya, model kami belajar langsung dari bentuk graf molekul, bukan menghafal "
            "nama merek obatnya."
        )),
        ("Amanda", (
            f"Data latih kami berisi {fint(EDA['pairs'])} pasangan obat dari DrugBank melalui "
            "Therapeutics Data Commons. Seperti batang di atas, komposisinya tepat lima puluh "
            f"banding lima puluh: {fint(EDA['pos'])} pasangan positif yang tercatat berinteraksi, "
            f"dan {fint(EDA['neg'])} pasangan negatif acak sintetis sebagai pembanding. Keseimbangan "
            "ini mencegah model curang menebak satu kelas terus. Dari seribu tujuh ratus enam obat "
            f"unik tersebut, ukuran mediannya {int(EDA['heavy_atoms_median'])} atom berat, didominasi "
            f"{fnum(EDA['element_share']['C'], 0)} persen karbon. Selanjutnya Aisha akan menjelaskan "
            "bagian terpenting: kenapa cara menguji model sangat menentukan."
        )),
        ("Aisha", (
            "Terima kasih, Amanda. Bayangkan ujian di kelas: jika soal ujian akhir persis mirip "
            "soal latihan kemarin lalu kita dapat seratus, apakah pasti paham? Belum tentu — bisa "
            "saja hafal jawabannya. Di machine learning, pembagian data latih dan uji disebut split. "
            "Kalau split-nya bocor, skor tinggi itu menipu. Karena itu kami menguji tiga skenario "
            "dari mudah ke sulit: random split, cold-start split, dan scaffold split."
        )),
        ("Aisha", (
            "Pertama, random split. Bayangkan sepuluh obat A sampai J disusun menjadi grid obat "
            "kali obat di kiri; tiap kotak adalah satu pasangan, dan diagonal strip tidak dipakai. "
            "Di random split, pasangan langsung diacak ke latih biru, validasi kuning, dan uji merah. "
            "Lihat baris A yang dibingkai tebal — anggap Warfarin: obat A muncul di biru, kuning, "
            "DAN merah sekaligus! Model pun mudah menghafal profil obat A tanpa paham kimianya, "
            "seperti ujian memakai soal latihan yang diacak."
        )),
        ("Aisha", (
            "Kedua, cold-start split. Di sini kami membagi OBAT-nya dulu: A sampai F obat latih, "
            "G dan H validasi, I dan J obat uji. Sesuai kode kami, pasangan masuk uji HANYA jika "
            "KEDUA obatnya obat uji — blok merah kecil di pojok kanan bawah. Semua kotak abu-abu "
            "bertanda silang adalah pasangan nyebrang — satu latih, satu uji — dan semuanya DIBUANG "
            f"agar nol obat bocor. Efeknya di kanan bawah: {fint(COLD['train_rows'])} baris latih "
            f"berbanding {fint(COLD['test_rows'])} baris uji, jujur mewakili obat baru."
        )),
        ("Aisha", (
            "Ketiga, scaffold split. Pasangan nyebrang tetap dibuang, tetapi obat dikelompokkan "
            "dulu berdasarkan keluarga kerangka molekul atau Bemis-Murcko scaffold. Di kiri ada "
            "empat kerangka cincin berbeda: satu keluarga utuh harus masuk sisi yang sama dan tidak "
            "boleh pecah. Di grid kanan terlihat garis hitam pemisah antarkeluarga, dengan seluruh "
            f"Kerangka 4 masuk blok uji, menghasilkan {fint(SCAF['train_rows'])} baris latih dan "
            f"{fint(SCAF['test_rows'])} baris uji — seperti ujian dengan keluarga molekul baru."
        )),
        ("Aisha", (
            "Tabel ini merangkum ketiganya. Random membagi pasangan seperti soal latihan diacak, "
            f"AUROC kami {fnum(RAND['auroc'])}. Cold-start membagi obat tanpa tumpang tindih, "
            f"skornya {fnum(COLD['auroc'])}. Scaffold membagi keluarga kerangka, paling sulit, "
            f"skornya {fnum(SCAF['auroc'])}. Patokan utama kami adalah cold-start rata-rata lima "
            "seed karena paling jujur untuk obat baru. Berikutnya Kenny akan menjelaskan cara kerja "
            "model dan kenapa angka random split menipu."
        )),
        ("Kenny", (
            "Terima kasih, Aisha. Model PharmaGNN bekerja dalam enam langkah sederhana. Di fase "
            "biru, langkah satu sampai tiga memproses obat A dan B terpisah memakai bobot yang sama: "
            "pertama, SMILES menjadi graf atom; kedua, lewat tiga lapis GATv2 setiap atom ngobrol "
            "dengan tetangganya agar paham lingkungan kimianya; ketiga, seluruh atom diringkas "
            "menjadi empat gugus penting per obat. Barulah di fase merah kedua obat bertemu: keempat, "
            "gugus A dan B saling lirik lewat cross-attention; kelima, digabung secara simetris; "
            f"keenam, keluar peluang nol sampai satu. Modelnya ringan, {fint(DEMO['params']['total'])} "
            f"parameter, dan memberi peluang {fnum(DEMO['prob'], 3)} untuk Warfarin plus Aspirin."
        )),
        ("Kenny", (
            "Satu sifat wajib model interaksi obat adalah simetri: urutan input tidak boleh mengubah "
            "prediksi. Minum Warfarin lalu Aspirin sama persis dengan Aspirin lalu Warfarin. "
            "Lihat dua jalur di atas: saat kedua obat ditukar, skor dari PharmaGNN tetap sama persis, "
            f"{fnum(DEMO['prob'], 3)}, sehingga f(A, B) sama dengan f(B, A). Kami menguncinya di rumus "
            "gabungan memakai perkalian elemen dan selisih mutlak. Seperti contoh angka di kanan bawah: "
            "tiga kali tujuh sama dengan tujuh kali tiga, dan selisih mutlaknya sama-sama empat — "
            "dijamin penuh oleh matematika."
        )),
        ("Kenny", (
            "Ini hasil evaluasi utama dalam metrik AUROC: nol koma lima artinya menebak seperti "
            "lempar koin, sedangkan satu koma nol selalu benar membedakan interaksi dan non-interaksi. "
            "Batang merah adalah PharmaGNN kami, batang abu-abu pembanding ECFP4 plus XGBoost, dan "
            "garis tipis di puncak menunjukkan variasi antar-seed. Di cold-start lima seed kami "
            f"{fnum(COLD['auroc'])} melawan XGBoost {fnum(XGB['cold_start']['auroc'])}; di scaffold "
            f"lima seed kami {fnum(SCAF['auroc'])} melawan {fnum(XGB['scaffold']['auroc'])}. Di kanan, "
            f"random split tiga seed mencapai {fnum(RAND['auroc'])}; XGBoost sengaja dikosongkan "
            "karena fokus uji kami di obat baru."
        )),
        ("Kenny", (
            f"Kalau random split bisa dapat {fnum(RAND['auroc'])}, kenapa kami bilang angka itu menipu? "
            "Lihat diagram kecil di kiri: obat populer yang punya banyak koneksi cenderung selalu "
            "berinteraksi. Kami menguji baseline hitung-popularitas obat tanpa melihat struktur kimia "
            f"sama sekali, dihitung di seluruh tabel — hasilnya sudah meraih AUROC {fnum(DEGREE_ONLY)} "
            "pada batang kuning! Di random split, obat populer hadir di latih dan uji sehingga mudah "
            f"dihafal. Maka angka jujur untuk obat baru adalah cold-start, {fnum(COLD['auroc'])}. "
            "Selanjutnya Vaurolla akan mengulas batasan dan pengembangan proyek kami."
        )),
        ("Vaurolla", (
            "Terima kasih, Kenny. Kami juga mencatat tiga keterbatasan secara jujur. Pertama, "
            f"selisih cold-start kami plus {fnum(WELCH['difference'])} di atas XGBoost belum signifikan "
            f"secara statistik, dengan t {fnum(WELCH['t'], 3)} di bawah batas {fnum(WELCH_CRIT, 3)}. "
            "Namun pada uji terpisah memakai bag 5 seed (42 sampai 46), korelasi error keduanya "
            f"hanya {fnum(ENS['err_corr'], 2)}, sehingga gabungan lima puluh lima puluh naik ke "
            f"{fnum(ENS['blend'])}. Kedua, pada data eksternal TwoSides, MIMIC, dan FAERS skornya "
            "sekitar nol koma lima karena label DrugBank berbeda dari efek samping nyata pasien. "
            f"Ketiga, error kalibrasi ECE cold-start masih {fnum(CAL['cold_start']['ece'], 3)} — "
            "tanda model terlalu percaya diri di obat baru."
        )),
        ("Vaurolla", (
            "Dari batasan itu kami lanjut ke dua pengembangan. Di panel kiri, model menebak jenis "
            f"interaksi dari 86 kelas: pada cold-start, top-1 mencapai {fnum(MC_COLD['top1'], 3)} "
            f"dan top-3 mencapai {fnum(MC_COLD['top3'], 3)} atau sekitar 70 persen — pembanding random "
            f"top-1 di {fnum(MC_RAND['top1'], 3)}. Di panel kanan, kami menggabungkan fitur molekul "
            f"dengan data pasien MIMIC-IV sebanyak {fint(MM['admissions'])} admisi dan "
            f"{fint(MM['total_patients'])} pasien, dipisah ketat per pasien. Hasilnya jelas: molekul "
            f"saja {fnum(MM_ABL['mol_only']['test_auroc_mean'])}, pasien saja "
            f"{fnum(MM_ABL['patient_only']['test_auroc_mean'])}, dan hybrid gabungan naik ke "
            f"{fnum(MM_ABL['hybrid_gated']['test_auroc_mean'])}."
        )),
        ("Vaurolla", (
            "Kami juga membungkus model ini menjadi prototipe aplikasi cek obat untuk orang awam "
            "seperti tampilan ponsel di kanan. Tahap pertama memakai model GNN versi ONNX untuk "
            f"menghitung peluang dari struktur kimia, dengan kecepatan sekitar {fnum(ONNX_MS, 2)} "
            "milidetik per pasangan di satu thread CPU laptop tanpa GPU. Tahap kedua menambahkan "
            "penyesuaian usia, ginjal, dan genotipe CYP. Perlu kami tegaskan, bobot tahap kedua ini "
            "diambil dari literatur dan belum divalidasi secara klinis, sehingga aplikasi ini murni "
            "prototipe edukasi dan bukan pengganti dokter."
        )),
        ("Vaurolla", (
            "Sebagai penutup, ada tiga pelajaran utama dari proyek PharmaGNN. Pertama, cara menguji "
            f"menentukan arti angka: random {fnum(RAND['auroc'])} mudah menipu, sedangkan cold-start "
            f"{fnum(COLD['auroc'])} jauh lebih jujur untuk obat baru. Kedua, GNN melengkapi baseline "
            "tradisional seperti XGBoost — walau belum unggul signifikan sendirian, gabungannya "
            "lebih kuat. Ketiga, lompatan performa berikutnya ada pada konteks klinis pasien, terbukti "
            f"di fusi MIMIC-IV yang naik dari {fnum(MM_ABL['mol_only']['test_auroc_mean'])} ke "
            f"{fnum(MM_ABL['hybrid_gated']['test_auroc_mean'])}. Terima kasih atas perhatian Pak David "
            "dan teman-teman, kami persilakan jika ada pertanyaan."
        )),
    ]


def estimate_seconds(spoken_text, is_handoff=False):
    words = len(spoken_text.split())
    extra = SLIDE_PAUSE_SEC + (HANDOFF_PAUSE_SEC if is_handoff else 0)
    return round(words / WPM * 60 + extra)


def write_script_markdown(notes_list):
    """Tulis NASKAH_PRESENTASI.md dengan estimasi detik per slide & subtotal pembicara."""
    per_slide = []
    by_speaker = {}
    prev_sp = None
    for idx, (sp, body) in enumerate(notes_list, start=1):
        handoff = (prev_sp is not None and sp != prev_sp)
        sec = estimate_seconds(body, is_handoff=handoff)
        per_slide.append((idx, sp, sec, body))
        by_speaker[sp] = by_speaker.get(sp, 0) + sec
        prev_sp = sp

    total_sec = sum(sec for _, _, sec, _ in per_slide)
    total_min, rem_sec = divmod(total_sec, 60)

    lines = [
        "# Naskah Presentasi UAS Kelas · PharmaGNN (15 Menit)",
        "",
        f"Total estimasi: **≈ {total_min} menit {rem_sec:02d} detik** ({total_sec} detik) "
        f"pada kecepatan bicara kelas {WPM} kata/menit + jeda klik/pergantian pembicara "
        "(sisakan ~1 menit buffer dari alokasi 15 menit).",
        "",
        "## Pembagian Waktu 4 Pembicara",
        "",
        "| Pembicara | Slide | Estimasi Waktu |",
        "| --- | --- | --- |",
    ]
    for sp in ("Amanda", "Aisha", "Kenny", "Vaurolla"):
        s_nums = [idx for idx, s_sp, _, _ in per_slide if s_sp == sp]
        sec = by_speaker.get(sp, 0)
        m, s_rem = divmod(sec, 60)
        lines.append(f"| {sp} | Slide {s_nums[0]}–{s_nums[-1]} ({len(s_nums)} slide) | {m} menit {s_rem:02d} detik ({sec} dtk) |")

    lines.extend([
        "",
        "> Catatan: Teks di bawah identik dengan speaker notes pada tiap slide di "
        "`PharmaGNN_UAS_Presentasi.pptx`. Dihasilkan otomatis oleh `build_kelas_deck.py`.",
        "",
    ])

    for idx, sp, sec, body in per_slide:
        title = SLIDE_META[idx][0]
        lines.append(f"## Slide {idx} · {title} — {sp} (~{sec} detik)")
        lines.append("")
        lines.append(body)
        lines.append("")

    SCRIPT.write_text("\n".join(lines), encoding="utf-8")
    return total_sec, by_speaker


def main():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    for idx, builder in enumerate(SLIDE_BUILDERS, start=1):
        builder(prs, idx)

    notes_list = build_notes()
    assert len(prs.slides) == len(notes_list) == TOTAL_SLIDES, (
        f"Slide count mismatch: {len(prs.slides)} vs {len(notes_list)}"
    )

    for slide, (_, body) in zip(prs.slides, notes_list):
        slide.notes_slide.notes_text_frame.text = body

    prs.save(OUT)
    total_sec, by_speaker = write_script_markdown(notes_list)
    m, s_rem = divmod(total_sec, 60)
    print(f"saved {OUT} ({TOTAL_SLIDES} slides)")
    print(f"saved {SCRIPT} (total ~{m}m{s_rem:02d}s = {total_sec}s)")
    for sp, sec in by_speaker.items():
        sm, ss = divmod(sec, 60)
        print(f"  {sp:9s}: {sm}m{ss:02d}s ({sec}s)")


if __name__ == "__main__":
    main()
