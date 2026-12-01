#!/usr/bin/env python3
"""Build the short UTS progress deck (10 slides) for IF542.

Numbers come from runs_kaggle/eval_metrics.json, runs_kaggle/*/summary.json,
runs_kaggle/onnx_latency.json, runs_kaggle/baseline_ecfp4_xgb.json and
docs/progress_parts/05_model_evaluation_results.md §3.3.
Run with system python3 (needs python-pptx).
"""
import json
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from reporting_metrics import load_seed_variance

# Chart series read the sweeps; the results slide used to plot the literals
# (0.9493, 0.7408, 0.6660) under the label "3 seed". Chart data labels do not
# survive pptx -> PDF text extraction, so tools/scan_retracted_claims.py cannot
# see a stale number here -- only sourcing it can keep it honest.
SV = load_seed_variance()
BASELINE = json.loads(
    (ROOT / "runs_kaggle" / "baseline_ecfp4_xgb_seeds.json").read_text(
        encoding="utf-8"))
# The random-split control was deliberately not reseeded: the open question
# lives on the entity splits, so its single published 0.8864 still stands.
BASELINE_RANDOM_AUROC = 0.8864
OUT = HERE / "PharmaGNN_Progres_UTS.pptx"
VIDEO = HERE / "demo_app.mp4"
POSTER = HERE / "demo_poster.png"
SCRIPT = HERE / "NASKAH_PRESENTASI.md"

# Palette matches the demo app (cream + rust).
CANVAS = RGBColor(0xFB, 0xF8, 0xF2)
INK = RGBColor(0x1F, 0x1B, 0x16)
MUTED = RGBColor(0x6B, 0x62, 0x59)
LINE = RGBColor(0xE6, 0xDE, 0xD2)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xF3, 0xEC, 0xE1)
RUST = RGBColor(0xB4, 0x47, 0x2A)
GREEN = RGBColor(0x2F, 0x6B, 0x4F)
AMBER = RGBColor(0xB7, 0x79, 0x1F)
STONE = RGBColor(0xB9, 0xAE, 0xA0)

HEAD = "Georgia"
BODY = "Calibri"
W, H = Inches(13.333), Inches(7.5)
MX = Inches(0.8)
TOTAL = 10


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.15):
    """Add a text box. `runs` is a str or a list of paragraphs (str or (str, overrides))."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        content, opts = (para, {}) if isinstance(para, str) else para
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(opts.get("after", 6))
        r = p.add_run()
        r.text = content
        f = r.font
        f.name = opts.get("font", font)
        f.size = Pt(opts.get("size", size))
        f.bold = opts.get("bold", bold)
        f.color.rgb = opts.get("color", color)
    return box


def rect(slide, x, y, w, h, fill=CARD, line=LINE, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    return s


def new_slide(prs, n, eyebrow, title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=CANVAS, line=None)
    text(s, MX, Inches(0.55), Inches(10), Inches(0.3), eyebrow.upper(), size=11, color=RUST, bold=True)
    text(s, MX, Inches(0.85), Inches(11.7), Inches(0.9), title, size=30, font=HEAD)
    text(s, MX, Inches(7.0), Inches(8), Inches(0.25), "PharmaGNN · Progres UTS IF542", size=10, color=MUTED)
    text(s, W - MX - Inches(1), Inches(7.0), Inches(1), Inches(0.25), f"{n} / {TOTAL}",
         size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def card(slide, x, y, w, h, label, value, caption, accent=RUST):
    rect(slide, x, y, w, h)
    rect(slide, x, y, Inches(0.07), h, fill=accent, line=None)
    text(slide, x + Inches(0.3), y + Inches(0.22), w - Inches(0.5), Inches(0.3), label.upper(),
         size=10.5, color=MUTED, bold=True)
    text(slide, x + Inches(0.3), y + Inches(0.5), w - Inches(0.5), Inches(0.7), value, size=28, font=HEAD)
    text(slide, x + Inches(0.3), y + Inches(1.2), w - Inches(0.5), h - Inches(1.3), caption, size=13, color=MUTED)


def bullets(slide, x, y, w, h, items, size=15, marker="•", color=INK):
    return text(slide, x, y, w, h, [(f"{marker}  {it}", {"after": 9}) for it in items], size=size, color=color)


def slide_cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=CANVAS, line=None)
    rect(s, 0, 0, Inches(0.25), H, fill=RUST, line=None)
    text(s, MX, Inches(0.9), Inches(11), Inches(0.3),
         "LAPORAN PROGRES UTS · IF542 DEEP LEARNING · UNIVERSITAS MULTIMEDIA NUSANTARA",
         size=11, color=RUST, bold=True)
    text(s, MX, Inches(1.6), Inches(11), Inches(1.2), "PharmaGNN", size=60, font=HEAD)
    text(s, MX, Inches(2.75), Inches(10.5), Inches(1.1),
         "Prediksi interaksi dua obat dari struktur molekulnya, memakai Graph Neural Network",
         size=22, color=MUTED, font=HEAD)
    team = [("Amanda Aliyah", "00000135964"), ("Aisha Reissani Sopyan", "00000136172"),
            ("Kenny Valent Winalda Sembiring", "00000136177"), ("Vaurolla Az Zahra", "00000139045")]
    for i, (name, nim) in enumerate(team):
        x = MX + Inches(2.95) * i
        rect(s, x, Inches(4.5), Inches(2.75), Inches(0.03), fill=LINE, line=None)
        text(s, x, Inches(4.65), Inches(2.75), Inches(0.6), name, size=14, bold=True)
        text(s, x, Inches(5.25), Inches(2.75), Inches(0.3), nim, size=12, color=MUTED)
    text(s, MX, Inches(6.3), Inches(8), Inches(0.6),
         ["Dosen: Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.",
          ("github.com/KennyUMN/molecular-gnn-ddi", {"color": MUTED, "size": 12})], size=13)


def slide_problem(prs):
    s = new_slide(prs, 2, "Masalah & tujuan", "Pasien lansia sering minum banyak obat sekaligus")
    text(s, MX, Inches(1.9), Inches(5.6), Inches(3.5), [
        ("Interaksi obat (drug–drug interaction, DDI) bisa memicu perdarahan, gagal ginjal, atau gangguan irama jantung.",
         {"after": 14}),
        ("1.706 obat di dataset sudah menghasilkan ±1,45 juta kemungkinan pasangan. Menguji semuanya di lab tidak realistis.",
         {"after": 14}),
    ], size=17)
    x = Inches(7.0)
    text(s, x, Inches(1.9), Inches(5.5), Inches(0.3), "TUJUAN PROYEK", size=11, color=RUST, bold=True)
    goals = [("1", "Model GNN yang membaca graf atom dua obat dan mengeluarkan peluang interaksi."),
             ("2", "Diuji jujur pada obat yang tidak muncul saat training (cold-start)."),
             ("3", "Cukup kecil dan cepat untuk dipakai di aplikasi cek obat.")]
    for i, (n, g) in enumerate(goals):
        y = Inches(2.35) + Inches(1.15) * i
        rect(s, x, y, Inches(5.5), Inches(1.0))
        text(s, x + Inches(0.25), y, Inches(0.5), Inches(1.0), n, size=26, font=HEAD, color=RUST,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + Inches(0.85), y, Inches(4.5), Inches(1.0), g, size=15, anchor=MSO_ANCHOR.MIDDLE)


def slide_data(prs):
    s = new_slide(prs, 3, "Dataset & pre-processing", "382.804 pasangan obat dari TDC (DrugBank)")
    cw = Inches(3.75)
    card(s, MX, Inches(1.85), cw, Inches(1.85), "Pasangan", "382.804",
         "191.402 positif · 191.402 negatif (sampling, seed 42)")
    card(s, MX + cw + Inches(0.2), Inches(1.85), cw, Inches(1.85), "Obat unik", "1.706",
         "DrugBank, mayoritas molekul kecil. 1 SMILES gagal → 382.545 baris terpakai", accent=AMBER)
    card(s, MX + (cw + Inches(0.2)) * 2, Inches(1.85), cw, Inches(1.85), "Fitur atom", "24 dimensi",
         "Jenis unsur, hibridisasi, derajat, muatan, aromatik, jumlah H (RDKit)", accent=GREEN)

    text(s, MX, Inches(4.0), Inches(11), Inches(0.3), "TIGA CARA SPLIT DATA", size=11, color=RUST, bold=True)
    rows = [("Random", "Pasangan diacak 80/10/10. Obat yang sama bisa muncul di train dan test.", "38.488", "Mudah"),
            ("Scaffold", "Kerangka cincin (Bemis–Murcko) di test tidak ada di train.", "10.979", "Sulit"),
            ("Cold-start", "Obat di test sama sekali tidak muncul saat training.", "3.493", "Paling realistis")]
    for i, (name, desc, n, tag) in enumerate(rows):
        y = Inches(4.4) + Inches(0.75) * i
        rect(s, MX, y, Inches(11.7), Inches(0.65))
        text(s, MX + Inches(0.25), y, Inches(1.6), Inches(0.65), name, size=15, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, MX + Inches(1.9), y, Inches(6.9), Inches(0.65), desc, size=14, anchor=MSO_ANCHOR.MIDDLE)
        text(s, MX + Inches(8.9), y, Inches(1.4), Inches(0.65), f"test {n}", size=13, color=MUTED,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, MX + Inches(10.2), y, Inches(1.35), Inches(0.65), tag, size=13, color=RUST, bold=True,
             anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT)


def slide_model(prs):
    s = new_slide(prs, 4, "Arsitektur", "Dua obat masuk, satu peluang interaksi keluar")
    steps = [("Input", "SMILES obat A & B\n→ graf atom 24D"),
             ("Encoder", "GATv2 ×3, hidden 64\nbobot dibagi (Siamese)"),
             ("Pooling", "Soft pooling\nK = 4 substruktur"),
             ("Cross-attention", "A ↔ B dua arah\n4 head"),
             ("Fusion", "[A⊙B ‖ |A−B|]\nf(A,B) = f(B,A)")]
    bw, gap, y = Inches(2.15), Inches(0.24), Inches(2.0)
    for i, (t, d) in enumerate(steps):
        x = MX + (bw + gap) * i
        rect(s, x, y, bw, Inches(1.7), fill=TINT if i == 0 else CARD)
        text(s, x + Inches(0.2), y + Inches(0.2), bw - Inches(0.4), Inches(0.4), t, size=16, bold=True, color=RUST)
        text(s, x + Inches(0.2), y + Inches(0.65), bw - Inches(0.4), Inches(1.0), d, size=13)
        if i < len(steps) - 1:
            text(s, x + bw, y, gap, Inches(1.7), "›", size=22, color=STONE, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX, Inches(3.85), Inches(11.7), Inches(0.4),
         "Stage 1 · 118.021 parameter · BCE loss · AdamW lr 1e-3 · batch 256 · early stopping · Kaggle T4",
         size=13, color=MUTED)

    y2 = Inches(4.55)
    rect(s, MX, y2, Inches(11.7), Inches(2.1))
    rect(s, MX, y2, Inches(0.07), Inches(2.1), fill=AMBER, line=None)
    text(s, MX + Inches(0.35), y2 + Inches(0.25), Inches(4), Inches(0.3), "STAGE 2 · PROFIL PASIEN",
         size=11, color=AMBER, bold=True)
    text(s, MX + Inches(0.35), y2 + Inches(0.6), Inches(5.4), Inches(1.4),
         "logit(risiko) = logit(skor Stage 1) + Δusia + Δginjal + Δgenotipe CYP + Δjantung + Δherbal",
         size=16, font=HEAD)
    text(s, MX + Inches(6.2), y2 + Inches(0.6), Inches(5.2), Inches(1.4), [
        "Δusia dari data FAERS (6 pasangan obat). Delta lain masih aturan tangan.",
        ("Status: belum divalidasi, dan penalti belum bergantung pada pasangan obatnya.", {"color": RUST}),
    ], size=14)


def style_chart(ch):
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    ch.legend.font.color.rgb = INK
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0.5, 1.0, 0.1
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = "0.0"
    va.tick_labels.number_format_is_linked = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(13)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = LINE
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.000", False
    dl.font.size = Pt(11)
    dl.font.color.rgb = INK
    for ser, col in zip(plot.series, (RUST, STONE)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col


def slide_results(prs):
    s = new_slide(prs, 5, "Hasil evaluasi", "Makin sulit split-nya, makin turun skornya")
    data = CategoryChartData()
    data.categories = ["Random", "Cold-start", "Scaffold"]
    seeds = SV["cold_start"]["auroc"]["n"]
    data.add_series(f"PharmaGNN ({seeds} seed)",
                    (SV["random"]["auroc"]["mean"],
                     SV["cold_start"]["auroc"]["mean"],
                     SV["scaffold"]["auroc"]["mean"]))
    data.add_series("ECFP4 + XGBoost",
                    (BASELINE_RANDOM_AUROC,
                     BASELINE["cold_start"]["auroc_mean"],
                     BASELINE["scaffold"]["auroc_mean"]))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, MX, Inches(1.8), Inches(6.6), Inches(4.7), data)
    style_chart(gf.chart)
    text(s, MX, Inches(6.55), Inches(6.6), Inches(0.3), "AUROC pada test set", size=11, color=MUTED)

    x, w = Inches(7.8), Inches(4.75)
    text(s, x, Inches(1.85), w, Inches(0.3), "DETAIL (SEED 42)", size=11, color=RUST, bold=True)
    hdr = ("Split", "AUROC", "AUPRC", "F1")
    rows = [("Random", "0,949", "0,948", "0,877"), ("Cold-start", "0,762", "0,760", "0,670"),
            ("Scaffold", "0,661", "0,598", "0,469")]
    tbl = s.shapes.add_table(4, 4, x, Inches(2.2), w, Inches(1.6)).table
    for c, wid in enumerate((1.55, 1.05, 1.05, 1.1)):
        tbl.columns[c].width = Inches(wid)
    for r, row in enumerate([hdr] + rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = TINT if r == 0 else CARD
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size, p.font.name = Pt(13), BODY
            p.font.bold = r == 0
            p.font.color.rgb = INK
    text(s, x, Inches(4.1), w, Inches(0.3), "DIULANG 3 SEED (42, 43, 44)", size=11, color=RUST, bold=True)
    text(s, x, Inches(4.45), w, Inches(1.0), [
        "Cold-start AUROC  0,756 ± 0,007",
        "Scaffold AUROC  0,679 ± 0,016",
    ], size=16, font=HEAD)
    text(s, x, Inches(5.4), w, Inches(1.3),
         "Random split terlalu mudah, karena obat yang sama ada di train dan test. "
         "Cold-start adalah angka yang paling jujur.", size=13, color=MUTED)


def slide_deploy(prs):
    s = new_slide(prs, 6, "Deployment", "Model kecil, cepat di CPU biasa")
    cw = Inches(3.75)
    card(s, MX, Inches(1.9), cw, Inches(2.0), "Ukuran ONNX FP32", "815 KB", "118.021 parameter")
    card(s, MX + cw + Inches(0.2), Inches(1.9), cw, Inches(2.0), "Inferensi per pasangan", "0,21 ms",
         "ONNX Runtime, CPU 1 thread, Apple Silicon. ±4.850 pasangan/detik", accent=GREEN)
    card(s, MX + (cw + Inches(0.2)) * 2, Inches(1.9), cw, Inches(2.0), "Unit test", "728 lulus",
         "pytest: data, model, modul klinis, API", accent=AMBER)
    text(s, MX, Inches(4.3), Inches(11.7), Inches(0.3), "YANG PERLU DICATAT", size=11, color=RUST, bold=True)
    bullets(s, MX, Inches(4.7), Inches(11.7), Inches(2.2), [
        "0,21 ms hanya waktu model. Lewat API end-to-end (termasuk SMILES → graf) sekitar 6–8 ms.",
        "Export INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4); yang dilayani API tetap FP32. Kegagalan MatMulInteger hanya pada artefak jit-trace lama.",
        "Server demo memakai http.server bawaan Python, berjalan lokal, tanpa autentikasi.",
    ], size=15)


def slide_demo(prs):
    s = new_slide(prs, 7, "Demo", "Aplikasi cek obat untuk orang awam")
    vh = Inches(4.95)
    vw = int(vh * 824 / 1784)
    vx = MX + Inches(0.4)
    frame = rect(s, vx - Inches(0.12), Inches(1.68), vw + Inches(0.24), vh + Inches(0.24), fill=INK, line=None,
                 shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    frame.adjustments[0] = 0.06
    s.shapes.add_movie(str(VIDEO), vx, Inches(1.8), vw, vh, poster_frame_image=str(POSTER), mime_type="video/mp4")
    x = Inches(5.0)
    text(s, x, Inches(1.9), Inches(7.4), Inches(0.3), "ALUR DI VIDEO", size=11, color=RUST, bold=True)
    steps = ["Ketik atau pilih obat: Warfarin + Aspirin",
             "Isi profil pasien (boleh dilewati): usia 68",
             "Tekan “Cek 2 obat sekarang”",
             "Hasil: Berbahaya, 96 dari 100, dengan alasan yang mudah dibaca"]
    for i, st in enumerate(steps):
        y = Inches(2.3) + Inches(0.7) * i
        text(s, x, y, Inches(0.5), Inches(0.6), str(i + 1), size=22, font=HEAD, color=RUST)
        text(s, x + Inches(0.55), y + Inches(0.05), Inches(6.8), Inches(0.6), st, size=16)
    rect(s, x, Inches(5.3), Inches(7.4), Inches(1.4), fill=TINT, line=None)
    text(s, x + Inches(0.25), Inches(5.42), Inches(6.9), Inches(1.2), [
        ("Catatan", {"bold": True, "color": RUST, "size": 13}),
        "Warfarin + Aspirin ada di tabel aturan kurasi kami (skor dasar 0,94); skor GNN mentahnya 0,885. "
        "Pasangan lain dinilai murni oleh model.",
    ], size=13)


def slide_status(prs):
    s = new_slide(prs, 8, "Status", "Sudah jalan vs. belum")
    col = Inches(5.75)
    done = ["Pipeline data: SMILES → graf, 3 cara split",
            "Training 3 split di Kaggle + evaluasi lengkap",
            "Ulang 3 seed untuk cold-start & scaffold",
            "Baseline pembanding ECFP4 + XGBoost",
            "Export ONNX FP32 + uji kecepatan",
            "Aplikasi demo + API lokal, 728 unit test lulus"]
    todo = ["Penjelasan model (saliency) belum diuji ke pola kimia acuan",
            "Stage 2 (profil pasien) belum divalidasi, penalti belum per pasangan",
            "Di split scaffold GNN baru setara baseline",
            "Random split baru 1 seed, skornya masih naik di epoch 30",
            "Export INT8 berhasil (dynamo)",
            "Data MIMIC-IV penuh menunggu pelatihan CITI selesai"]
    for i, (head, items, accent, mark) in enumerate([("SUDAH JALAN", done, GREEN, "✓"),
                                                     ("BELUM / KENDALA", todo, RUST, "–")]):
        x = MX + (col + Inches(0.2)) * i
        rect(s, x, Inches(1.85), col, Inches(4.3))
        rect(s, x, Inches(1.85), col, Inches(0.07), fill=accent, line=None)
        text(s, x + Inches(0.3), Inches(2.1), col, Inches(0.3), head, size=12, color=accent, bold=True)
        bullets(s, x + Inches(0.3), Inches(2.55), col - Inches(0.6), Inches(4.0), items, size=15, marker=mark)


def slide_lessons(prs):
    s = new_slide(prs, 9, "Pelajaran", "Skor tinggi belum tentu model pintar")
    items = [("Random split menipu.",
              "Obat yang sama ada di train dan test. Model bisa menghafal identitas obat, "
              "jadi baseline sederhana pun dapat 0,89."),
             ("Selalu pasang baseline.",
              "Tanpa XGBoost kami tidak akan tahu bahwa di scaffold GNN belum unggul."),
             ("Ulang dengan beberapa seed.",
              "Skor scaffold 0,661 di seed 42 ternyata 0,679 ± 0,016. Satu angka saja bisa menyesatkan.")]
    for i, (h, d) in enumerate(items):
        y = Inches(1.95) + Inches(1.6) * i
        text(s, MX, y, Inches(0.8), Inches(1.0), f"0{i + 1}", size=34, font=HEAD, color=RUST)
        text(s, MX + Inches(1.1), y + Inches(0.05), Inches(10.5), Inches(1.4),
             [(h, {"size": 20, "font": HEAD, "after": 4}), (d, {"size": 15, "color": MUTED})])


def slide_plan(prs):
    s = new_slide(prs, 10, "Rencana sampai UAS", "Empat hal yang akan kami kerjakan")
    plan = [("Uji penjelasan model",
             "Cocokkan atom penting hasil saliency dengan 10 motif SMARTS CYP450, lalu ukur hit rate-nya."),
            ("Perbaiki generalisasi scaffold",
             "Eksperimen fitur ikatan dan regularisasi; target mengungguli baseline XGBoost."),
            ("Validasi Stage 2",
             "Buat penalti bergantung pada pasangan obat; uji ke data MIMIC-IV setelah CITI selesai."),
            ("Rapikan eksperimen", "Tambah seed, latih random split lebih lama, dan tulis laporan akhir.")]
    cw, ch = Inches(5.75), Inches(1.95)
    for i, (h, d) in enumerate(plan):
        x = MX + (cw + Inches(0.2)) * (i % 2)
        y = Inches(1.9) + (ch + Inches(0.2)) * (i // 2)
        rect(s, x, y, cw, ch)
        text(s, x + Inches(0.3), y + Inches(0.25), Inches(0.6), Inches(0.6), str(i + 1), size=26, font=HEAD,
             color=RUST)
        text(s, x + Inches(0.9), y + Inches(0.3), cw - Inches(1.2), ch - Inches(0.4),
             [(h, {"size": 18, "bold": True, "after": 6}), (d, {"size": 14, "color": MUTED})])
    text(s, MX, Inches(6.35), Inches(11.7), Inches(0.5), "Terima kasih — silakan bertanya.",
         size=20, font=HEAD, color=RUST)


def speaker_notes():
    """Slide-by-slide script from NASKAH_PRESENTASI.md (one '## Slide N' section each)."""
    body = SCRIPT.read_text(encoding="utf-8").split("\n---\n")[0]
    sections = re.split(r"^## Slide \d+ .*$", body, flags=re.M)[1:]
    return [sec.strip() for sec in sections]


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    slide_cover(prs)
    for build in (slide_problem, slide_data, slide_model, slide_results, slide_deploy,
                  slide_demo, slide_status, slide_lessons, slide_plan):
        build(prs)
    notes = speaker_notes()
    assert len(prs.slides) == len(notes) == TOTAL
    for slide, note in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = note
    prs.save(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
