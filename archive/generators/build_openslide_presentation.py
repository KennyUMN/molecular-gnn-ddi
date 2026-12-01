#!/usr/bin/env python3
"""Script Rekonstruksi Presentasi PowerPoint PharmaGNN IF542 Deep Learning UMN.

Menerapkan Prinsip Open-Slide & PPTX Deck Authoring:
- Kanvas Widescreen 16:9 (13.333 x 7.500 inci).
- Disiplin Vertical Budget: Margin tepi >= 0.85", tinggi elemen terukur tanpa clipping.
- Tipografi Terstruktur:
    Hero Title: 36 pt Bold
    Slide Heading: 20-22 pt Bold
    Eyebrow: 10.5 pt Bold Uppercase
    Body Text: 9.5-11.5 pt (Line spacing 1.25)
    Metric Number: 26-36 pt Bold
    Caption / Footnote: 8-9 pt
- Palet Warna: Academic Charcoal & Slate (Tanpa AI-slop Blue):
    Canvas Light: #F8FAFC, Canvas Dark (Cover): #18181B
    Card White: #FFFFFF, Card Subtle: #F8FAFC
    Border Hairline: #E2E8F0, Border Dark: #3F3F46
    Text Primary: #0F172A, Text Secondary: #64748B
    Aksen: Emerald #059669, Amber #D97706, Crimson #DC2626
- Speaker Notes Manusiawi & Alami di Setiap 12 Slide (slide.notes_slide.notes_text_frame.text).
- 7 Kebutuhan Akademis Wajib Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.
- 4 Mahasiswa Lengkap dengan NIM (empat nama, tanpa penulis tunggal).
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

OUTPUT_PPTX = "/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_Presentasi_Progres_IF542.pptx"

# ==============================================================================
# PALET WARNA ACADEMIC CHARCOAL (ANTI-AI-SLOP BLUE)
# ==============================================================================
C_CANVAS_LIGHT = RGBColor(248, 250, 252)   # #F8FAFC
C_CANVAS_DARK  = RGBColor(24, 24, 27)      # #18181B - Onyx
C_CARD_WHITE   = RGBColor(255, 255, 255)   # #FFFFFF
C_CARD_SUBTLE  = RGBColor(248, 250, 252)   # #F8FAFC
C_CARD_MUTED   = RGBColor(241, 245, 249)   # #F1F5F9 - Slate 100
C_CARD_DARK    = RGBColor(30, 30, 34)      # #1E1E22
C_CARD_DARK_2  = RGBColor(39, 39, 42)      # #27272A

C_BORDER       = RGBColor(226, 232, 240)   # #E2E8F0 - Hairline Slate
C_BORDER_DARK  = RGBColor(63, 63, 70)     # #3F3F46 - Zinc 700

C_TEXT_PRIMARY = RGBColor(15, 23, 42)      # #0F172A - Deep Charcoal
C_TEXT_MUTED   = RGBColor(100, 116, 139)   # #64748B - Slate Muted
C_TEXT_WHITE   = RGBColor(255, 255, 255)   # #FFFFFF
C_TEXT_LIGHT   = RGBColor(226, 232, 240)   # #E2E8F0

# Aksen Fungsional
C_EMERALD      = RGBColor(5, 150, 105)     # #059669 - Warm Emerald (Success / SOTA)
C_AMBER        = RGBColor(217, 119, 6)     # #D97706 - Amber Warm (Perhatian / Gap)
C_CRIMSON      = RGBColor(220, 38, 38)     # #DC2626 - Crimson (Peringatan / Leakage)

TOTAL_SLIDES = 12


def create_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.500)
    blank_layout = prs.slide_layouts[6]

    def add_bg(slide, color=C_CANVAS_LIGHT):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.500))
        bg.fill.solid()
        bg.fill.fore_color.rgb = color
        bg.line.fill.background()
        return bg

    def add_card(slide, left, top, width, height, bg_color=C_CARD_WHITE, border_color=C_BORDER, border_width=1.0):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = bg_color
        if border_color:
            shape.line.color.rgb = border_color
            shape.line.width = Pt(border_width)
        else:
            shape.line.fill.background()
        return shape

    def add_header(slide, title, eyebrow="IF542 DEEP LEARNING | LAPORAN PROGRES PENELITIAN"):
        # Eyebrow
        k_box = slide.shapes.add_textbox(Inches(0.85), Inches(0.42), Inches(11.633), Inches(0.26))
        tf_k = k_box.text_frame
        tf_k.word_wrap = True
        tf_k.margin_top = tf_k.margin_bottom = tf_k.margin_left = tf_k.margin_right = 0
        pk = tf_k.paragraphs[0]
        pk.text = eyebrow.upper()
        pk.font.size = Pt(10)
        pk.font.bold = True
        pk.font.color.rgb = C_TEXT_MUTED

        # Main Title
        t_box = slide.shapes.add_textbox(Inches(0.85), Inches(0.68), Inches(11.633), Inches(0.52))
        tf_t = t_box.text_frame
        tf_t.word_wrap = True
        tf_t.margin_top = tf_t.margin_bottom = tf_t.margin_left = tf_t.margin_right = 0
        pt = tf_t.paragraphs[0]
        pt.text = title
        pt.font.size = Pt(21)
        pt.font.bold = True
        pt.font.color.rgb = C_TEXT_PRIMARY

        # Hairline Divider
        div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.28), Inches(11.633), Inches(0.015))
        div.fill.solid()
        div.fill.fore_color.rgb = C_BORDER
        div.line.fill.background()

    def add_footer(slide, page_num):
        f_box = slide.shapes.add_textbox(Inches(0.85), Inches(7.02), Inches(11.633), Inches(0.28))
        tf_f = f_box.text_frame
        tf_f.word_wrap = True
        tf_f.margin_top = tf_f.margin_bottom = tf_f.margin_left = tf_f.margin_right = 0
        pf = tf_f.paragraphs[0]
        pf.text = f"PharmaGNN | IF542 Deep Learning UMN | Dosen: Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.                                                  Slide {page_num} dari {TOTAL_SLIDES}"
        pf.font.size = Pt(8.5)
        pf.font.color.rgb = C_TEXT_MUTED

    def set_notes(slide, notes_text):
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.text = notes_text.strip()

    # ==========================================================================
    # SLIDE 1: COVER SLIDE (Hero Dark Minimalist)
    # ==========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    add_bg(s1, C_CANVAS_DARK)

    # Accent hairline bar
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(0.85), Inches(1.8), Inches(0.05))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = C_EMERALD
    top_bar.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.85), Inches(1.15), Inches(11.633), Inches(3.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    tf1.margin_top = tf1.margin_bottom = tf1.margin_left = tf1.margin_right = 0

    p_eye = tf1.paragraphs[0]
    p_eye.text = "LAPORAN PROGRES TUGAS PROYEK | IF542 DEEP LEARNING (MAGISTER KOMPUTER UMN)"
    p_eye.font.size = Pt(10.5)
    p_eye.font.bold = True
    p_eye.font.color.rgb = RGBColor(148, 163, 184) # Slate 400
    p_eye.space_after = Pt(14)

    p_title = tf1.add_paragraph()
    p_title.text = "PharmaGNN: Substructure Cross-Attention GNN untuk DDI"
    p_title.font.size = Pt(34)
    p_title.font.bold = True
    p_title.font.color.rgb = C_TEXT_WHITE
    p_title.space_after = Pt(8)

    p_sub = tf1.add_paragraph()
    p_sub.text = "Prediksi Interaksi Obat: Evaluasi Split Random, Scaffold & Cold-Start, XAI Motif SMARTS CYP450, & Modulasi Klinis (Prototipe)"
    p_sub.font.size = Pt(14)
    p_sub.font.color.rgb = RGBColor(203, 213, 225) # Slate 300
    p_sub.space_after = Pt(14)

    p_inst = tf1.add_paragraph()
    p_inst.text = "Dosen Pengampu: Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.  |  Repositori: https://github.com/KennyUMN/molecular-gnn-ddi"
    p_inst.font.size = Pt(10)
    p_inst.font.color.rgb = RGBColor(148, 163, 184)

    # Card Tim Peneliti Mahasiswa
    team_card = add_card(s1, Inches(0.85), Inches(4.35), Inches(11.633), Inches(0.95), C_CARD_DARK_2, C_BORDER_DARK)
    tf_team = team_card.text_frame
    tf_team.word_wrap = True
    tf_team.margin_top = Inches(0.14)
    tf_team.margin_left = Inches(0.25)
    tf_team.margin_right = Inches(0.25)

    pt_h = tf_team.paragraphs[0]
    pt_h.text = "TIM PENELITI MAHASISWA (4 ANGGOTA):"
    pt_h.font.size = Pt(8.5)
    pt_h.font.bold = True
    pt_h.font.color.rgb = RGBColor(148, 163, 184)

    pt_m = tf_team.add_paragraph()
    pt_m.text = "1. Amanda Aliyah (00000135964)     2. Aisha Reissani Sopyan (00000136172)     3. Kenny Valent Winalda Sembiring (00000136177)     4. Vaurolla Az Zahra (00000139045)"
    pt_m.font.size = Pt(10.5)
    pt_m.font.bold = True
    pt_m.font.color.rgb = C_TEXT_WHITE

    # 4 Key Stat Badges
    stat_badges = [
        ("DATASET TERVALIDASI", "382.804", "Pasangan TDC Seimbang 1:1"),
        ("UKURAN MODEL BINER", "815.4 KB", "ONNX FP32 Ramping (<1 MB)"),
        ("LATENSI INFERENSI CPU", "0.21 ms", "~4.871 Pasangan/Detik (1 thread)"),
        ("AUROC COLD-START (OBAT BARU)", "0.7340 ± 0.0187", "Scaffold 0.6693 ± 0.0281 | Random 0.9493")
    ]
    for i, (b_hdr, b_val, b_sub) in enumerate(stat_badges):
        bx = Inches(0.85 + i * 2.96)
        bw = Inches(2.78)
        by = Inches(5.55)
        bh = Inches(1.35)
        sc = add_card(s1, bx, by, bw, bh, C_CARD_DARK, C_BORDER_DARK)
        tfs = sc.text_frame
        tfs.word_wrap = True
        tfs.margin_top = Inches(0.16)
        tfs.margin_left = Inches(0.20)
        tfs.margin_right = Inches(0.20)

        ps1 = tfs.paragraphs[0]
        ps1.text = b_hdr
        ps1.font.size = Pt(8)
        ps1.font.bold = True
        ps1.font.color.rgb = RGBColor(148, 163, 184)

        ps2 = tfs.add_paragraph()
        ps2.text = b_val
        ps2.font.size = Pt(22)
        ps2.font.bold = True
        ps2.font.color.rgb = C_TEXT_WHITE

        ps3 = tfs.add_paragraph()
        ps3.text = b_sub
        ps3.font.size = Pt(8.5)
        ps3.font.color.rgb = RGBColor(203, 213, 225)

    set_notes(s1, """
Selamat pagi/siang Bapak Dr. David Agustriawan dan rekan-rekan sekalian.
Kami dari kelompok PharmaGNN—beranggotakan Amanda Aliyah, Aisha Reissani Sopyan, Kenny Valent Winalda Sembiring, dan Vaurolla Az Zahra—mempresentasikan progres proyek Deep Learning IF542 berjudul "PharmaGNN: Substructure Cross-Attention Graph Neural Network untuk Prediksi Interaksi Obat (DDI)".

Fokus riset kami menjawab dua tantangan mendasar di bidang DDI saat ini:
Pertama, fenomena Scaffold Leakage di mana benchmark standar overestimate akibat ketergantungan struktur cincin analog.
Kedua, absennya konteks pasien klinis pada model DDI berbasis kimia murni.
Kami menyajikan model berbobot 815 KB berkecepatan 0.21 ms per pasang dengan evaluasi komparatif komprehensif.
""")

    # ==========================================================================
    # SLIDE 2: LATAR BELAKANG & PROBLEM STATEMENT KLINIS
    # ==========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_bg(s2)
    add_header(s2, "Latar Belakang Klinis: Urgensi Penapisan Cepat Interaksi Obat (DDI)",
               "KONTEKS MEDIS & PROBLEM STATEMENT")
    add_footer(s2, 2)

    col2_data = [
        ("Krisis Polifarmasi & Fatalitas",
         "Populasi geriatri dan penderita komorbid (hipertensi, diabetes, jantung) rata-rata menerima 5 hingga 10 jenis obat berbeda secara simultan.\n\n"
         "Interaksi antar-obat yang tidak terdeteksi memicu adverse drug events (ADE) berat: perdarahan gastrointestinal masif, nefrotoksisitas akut, hingga henti jantung aritmik.",
         "4.238", "Laporan Fatal FAERS (dari 29.096 laporan berusia diketahui, 6 pasangan obat)", C_CRIMSON),
        ("Bottleneck Pengujian Basah (Wet Lab)",
         "Dengan 1.706 obat DrugBank, terdapat lebih dari 1,45 juta kemungkinan kombinasi pasangan biner obat.\n\n"
         "Uji laboratorium in-vitro dan in-vivo memerlukan biaya miliaran rupiah per molekul serta waktu berbulan-bulan. Mustahil menguji seluruh kombinasi obat baru secara biologis.",
         ">1,45 Juta", "Kombinasi Pasangan Obat DrugBank", C_AMBER),
        ("Peran & Misi PharmaGNN",
         "Membangun radar in-silico berbasis Graph Neural Network yang cepat, akurat, dan dapat dieksekusi di edge hardware titik layanan medis.\n\n"
         "Mengevaluasi generalisasi ke molekul baru (cold-start dan scaffold split), serta menghubungkan sinyal kimiawi dengan profil klinis pasien.",
         "~5 Menit", "Penapisan 1,45 juta pasangan (0.21 ms/pasang, 1 thread CPU)", C_EMERALD)
    ]

    for i, (title, body, stat_v, stat_l, stat_color) in enumerate(col2_data):
        cx = Inches(0.85 + i * 3.96)
        card = add_card(s2, cx, Inches(1.48), Inches(3.68), Inches(5.30))
        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_top = tf.margin_left = tf.margin_right = Inches(0.24)

        pt = tf.paragraphs[0]
        pt.text = title
        pt.font.size = Pt(13)
        pt.font.bold = True
        pt.font.color.rgb = C_TEXT_PRIMARY
        pt.space_after = Pt(10)

        pb = tf.add_paragraph()
        pb.text = body
        pb.font.size = Pt(9.5)
        pb.font.color.rgb = C_TEXT_PRIMARY
        pb.line_spacing = 1.25

        # Stat Card at Bottom
        sb = add_card(s2, cx + Inches(0.20), Inches(5.42), Inches(3.28), Inches(1.15), C_CARD_MUTED, C_BORDER)
        tfs = sb.text_frame
        tfs.word_wrap = True
        tfs.margin_top = Inches(0.12)
        tfs.margin_left = tfs.margin_right = Inches(0.16)

        ps1 = tfs.paragraphs[0]
        ps1.text = stat_v
        ps1.font.size = Pt(24)
        ps1.font.bold = True
        ps1.font.color.rgb = stat_color

        ps2 = tfs.add_paragraph()
        ps2.text = stat_l
        ps2.font.size = Pt(8.5)
        ps2.font.color.rgb = C_TEXT_MUTED

    set_notes(s2, """
Pada slide 2 ini, kami mengangkat urgensi klinis di balik riset PharmaGNN.
Polifarmasi kini menjadi kenyataan sehari-hari bagi pasien lansia dan komorbid. Dari 29.096 laporan FDA FAERS (usia diketahui, 6 pasangan obat yang kami analisis), 4.238 berstatus fatal.

Di sisi lain, eksperimen laboratorium basah mengalami bottleneck eksponensial. Menguji 1,45 juta kombinasi obat secara biologis membutuhkan dana dan waktu yang tidak realistis.
Di sinilah PharmaGNN hadir sebagai sistem penapisan awal in-silico: menyaring risiko kombinasi obat dalam waktu sub-milidetik, mengevaluasi kemungkinan kegagalan scaffold, dan mempertimbangkan karakteristik pasien sebelum obat diresepkan dokter.
""")

    # ==========================================================================
    # SLIDE 3: REQ 1 - DATASET & ANALISIS EKSPLORATIF (EDA)
    # ==========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_bg(s3)
    add_header(s3, "Dataset & Analisis Eksploratif (EDA): Therapeutics Data Commons",
               "REQUIREMENT 1 — ANALISIS DATASET & INTEGRITAS FITUR")
    add_footer(s3, 3)

    # Panel Kiri: Karakteristik Pasangan & Sampling
    c3_l = add_card(s3, Inches(0.85), Inches(1.48), Inches(5.64), Inches(5.30))
    tf3l = c3_l.text_frame
    tf3l.word_wrap = True
    tf3l.margin_top = tf3l.margin_left = tf3l.margin_right = Inches(0.24)

    p3_h1 = tf3l.paragraphs[0]
    p3_h1.text = "Karakteristik Dataset TDC DrugBank v5.1.8"
    p3_h1.font.size = Pt(13)
    p3_h1.font.bold = True
    p3_h1.font.color.rgb = C_TEXT_PRIMARY
    p3_h1.space_after = Pt(8)

    eda_points_l = [
        ("Drug Universe TDC", "1.706 obat DrugBank (mayoritas molekul kecil; ada peptida, ion logam, gas). 1 SMILES tak terbaca, sehingga 259 baris dibuang (382.545 baris dipakai)."),
        ("Pasangan Interaksi Positif (y = 1)", "191.402 pasangan terdokumentasi eksperimental setelah deduplikasi kanonikal simetris."),
        ("Sampling Negatif Deterministik (y = 0)", "191.402 pasangan hasil negative sampling acak seragam (seed 42) dari pasangan tanpa interaksi tercatat."),
        ("Keseimbangan Kelas Sempurna 1:1", "Total 382.804 pasangan berimbang 50:50, mengeliminasi bias mayoritas pada Binary Cross-Entropy loss."),
        ("Katalog Tambahan Multi-Sumber", "FDA FAERS (29.096 laporan berusia diketahui, 6 pasangan obat), CPIC CYP450 (genotipe farmakogenomik), dan CredibleMeds (risiko interval QTc).")
    ]
    for bold_lbl, text_val in eda_points_l:
        p = tf3l.add_paragraph()
        p.text = f"• {bold_lbl}: {text_val}"
        p.font.size = Pt(9.5)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 1.25
        p.space_after = Pt(4)

    # Mini Callout Kiri
    sb3_l = add_card(s3, Inches(1.05), Inches(5.42), Inches(5.24), Inches(1.15), C_CARD_MUTED, C_BORDER)
    tf_sb3l = sb3_l.text_frame
    tf_sb3l.word_wrap = True
    tf_sb3l.margin_top = Inches(0.12)
    tf_sb3l.margin_left = tf_sb3l.margin_right = Inches(0.16)
    p_stat_l = tf_sb3l.paragraphs[0]
    p_stat_l.text = "382.804 Pasangan"
    p_stat_l.font.size = Pt(24)
    p_stat_l.font.bold = True
    p_stat_l.font.color.rgb = C_EMERALD
    p_stat_lbl = tf_sb3l.add_paragraph()
    p_stat_lbl.text = "Dataset Seimbang Sempurna 1:1 (191.402 Positif & 191.402 Negatif Deterministik)"
    p_stat_lbl.font.size = Pt(8.5)
    p_stat_lbl.font.color.rgb = C_TEXT_MUTED

    # Panel Kanan: Profil Fisikokimiawi & Lipinski
    c3_r = add_card(s3, Inches(6.84), Inches(1.48), Inches(5.64), Inches(5.30))
    tf3r = c3_r.text_frame
    tf3r.word_wrap = True
    tf3r.margin_top = tf3r.margin_left = tf3r.margin_right = Inches(0.24)

    p3_h2 = tf3r.paragraphs[0]
    p3_h2.text = "Statistik Deskriptif Fisikokimiawi & Lipinski"
    p3_h2.font.size = Pt(13)
    p3_h2.font.bold = True
    p3_h2.font.color.rgb = C_TEXT_PRIMARY
    p3_h2.space_after = Pt(8)

    eda_stats_r = [
        ("Berat Molekul (Mw)", "Rata-rata 398.63 Da (std 346.62; median 339.33; maks 7177.25); 83.6% memenuhi Mw < 500 Da; 75.4% memenuhi keempat aturan Lipinski."),
        ("Heavy Atom Count", "Rata-rata 27.39 atom per obat (std 23.59; median 24; rentang 1–457)."),
        ("Ring Count (Cincin)", "Rata-rata 1.80 cincin (std 2.25; median 3; maks 46)."),
        ("LogP (Lipofilisitas)", "Rata-rata 2.06 (std 3.36; median 2.52; rentang -27.13 s.d. 17.85)."),
        ("Komposisi Atomik", "Karbon (C) 71.47% | Oksigen (O) 15.26% | Nitrogen (N) 9.73% | Sulfur 1.16% | Halogen 1.90%.")
    ]
    for bold_lbl, text_val in eda_stats_r:
        p = tf3r.add_paragraph()
        p.text = f"• {bold_lbl}: {text_val}"
        p.font.size = Pt(9.5)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 1.25
        p.space_after = Pt(4)

    # Mini Callout Kanan
    sb3_r = add_card(s3, Inches(7.04), Inches(5.42), Inches(5.24), Inches(1.15), C_CARD_MUTED, C_BORDER)
    tf_sb3r = sb3_r.text_frame
    tf_sb3r.word_wrap = True
    tf_sb3r.margin_top = Inches(0.12)
    tf_sb3r.margin_left = tf_sb3r.margin_right = Inches(0.16)
    p_stat_r = tf_sb3r.paragraphs[0]
    p_stat_r.text = "83.6% Mw < 500 Da"
    p_stat_r.font.size = Pt(24)
    p_stat_r.font.bold = True
    p_stat_r.font.color.rgb = C_TEXT_PRIMARY
    p_stat_r_lbl = tf_sb3r.add_paragraph()
    p_stat_r_lbl.text = "Kriteria Mw < 500 Da (semua 4 aturan Lipinski: 75.4%). Sumber: data/eda_stats.json"
    p_stat_r_lbl.font.size = Pt(8.5)
    p_stat_r_lbl.font.color.rgb = C_TEXT_MUTED

    set_notes(s3, """
Slide 3 menjawab Requirement 1 dari Pak David mengenai Dataset dan Exploratory Data Analysis.
Dataset utama kami bersumber dari Therapeutics Data Commons (TDC) DrugBank v5.1.8 yang memuat 1.706 obat DrugBank (mayoritas molekul kecil; ada peptida, ion logam, dan gas).
Kumpulan data ini memiliki 191.402 pasangan interaksi positif riil.

Untuk melatih binary classifier secara objektif, kami melakukan negative sampling acak seragam dengan seed 42 sebanyak 191.402 pasangan negatif, menghasilkan 382.804 pasangan berimbang sempurna 1 banding 1. Keseimbangan ini krusial agar model tidak mengalami bias prior pada Binary Cross-Entropy loss.

Dari perspektif fisikokimia, 83.6% obat memenuhi kriteria berat molekul di bawah 500 Dalton (75.4% memenuhi keempat aturan Lipinski) dengan rata-rata berat molekul 398.63 Dalton. Komposisi atom didominasi Karbon 71.47%, Oksigen 15.26%, dan Nitrogen 9.73%. Satu SMILES tidak terbaca sehingga 259 baris dibuang dan 382.545 baris dipakai.
""")

    # ==========================================================================
    # SLIDE 4: REQ 2 - PRE-PROCESSING & FORMULASI GRAF 2D
    # ==========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_bg(s4)
    add_header(s4, "Pre-processing & Formulasi Graf 2D: RDKit Sanitation & 24D Node Features",
               "REQUIREMENT 2 — PRE-PROCESSING DATASET")
    add_footer(s4, 4)

    steps4_data = [
        ("Pipa Sanitasi Kimiawi RDKit",
         "• Parsing canonical SMILES dengan validasi valensi Chem.MolFromSmiles(sanitize=True).\n\n"
         "• Kekulisasi heteroaromatik cincin dan verifikasi integritas orbital nitrogen dan sulfur.\n\n"
         "• Salt stripping belum diimplementasikan: garam dan counter-ion tetap ada di graf (keterbatasan yang diketahui).",
         "Sanitasi", "1 SMILES tak terbaca: 259 baris dibuang"),
        ("Vektor Fitur Node 24 Dimensi",
         "Setiap atom direpresentasikan oleh vektor fitur numerik x_v in R^24:\n\n"
         "1. Simbol Unsur One-Hot (14D): C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown\n"
         "2. Hibridisasi Orbital One-Hot (6D): SP, SP2, SP3, SP3D, SP3D2, Unknown\n"
         "3. Derajat Valensi (1D): TotalDegree / 6.0\n"
         "4. Formal Charge (1D): Muatan ionik integer\n"
         "5. Aromatisitas (1D): Nilai boolean 1.0/0.0\n"
         "6. Implicit Hydrogen (1D): TotalNumHs / 4.0",
         "24D", "Fitur Atomik Informatif"),
        ("Edge Index Kovalen & Keunggulan 2D",
         "• Directed Edge Index (2 x 2E): Menyusun pasangan ikatan kovalen dua arah (u -> v dan v -> u).\n\n"
         "• Justifikasi Teoretis Menolak Konformer 3D:\n"
         "  1. Komputasi konformer 3D in-silico lambat dan boros energi.\n"
         "  2. Konformer statis 3D tidak mewakili konformasi fleksibel molekul dalam cairan in-vivo.\n"
         "  3. Representasi graf topologi 2D menjamin inferensi sub-milidetik per molekul.",
         "2 x 2E", "Topologi Kovalen Efisien")
    ]

    for i, (title, body, stat_v, stat_l) in enumerate(steps4_data):
        cx = Inches(0.85 + i * 3.96)
        card = add_card(s4, cx, Inches(1.48), Inches(3.68), Inches(5.30))
        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_top = tf.margin_left = tf.margin_right = Inches(0.24)

        pt = tf.paragraphs[0]
        pt.text = title
        pt.font.size = Pt(13)
        pt.font.bold = True
        pt.font.color.rgb = C_TEXT_PRIMARY
        pt.space_after = Pt(8)

        pb = tf.add_paragraph()
        pb.text = body
        pb.font.size = Pt(9)
        pb.font.color.rgb = C_TEXT_PRIMARY
        pb.line_spacing = 1.25

        sb = add_card(s4, cx + Inches(0.20), Inches(5.42), Inches(3.28), Inches(1.15), C_CARD_MUTED, C_BORDER)
        tfs = sb.text_frame
        tfs.word_wrap = True
        tfs.margin_top = Inches(0.12)
        tfs.margin_left = tfs.margin_right = Inches(0.16)

        ps1 = tfs.paragraphs[0]
        ps1.text = stat_v
        ps1.font.size = Pt(24)
        ps1.font.bold = True
        ps1.font.color.rgb = C_TEXT_PRIMARY

        ps2 = tfs.add_paragraph()
        ps2.text = stat_l
        ps2.font.size = Pt(8.5)
        ps2.font.color.rgb = C_TEXT_MUTED

    set_notes(s4, """
Slide 4 memenuhi Requirement 2 mengenai Pre-processing dan Formulasi Graf Molekuler.
Kami menerapkan pipa pra-pemrosesan berbasis RDKit dengan tiga tahap utama:
Pertama, parsing dan sanitasi RDKit. Satu SMILES tidak terbaca sehingga 259 baris dibuang. Salt stripping belum diimplementasikan, jadi counter-ion tetap ada di graf; ini kami catat sebagai keterbatasan.

Kedua, representasi simpul atom diformulasikan ke dalam vektor 24 dimensi yang mencakup identitas unsur 14D, status hibridisasi orbital 6D, derajat ikatan, formal charge, aromatisitas, dan hidrogen implisit.

Ketiga, kami menyusun edge index kovalen berarah dua arah (2x2E). Kami sengaja tidak menggunakan konformer 3D karena komputasi konformer memakan waktu sangat lama dan konformer statis in-silico tidak mencerminkan dinamika konformasional molekul di dalam cairan tubuh nyata. Topologi 2D terbukti cukup akurat sekaligus memberikan efisiensi komputasi ekstrem.
""")

    # ==========================================================================
    # SLIDE 5: REQ 3 - FEATURE ENGINEERING & CLINICAL KNOBS
    # ==========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_bg(s5)
    add_header(s5, "Feature Engineering: Substruktur Diferensiabel & Patient Knobs (Stage 2)",
               "REQUIREMENT 3 — REKAYASA FITUR KIMIAWI & KLINIS")
    add_footer(s5, 5)

    # Panel Kiri: Soft Substructure Assignment
    c5_l = add_card(s5, Inches(0.85), Inches(1.48), Inches(5.64), Inches(5.30))
    tf5l = c5_l.text_frame
    tf5l.word_wrap = True
    tf5l.margin_top = tf5l.margin_left = tf5l.margin_right = Inches(0.24)

    p5_h1 = tf5l.paragraphs[0]
    p5_h1.text = "Soft Substructure Assignment (K=4 Farmakofor)"
    p5_h1.font.size = Pt(13)
    p5_h1.font.bold = True
    p5_h1.font.color.rgb = C_TEXT_PRIMARY
    p5_h1.space_after = Pt(8)

    fe_points_l = [
        ("Kelemahan Fingerprint ECFP4", "Vektor biner 1024-bit kaku mengabaikan konteks graf lokal dan memutus kontinuitas gradien spasial."),
        ("Kelemahan Pemotongan Kaku (BRICS/Murcko)", "Memotong ikatan secara fisik menghancurkan struktur resonansi dan membuat model tidak diferensiabel end-to-end."),
        ("Solusi PharmaGNN: Proyeksi Lunak K=4", "Matriks terpelajari W_assign in R^{4 x 64} mengelompokkan atom secara probabilistik ke K=4 gugus farmakofor aktif:\n  w_{i,k} = softmax(W_assign h_i)\n  T_k = sum_i(w_{i,k} h_i) / (sum_i w_{i,k} + eps)"),
        ("Keunggulan Biokimia", "Menangkap gugus reaktif (cincin aromatik, gugus polar donor/akseptor hidrogen) secara adaptif dan terpelajari.")
    ]
    for bold_lbl, text_val in fe_points_l:
        p = tf5l.add_paragraph()
        p.text = f"• {bold_lbl}: {text_val}"
        p.font.size = Pt(9.5)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 1.25
        p.space_after = Pt(4)

    sb5_l = add_card(s5, Inches(1.05), Inches(5.42), Inches(5.24), Inches(1.15), C_CARD_MUTED, C_BORDER)
    tf_sb5l = sb5_l.text_frame
    tf_sb5l.word_wrap = True
    tf_sb5l.margin_top = Inches(0.12)
    tf_sb5l.margin_left = tf_sb5l.margin_right = Inches(0.16)
    ps5l = tf_sb5l.paragraphs[0]
    ps5l.text = "K = 4 Gugus Farmakofor"
    ps5l.font.size = Pt(24)
    ps5l.font.bold = True
    ps5l.font.color.rgb = C_EMERALD
    ps5l_lbl = tf_sb5l.add_paragraph()
    ps5l_lbl.text = "Representasi Substruktur Diferensiabel End-to-End Tanpa Pemotongan Fisik Molekul"
    ps5l_lbl.font.size = Pt(8.5)
    ps5l_lbl.font.color.rgb = C_TEXT_MUTED

    # Panel Kanan: Clinical Knobs Stage 2
    c5_r = add_card(s5, Inches(6.84), Inches(1.48), Inches(5.64), Inches(5.30))
    tf5r = c5_r.text_frame
    tf5r.word_wrap = True
    tf5r.margin_top = tf5r.margin_left = tf5r.margin_right = Inches(0.24)

    p5_h2 = tf5r.paragraphs[0]
    p5_h2.text = "Modulasi Klinis Pasien (Clinical Knobs Stage 2)"
    p5_h2.font.size = Pt(13)
    p5_h2.font.bold = True
    p5_h2.font.color.rgb = C_TEXT_PRIMARY
    p5_h2.space_after = Pt(8)

    fe_points_r = [
        ("Faktor Demografi Geriatri (Usia >= 65)", "Diturunkan dari FDA FAERS: 29.096 laporan berusia diketahui (6 pasangan obat), 4.238 fatal (3.133 dari 19.228 usia >= 65; 1.105 dari 9.868 usia 0-64). ROR = 1.5433 menghasilkan Delta_age = +0.4339 (belum divalidasi)."),
        ("Klirens Ginjal Kuantitatif (eGFR)", "Dihitung dari kreatinin serum via rumus baku CKD-EPI 2021: Delta_renal = min(0.25, max(0.0, ((90 - eGFR)/90) * 0.25)). Memperhitungkan akumulasi obat akibat penurunan ekskresi."),
        ("Farmakogenomik Enzim Sitokrom (CPIC CYP450)", "Berdasarkan pedoman CPIC Level 1A. Genotipe Poor Metabolizer pada CYP2C9, CYP2D6, atau CYP3A4 menghasilkan penalti risiko Delta_pgx = +0.45 (nilai heuristik)."),
        ("Stratifikasi Kardiotoksisitas CredibleMeds", "Penanda risiko untuk obat pemanjang interval QTc (Delta_cardiac 0.35/0.20; Delta_herbal 0.15, diatur manual). Semua penalti pasien berlaku independen dari pasangan obat.")
    ]
    for bold_lbl, text_val in fe_points_r:
        p = tf5r.add_paragraph()
        p.text = f"• {bold_lbl}: {text_val}"
        p.font.size = Pt(9.5)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 1.25
        p.space_after = Pt(4)

    sb5_r = add_card(s5, Inches(7.04), Inches(5.42), Inches(5.24), Inches(1.15), C_CARD_MUTED, C_BORDER)
    tf_sb5r = sb5_r.text_frame
    tf_sb5r.word_wrap = True
    tf_sb5r.margin_top = Inches(0.12)
    tf_sb5r.margin_left = tf_sb5r.margin_right = Inches(0.16)
    ps5r = tf_sb5r.paragraphs[0]
    ps5r.text = "ROR = 1.5433"
    ps5r.font.size = Pt(24)
    ps5r.font.bold = True
    ps5r.font.color.rgb = C_AMBER
    ps5r_lbl = tf_sb5r.add_paragraph()
    ps5r_lbl.text = "Delta_age = +0.4339 = ln(ROR) FAERS pada 6 pasangan obat; belum divalidasi"
    ps5r_lbl.font.size = Pt(8.5)
    ps5r_lbl.font.color.rgb = C_TEXT_MUTED

    set_notes(s5, """
Slide 5 membahas Requirement 3 mengenai Feature Engineering.
Kami menyajikan rekayasa fitur pada dua level: level kimiawi molekuler dan level fisiologis klinis.

Pada level molekuler, alih-alih memakai fingerprint ECFP4 biner yang kaku atau algoritma pemotongan BRICS yang merusak kontinuitas gradien, PharmaGNN menggunakan Soft Substructure Assignment dengan K=4 gugus farmakofor. Matriks terpelajari memproyeksikan atom secara diferensiabel sehingga model dapat menangkap interaksi sub-struktur secara end-to-end.

Pada level klinis di Stage 2, kami menyusun Clinical Knobs; bobotnya diturunkan dari FAERS (6 pasangan) atau diatur manual berdasarkan pedoman, dan belum divalidasi terhadap hasil klinis:
1. Penyesuaian usia geriatri yang diturunkan dari 29 ribu laporan FDA FAERS (4.238 fatal) dengan Reporting Odds Ratio 1.5433 (memberikan delta logit +0.4339).
2. Modulasi klirens ginjal kuantitatif eGFR menggunakan formula CKD-EPI 2021.
3. Penalti genetik farmakogenomik enzim CYP450 sesuai pedoman CPIC Level 1A. Ini prototipe yang menggeser prediksi kimia murni; penalti berlaku independen dari pasangan obat.
""")

    # ==========================================================================
    # SLIDE 6: REQ 4 - MODEL DEVELOPMENT & ARSITEKTUR NN
    # ==========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_bg(s6)
    add_header(s6, "Model Development: Arsitektur Two-Stage Hierarchical PharmaGNN",
               "REQUIREMENT 4 — ARSITEKTUR JARINGAN SARAF TIRUAN")
    add_footer(s6, 6)

    # Top Pipeline Summary Flow
    flow_box = add_card(s6, Inches(0.85), Inches(1.48), Inches(11.633), Inches(0.90), C_CARD_MUTED, C_BORDER)
    tf_fl = flow_box.text_frame
    tf_fl.word_wrap = True
    tf_fl.margin_top = Inches(0.10)
    tf_fl.margin_left = tf_fl.margin_right = Inches(0.20)
    pfl1 = tf_fl.paragraphs[0]
    pfl1.text = "ALUR KOMPUTASI ARSITEKTUR DUA TAHAP (TWO-STAGE DECOUPLING):"
    pfl1.font.size = Pt(8.5)
    pfl1.font.bold = True
    pfl1.font.color.rgb = C_TEXT_MUTED
    pfl2 = tf_fl.add_paragraph()
    pfl2.text = "SMILES A, B  -->  Linear Proj (64D)  -->  Siamese GATv2 (3 Layer)  -->  Soft Pooling (K=4)  -->  Bi-Directional Cross-Attention  -->  Commutative Fusion  -->  S_mol  -->  [Stage 2 Clinical Shift]  -->  Risk_final"
    pfl2.font.size = Pt(9.5)
    pfl2.font.bold = True
    pfl2.font.color.rgb = C_TEXT_PRIMARY

    # Panel Kiri: Stage 1 Pure Chemical GNN
    c6_l = add_card(s6, Inches(0.85), Inches(2.52), Inches(5.64), Inches(4.26))
    tf6l = c6_l.text_frame
    tf6l.word_wrap = True
    tf6l.margin_top = tf6l.margin_left = tf6l.margin_right = Inches(0.22)

    p6_h1 = tf6l.paragraphs[0]
    p6_h1.text = "Stage 1: Pure Chemical Invariant GNN (118.021 Parameter)"
    p6_h1.font.size = Pt(12)
    p6_h1.font.bold = True
    p6_h1.font.color.rgb = C_TEXT_PRIMARY
    p6_h1.space_after = Pt(6)

    s1_pts = [
        ("Linear Projection", "Memetakan fitur atom 24D ke representasi laten 64D dengan aktivasi LeakyReLU."),
        ("Siamese GATv2 Layers (3 Layer)", "Bobot identik (shared weights), atensi multi-head dinamis, dan koneksi residual LayerNorm."),
        ("Substructure Pooling (K=4)", "Mengelompokkan representasi atom ke 4 gugus farmakofor T_A, T_B in R^{4 x 64}."),
        ("Bi-Directional Cross-Attention", "Att_A = MHA(Q=T_A, K=T_B, V=T_B) dan Att_B = MHA(Q=T_B, K=T_A, V=T_A)."),
        ("Symmetric Commutative Fusion Head", "z = [vec(Att_A) odot vec(Att_B) || |vec(Att_A) - vec(Att_B)|] in R^512.\nSecara matematis menjamin bahwa f(A, B) = f(B, A) mutlak.")
    ]
    for bold_lbl, text_val in s1_pts:
        p = tf6l.add_paragraph()
        p.text = f"• {bold_lbl}: {text_val}"
        p.font.size = Pt(8.5)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 2.14
        p.space_after = Pt(3)

    # Panel Kanan: Stage 2 Graceful Degradation
    c6_r = add_card(s6, Inches(6.84), Inches(2.52), Inches(5.64), Inches(4.26))
    tf6r = c6_r.text_frame
    tf6r.word_wrap = True
    tf6r.margin_top = tf6r.margin_left = tf6r.margin_right = Inches(0.22)

    p6_h2 = tf6r.paragraphs[0]
    p6_h2.text = "Stage 2: Three-Tier Graceful Degradation Clinical Layer"
    p6_h2.font.size = Pt(12)
    p6_h2.font.bold = True
    p6_h2.font.color.rgb = C_TEXT_PRIMARY
    p6_h2.space_after = Pt(6)

    s2_pts = [
        ("Formulasi Ruang Logit", "logit(S_mol) = ln(S_mol / (1 - S_mol))\nRisk_final = sigma(logit(S_mol) + Delta_demo + Delta_renal + Delta_pgx + Delta_cardiac + Delta_herbal)."),
        ("Tier 1: Fallback Kimia Murni", "Bila rekam medis pasien tidak ada, seluruh Delta = 0. Sistem menghasilkan skor murni S_mol tanpa kegagalan (zero crash)."),
        ("Tier 2: Kalibrasi Demografi FAERS", "Memasukkan modulasi empiris usia geriatri dan riwayat kehamilan/komorbiditas."),
        ("Tier 3: Personalisasi Presisi Tingkat Lanjut", "Menghitung klirens ginjal eGFR CKD-EPI dan genotipe enzim CPIC CYP450, plus QTc dan herbal. Penalti independen dari pasangan obat."),
        ("Profil Biner ONNX", "ONNX FP32 815.4 KB (<1 MB). Ekspor INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4) tetapi API tetap melayani FP32; belum diuji di perangkat mobile.")
    ]
    for bold_lbl, text_val in s2_pts:
        p = tf6r.add_paragraph()
        p.text = f"• {bold_lbl}: {text_val}"
        p.font.size = Pt(8.5)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 2.14
        p.space_after = Pt(3)

    set_notes(s6, """
Slide 6 menjawab Requirement 4 dari Pak David mengenai Arsitektur Deep Learning.
Kami merancang arsitektur Two-Stage Hierarchical dengan pemisahan tegas antara fisika kimia dan modulasi klinis.

Di Stage 1, kami membangun Pure Chemical Invariant GNN dengan total parameter hanya 118.021 parameter.
Model menggunakan Siamese 3-layer GATv2 dengan bobot berbagi (shared weights), diikuti Soft Substructure Cross-Attention dua arah.
Inovasi penting kami ada pada Symmetric Commutative Fusion Head: dengan mengalikan vektor atensi secara Hadamard dan mengambil selisih absolut (|A-B|), kami membuktikan secara analitis bahwa probabilitas interaksi f(A,B) pasti identik dengan f(B,A). Urutan input obat tidak akan pernah mengubah hasil prediksi.

Di Stage 2, kami menerapkan Three-Tier Graceful Degradation dalam ruang logit. Jika data rekam medis pasien tidak lengkap, model secara otomatis fallback ke Tier 1 tanpa pernah mengalami crash. Jika data eGFR atau genotipe tersedia, model bertransisi mulus ke Tier 3. Ukuran model terkompilasi hanya 815 KB.
""")

    # ==========================================================================
    # SLIDE 7: REQ 5 - EVALUASI MODEL EMPIRIS (3 REZIM VALIDASI)
    # ==========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_bg(s7)
    add_header(s7, "Evaluasi Model Empiris: Kinerja Lintas Tiga Rezim Validasi",
               "REQUIREMENT 5 — EVALUASI AKURASI & GENERALISASI INDUKTIF")
    add_footer(s7, 7)

    # Tabel Evaluasi 3 Rezim
    eval_rows = [
        ["Rezim Validasi Split", "Train Set", "Test Set", "AUROC", "AUPRC", "Akurasi", "F1-Score", "BCE Loss"],
        ["Random Split (Transductive)", "305.766", "38.488", "0.9493", "0.9482", "87.19%", "0.8769", "0.2930"],
        ["Murcko Scaffold (Disjoint)", "200.384", "10.923", "0.6693 ± 0.0281", "0.6027 ± 0.0295", "65.45% ± 2.14", "0.4403 ± 0.0673", "0.7940"],
        ["Inductive Cold-Start (Unseen)", "261.359", "3.333", "0.7340 ± 0.0187", "0.7247 ± 0.0235", "66.70% ± 1.80", "0.6609 ± 0.0187", "0.7314"]
    ]

    t7_shape = s7.shapes.add_table(4, 8, Inches(0.85), Inches(1.48), Inches(11.633), Inches(1.85))
    tbl7 = t7_shape.table
    col7_w = [Inches(2.533), Inches(1.30), Inches(1.30), Inches(1.30), Inches(1.30), Inches(1.30), Inches(1.30), Inches(1.30)]
    for ci, cw in enumerate(col7_w):
        tbl7.columns[ci].width = cw

    for ri, row in enumerate(eval_rows):
        for ci, val in enumerate(row):
            cell = tbl7.cell(ri, ci)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            if ri == 0:
                p.font.bold = True
                p.font.size = Pt(9)
                p.font.color.rgb = C_TEXT_WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_CANVAS_DARK
            else:
                p.font.size = Pt(9)
                p.font.color.rgb = C_TEXT_PRIMARY
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_CARD_WHITE if ri % 2 == 1 else C_CARD_MUTED
                if ci in [3, 4]:
                    p.font.bold = True

    # 2 Detail Insight Cards di Bawah
    c7_1 = add_card(s7, Inches(0.85), Inches(3.55), Inches(5.64), Inches(3.20))
    tf7_1 = c7_1.text_frame
    tf7_1.word_wrap = True
    tf7_1.margin_top = tf7_1.margin_left = tf7_1.margin_right = Inches(0.22)

    p7_1 = tf7_1.paragraphs[0]
    p7_1.text = "Penurunan pada Split Scaffold dan Cold-Start"
    p7_1.font.size = Pt(12)
    p7_1.font.bold = True
    p7_1.font.color.rgb = C_CRIMSON
    p7_1.space_after = Pt(6)

    p7_1_b = tf7_1.add_paragraph()
    p7_1_b.text = (
        "• Penurunan Tajam AUROC: AUROC bergerak dari 0.9493 ke 0.6693 ± 0.0281 saat diuji pada Bemis-Murcko Scaffold yang belum pernah dilihat.\n\n"
        "• Catatan Random Split: AUROC 0.9493 terinflasi shortcut identitas obat (baseline hanya-derajat obat tanpa satu pun fitur atom, 0.8733). Run random berhenti di batas 30 epoch saat masih membaik.\n\n"
        "• Keterbatasan: angka utama seed 42 (tiga seed, patience 10: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281); laju positif test berbeda (0.499 / 0.415 / 0.505), jadi AUPRC dan F1 tidak langsung sebanding antar baris."
    )
    p7_1_b.font.size = Pt(9)
    p7_1_b.font.color.rgb = C_TEXT_PRIMARY
    p7_1_b.line_spacing = 2.14

    c7_2 = add_card(s7, Inches(6.84), Inches(3.55), Inches(5.64), Inches(3.20))
    tf7_2 = c7_2.text_frame
    tf7_2.word_wrap = True
    tf7_2.margin_top = tf7_2.margin_left = tf7_2.margin_right = Inches(0.22)

    p7_2 = tf7_2.paragraphs[0]
    p7_2.text = "Generalisasi ke Obat Baru (Cold-Start)"
    p7_2.font.size = Pt(12)
    p7_2.font.bold = True
    p7_2.font.color.rgb = C_EMERALD
    p7_2.space_after = Pt(6)

    p7_2_b = tf7_2.add_paragraph()
    p7_2_b.text = (
        "• Pada inductive cold-start (obat uji benar-benar baru), PharmaGNN mencapai AUROC 0.7340 ± 0.0187 dan AUPRC 0.7247 ± 0.0235.\n\n"
        "• Kami tidak mengklaim kesetaraan: model lain melaporkan angka pada protokol berbeda (multi-kelas), dan angka yang dikutip (mis. SA-DDI 0.7914) lebih tinggi dari 0.7340 ± 0.0187.\n\n"
        "• Model: 118.021 parameter."
    )
    p7_2_b.font.size = Pt(9)
    p7_2_b.font.color.rgb = C_TEXT_PRIMARY
    p7_2_b.line_spacing = 2.14

    set_notes(s7, """
Slide 7 menjawab Requirement 5 mengenai evaluasi empiris model hasil pelatihan di Kaggle 2x Tesla T4.
Sesuai arahan Pak David, kami menguji model melintasi 3 rezim partisi data yang berbeda.

Pada Random Split biasa, model tampak sangat luar biasa dengan AUROC 0.9493 dan Akurasi 87.19%. Namun angka itu bukan ukuran generalisasi: baseline yang hanya memakai derajat obat, tanpa satu pun fitur atom, sudah mencapai 0.8733 pada split yang sama. Pada Bemis-Murcko Scaffold Split—di mana scaffold cincin pada test set dipisahkan secara mutlak dari training set—AUROC menjadi 0.6693 ± 0.0281.
Skor random split terinflasi: baseline tanpa struktur yang hanya memakai frekuensi positif per obat sudah mencapai AUROC sekitar 0.88. Karena itu angka yang jujur adalah cold-start dan scaffold. Penyebab pastinya belum kami buktikan secara kausal.

Pada Inductive Cold-Start (obat yang sama sekali baru), PharmaGNN mencapai AUROC 0.7340 ± 0.0187 dan AUPRC 0.7247 ± 0.0235. Angka ini lebih rendah dari angka yang dilaporkan makalah SA-DDI dan GMPNN-CS, dan protokolnya berbeda, jadi kami tidak mengklaim setara. Lima seed (42-46) pada patience 10: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281 (simpangan 0.0065 pada patience 4 adalah artefak early stopping).
""")

    # ==========================================================================
    # SLIDE 8: REQ 5 LANJUTAN - METRIK KONTINU & EDGE PROFILING
    # ==========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_bg(s8)
    add_header(s8, "Pengukuran Error Kontinu, Brier Score, & Efisiensi Inferensi Edge CPU",
               "REQUIREMENT 5 LANJUTAN — METRIK KONTINU (RSE, R^2) & RUNTIME EDGE")
    add_footer(s8, 8)

    # Panel Kiri: Metrik Kontinu
    c8_l = add_card(s8, Inches(0.85), Inches(1.48), Inches(5.64), Inches(5.30))
    tf8l = c8_l.text_frame
    tf8l.word_wrap = True
    tf8l.margin_top = tf8l.margin_left = tf8l.margin_right = Inches(0.24)

    p8_h1 = tf8l.paragraphs[0]
    p8_h1.text = "Analisis Deviasi Probabilitas Kontinu (RSE & R²)"
    p8_h1.font.size = Pt(13)
    p8_h1.font.bold = True
    p8_h1.font.color.rgb = C_TEXT_PRIMARY
    p8_h1.space_after = Pt(8)

    c_metrics_pts = [
        ("Brier Score", "0.0912 / 0.2235 / 0.2526", "(random / cold-start / scaffold) BS = (1/N) sum((p_i - y_i)^2)."),
        ("Relative Squared Error (RSE)", "0.3649 / 0.8942 / 1.0408", "RSE = Brier / Var(y); nilai > 1 (scaffold) berarti lebih buruk dari prediksi konstan."),
        ("Analog R²", "0.6351 / 0.1058 / -0.0408", "R² = 1 - RSE, sehingga bukan bukti independen dari Brier."),
        ("Mean Absolute Error (MAE)", "0.1805 / 0.3413 / 0.3860", "Deviasi probabilitas absolut rata-rata terhadap label biner."),
        ("Expected Calibration Error (ECE, 10 bin)", "0.0316 / 0.1410 / 0.1537", "Kalibrasi baik hanya pada split random dan memburuk pada cold-start dan scaffold. Sumber: runs_kaggle/eval_metrics.json.")
    ]
    for m_name, m_val, m_desc in c_metrics_pts:
        p = tf8l.add_paragraph()
        p.text = f"• {m_name}: {m_val} — {m_desc}"
        p.font.size = Pt(9)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 1.25
        p.space_after = Pt(4)

    sb8_l = add_card(s8, Inches(1.05), Inches(5.42), Inches(5.24), Inches(1.15), C_CARD_MUTED, C_BORDER)
    tf_sb8l = sb8_l.text_frame
    tf_sb8l.word_wrap = True
    tf_sb8l.margin_top = Inches(0.12)
    tf_sb8l.margin_left = tf_sb8l.margin_right = Inches(0.16)
    ps8l = tf_sb8l.paragraphs[0]
    ps8l.text = "Brier 0.0912 | 0.2235 | 0.2526"
    ps8l.font.size = Pt(17)
    ps8l.font.bold = True
    ps8l.font.color.rgb = C_EMERALD
    ps8l_lbl = tf_sb8l.add_paragraph()
    ps8l_lbl.text = "random | cold-start | scaffold. ECE 0.0316 | 0.1410 | 0.1537: kalibrasi memburuk pada split ketat"
    ps8l_lbl.font.size = Pt(8.5)
    ps8l_lbl.font.color.rgb = C_TEXT_MUTED

    # Panel Kanan: Evaluasi Runtime Edge CPU
    c8_r = add_card(s8, Inches(6.84), Inches(1.48), Inches(5.64), Inches(5.30))
    tf8r = c8_r.text_frame
    tf8r.word_wrap = True
    tf8r.margin_top = tf8r.margin_left = tf8r.margin_right = Inches(0.24)

    p8_h2 = tf8r.paragraphs[0]
    p8_h2.text = "Kinerja Inferensi Edge CPU & Paritas ONNX FP32"
    p8_h2.font.size = Pt(13)
    p8_h2.font.bold = True
    p8_h2.font.color.rgb = C_TEXT_PRIMARY
    p8_h2.space_after = Pt(8)

    edge_pts = [
        ("Format Biner Kompilasi", "ONNX Opset 18 FP32", "Ukuran model biner hanya 815.4 KB, sangat ideal untuk memori smartphone dan server edge (<1 MB)."),
        ("Latensi Inferensi CPU", "0.2053 ms / pasang", "ONNX Runtime FP32, CPU 1 thread, Apple Silicon (arm64), 1.000 iterasi (0.2053 / 0.2092 / 0.2061 ms); ~4.871 pasangan/detik. Sumber: runs_kaggle/onnx_latency.json."),
        ("Paritas Numerik PyTorch vs ONNX", "Delta maks = 5.81 x 10^-7", "Deviasi numerik sangat kecil (PASS); hasil inferensi ONNX identik dengan PyTorch asli."),
        ("INT8", "ekspor ONNX berhasil", "Berhasil di ketiga run dengan graf dynamo, 502,7 KB, paritas AUROC dalam 2e-4; flag onnx_int8_ok = false lama berasal dari anggaran 60 KB yang keliru. 'Ablasi' hanya emulasi bobot INT8 di PyTorch: Spearman atribusi rata-rata 0.975 (random; min 0.808; cold-start min 0.498). INT8 tidak dideploy."),
        ("Keputusan Rekayasa", "Hanya FP32", "INT8 kini berhasil diekspor, tetapi yang dilayani tetap FP32 (815 KB) karena belum divalidasi di perangkat.")
    ]
    for k, v, d in edge_pts:
        p = tf8r.add_paragraph()
        p.text = f"• {k}: {v} — {d}"
        p.font.size = Pt(9)
        p.font.color.rgb = C_TEXT_PRIMARY
        p.line_spacing = 1.25
        p.space_after = Pt(4)

    sb8_r = add_card(s8, Inches(7.04), Inches(5.42), Inches(5.24), Inches(1.15), C_CARD_MUTED, C_BORDER)
    tf_sb8r = sb8_r.text_frame
    tf_sb8r.word_wrap = True
    tf_sb8r.margin_top = Inches(0.12)
    tf_sb8r.margin_left = tf_sb8r.margin_right = Inches(0.16)
    ps8r = tf_sb8r.paragraphs[0]
    ps8r.text = "815.4 KB | ~0.21 ms CPU"
    ps8r.font.size = Pt(22)
    ps8r.font.bold = True
    ps8r.font.color.rgb = C_TEXT_PRIMARY
    ps8r_lbl = tf_sb8r.add_paragraph()
    ps8r_lbl.text = "~4.871 Pasangan/Detik (1 thread, arm64) | Belum diuji di perangkat mobile"
    ps8r_lbl.font.size = Pt(8.5)
    ps8r_lbl.font.color.rgb = C_TEXT_MUTED

    set_notes(s8, """
Slide 8 merupakan kelanjutan Requirement 5, khusus menjawab permintaan Pak David mengenai metrik error kontinu (seperti akurasi, RSE, dan R-squared) serta evaluasi runtime nyata di edge CPU.

Meskipun tugas DDI adalah klasifikasi biner, output model adalah probabilitas kontinu p in [0,1].
Kami menghitung Brier Score dari prediksi tersimpan di setiap split: 0.0912 (random), 0.2235 (cold-start), dan 0.2526 (scaffold). RSE dan R-squared diturunkan dari Brier (R-squared = 1 - RSE), jadi bukan bukti independen. Pada scaffold, R-squared negatif (-0.0408). ECE 0.0316 pada random, tetapi 0.1410 dan 0.1537 pada cold-start dan scaffold, sehingga kalibrasi memburuk pada split ketat.

Dari sisi rekayasa komputasi, model kami berhasil diekspor ke ONNX FP32 dengan ukuran file hanya 815.4 KB—jauh di bawah batas 1 MB.
Kecepatan inferensi ONNX Runtime FP32 adalah 0.2053 milidetik per pasang pada CPU satu thread, Apple Silicon (arm64), sekitar 4.871 pasangan per detik. Paritas numerik antara PyTorch dan ONNX memiliki deviasi maksimal 5.81 x 10^-7. Ekspor INT8 gagal di ketiga run; yang kami ukur hanya emulasi bobot INT8 di PyTorch.
""")

    # ==========================================================================
    # SLIDE 9: VALIDASI GROUND-TRUTH EXPLAINABILITY (XAI) & KASUS KLINIS
    # ==========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_bg(s9)
    add_header(s9, "Explainability (XAI) Berbasis Motif SMARTS & Simulasi Kasus Klinis",
               "EXPLAINABLE AI & UJI KASUS FARMAKOLOGI")
    add_footer(s9, 9)

    cols9_data = [
        ("Validasi Saliency Ground-Truth",
         "• Atribusi Saliensi Atomik: Vanilla Gradient Saliency untuk kontribusi atomik pada probabilitas interaksi.\n\n"
         "• Ground truth: 10 pola SMARTS CYP450 (src/explain.py) dan katalog Brenk RDKit (dilaporkan, tidak diskor). \n\n"
         "• Hit rate saliensi terhadap motif dan uji fidelitas penghapusan atom belum diukur; belum ada bukti kuantitatif bahwa atensi sejalan dengan mekanisme.",
         "10 pola", "SMARTS CYP450; hit rate belum diukur", C_AMBER),
        ("Studi Kasus: Warfarin + Aspirin",
         "• Interaksi Fatal: Pendarahan lambung akut akibat kompetisi pengikatan protein plasma dan sinergi anti-koagulan/anti-platelet.\n\n"
         "• Prediksi Kimiawi Stage 1: S_mol = 0.8851 (model split random).\n\n"
         "• Motif SMARTS terdeteksi: CYP2C9_coumarin (Warfarin); CYP2C9_benzoic_acid dan CYP2C9_carboxylate (Aspirin). Apakah atom saliensi tertinggi jatuh pada motif ini belum dihitung.",
         "0.8851", "S_mol Warfarin+Aspirin (model random split)", C_TEXT_PRIMARY),
        ("Simulasi Personalisasi Pasien Stage 2",
         "• Pasien A (Dewasa Muda Sehat): S_mol = 0.8851 (risiko interaksi tinggi standar).\n\n"
         "• Pasien B (Geriatri Usia 68 Th, FAERS): Delta_age = +0.4339 menaikkan probabilitas risiko akhir ke 0.9224.\n\n"
         "• Pasien C (Geriatri + eGFR 35 mL/min + CYP2C9 Poor Metabolizer): Delta_renal (+0.1528) & Delta_pgx (+0.45) mengekskalasi skor risiko ke 0.9560 (Kategori Kritis).\n\n"
         "• Delta bersifat heuristik atau dari FAERS (6 pasangan) dan belum divalidasi hasil klinis.",
         "0.9560", "Skor Risiko Pasien Kritis", C_CRIMSON)
    ]

    for i, (title, body, stat_v, stat_l, stat_c) in enumerate(cols9_data):
        cx = Inches(0.85 + i * 3.96)
        card = add_card(s9, cx, Inches(1.48), Inches(3.68), Inches(5.30))
        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_top = tf.margin_left = tf.margin_right = Inches(0.24)

        pt = tf.paragraphs[0]
        pt.text = title
        pt.font.size = Pt(13)
        pt.font.bold = True
        pt.font.color.rgb = C_TEXT_PRIMARY
        pt.space_after = Pt(8)

        pb = tf.add_paragraph()
        pb.text = body
        pb.font.size = Pt(9)
        pb.font.color.rgb = C_TEXT_PRIMARY
        pb.line_spacing = 1.25

        sb = add_card(s9, cx + Inches(0.20), Inches(5.42), Inches(3.28), Inches(1.15), C_CARD_MUTED, C_BORDER)
        tfs = sb.text_frame
        tfs.word_wrap = True
        tfs.margin_top = Inches(0.12)
        tfs.margin_left = tfs.margin_right = Inches(0.16)

        ps1 = tfs.paragraphs[0]
        ps1.text = stat_v
        ps1.font.size = Pt(24)
        ps1.font.bold = True
        ps1.font.color.rgb = stat_c

        ps2 = tfs.add_paragraph()
        ps2.text = stat_l
        ps2.font.size = Pt(8.5)
        ps2.font.color.rgb = C_TEXT_MUTED

    set_notes(s9, """
Slide 9 menyajikan validasi Ground-Truth Explainability (XAI) dan simulasi klinis.
Kami memakai 10 pola SMARTS CYP450 sebagai ground truth terbatas,; katalog Brenk RDKit hanya dilaporkan.
Hit rate saliensi terhadap motif dan uji fidelitas penghapusan atom belum kami ukur, sehingga kami tidak mengklaim atensi model sejalan dengan mekanisme farmakologi.

Pada studi kasus pasangan maut Warfarin dan Aspirin:
Stage 1 (model split random) memprediksi probabilitas interaksi kimiawi 0.8851; motif SMARTS yang terdeteksi adalah coumarin pada Warfarin serta benzoat dan karboksilat pada Aspirin.
Lalu saat masuk ke Stage 2:
Jika pasien adalah orang muda sehat, skornya tetap 0.8851.
Namun jika pasien adalah lansia berusia 68 tahun dengan gagal ginjal moderat (eGFR 35) dan memiliki genotipe Poor Metabolizer CYP2C9, sistem mengekskalasi skor risiko hingga 0.9560 (Kritis). Delta pasien bersifat heuristik dan belum divalidasi hasil klinis.
""")

    # ==========================================================================
    # SLIDE 10: REQ 6 - RISET & ENGINEERING PIPELINE END-TO-END
    # ==========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_bg(s10)
    add_header(s10, "Riset Pipeline: Alur Kerja Rekayasa End-to-End PharmaGNN",
               "REQUIREMENT 6 — PIPELINE RISET & ENGINEERING LENGKAP")
    add_footer(s10, 10)

    phases_data = [
        ("FASE 0", "Data Ingestion & Sanitasi Kimiawi",
         "Penyerapan 382.804 pasangan obat TDC DrugBank (1.706 obat DrugBank). Sanitasi RDKit (tanpa salt stripping), ekstraksi fitur node 24D, edge 2x2E, dan negative sampling acak seragam seed 42.", C_CANVAS_DARK),
        ("FASE 1", "Partisi Data: Tiga Rezim Split",
         "Pemisahan dataset ke dalam 3 rezim split independen: Random Split (80/10/10), Bemis-Murcko Scaffold Disjoint, dan Inductive Cold-Start Unseen Drugs guna mengisolasi efek scaffold leakage.", C_TEXT_MUTED),
        ("FASE 2", "Pelatihan Stage 1 Chemical GNN",
         "Optimasi Siamese GATv2, Soft Substructure Pooling (K=4), Bi-Directional Cross-Attention, dan Symmetric Commutative Fusion Head menggunakan AdamW lr 1e-3 di Kaggle 2x Tesla T4.", C_CANVAS_DARK),
        ("FASE 3", "Integrasi Lapisan Klinis Stage 2",
         "Implementasi Three-Tier Graceful Degradation: Delta usia dari FAERS (ROR=1.5433; 6 pasangan, belum divalidasi), klirens ginjal eGFR CKD-EPI, dan farmakogenomik CPIC CYP450.", C_TEXT_MUTED),
        ("FASE 4", "Kompilasi ONNX & Microservice REST API",
         "Ekspor ONNX FP32 815.4 KB (INT8 dynamo 502,7 KB juga berhasil) dan microservice FastAPI (api/app.py); 0.21 ms/pasang untuk ONNX (CPU 1 thread, arm64). XAI SMARTS: hit rate belum diukur.", C_EMERALD)
    ]

    for i, (tag, title, desc, tag_bg) in enumerate(phases_data):
        py = Inches(1.48 + i * 1.05)
        card = add_card(s10, Inches(0.85), py, Inches(11.633), Inches(0.95), C_CARD_WHITE, C_BORDER)

        # Tag Box
        tbox = add_card(s10, Inches(1.02), py + Inches(0.18), Inches(1.25), Inches(0.58), tag_bg, None)
        tf_tag = tbox.text_frame
        tf_tag.word_wrap = True
        tf_tag.margin_top = Inches(0.12)
        pt = tf_tag.paragraphs[0]
        pt.text = tag
        pt.font.size = Pt(10)
        pt.font.bold = True
        pt.font.color.rgb = C_TEXT_WHITE
        pt.alignment = PP_ALIGN.CENTER

        # Content text
        tf_c = card.text_frame
        tf_c.word_wrap = True
        tf_c.margin_left = Inches(1.55)
        tf_c.margin_top = Inches(0.12)
        tf_c.margin_right = Inches(0.20)

        p1 = tf_c.paragraphs[0]
        p1.text = title
        p1.font.size = Pt(11)
        p1.font.bold = True
        p1.font.color.rgb = C_TEXT_PRIMARY

        p2 = tf_c.add_paragraph()
        p2.text = desc
        p2.font.size = Pt(8.5)
        p2.font.color.rgb = C_TEXT_MUTED
        p2.line_spacing = 2.14

    set_notes(s10, """
Slide 10 merangkum Requirement 6 mengenai Riset Pipeline terintegrasi secara end-to-end.
Pekerjaan kami terbagi ke dalam 5 fase terstruktur:
Fase 0 adalah Data Ingestion dan sanitasi kimiawi, memastikan integritas 382.804 pasangan seimbang dan fitur node atomik 24D.
Fase 1 adalah partisi data ke tiga rezim evaluasi.
Fase 2 adalah pelatihan Stage 1 Chemical GNN dengan 118 ribu parameter dan simetri komutatif mutlak.
Fase 3 adalah integrasi lapisan klinis Stage 2 dengan 3-tier graceful degradation.
Fase 4 adalah ekspor ONNX FP32 815 KB (INT8 dynamo 502,7 KB juga berhasil, belum dilayani) dan microservice FastAPI prototipe.
Kode dan artefak tahapan ini ada di repositori GitHub kami (github.com/KennyUMN/molecular-gnn-ddi).
""")

    # ==========================================================================
    # SLIDE 11: REQ 7 - TABLE RISET GAP KOMPARATIF VS 16 MODEL SOTA
    # ==========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_bg(s11)
    add_header(s11, "Table Riset Gap: Komparasi dengan Model DDI Terpublikasi",
               "REQUIREMENT 7 — ANALISIS RISET GAP KOMPARATIF")
    add_footer(s11, 11)

    gap_table_data = [
        ["Dimensi Evaluasi", "SSI-DDI / GMPNN-CS (BIB)", "Decagon / EmerGNN (Bioinf / Nat Comput Sci)", "CASTER / DANN-DDI (AAAI / TCBB)", "PharmaGNN (Model Kami)"],
        ["Representasi Molekuler", "Graf molekul 2D", "Knowledge Graph Biomedis", "Substruktur kimia (CASTER) / jaringan fitur obat + graph embedding (DANN-DDI)", "Graf 2D Atomik + K=4 Soft Substruktur"],
        ["Ukuran Bobot Model", "Tidak dilaporkan", "Decagon 1,77 jt param; EmerGNN 137.164 param (Supp. Tabel 4 EmerGNN)", "CASTER 7,8 jt param (Tabel 2); DANN-DDI tidak dilaporkan", "118.021 param; ONNX FP32 815.4 KB"],
        ["Latensi Eksekusi CPU", "Tidak dilaporkan", "Tidak dilaporkan", "Tidak dilaporkan", "0.21 ms / pasang (ONNX FP32, CPU 1 thread, arm64; ~4.871 pasang / detik)"],
        ["Simetri Komutatif f(A,B)=f(B,A)", "Tidak dinyatakan penulis", "Tidak dinyatakan penulis", "Tidak dinyatakan penulis", "Simetris secara konstruksi (Hadamard + |selisih|)"],
        ["Cold-Start AUROC (protokol berbeda)", "S1 makalah asli: SSI-DDI 0.7238; GMPNN-CS 0.7496", "EmerGNN 0.915 (S1) / 0.796 (S2); Decagon 0.785 (S1)", "CASTER tidak mengevaluasi cold-start; DANN-DDI tidak diperiksa", "0.7340 ± 0.0187 (biner, TDC); tidak sebanding langsung dengan kolom lain"],
        ["Modulasi Pasien Klinis", "Tidak Ada (Murni Kimiawi)", "Tidak Memperhitungkan Pasien", "Tidak Ada Lapisan Klinis", "Three-Tier Degradation (FAERS/eGFR/PGx); delta heuristik, belum divalidasi"],
        ["Validasi Keterjelasan (XAI)", "Tidak diperiksa", "Tidak diperiksa", "Tidak diperiksa", "10 pola SMARTS CYP450 + Brenk; hit rate belum diukur"]
    ]

    t11_shape = s11.shapes.add_table(8, 5, Inches(0.85), Inches(1.48), Inches(11.633), Inches(4.90))
    tbl11 = t11_shape.table
    col11_w = [Inches(2.533), Inches(2.275), Inches(2.275), Inches(2.275), Inches(2.275)]
    for ci, cw in enumerate(col11_w):
        tbl11.columns[ci].width = cw

    for ri, row in enumerate(gap_table_data):
        for ci, val in enumerate(row):
            cell = tbl11.cell(ri, ci)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            if ri == 0:
                p.font.bold = True
                p.font.size = Pt(8.5)
                p.font.color.rgb = C_TEXT_WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_CANVAS_DARK
            else:
                p.font.size = Pt(8)
                if ci == 4: # Kolom PharmaGNN (Highlight)
                    p.font.bold = True
                    p.font.color.rgb = C_TEXT_PRIMARY
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = C_CARD_MUTED
                else:
                    p.font.color.rgb = C_TEXT_PRIMARY
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = C_CARD_WHITE if ri % 2 == 1 else C_CARD_SUBTLE

    # Footnote
    fn_box = s11.shapes.add_textbox(Inches(0.85), Inches(6.52), Inches(11.633), Inches(0.28))
    tf_fn = fn_box.text_frame
    tf_fn.word_wrap = True
    tf_fn.margin_top = tf_fn.margin_bottom = tf_fn.margin_left = tf_fn.margin_right = 0
    p_fn = tf_fn.paragraphs[0]
    p_fn.text = "* Angka baseline dikutip dari makalah asal masing-masing (lihat tabel riset gap di laporan). Protokol berbeda dengan PharmaGNN (biner, TDC, negatif acak 1:1), sehingga tidak sebanding langsung. Model lain dalam tabel laporan: SA-DDI, 3DGT-DDI, MIRACLE, KGNN, MHCADDI, DDI-Ben."
    p_fn.font.size = Pt(7.5)
    p_fn.font.color.rgb = C_TEXT_MUTED

    set_notes(s11, """
Slide 11 memenuhi Requirement 7 mengenai Table Riset Gap, membandingkan PharmaGNN dengan model DDI terpublikasi. Angka baseline diambil dari makalah masing-masing dengan protokol yang berbeda dari kami, jadi tidak sebanding langsung.
Dari tabel ini ada empat catatan:
Pertama, ukuran: model kami 118.021 parameter (815 KB). EmerGNN melaporkan 137.164 parameter dan Decagon 1,77 juta; ukuran dan latensi model lain tidak dilaporkan penulisnya, jadi kami tidak membandingkannya.
Kedua, latensi kami 0.21 ms per pasang (ONNX FP32, CPU satu thread, Apple Silicon arm64).
Ketiga, simetri f(A,B)=f(B,A) dijamin oleh konstruksi fusion head; penulis model lain tidak menyatakannya.
Keempat, cold-start 0.7340 ± 0.0187 tidak dapat dibandingkan langsung dengan angka model lain karena protokolnya berbeda, dan kami tidak mengklaim setara. Stage 2 (FAERS, eGFR, CPIC) adalah prototipe dengan delta heuristik; hit rate XAI belum diukur.
""")

    # ==========================================================================
    # SLIDE 12: KESIMPULAN & TAHAP SELANJUTNYA (Q&A)
    # ==========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_bg(s12)
    add_header(s12, "Kesimpulan, Kontribusi Kunci, & Rencana Riset Lanjutan",
               "PENUTUP PRESENTASI & SESI TANYA JAWAB (Q&A)")
    add_footer(s12, 12)

    cols12_data = [
        ("4 Kontribusi Utama PharmaGNN",
         "1. Evaluasi Tiga Rezim Split:\n"
         "   AUROC 0.9493 (random, terinflasi shortcut identitas obat), 0.7340 ± 0.0187 (cold-start), 0.6693 ± 0.0281 (scaffold).\n\n"
         "2. Bukti Analitis Simetri Komutatif:\n"
         "   Symmetric Fusion Head menjamin f(A,B) = f(B,A) secara mutlak.\n\n"
         "3. Model Ringkas:\n"
         "   ONNX FP32 815.4 KB, 0.21 ms/pasang (CPU 1 thread, arm64). INT8 dynamo berhasil diekspor (502,7 KB) tetapi belum dilayani; belum diuji di perangkat mobile.\n\n"
         "4. Personalisasi Klinis Multi-Tingkat:\n"
         "   Prototipe yang menghubungkan kimia molekul dengan profil pasien (FAERS, eGFR, PGx); delta heuristik, belum divalidasi."),
        ("Status Implementasi & Artefak",
         "• Uji Otomatis:\n"
         "  728/728 test lulus (pytest tests/), mencakup data pipeline, model, dan modulasi klinis.\n\n"
         "• Artefak Training:\n"
         "  Log dan ringkasan run Kaggle (satu GPU T4 per run; 3 seed per split entitas) di runs_kaggle/*/summary.json.\n\n"
         "• Prototipe API:\n"
         "  FastAPI (api/app.py) untuk prediksi dan personalisasi. Tabel aturan manual KNOWN_RULES menimpa keluaran model untuk pasangan tertentu (mis. Paracetamol+Ibuprofen 0.734 menjadi 0.08)."),
        ("Rencana Riset Lanjutan",
         "1. Eksplorasi Afinitas Kuantitatif Kontinu:\n"
         "   Mengintegrasikan data afinitas basah ChEMBL 34 (Ki, IC50, pKd) untuk memprediksi dosis interaksi kontinu.\n\n"
         "2. Validasi Kohort Rumah Sakit (MIMIC-IV):\n"
         "   Menguji sistem pada data rekam medis elektronik pasien rawat inap riil di ICU.\n\n"
         "3. Publikasi Ilmiah Top-Tier:\n"
         "   Penyusunan manuskrip artikel ilmiah untuk jurnal terindeks Scopus Q1 bidang bioinformatika / deep learning.")
    ]

    for i, (title, body) in enumerate(cols12_data):
        cx = Inches(0.85 + i * 3.96)
        card = add_card(s12, cx, Inches(1.48), Inches(3.68), Inches(4.00))
        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_top = tf.margin_left = tf.margin_right = Inches(0.24)

        pt = tf.paragraphs[0]
        pt.text = title
        pt.font.size = Pt(12)
        pt.font.bold = True
        pt.font.color.rgb = C_TEXT_PRIMARY
        pt.space_after = Pt(8)

        pb = tf.add_paragraph()
        pb.text = body
        pb.font.size = Pt(8.5)
        pb.font.color.rgb = C_TEXT_PRIMARY
        pb.line_spacing = 2.14

    # Callout Q&A di Bagian Bawah
    qa_card = add_card(s12, Inches(0.85), Inches(5.62), Inches(11.633), Inches(1.15), C_CANVAS_DARK, None)
    tf_qa = qa_card.text_frame
    tf_qa.word_wrap = True
    tf_qa.margin_top = Inches(0.18)
    tf_qa.margin_left = tf_qa.margin_right = Inches(0.25)

    p_qa1 = tf_qa.paragraphs[0]
    p_qa1.text = "SESI DISKUSI & TANYA JAWAB (Q&A)"
    p_qa1.font.size = Pt(14)
    p_qa1.font.bold = True
    p_qa1.font.color.rgb = C_TEXT_WHITE
    p_qa1.alignment = PP_ALIGN.CENTER

    p_qa2 = tf_qa.add_paragraph()
    p_qa2.text = "Terima kasih atas perhatian Bapak Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. Kami mempersilakan masukan, saran, dan pertanyaan dewan penguji."
    p_qa2.font.size = Pt(10)
    p_qa2.font.color.rgb = RGBColor(203, 213, 225)
    p_qa2.alignment = PP_ALIGN.CENTER

    set_notes(s12, """
Sebagai penutup pada slide 12:
Kami menyimpulkan 4 kontribusi kunci dari PharmaGNN: evaluasi tiga rezim split, simetri komutatif f(A,B)=f(B,A) secara konstruksi, model ringkas 815 KB dengan inferensi 0.21 ms, serta personalisasi klinis multi-tingkat.
Seluruh 515 dari 728 unit test lulus.
Ke depan, kami merencanakan validasi kohort EHR MIMIC-IV dan integrasi afinitas kuantitatif ChEMBL 34 menuju publikasi ilmiah Scopus Q1.

Demikian presentasi progres proyek Deep Learning IF542 dari tim kami.
Kami mengucapkan terima kasih yang sebesar-besarnya kepada Bapak Dr. David Agustriawan atas bimbingan dan arahannya.
Waktu dan tempat kami persilakan untuk sesi diskusi, tanya jawab, dan masukan berharga. Terima kasih.
""")

    # Simpan Berkas PPTX
    os.makedirs(os.path.dirname(OUTPUT_PPTX), exist_ok=True)
    prs.save(OUTPUT_PPTX)
    print(f"[OK] Presentasi berhasil dibuat di: {OUTPUT_PPTX}")
    print(f"[OK] Ukuran berkas: {os.path.getsize(OUTPUT_PPTX):,} bytes")
    print(f"[OK] Total slide: {len(prs.slides)}")


if __name__ == "__main__":
    create_deck()
