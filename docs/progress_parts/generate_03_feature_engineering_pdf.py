#!/usr/bin/env python3
"""
generate_03_feature_engineering_pdf.py

Menghasilkan dokumen PDF teknis akademik untuk Bagian 3:
"Rekayasa Fitur Molekuler dan Parameter Personalisasi Klinis (Feature Engineering)"
dalam proyek riset PharmaGNN.
"""

import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Canvas dua-arah untuk menghitung total halaman dan menggambar running header/footer."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#475569"))

        # Running Header (mulai dari halaman 2)
        if self._pageNumber > 1:
            self.drawString(36, 810, "PHARMAGNN: REKAYASA FITUR MOLEKULER & PERSONALISASI KLINIS")
            self.drawRightString(559, 810, "BAGIAN 3: FEATURE ENGINEERING")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 804, 559, 804)

        # Running Footer (seluruh halaman)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 36, 559, 36)

        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 24, "PharmaGNN Rekayasa Fitur | Tim Mahasiswa IF542 UMN | Dosen: Dr. David Agustriawan, Ph.D.")
        page_str = f"Halaman {self._pageNumber} dari {page_count}"
        self.drawRightString(559, 24, page_str)
        self.restoreState()


def build_pdf(output_pdf_path):
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    # Typography styles
    doc_title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#18181B'),
        spaceAfter=4
    )

    doc_subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#27272A'),
        spaceAfter=8
    )

    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#475569'),
        spaceAfter=12
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#18181B'),
        spaceBefore=11,
        spaceAfter=5,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#27272A'),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12.2,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=5
    )

    body_bold_style = ParagraphStyle(
        'BodyBold_Custom',
        parent=body_style,
        fontName='Helvetica-Bold'
    )

    formula_style = ParagraphStyle(
        'Formula_Custom',
        parent=styles['Normal'],
        fontName='Courier-Bold',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#18181B'),
        alignment=1, # Center
        spaceBefore=3,
        spaceAfter=3
    )

    formula_box_style = ParagraphStyle(
        'FormulaBox_Custom',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#18181B')
    )

    callout_style = ParagraphStyle(
        'Callout_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor('#1E293B')
    )

    table_header_style = ParagraphStyle(
        'TableHeader_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.white
    )

    table_cell_style = ParagraphStyle(
        'TableCell_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor('#1E293B')
    )

    table_cell_bold_style = ParagraphStyle(
        'TableCellBold_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor('#18181B')
    )

    table_cell_center_style = ParagraphStyle(
        'TableCellCenter_Custom',
        parent=table_cell_style,
        alignment=1
    )

    story = []

    # Header Dokumen
    story.append(Paragraph("Rekayasa Fitur Molekuler dan Parameter Personalisasi Klinis", doc_title_style))
    story.append(Paragraph("Metodologi Representasi Kimiawi Diferensiabel dan Modulasi Risiko Pasien Multi-Tingkat", doc_subtitle_style))
    meta_text = (
        "<b>Tim Peneliti Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); "
        "3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045)<br/>"
        "<b>Program:</b> Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceBefore=0, spaceAfter=8))

    # Ringkasan Eksekutif Rekayasa Fitur
    intro_box = [[
        Paragraph(
            "<b>Pemisahan Hierarki Dua Tahap:</b> Rekayasa fitur dalam PharmaGNN membedakan secara tegas antara "
            "representasi fisikokimia invarian tingkat molekul (Tahap 1) dan modulasi risiko adaptif berbasis faktor "
            "fisiologis serta farmakogenomik pasien (Tahap 2). Pemisahan ini menjamin prediksi kimiawi murni tetap stabil "
            "dan komutatif, sementara skor risiko klinis disesuaikan dengan penalti logit aditif (hanya penalti usia dan tabel alel PGx yang diturunkan dari data; bobot lain ditetapkan manual dan belum divalidasi).",
            callout_style
        )
    ]]
    t_intro = Table(intro_box, colWidths=[523])
    t_intro.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F1F5F9")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E1")),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_intro)
    story.append(Spacer(1, 6))

    # Bagian 1: Representasi Graf Molekuler
    story.append(Paragraph("1. Representasi Graf Molekuler pada Tingkat Atom", h1_style))
    story.append(Paragraph(
        "Setiap struktur senyawa obat dikonversi dari string SMILES menjadi graf molekuler tidak berarah "
        "G = (V, E) menggunakan modul RDKit. Struktur simpul V mewakili atom individu dan himpunan sisi E mewakili ikatan kovalen.",
        body_style
    ))

    story.append(Paragraph("1.1 Vektor Fitur Simpul Atom (x_v in R^24)", h2_style))
    story.append(Paragraph(
        "Setiap simpul atom dikodekan ke dalam vektor fitur riil berdimensi 24 yang merepresentasikan properti fisikokimia lokal atom:",
        body_style
    ))

    atom_feat_data = [
        [
            Paragraph("Dimensi", table_header_style),
            Paragraph("Properti Fisikokimia Atom", table_header_style),
            Paragraph("Metode Encoding", table_header_style),
            Paragraph("Rentang Nilai & Konfigurasi", table_header_style)
        ],
        [
            Paragraph("1-14 (14D)", table_cell_bold_style),
            Paragraph("Simbol Unsur Kimiawi", table_cell_style),
            Paragraph("One-hot encoding", table_cell_style),
            Paragraph("[C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown]", table_cell_style)
        ],
        [
            Paragraph("15-20 (6D)", table_cell_bold_style),
            Paragraph("Hibridisasi Orbital Atom", table_cell_style),
            Paragraph("One-hot encoding", table_cell_style),
            Paragraph("[SP, SP2, SP3, SP3D, SP3D2, Unknown]", table_cell_style)
        ],
        [
            Paragraph("21 (1D)", table_cell_bold_style),
            Paragraph("Derajat Valensi (Total Ikatan)", table_cell_style),
            Paragraph("Skalar ternormalisasi", table_cell_style),
            Paragraph("TotalDegree / 6.0", table_cell_style)
        ],
        [
            Paragraph("22 (1D)", table_cell_bold_style),
            Paragraph("Muatan Formal Ionik", table_cell_style),
            Paragraph("Skalar riil langsung", table_cell_style),
            Paragraph("Nilai muatan ionik atom, tidak dinormalisasi (-2 sampai +4 pada 1.706 obat)", table_cell_style)
        ],
        [
            Paragraph("23 (1D)", table_cell_bold_style),
            Paragraph("Aromatisitas Cincin", table_cell_style),
            Paragraph("Biner indikator", table_cell_style),
            Paragraph("1.0 jika berada dalam cincin aromatik, 0.0 jika alifatik", table_cell_style)
        ],
        [
            Paragraph("24 (1D)", table_cell_bold_style),
            Paragraph("Jumlah Atom Hidrogen", table_cell_style),
            Paragraph("Skalar ternormalisasi", table_cell_style),
            Paragraph("TotalNumHs / 4.0", table_cell_style)
        ],
    ]
    t_atom = Table(atom_feat_data, colWidths=[65, 130, 110, 218])
    t_atom.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_atom)
    story.append(Spacer(1, 5))

    story.append(Paragraph("1.2 Topologi Ikatan Tanpa Fitur Tepi Buatan", h2_style))
    story.append(Paragraph(
        "Konektivitas antar-atom direpresentasikan oleh matriks indeks sisi edge_index berukuran [2, 2E] tanpa atribut tepi "
        "tambahan (edge_attr). Ikatan kovalen diduplikasi bolak-balik: (u -> v) dan (v -> u). Peniadaan fitur sisi buatan "
        "mengurangi jejak memori secara signifikan dan menjaga format komputasi tetap efisien saat diekspor ke ONNX runtime.",
        body_style
    ))

    # Bagian 2: Soft Substructure Assignment
    story.append(Paragraph("2. Pengelompokan Substruktur Terpelajari (Soft Substructure Assignment)", h1_style))
    story.append(Paragraph(
        "Metode fragmentasi deterministik seperti BRICS (Breaking of Retrosynthetically Interesting Chemical Substructures) "
        "maupun dekomposisi Bemis-Murcko memotong ikatan kimia secara kaku berdasarkan aturan heuristik eksternal. "
        "Pendekatan tersebut memiliki kelemahan mendasar: memutus aliran gradien diferensiabel balik (backpropagation), "
        "merusak resonansi delokalisasi elektron aromatik, dan membatasi representasi atom menjadi partisi biner yang kaku.",
        body_style
    ))

    story.append(Paragraph("2.1 Formulasi Matematis Substructure Pooling (K=4 Token Farmakofor)", h2_style))
    story.append(Paragraph(
        "PharmaGNN mengatasi batasan tersebut melalui lapisan SubstructurePooler. Representasi laten atom h_i in R^64 "
        "hasil 3 lapisan GATv2 diproyeksikan ke K=4 token substruktur fungsional menggunakan matriks terpelajari W_assign in R^(K x D):",
        body_style
    ))

    f_box = [
        [Paragraph("Bobot Penugasan Atom:  w_{i, k} = softmax( W_assign · h_i )_k  in  R^K", formula_style)],
        [Paragraph("Representasi Token Farmakofor:  T_k = ( sum_{i in V} w_{i, k} · h_i ) / ( sum_{i in V} w_{i, k} + eps )  in  R^64", formula_style)]
    ]
    t_f = Table(f_box, colWidths=[523])
    t_f.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_f)
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "Konstanta eps = 1e-9 mencegah pembagian nol. Komputasi diimplementasikan melalui perkalian matriks tensor "
        "(mask_t @ weighted) sehingga ukuran token invarian terhadap jumlah atom molekul serta kompatibel dengan dynamic batching ONNX. "
        "Model mampu mengelompokkan gugus fungsi kunci (seperti cincin fenil, gugus karboksilat, amina alifatik, dan heterosiklik) "
        "secara end-to-end tanpa membutuhkan aturan SMARTS manual saat inferensi primer.",
        body_style
    ))

    # Bagian 3: Komparasi terhadap Baseline ECFP4 Morgan
    story.append(Paragraph("3. Komparasi terhadap Baseline Fingerprint Molekuler Tradisional", h1_style))
    story.append(Paragraph(
        "Untuk memvalidasi arsitektur graf substruktur, model dikomparasikan terhadap baseline Extended-Connectivity "
        "Fingerprints (ECFP4 / Morgan radius 2, 1024-bit). Pasangan obat pada baseline dihubungkan melalui fusi simetris komutatif "
        "X(A, B) = [ f_A * f_B , |f_A - f_B| ] berdimensi 2048, di mana perkalian elemen bertindak sebagai bitwise AND dan selisih absolut "
        "bertindak sebagai bitwise XOR.",
        body_style
    ))

    comp_table_data = [
        [
            Paragraph("Aspek Perbandingan", table_header_style),
            Paragraph("Baseline Tradisional ECFP4 Morgan", table_header_style),
            Paragraph("Soft Substructure GNN (PharmaGNN)", table_header_style)
        ],
        [
            Paragraph("Bentuk Representasi", table_cell_bold_style),
            Paragraph("Vektor biner sparse statis (1024 bit)", table_cell_style),
            Paragraph("Vektor kontinu dinamis (K=4 token x 64D = 256D)", table_cell_style)
        ],
        [
            Paragraph("Kapasitas Diferensiabel", table_cell_bold_style),
            Paragraph("Aturan hash tetap, tidak dapat dioptimasi balik", table_cell_style),
            Paragraph("Diferensiabel penuh end-to-end via GATv2 & W_assign", table_cell_style)
        ],
        [
            Paragraph("Fenomena Tabrakan (Hash)", table_cell_bold_style),
            Paragraph("Rentan bit collision (substruktur berbeda jatuh di bit sama)", table_cell_style),
            Paragraph("Bebas collision, embedding berada pada manifold laten halus", table_cell_style)
        ],
        [
            Paragraph("Topologi & Jarak Relatif", table_cell_bold_style),
            Paragraph("Informasi spasial dan jalur konektivitas global hilang", table_cell_style),
            Paragraph("Mempertahankan struktur graf lengkap dan keterkaitan lokal", table_cell_style)
        ],
        [
            Paragraph("Interaksi Antar-Molekul", table_cell_bold_style),
            Paragraph("Operasi bitwise statis (AND & XOR) tanpa interaksi silang", table_cell_style),
            Paragraph("Multi-Head Cross-Attention dinamis antar-substruktur kedua obat", table_cell_style)
        ],
        [
            Paragraph("Generalisasi Scaffold", table_cell_bold_style),
            Paragraph("Rentan menghafal bit spesifik dari kerangka latihan", table_cell_style),
            Paragraph("Mempelajari pola geometri farmakofor fungsional yang adaptif", table_cell_style)
        ],
    ]
    t_comp = Table(comp_table_data, colWidths=[120, 201, 202])
    t_comp.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_comp)
    story.append(Spacer(1, 8))

    # Page break untuk Bagian 4 & 5 agar layout rapi dan seimbang
    story.append(PageBreak())

    # Bagian 4: Parameter Personalisasi Klinis Pasien (Stage 2)
    story.append(Paragraph("4. Rekayasa Parameter Personalisasi Klinis Pasien (Stage 2)", h1_style))
    story.append(Paragraph(
        "Model kimia murni Tahap 1 menghasilkan probabilitas dasar S_mol in [0, 1]. Namun, luaran klinis interaksi obat "
        "sangat dipengaruhi oleh parameter farmakokinetik pasien. Modulasi risiko diimplementasikan pada ruang logit aditif:",
        body_style
    ))

    logit_formula_box = [
        [Paragraph("logit(S_mol) = ln( S_mol / (1 - S_mol) )", formula_style)],
        [Paragraph("Risk_final = sigma( logit(S_mol) + Delta_demo + Delta_renal + Delta_pgx + Delta_cardiac + Delta_herbal )", formula_style)]
    ]
    t_l = Table(logit_formula_box, colWidths=[523])
    t_l.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
    ]))
    story.append(t_l)
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "Arsitektur Three-Tier Graceful Degradation memastikan proses inferensi tidak pernah gagal jika data pasien tidak lengkap: "
        "Tier 1 (Fallback tanpa profil, semua Delta = 0, Risk_final = S_mol); Tier 2 (Demografi & Farmakovigilans); dan "
        "Tier 3 (Lab Biomarker eGFR, Farmakogenomik CPIC, Interval QTc EKG, serta Suplemen Herbal).",
        body_style
    ))

    story.append(Paragraph("4.1 Kalibrasi Demografi Berbasis Bukti FDA FAERS", h2_style))
    story.append(Paragraph(
        "Penalti usia lanjut diturunkan dari 29.096 laporan berumur (hanya 6 pasangan obat: warfarin+aspirin, warfarin+acetaminophen, "
        "warfarin+ibuprofen, simvastatin+amiodarone, clopidogrel+omeprazole, digoxin+amiodarone; 4.238 berluaran fatal) pada "
        "basis data FDA Adverse Event Reporting System (FAERS). Pada populasi usia 0-64 tahun terdapat 1.105 kasus fatal dan 8.763 non-fatal, "
        "sedangkan usia >= 65 tahun terdapat 3.133 kasus fatal dan 16.095 non-fatal. Nilai Reporting Odds Ratio (ROR) dihitung:",
        body_style
    ))

    ror_calc_box = [[
        Paragraph(
            "<b>ROR (Usia >= 65 vs 0-64)</b> = (3.133 × 8.763) / (16.095 × 1.105) = 27.454.479 / 17.784.975 = <b>1.5433</b><br/>"
            "<b>Penalti Logit Usia Geriatri:</b> &Delta;<sub>age</sub> = ln(1.5433) = <b>+0.4339</b> (diterapkan otomatis pada usia &ge; 65 tahun, untuk semua pasangan obat). Keterbatasan: ROR kasar tanpa kontrol perancu; luaran fatal dipilih (luaran serius memberi ln ROR = -0.2367).<br/>"
            "<b>Kondisi Fisiologis Rentan Lain (bobot manual, belum divalidasi):</b> Kehamilan (&Delta;<sub>preg</sub> = <b>+0.10</b>) dan Disfungsi Hepar (&Delta;<sub>hep</sub> = <b>+0.12</b>).",
            callout_style
        )
    ]]
    t_ror = Table(ror_calc_box, colWidths=[523])
    t_ror.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F4F4F5")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#3F3F46")),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_ror)
    story.append(Spacer(1, 5))

    story.append(Paragraph("4.2 Nefrologi Kuantitatif: Klirens Ginjal CKD-EPI 2021", h2_style))
    story.append(Paragraph(
        "Penurunan ekskresi ginjal diukur secara kuantitatif melalui estimasi laju filtrasi glomerulus (eGFR) menggunakan "
        "persamaan baku 2021 CKD-EPI berbasis serum kreatinin (Scr, mg/dL) tanpa variabel ras:",
        body_style
    ))

    egfr_box = [
        [Paragraph("eGFR = 142 × min(Scr/kappa, 1)^alpha × max(Scr/kappa, 1)^(-1.200) × 0.9938^Age × [1.012 jika perempuan]", formula_style)],
        [Paragraph("Penalti Eliminasi Renal:  Delta_renal = min( 0.25 , max( 0.0 , ((90 - eGFR) / 90) × 0.25 ) )", formula_style)]
    ]
    t_egfr = Table(egfr_box, colWidths=[523])
    t_egfr.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.8, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
    ]))
    story.append(t_egfr)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Keterangan: kappa = 0.7 (perempuan) atau 0.9 (laki-laki); alpha = -0.241 (perempuan) atau -0.302 (laki-laki). "
        "Fungsi penalti bernilai 0.0 jika eGFR >= 90 mL/min/1.73 m^2 dan meningkat secara proporsional hingga mencapai batas 0.25 pada gagal ginjal terminal.",
        body_style
    ))

    story.append(Paragraph("4.3 Farmakogenomik Enzim Sitokrom P450 (CPIC & PharmGKB Level 1A)", h2_style))
    story.append(Paragraph(
        "Sistem mengintegrasikan katalog fungsi alel enzim sitokrom P450 dan transporter SLCO1B1 untuk memetakan diplotipe "
        "pasien ke dalam kategori fenotipe metabolizer klinis:",
        body_style
    ))

    pgx_table_data = [
        [
            Paragraph("Fenotipe Metabolizer", table_header_style),
            Paragraph("Kriteria Fungsional Alel Pasien", table_header_style),
            Paragraph("Penalti Logit (Delta_pgx)", table_header_style)
        ],
        [
            Paragraph("Poor Metabolizer (PM)", table_cell_bold_style),
            Paragraph("Membawa dua alel defisien / non-fungsi (misalnya CYP2C9 *2/*3, CYP2D6 *4/*4, CYP3A4 *22/*22)", table_cell_style),
            Paragraph("+0.45", table_cell_center_style)
        ],
        [
            Paragraph("Intermediate Metabolizer (IM)", table_cell_bold_style),
            Paragraph("Membawa satu alel fungsi normal dan satu alel defisien (misalnya CYP2C19 *1/*2)", table_cell_style),
            Paragraph("+0.225", table_cell_center_style)
        ],
        [
            Paragraph("Normal Metabolizer (NM)", table_cell_bold_style),
            Paragraph("Dua alel fungsi normal wild-type (misalnya *1/*1)", table_cell_style),
            Paragraph("0.00", table_cell_center_style)
        ],
        [
            Paragraph("Rapid / Ultrarapid", table_cell_bold_style),
            Paragraph("Membawa alel peningkatan aktivitas enzimatis (misalnya *17)", table_cell_style),
            Paragraph("0.00", table_cell_center_style)
        ],
    ]
    t_pgx = Table(pgx_table_data, colWidths=[120, 313, 90])
    t_pgx.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_pgx)
    story.append(Spacer(1, 4))

    story.append(Paragraph("4.4 Kardiotoksisitas CredibleMeds dan Interaksi Jamu Herbal", h2_style))
    story.append(Paragraph(
        "Kardiotoksisitas aritmia Torsades de Pointes dipetakan melalui kategori CredibleMeds QTDrugs: "
        "Known Risk atau baseline interval QTc >= 470 ms (&Delta;<sub>cardiac</sub> = +0.35); Possible Risk atau QTc 450-469 ms "
        "(&Delta;<sub>cardiac</sub> = +0.20); serta Conditional Risk (&Delta;<sub>cardiac</sub> = +0.15). "
        "Interaksi jamu lokal Indonesia (KNApSAcK & Supp.AI) menyertakan ekstrak Curcuma longa (kunyit, &Delta; = +0.15), "
        "Andrographis paniculata (sambiloto, &Delta; = +0.20), Hypericum perforatum (St. John's Wort, &Delta; = +0.30), "
        "dan Citrus paradisi (grapefruit, &Delta; = +0.30) dengan batas akumulasi &Delta;<sub>herbal</sub> &le; 0.40.",
        body_style
    ))

    # Bagian 5: Ringkasan Fitur dan Verifikasi
    story.append(Paragraph("5. Ringkasan Parameter dan Verifikasi Sistem", h1_style))

    summary_table_data = [
        [
            Paragraph("Parameter Fitur", table_header_style),
            Paragraph("Dimensi / Nilai", table_header_style),
            Paragraph("Basis Bukti / Rujukan", table_header_style),
            Paragraph("Peran Teknis dalam Pipeline", table_header_style)
        ],
        [
            Paragraph("Simbol Atom", table_cell_bold_style),
            Paragraph("14D one-hot", table_cell_style),
            Paragraph("Simbol periodik FDA", table_cell_style),
            Paragraph("Identitas kimia dasar atom obat", table_cell_style)
        ],
        [
            Paragraph("Hibridisasi Orbital", table_cell_bold_style),
            Paragraph("6D one-hot", table_cell_style),
            Paragraph("RDKit Orbital Model", table_cell_style),
            Paragraph("Geometri spasial lokal ikatan", table_cell_style)
        ],
        [
            Paragraph("Valensi, Muatan, Cincin, H", table_cell_bold_style),
            Paragraph("4D skalar", table_cell_style),
            Paragraph("Topologi RDKit", table_cell_style),
            Paragraph("Kerapatan elektron & aromatisitas", table_cell_style)
        ],
        [
            Paragraph("Substructure Pooler", table_cell_bold_style),
            Paragraph("K=4 x 64D", table_cell_style),
            Paragraph("W_assign terpelajari", table_cell_style),
            Paragraph("Ekstraksi token farmakofor", table_cell_style)
        ],
        [
            Paragraph("Cross-Attention Fusi", table_cell_bold_style),
            Paragraph("512D simetris", table_cell_style),
            Paragraph("Hadamard & Abs-Diff", table_cell_style),
            Paragraph("Interaksi silang komutatif f(A,B)=f(B,A)", table_cell_style)
        ],
        [
            Paragraph("Penalti Usia Geriatri", table_cell_bold_style),
            Paragraph("+0.4339 (logit)", table_cell_style),
            Paragraph("FAERS (4.238 fatal dari 29.096 laporan, 6 pasangan; ROR 1.5433)", table_cell_style),
            Paragraph("Koreksi risiko usia >= 65 tahun", table_cell_style)
        ],
        [
            Paragraph("Klirens Ginjal eGFR", table_cell_bold_style),
            Paragraph("0.0 - 0.25", table_cell_style),
            Paragraph("Formula 2021 CKD-EPI", table_cell_style),
            Paragraph("Koreksi disfungsi eliminasi renal", table_cell_style)
        ],
        [
            Paragraph("Farmakogenomik CYP450", table_cell_bold_style),
            Paragraph("0.0 - 0.45", table_cell_style),
            Paragraph("CPIC / PharmGKB Level 1A", table_cell_style),
            Paragraph("Penyesuaian kapasitas metabolik enzim", table_cell_style)
        ],
        [
            Paragraph("Kardiotoksisitas QTc", table_cell_bold_style),
            Paragraph("0.0 - 0.35", table_cell_style),
            Paragraph("CredibleMeds QTDrugs", table_cell_style),
            Paragraph("Pencegahan aritmia fatal TdP", table_cell_style)
        ],
        [
            Paragraph("Interaksi Herbal & Jamu", table_cell_bold_style),
            Paragraph("0.0 - 0.40", table_cell_style),
            Paragraph("KNApSAcK & Supp.AI", table_cell_style),
            Paragraph("Modulasi suplemen dan jamu lokal", table_cell_style)
        ],
    ]
    t_summary = Table(summary_table_data, colWidths=[105, 80, 168, 170])
    t_summary.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_summary)
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "<b>Status Verifikasi:</b> Seluruh modul rekayasa fitur di atas telah diuji menggunakan rangkaian pengujian otomatis "
        "(tests/test_pipeline.py dan src/personalization.py) yang lulus. Komputasi mempertahankan invarian "
        "simetri komutatif mutlak f(A, B) = f(B, A) serta stabil tanpa kegagalan numerik pada kondisi ekstrem.",
        body_style
    ))

    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF berhasil dibuat di: {output_pdf_path}")


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_pdf = os.path.join(out_dir, "03_feature_engineering.pdf")
    build_pdf(out_pdf)
