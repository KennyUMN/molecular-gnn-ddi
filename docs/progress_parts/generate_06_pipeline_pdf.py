"""generate_06_pipeline_pdf.py

Menghasilkan dokumen PDF publikasi ilmiah untuk Bagian 6: Riset & Engineering
Pipeline End-to-End Proyek PharmaGNN (Mata Kuliah IF542 Deep Learning, UMN).
"""
import os
import sys
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable, Preformatted
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = "/Users/kennyvws/projects/molecular-gnn-ddi"
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "docs", "progress_parts", "06_riset_pipeline.pdf")


class NumberedCanvas(canvas.Canvas):
    """Canvas dua tahap untuk menambahkan penomoran halaman dinamis dan header/footer."""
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

    def draw_decorations(self, num_pages):
        w, h = A4
        self.saveState()

        # Running Header pada halaman > 1
        if self._pageNumber > 1:
            self.setFillColor(colors.HexColor("#18181B"))
            self.rect(36, h - 28, w - 72, 1.5, fill=1, stroke=0)

            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(colors.HexColor("#18181B"))
            self.drawString(36, h - 22, "BAGIAN 6: RISET & ENGINEERING PIPELINE END-TO-END — PHARMAGNN")

            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawRightString(w - 36, h - 22, "IF542 DEEP LEARNING | UNIVERSITAS MULTIMEDIA NUSANTARA")

        # Running Footer pada seluruh halaman
        self.setFillColor(colors.HexColor("#CBD5E1"))
        self.rect(36, 30, w - 72, 0.75, fill=1, stroke=0)

        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 20, "PharmaGNN Riset Pipeline | Tim Mahasiswa IF542 UMN | Dosen: Dr. David Agustriawan, Ph.D.")
        self.drawRightString(w - 36, 20, f"Halaman {self._pageNumber} dari {num_pages}")

        self.restoreState()


def build_pdf():
    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=40,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    c_primary = colors.HexColor("#18181B")
    c_dark = colors.HexColor("#18181B")
    c_slate = colors.HexColor("#1E293B")
    c_muted = colors.HexColor("#475569")
    c_bg_box = colors.HexColor("#F4F4F5")
    c_bg_code = colors.HexColor("#F8FAFC")

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=17,
        textColor=c_dark,
        spaceAfter=2
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#27272A"),
        spaceAfter=4
    )

    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10.5,
        textColor=c_muted,
        spaceAfter=6
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=12.5,
        textColor=c_dark,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#27272A"),
        spaceBefore=4,
        spaceAfter=2,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10.5,
        textColor=c_slate,
        spaceAfter=4
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=c_slate,
        leftIndent=10,
        firstLineIndent=-7,
        spaceAfter=2
    )

    callout_style = ParagraphStyle(
        'Callout_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#18181B")
    )

    th_style = ParagraphStyle(
        'TH_Style',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=6.5,
        leading=8.5,
        textColor=colors.white,
        alignment=1
    )

    td_style = ParagraphStyle(
        'TD_Style',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=6.5,
        leading=8.5,
        textColor=c_slate
    )

    td_bold = ParagraphStyle(
        'TD_Bold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=6.5,
        leading=8.5,
        textColor=c_dark
    )

    code_ascii = ParagraphStyle(
        'CodeAscii',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=6.0,
        leading=7.8,
        textColor=colors.HexColor("#18181B")
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("LAPORAN PROGRES PENELITIAN DEEP LEARNING (IF542)", title_style))
    story.append(Paragraph("Bagian 6: Riset & Engineering Pipeline End-to-End — PharmaGNN", subtitle_style))

    meta_text = (
        "<b>Tim Peneliti Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); "
        "3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045)<br/>"
        "<b>Program:</b> Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceAfter=5))

    # Executive Summary Box
    summary_html = (
        "<b>Ringkasan Eksekutif Riset Pipeline:</b> Pipeline riset dan rekayasa PharmaGNN disusun dalam 5 fase terintegrasi yang "
        "menghubungkan data kimia mentah dengan keputusan klinis terpersonalisasi. Dimulai dari penyerapan 382.804 pasangan obat TDC "
        "DrugBank (1.706 obat unik; 259 baris dibuang karena 1 SMILES tak terparse, 382.545 dipakai) dengan sanitasi RDKit (Fase 0; salt stripping tidak diimplementasikan), data dibagi melalui protokol 3 rezim split berbasis hash "
        "(Fase 1). Pelatihan GNN kimiawi Stage 1 (Fase 2) mengimplementasikan Dual-Branch GATv2, Soft Substructure Pooling K=4, "
        "Bi-Directional Cross-Attention, dan Symmetric Commutative Fusion Head (118.021 parameter). Lapisan klinis Stage 2 (Fase 3) "
        "menerapkan Three-Tier Graceful Degradation dengan penalti usia dari FDA FAERS (29.096 laporan berumur untuk 6 pasangan obat, 4.238 fatal; ROR 1.5433; bobot lain manual dan belum divalidasi), klirens ginjal CKD-EPI 2021, "
        "dan farmakogenomik CPIC/PharmGKB Level 1A. Fase 4 menyediakan penjelasan saliensi dan 10 motif SMARTS CYP450 sebagai ground truth (kecocokan saliensi-motif belum diukur) "
        "serta mengekspor model ke biner ONNX Opset 18 FP32 (815.4 KB; ekspor INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4; artefak jit-trace lama yang gagal)) dengan latensi CPU ~0.21 ms per pasang obat (ONNX Runtime, single-thread, Apple Silicon arm64)."
    )
    box_data = [[Paragraph(summary_html, callout_style)]]
    box_table = Table(box_data, colWidths=[523])
    box_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), c_bg_box),
        ('BOX', (0, 0), (-1, -1), 0.75, c_primary),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 7),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(box_table)
    story.append(Spacer(1, 5))

    # Section 1: Architecture Pipeline Overview
    story.append(Paragraph("1. Arsitektur Diagram Alur Pipeline End-to-End", h1_style))
    p_arch = (
        "Seluruh siklus hidup eksperimen dan rekayasa perangkat lunak PharmaGNN terstruktur dalam lima tahapan linear yang saling "
        "terkunci secara fungsional. Diagram berikut menggambarkan perpindahan representasi data dari representasi string molekuler "
        "hingga biner inferensi di perangkat klinik tepi:"
    )
    story.append(Paragraph(p_arch, body_style))

    ascii_flowchart = (
        "+---------------------------------------------------------------------------------------------------------+\n"
        "| FASE 0: DATA INGESTION & SANITASI RDKit (src/dataset.py)                                                |\n"
        "|   TDC DrugBank DDI (191.402 Positif) + Sampel Negatif Non-Edge Acak (191.402 Negatif) -> 382.804 Pasang |\n"
        "|   RDKit Parsing -> Canonical SMILES -> (tanpa salt stripping) -> Ekstraksi Graf 2D (Node 24D, Edge 2D)  |\n"
        "+----------------------------------------------------+----------------------------------------------------+\n"
        "                                                     |\n"
        "                                                     v\n"
        "+---------------------------------------------------------------------------------------------------------+\n"
        "| FASE 1: PARTISI DATA TANPA KEBOCORAN (src/dataset.py)                                                   |\n"
        "|   Protokol 3 Rezim MD5: Random Transductive (80/10/10) | Bemis-Murcko Scaffold | Inductive Cold-Start   |\n"
        "|   Held-Out Clinical Pair Exclusion: Warfarin + Aspirin diproteksi mutlak dari kebocoran data latih      |\n"
        "+----------------------------------------------------+----------------------------------------------------+\n"
        "                                                     |\n"
        "                                                     v\n"
        "+---------------------------------------------------------------------------------------------------------+\n"
        "| FASE 2: PEMODELAN GNN KIMIAWI STAGE 1 (src/model.py; kaggle_train.py)                                   |\n"
        "|   Siamese GATv2 (3 Layer, D=64) -> Soft Substructure Pooling (K=4 Tokens) -> Bi-Cross-Attention         |\n"
        "|   Symmetric Commutative Fusion: [vec(A)*vec(B) || |vec(A)-vec(B)|] -> MLP Classifier -> S_mol in [0,1]  |\n"
        "+----------------------------------------------------+----------------------------------------------------+\n"
        "                                                     |\n"
        "                                                     v\n"
        "+---------------------------------------------------------------------------------------------------------+\n"
        "| FASE 3: INTEGRASI LAPISAN KLINIS STAGE 2 (src/personalization.py)                                       |\n"
        "|   Transformasi Logit Space: Risk = sigmoid(logit(S_mol) + Delta_demo + Delta_renal + Delta_pgx)         |\n"
        "|   Three-Tier Degradation: Tier 1 (Fallback S_mol) | Tier 2 (FAERS Age/Hamil) | Tier 3 (CKD-EPI & CPIC)  |\n"
        "+----------------------------------------------------+----------------------------------------------------+\n"
        "                                                     |\n"
        "                                                     v\n"
        "+---------------------------------------------------------------------------------------------------------+\n"
        "| FASE 4: VALIDASI XAI GROUND-TRUTH & KOMPILASI MODEL EDGE (src/explain.py; src/export_onnx.py; app.py)   |\n"
        "|   Vanilla Gradient Saliency + 10 SMARTS CYP450 (hit rate belum diukur) | ONNX Opset 18 FP32 (815.4 KB)  |\n"
        "|   Benchmarking CPU Single-Thread (~0.21 ms/pasang) | Layanan Microservice REST API (POST /api/predict)  |\n"
        "+---------------------------------------------------------------------------------------------------------+"
    )
    story.append(Preformatted(ascii_flowchart, code_ascii))
    story.append(Spacer(1, 4))

    # Section 2: Phase 0
    story.append(Paragraph("2. Fase 0: Data Ingestion & Sanitasi RDKit", h1_style))
    p_f0 = (
        "Fase 0 mengonversi struktur molekul obat ke representasi graf topologi 2D "
        "(garam dan counter-ion TIDAK dibuang; salt stripping belum diimplementasikan):"
    )
    story.append(Paragraph(p_f0, body_style))

    story.append(Paragraph("<b>1. Sumber Data Primer & Sampling Negatif Terkontrol:</b> Data mentah diambil dari TDC DrugBank DDI v5.1.8 "
                           "mencakup 1.706 obat DrugBank (mayoritas molekul kecil; juga peptida, ion logam, gas) dengan 191.402 pasangan interaksi positif ($y=1$). Melalui sampling "
                           "non-edge seragam acak (seed 42, dari satu himpunan obat), pasangan obat tanpa catatan interaksi pada DrugBank disampling sebanyak "
                           "191.402 pasang ($y=0$), membentuk total 382.804 pasangan seimbang 1:1 (259 baris dibuang karena 1 SMILES tak terparse; 382.545 dipakai).", bullet_style))
    story.append(Paragraph("<b>2. Pipa Sanitasi RDKit (tanpa Salt Stripping):</b> String SMILES diparsing menggunakan Chem.MolFromSmiles(sanitize=True). "
                           "Salt stripping TIDAK diimplementasikan: fragmen garam dan pelarut tetap berada pada graf. "
                           "Validasi valensi dan kekulisasi menolak senyawa anomali (SMILES tak terparse dibuang).", bullet_style))
    story.append(Paragraph("<b>3. Ekstraksi Vektor Fitur Node 24-Dimensi:</b> Setiap atom berat dikonversi menjadi vektor numerik 24D: "
                           "One-hot simbol atom 14D (C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown); One-hot hibridisasi orbital 6D "
                           "(SP, SP2, SP3, SP3D, SP3D2, Unknown); Derajat valensi ternormalisasi TotalDegree/6.0 (1D); Muatan formal integer tanpa normalisasi (1D); "
                           "Indikator aromatisitas biner (1D); dan Rasio hidrogen implisit TotalNumHs/4.0 (1D).", bullet_style))
    story.append(Paragraph("<b>4. Matriks Konektivitas Ikatan Kovalen 2D:</b> Disimpan dalam directed edge list dua arah edge_index [2, 2E] "
                           "tanpa menghitung fitur ikatan 3D force-field (seperti MMFF94 atau DFT) yang lambat. Strategi ini mempertahankan "
                           "efisiensi komputasi edge runtime.", bullet_style))
    story.append(Spacer(1, 4))

    # Section 3: Phase 1
    story.append(Paragraph("3. Fase 1: Partisi Data Tanpa Kebocoran (Leakage-Free Partitioning)", h1_style))
    p_f1 = (
        "Random Split membagi data per pasangan sehingga obat dan kerangka cincin yang sama muncul di kedua subset latih dan uji; pada data ini baseline tanpa struktur kimia "
        "sudah mencapai AUROC ~0.88 (pintasan identitas obat). PharmaGNN "
        "melaporkan 3 rezim partisi berbasis MD5 hashing (modulo 10):"
    )
    story.append(Paragraph(p_f1, body_style))

    split_table_data = [
        [Paragraph("Rezim Partisi", th_style), Paragraph("Kunci Hashing", th_style), Paragraph("Train", th_style), Paragraph("Val", th_style), Paragraph("Test", th_style), Paragraph("Karakteristik & Integritas Ilmiah", th_style)],
        [Paragraph("Random Transductive", td_bold), Paragraph("name_a|name_b", td_style), Paragraph("305.766", td_style), Paragraph("38.291", td_style), Paragraph("38.488", td_style), Paragraph("Benchmark standar; pasangan acak; kerangka cincin berbagi antar-split.", td_style)],
        [Paragraph("Bemis-Murcko Scaffold", td_bold), Paragraph("Murcko Scaffold", td_style), Paragraph("200.383", td_style), Paragraph("4.560", td_style), Paragraph("10.979", td_style), Paragraph("Scaffold disjoint; kerangka cincin uji tidak ada di train set. Seluruh obat acyclic masuk ke test (tidak pernah dilatih).", td_style)],
        [Paragraph("Inductive Cold-Start", td_bold), Paragraph("Single Drug Name", td_style), Paragraph("258.988", td_style), Paragraph("2.607", td_style), Paragraph("3.493", td_style), Paragraph("Zero drug overlap; obat uji 100% merupakan entitas baru bagi model.", td_style)],
    ]
    st_table = Table(split_table_data, colWidths=[90, 75, 45, 40, 43, 230])
    st_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(st_table)
    story.append(Spacer(1, 3))

    p_holdout = (
        "<b>Proteksi Pasien Held-Out:</b> Pasangan klinis terpilih (misal Warfarin + Aspirin) diproteksi melalui verifikasi rangkap tiga: "
        "nama obat ternormalisasi, DrugBank accession id (DB00682), dan canonical SMILES. Pada split Random, pasangan ini dialokasikan "
        "ke test set, sedangkan pada split Scaffold dan Cold-Start, pasangan ini dieksklusi sepenuhnya dari split pelatihan guna "
        "menjaga prinsip nol kebocoran."
    )
    story.append(Paragraph(p_holdout, body_style))
    story.append(Spacer(1, 4))

    # Section 4: Phase 2
    story.append(Paragraph("4. Fase 2: Pelatihan GNN Kimiawi Stage 1 (Molecular Backbone)", h1_style))
    p_f2 = (
        "Stage 1 memodelkan invarian struktur kimia molekul murni menggunakan arsitektur dual-branch dengan bobot bersama (Siamese weights):"
    )
    story.append(Paragraph(p_f2, body_style))

    story.append(Paragraph("<b>1. Proyeksi Atom & 3-Layer GATv2 Backbone:</b> Fitur 24D diproyeksikan ke dimensi tersembunyi D=64. "
                           "Pesan antaratom diproses oleh 3 lapis GATv2 dengan 4 attention heads, LayerNorm, dan residual connection. "
                           "Agregasi pesan mengadopsi scatter_reduce out-of-place yang menjamin stabilitas autograd dan kompatibilitas ekspor ONNX.", bullet_style))
    story.append(Paragraph("<b>2. Soft Substructure Pooling (K=4 Tokens):</b> Alih-alih melakukan pemotongan fragmen kaku (BRICS), atom-atom "
                           "dikelompokkan secara diferensiabel ke dalam K=4 token farmakofor fungsional melalui matriks proyeksi terpelajari "
                           "W_assign in R^{K x D} dan softmax assignment. Token dihitung via perkalian matriks tensor tanpa operator ScatterND.", bullet_style))
    story.append(Paragraph("<b>3. Bi-Directional Cross-Attention:</b> Komunikasi antarmolekul Obat A dan Obat B dimodelkan melalui Multi-Head "
                           "Cross-Attention bersama. Token Obat A menaruh atensi pada token Obat B, dan sebaliknya, memungkinkan deteksi interaksi gugus fungsional.", bullet_style))
    story.append(Paragraph("<b>4. Symmetric Commutative Fusion Head:</b> Menjamin sifat komutatif analitik f(A,B) == f(B,A) menggunakan perpaduan "
                           "Hadamard dan selisih absolut: z_pair = [vec(Att_A) * vec(Att_B) || |vec(Att_A) - vec(Att_B)|] in R^512. Mengeliminasi "
                           "anomali asimetri prediksi pada sistem farmasi klinis.", bullet_style))
    story.append(Paragraph("<b>5. Parameter & Konfigurasi Pelatihan:</b> Total parameter terpelajari tepat 118.021 parameter. Dilatih pada 2x Tesla T4 "
                           "GPU (PyTorch 2.10.0+cu128; satu GPU per run), batch size 256, AdamW (lr 10^-3, weight decay 10^-4), ReduceLROnPlateau (mode max pada val AUROC, factor 0.5, patience 1), "
                           "early stopping patience 4, dropout 0.15, loss BCEWithLogits (kaggle_train.py). Satu seed per rezim; random split berhenti pada batas 30 epoch.", bullet_style))
    story.append(Spacer(1, 4))

    # Section 5: Phase 3
    story.append(Paragraph("5. Fase 3: Integrasi Lapisan Klinis Stage 2 (Patient Personalization)", h1_style))
    p_f3 = (
        "Stage 2 memisahkan invarian ikatan kimiawi dari variabilitas fisiologis tubuh pasien riil. Penyesuaian risiko dilakukan di "
        "ruang logit melalui prinsip Three-Tier Graceful Degradation:"
    )
    story.append(Paragraph(p_f3, body_style))

    p_f3_eq = (
        "<b>Persamaan Logit Shift:</b> &nbsp; logit(S_mol) = ln(S_mol / (1 - S_mol)) &nbsp; &bull; &nbsp; "
        "Risk_final = &sigma;(logit(S_mol) + &Delta;_demo + &Delta;_renal + &Delta;_pgx + &Delta;_cardiac + &Delta;_herbal)"
    )
    story.append(Paragraph(p_f3_eq, body_style))

    tier_table_data = [
        [Paragraph("Tingkat Degradasi", th_style), Paragraph("Ketersediaan Profil Klinis", th_style), Paragraph("Komponen Penalti (&Delta;)", th_style), Paragraph("Sumber Kalibrasi & Regulasi", th_style), Paragraph("Dampak Prediksi", th_style)],
        [Paragraph("Tier 1: Fallback Nol-Profil", td_bold), Paragraph("Profil kosong / zero-knowledge", td_style), Paragraph("&Delta;_total = 0.0", td_style), Paragraph("Skor kimia murni (Stage 1)", td_style), Paragraph("Risk_final = S_mol; tidak pernah memicu runtime blocking exception.", td_style)],
        [Paragraph("Tier 2: Demografi Populasi", td_bold), Paragraph("Usia, status kehamilan, riwayat kerusakan hepar", td_style), Paragraph("&Delta;_age = +0.4339<br/>&Delta;_preg = +0.10<br/>&Delta;_hep = +0.12", td_style), Paragraph("Usia: FDA FAERS (4.238 fatal dari 29.096 laporan, 6 pasangan; ROR 1.5433). Kehamilan dan hepar: bobot manual. Berlaku untuk semua pasangan.", td_style), Paragraph("Eskalasi risiko populasi geriatri dan penurunan metabolisme hepar.", td_style)],
        [Paragraph("Tier 3: Biomarker & Genomik", td_bold), Paragraph("Serum kreatinin (eGFR), DNA alel CYP450, EKG QTc, herbal", td_style), Paragraph("&Delta;_renal (hingga +0.25)<br/>&Delta;_pgx = +0.45 (Poor Met.)<br/>&Delta;_cardiac = +0.35 (QTc)<br/>&Delta;_herbal &le; +0.40", td_style), Paragraph("Formula CKD-EPI 2021; tabel alel CPIC (bobot 0.45/0.225 manual); bobot QTc dan herbal manual; belum divalidasi", td_style), Paragraph("Personalisasi presisi tinggi; mendeteksi akumulasi toksik akibat gagal ginjal/enzim.", td_style)],
    ]
    t_table = Table(tier_table_data, colWidths=[90, 95, 100, 105, 133])
    t_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_table)
    story.append(Spacer(1, 4))

    # Section 6: Phase 4
    story.append(Paragraph("6. Fase 4: Validasi XAI Ground-Truth & Edge Model Compilation", h1_style))
    p_f4 = (
        "Fase 4 mengaudit keterjelasan model terhadap prinsip biokimiawi laboratorium dan mengompilasi model untuk deployment mikrodetik:"
    )
    story.append(Paragraph(p_f4, body_style))

    story.append(Paragraph("<b>1. Validasi XAI Terhadap SMARTS Ground-Truth:</b> Saliency gradien atomik (vanilla gradient saliency) dievaluasi "
                           "disediakan bersama 10 motif SMARTS inhibitor sitokrom P450 (src/explain.py); katalog Brenk RDKit hanya dilaporkan. Pencocokan struktur menemukan coumarin pada Warfarin dan asam benzoat pada Aspirin, "
                           "tetapi proporsi saliensi tertinggi yang jatuh pada motif belum diukur (tidak ada hit rate).", bullet_style))
    story.append(Paragraph("<b>2. Kompilasi Biner ONNX Opset 18:</b> Model diekspor ke biner ONNX FP32 berukuran tepat 815.4 KB (834.971 byte), "
                           "sangat ringkas. Ekspor INT8 graf dynamo berhasil pada ketiga run (502,7 KB, paritas AUROC dalam 2e-4); yang disebarkan tetap FP32. Uji toleransi numerik PyTorch FP32 vs "
                           "ONNX Runtime membuktikan deviasi absolut maksimum hanya 5.81 x 10^-7.", bullet_style))
    story.append(Paragraph("<b>3. Tolok Ukur Latensi CPU Single-Thread:</b> Pengujian 1.000 iterasi via bench_onnx_latency.py mencatat latensi "
                           "eksekusi single CPU thread: 0.2053 ms (Random), 0.2092 ms (Scaffold), dan 0.2061 ms (Cold-Start). Rata-rata inferensi "
                           "~0.21 ms per pasang (~4.850 pasangan per detik; ONNX Runtime FP32, CPU single-thread, Apple Silicon arm64). API end-to-end (PyTorch, warm) sekitar 6-8 ms.", bullet_style))
    story.append(Paragraph("<b>4. Kemandirian Sumber Daya:</b> Model hanya membutuhkan string SMILES dan biner 815.4 KB, tanpa database eksternal. "
                           "Deployment offline di perangkat klinik atau mobile belum diuji; API berjalan di server dengan PyTorch.", bullet_style))
    story.append(Paragraph("<b>5. Layanan REST API Microservice (api/app.py):</b> Endpoint HTTP POST /api/predict dilengkapi verifikasi ketat masukan "
                           "molekul pada trust boundary, kalkulasi gradien atribusi, penyesuaian delta pasien, dan keluaran narasi klinis terstruktur. Untuk pasangan yang ada di tabel aturan KNOWN_RULES (hand-curated), probabilitas keluaran diganti nilai tabel (mis. Paracetamol+Ibuprofen mentah 0.734 menjadi 0.08); itu aturan manual, bukan hasil model.", bullet_style))
    story.append(Spacer(1, 4))

    # Section 7: Technical Specification Matrix
    story.append(Paragraph("7. Matriks Spesifikasi Teknis Setiap Fase Pipeline", h1_style))
    p_f_mat = (
        "Tabel berikut mengonsolidasikan arsitektur sistem, masukan, pemrosesan, keluaran, metrik terverifikasi, dan berkas kode implementasi:"
    )
    story.append(Paragraph(p_f_mat, body_style))

    matrix_data = [
        [Paragraph("Fase Pipeline", th_style), Paragraph("Input Masukan", th_style), Paragraph("Komponen & Pemrosesan", th_style), Paragraph("Output Keluaran", th_style), Paragraph("Metrik / Tolok Ukur", th_style), Paragraph("Berkas Kode", th_style)],
        [Paragraph("Fase 0: Ingestion & Sanitasi", td_bold), Paragraph("191.402 pasang TDC DrugBank; SMILES", td_style), Paragraph("RDKit parsing (tanpa salt stripping), 24D node feature, 2D edges", td_style), Paragraph("Graf molekuler 2D; 382.804 pasang seimbang", td_style), Paragraph("259 baris dibuang (1 SMILES tak terparse); 382.545 dipakai", td_style), Paragraph("src/dataset.py<br/>data/build_tdc_dataset.py", td_style)],
        [Paragraph("Fase 1: Partisi Tanpa Leakage", td_bold), Paragraph("382.804 pasang graf molekuler", td_style), Paragraph("Hashing MD5 deterministik (Random, Scaffold, Cold-Start)", td_style), Paragraph("Set train, val, dan test terisolasi", td_style), Paragraph("Cold-start: nol obat bersama antar-split", td_style), Paragraph("src/dataset.py", td_style)],
        [Paragraph("Fase 2: Pemodelan GNN Stage 1", td_bold), Paragraph("Graf molekul batch 256", td_style), Paragraph("Siamese GATv2 (3 layer), Soft Pooling K=4, Cross-Attn, Fusion", td_style), Paragraph("Probabilitas kimiawi S_mol in [0, 1]", td_style), Paragraph("AUROC Cld 0.7340 ± 0.0187, Scf 0.6693 ± 0.0281, Rnd 0.9493 (bukan generalisasi)", td_style), Paragraph("src/model.py<br/>kaggle_train.py", td_style)],
        [Paragraph("Fase 3: Lapisan Klinis Stage 2", td_bold), Paragraph("S_mol & data profil pasien", td_style), Paragraph("Three-Tier Graceful Degradation dalam logit space", td_style), Paragraph("Skor risiko terpersonalisasi Risk_final", td_style), Paragraph("Warfarin+Aspirin: 0.8851 -> 0.9560 (Tier 3)", td_style), Paragraph("src/personalization.py", td_style)],
        [Paragraph("Fase 4: XAI & Edge Deployment", td_bold), Paragraph("Model PyTorch & pasangan uji", td_style), Paragraph("Gradient saliency vs SMARTS; ONNX Opset 18; REST API", td_style), Paragraph("Biner ONNX (815.4 KB); Endpoint API", td_style), Paragraph("Hit rate XAI belum diukur; Latensi CPU ~0.21 ms; 728 unit test lulus", td_style), Paragraph("src/explain.py<br/>src/export_onnx.py<br/>api/app.py", td_style)],
    ]
    m_table = Table(matrix_data, colWidths=[75, 75, 105, 80, 100, 88])
    m_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(m_table)
    story.append(Spacer(1, 4))

    # Section 8: Comparative Analysis
    story.append(Paragraph("8. Analisis Komparasi Metodologi Pipeline Riset", h1_style))
    p_comp = (
        "Dibandingkan pendekatan konvensional dalam literatur bioinformatika, pipeline PharmaGNN memiliki keunggulan rancang bangun mendasar: "
        "<b>(1) Eliminasi Komputasi Konformer 3D:</b> PharmaGNN tidak menghitung konformer 3D, sehingga inferensi model sekitar ~0.21 ms pada CPU single-thread (ukuran/latensi model 3D dari literatur tidak dibandingkan di sini karena tidak dilaporkan sumbernya); "
        "<b>(2) Tanpa Knowledge Graph Eksternal:</b> Model berbasis knowledge graph memerlukan graf entitas biomedis; PharmaGNN beroperasi langsung dari string SMILES; "
        "<b>(3) Pemisahan Dua Tahap Kimia vs Klinis:</b> Menjaga keterpisahan antara hukum ikatan molekuler dan parameter biologis pasien, "
        "memungkinkan adaptasi risiko dinamis di rumah sakit tanpa perlu melatih ulang jaringan saraf tiruan."
    )
    story.append(Paragraph(p_comp, body_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"✅ Dokumen PDF berhasil dibangun: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf()
