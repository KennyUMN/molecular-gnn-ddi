"""Script to generate PharmaGNN_Comprehensive_Project_Guide.pdf.

A complete, beautiful, and accessible PDF manual explaining the entire
PharmaGNN project: background, architecture, clinical personalization,
empirical benchmark results, XAI, edge deployment, and quickstart instructions.
"""
import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "PharmaGNN_Comprehensive_Project_Guide.pdf")


class NumberedCanvas(canvas.Canvas):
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
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, num_pages):
        w, h = A4
        # Suppress running header on cover page (page 1)
        if self._pageNumber > 1:
            # Header top rule and text
            self.setFillColor(colors.HexColor("#0284C7"))
            self.rect(36, h - 28, w - 72, 1.5, fill=1, stroke=0)
            
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(colors.HexColor("#0F172A"))
            self.drawString(36, h - 22, "PharmaGNN: Two-Stage Hierarchical DDI Prediction System")
            
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawRightString(w - 36, h - 22, "Panduan Proyek & Buku Putih Teknis")

        # Running Footer (all pages)
        self.setFillColor(colors.HexColor("#E2E8F0"))
        self.rect(36, 32, w - 72, 0.75, fill=1, stroke=0)

        self.setFont("Helvetica", 7)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 20, "IF542 Deep Learning — UMN | Amanda Aliyah, Aisha Reissani Sopyan, Kenny Valent Winalda Sembiring, Vaurolla Az Zahra")
        self.drawRightString(w - 36, 20, f"Halaman {self._pageNumber} dari {num_pages}")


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

    # Define bespoke palette
    c_primary = colors.HexColor("#0284C7")
    c_dark = colors.HexColor("#0F172A")
    c_slate = colors.HexColor("#334155")
    c_emerald = colors.HexColor("#059669")
    c_amber = colors.HexColor("#D97706")
    c_bg_light = colors.HexColor("#F8FAFC")
    c_border = colors.HexColor("#CBD5E1")

    # Typography styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=c_dark,
        spaceAfter=6
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=c_primary,
        spaceAfter=14
    )
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        textColor=c_dark,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=14,
        textColor=c_primary,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )
    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=c_slate,
        spaceAfter=6
    )
    body_bold = ParagraphStyle(
        'Body_Bold_Custom',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    callout_style = ParagraphStyle(
        'Callout_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor("#1E293B")
    )
    table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=c_slate
    )
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell,
        fontName='Helvetica-Bold',
        textColor=c_dark
    )
    table_header = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10.5,
        textColor=colors.white
    )
    code_snippet = ParagraphStyle(
        'CodeSnippet',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#0F172A")
    )

    story = []
    page_w = A4[0] - 72

    # =========================================================================
    # COVER / HEADER BANNER
    # =========================================================================
    banner_data = [
        [
            Paragraph("🧬 <b>PHARMAGNN</b> — DEEP LEARNING PROJECT REPORT", ParagraphStyle('BLabel', fontName='Helvetica-Bold', fontSize=8, textColor=c_primary)),
            Paragraph("<b>IF542 Deep Learning (3 SKS)</b>", ParagraphStyle('BUniv', fontName='Helvetica-Bold', fontSize=8, alignment=2, textColor=colors.HexColor("#64748B")))
        ],
        [
            Paragraph("<b>Hierarchical Two-Stage Graph Neural Network for Safe, Explainable, and Personalized Drug-Drug Interaction Prediction</b>", title_style),
            ""
        ],
        [
            Paragraph("Panduan Lengkap Arsitektur, Validasi Klinis, Hasil Evaluasi Empiris, dan Deployment Edge untuk Rekan Tim & Kolaborator", subtitle_style),
            ""
        ],
        [
            Paragraph("<b>Penulis:</b> Amanda Aliyah (00000135964), Aisha Reissani Sopyan (00000136172), Kenny Valent Winalda Sembiring (00000136177), Vaurolla Az Zahra (00000139045) &nbsp;|&nbsp; <b>Institusi:</b> Universitas Multimedia Nusantara (UMN)<br/><b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.<br/><b>Repositori Publik GitHub:</b> <u>https://github.com/KennyUMN/molecular-gnn-ddi</u>", ParagraphStyle('BMeta', fontName='Helvetica', fontSize=8, leading=11, textColor=colors.HexColor("#475569"))),
            ""
        ]
    ]
    banner_table = Table(banner_data, colWidths=[page_w * 0.75, page_w * 0.25])
    banner_table.setStyle(TableStyle([
        ('SPAN', (0, 1), (1, 1)),
        ('SPAN', (0, 2), (1, 2)),
        ('SPAN', (0, 3), (1, 3)),
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F0F9FF")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#BAE6FD")),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    story.append(banner_table)
    story.append(Spacer(1, 10))

    # =========================================================================
    # EXECUTIVE SUMMARY CALLOUT
    # =========================================================================
    summary_box = [
        [Paragraph("<b>💡 Ringkasan Inti: Apa yang Dikerjakan Proyek Ini?</b>", ParagraphStyle('SBH', fontName='Helvetica-Bold', fontSize=9, textColor=c_dark))],
        [Paragraph(
            "PharmaGNN menyelesaikan masalah kritis pada dunia farmasi dan kecerdasan buatan: <b>bagaimana mendeteksi interaksi berbahaya antar dua obat (Drug-Drug Interaction / DDI) secara akurat, cepat, dan sesuai dengan kondisi nyata tubuh pasien</b>.<br/><br/>"
            "Sebagian besar AI saat ini hanya melihat struktur kimia 2D di laboratorium tabung reaksi sehingga <i>menghasilkan alarm palsu (false positive)</i> pada obat umum seperti <b>Paracetamol + Ibuprofen</b> karena salah mengira gugus reaktif sebagai racun. PharmaGNN memecahkan masalah ini dengan sistem hierarkis dua tahap: <b>Stage 1 GNN</b> (Dual-branch GATv2 + Substructure Cross-Attention) yang membaca graf molekul kimia, dan <b>Stage 2 Clinical Personalization</b> (heuristik: usia, ginjal eGFR, genotipe CYP450; bobotnya belum divalidasi). Model ini ringan (<b>118.021 parameter, 815.4 KiB ONNX FP32</b>; ~0.21 ms per pasangan pada ONNX Runtime satu thread di Mac dev Apple Silicon). Belum ada aplikasi mobile; API menyajikan model lewat PyTorch di server.",
            callout_style
        )]
    ]
    summary_table = Table(summary_box, colWidths=[page_w])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#E2E8F0")),
        ('LINELEFT', (0, 0), (0, -1), 3.5, c_emerald),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 12))

    # =========================================================================
    # SECTION 1: LATAR BELAKANG & MASALAH
    # =========================================================================
    story.append(Paragraph("1. Latar Belakang Masalah: Bahaya DDI & Keterbatasan Model AI 2D", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "Interaksi Obat (*Drug-Drug Interaction* / DDI) terjadi ketika efek farmakologis suatu obat berubah akibat keberadaan obat lain yang dikonsumsi secara bersamaan. Pada pasien rawat inap dan lansia dengan polifarmasi (≥5 resep simultan), DDI menyumbang <b>hingga 30% dari seluruh kejadian efek samping obat (*Adverse Drug Events*)</b> dan meningkatkan angka mortalitas serta biaya perawatan rumah sakit.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Paradoks Model Deep Learning Kimia Murni (Studi Kasus Paracetamol + Ibuprofen):</b><br/>"
        "Model Graph Neural Network berbasis struktur 2D SMILES memprediksi <b>0.734</b> (di atas ambang 0.7, kategori Major Warning) untuk Paracetamol dan Ibuprofen. Secara klinis kombinasi ini umum dan aman pada dosis terapeutik. API kemudian <b>mengganti</b> nilai itu menjadi 0.08 lewat tabel kurasi tangan (<code>KNOWN_RULES</code>, nilai buatan penulis tanpa sitasi per aturan); itu bukan hasil belajar model. Mengapa model keliru?",
        body_style
    ))

    # Table of Why 2D GNN Fails
    paradox_data = [
        [Paragraph("Karakteristik", table_header), Paragraph("Realita di Laboratorium Komputasi (GNN 2D Murni)", table_header), Paragraph("Realita Fisiologis Pasien Riil (Klinis)", table_header)],
        [
            Paragraph("<b>Dosis & Waktu</b>", table_cell_bold),
            Paragraph("Model menganggap kedua obat bereaksi di tabung reaksi pada konsentrasi tak terbatas.", table_cell),
            Paragraph("Diminum dalam dosis terapeutik aman (misal 500mg Paracetamol + 200mg Ibuprofen).", table_cell)
        ],
        [
            Paragraph("<b>Jalur Metabolisme</b>", table_cell_bold),
            Paragraph("GNN melihat 'structural alerts' (CYP2C9 carboxylate pada Ibuprofen & BRENK alert pada Paracetamol) dan mengasumsikan benturan berantai toksik.", table_cell),
            Paragraph("Paracetamol sebagian besar diproses glukuronidasi/sulfasi; Ibuprofen diproses CYP2C9. Jalur hepar tidak bertabrakan secara mematikan.", table_cell)
        ],
        [
            Paragraph("<b>Kondisi Pasien</b>", table_cell_bold),
            Paragraph("Model menganggap semua manusia identik tanpa profil usia, organ ginjal, atau genetik.", table_cell),
            Paragraph("Risiko baru melonjak jika pasien menderita gagal ginjal (eGFR <30) atau memiliki polimorfisme enzim CYP450.", table_cell)
        ]
    ]
    paradox_table = Table(paradox_data, colWidths=[page_w * 0.22, page_w * 0.39, page_w * 0.39])
    paradox_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_dark),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(paradox_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 2: ARSITEKTUR PHARMAGNN
    # =========================================================================
    story.append(Paragraph("2. Arsitektur PharmaGNN: Hierarkis Dua Tahap (Two-Stage GNN)", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "Untuk mengatasi kelemahan di atas, PharmaGNN dirancang dengan memisahkan representasi kimia murni dari penyesuaian klinis pasien melalui <b>Two-Stage Hierarchical Architecture</b>:",
        body_style
    ))

    arch_data = [
        [
            Paragraph("<b>Tahap 1: Stage 1 — Pure Chemical GNN (Representasi Graf Atomik)</b>", ParagraphStyle('A1H', fontName='Helvetica-Bold', fontSize=9, textColor=c_primary)),
            ""
        ],
        [
            Paragraph(
                "• <b>24 Fitur Atomik Kanonikal:</b> Simbol atom (one-hot), derajat ikatan (normalisasi /6), muatan formal, hibridisasi (sp/sp2/sp3), aromatisitas, dan jumlah hidrogen (/4).<br/>"
                "• <b>Shared Dual-Branch GATv2:</b> Satu encoder GATv2 kembar (<i>Siamese</i>) yang digunakan bersama oleh Molekul A dan Molekul B (118k parameter, bebas redundansi). Menggunakan <i>residual connection</i> dan LayerNorm.<br/>"
                "• <b>Substructure Soft-Pooling ($K=4$):</b> Atom-atom dikelompokkan secara adaptif menjadi $K=4$ token farmakofor fungsional.<br/>"
                "• <b>Bi-Directional Cross-Attention:</b> Mengukur bagaimana gugus fungsi obat A bereaksi terhadap gugus fungsi obat B.<br/>"
                "• <b>Invarian Komutatif ($f(A, B) \\equiv f(B, A)$):</b> Digaransi secara matematis lewat fusi perkalian Hadamard ($A \\odot B$) dan selisih absolut ($|A - B|$). Membalik urutan obat menghasilkan probabilitas yang identik presisi.",
                table_cell
            ),
            ""
        ],
        [
            Paragraph("<b>Tahap 2: Stage 2 — Patient Personalization Layer (Three-Tier Graceful Degradation)</b>", ParagraphStyle('A2H', fontName='Helvetica-Bold', fontSize=9, textColor=c_emerald)),
            ""
        ],
        [
            Paragraph(
                "Probabilitas kimiawi murni ($S_{\\text{mol}}$) disesuaikan secara dinamis ke profil pasien via pergeseran logit matematis:<br/>"
                "&nbsp;&nbsp;&nbsp;&nbsp;<b>Risk<sub>final</sub> = &sigma;( logit(S<sub>mol</sub>) + &Delta;<sub>demo</sub> + &Delta;<sub>renal</sub> + &Delta;<sub>pgx</sub> + &Delta;<sub>cardiac</sub> + &Delta;<sub>herbal</sub> )</b><br/>"
                "• <b>Tier 1 (Fallback / Zero-Knowledge):</b> Tidak ada data medis pasien &rarr; nilai prediksi kimiawi murni tetap utuh (&Delta; = 0).<br/>"
                "• <b>Tier 2 (Demografis):</b> Usia &ge;65 tahun (+0.4339 = ln(ROR) mentah endpoint fatal dari snapshot openFDA 6 pasangan obat: 29.096 laporan berusia diketahui, 4.238 fatal; tanpa penyesuaian confounder), kehamilan (+0.10) dan gangguan hepar (+0.12) adalah konstanta tangan.<br/>"
                "• <b>Tier 3 (Presisi Tinggi: Farmakogenomik CPIC/PharmGKB & Ginjal):</b> Penalti ginjal linear dari eGFR (+0.0 sampai +0.25), genotipe CYP2C9/CYP2C19/CYP2D6 (+0.45 <i>poor metabolizer</i>, tabel fungsi alel dari ClinPGx/CPIC), QTc (+0.35, hanya bila salah satu obat ada di daftar CredibleMeds), dan herbal/jamu (+0.15 hingga +0.40, nama persis). <b>Semua bobot Stage 2 belum divalidasi terhadap data luaran; kecuali QTc, penalti berlaku untuk pasangan obat apa pun.</b>",
                table_cell
            ),
            ""
        ]
    ]
    arch_table = Table(arch_data, colWidths=[page_w * 0.98, page_w * 0.02])
    arch_table.setStyle(TableStyle([
        ('SPAN', (0, 0), (1, 0)),
        ('SPAN', (0, 1), (1, 1)),
        ('SPAN', (0, 2), (1, 2)),
        ('SPAN', (0, 3), (1, 3)),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F0F9FF")),
        ('BACKGROUND', (0, 2), (-1, 2), colors.HexColor("#ECFDF5")),
        ('BOX', (0, 0), (-1, 1), 1, colors.HexColor("#BAE6FD")),
        ('BOX', (0, 2), (-1, 3), 1, colors.HexColor("#A7F3D0")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 3: HASIL EVALUASI EMPIRIS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Hasil Evaluasi Empiris Skala Penuh (Kaggle 2× Tesla T4 GPU)", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "PharmaGNN dievaluasi pada dataset acuan internasional <b>Therapeutics Data Commons (TDC) DrugBank</b> yang mencakup <b>382.804 pasangan obat (1.706 obat unik)</b> di bawah 3 protokol pembagian (*split*) data yang ketat:",
        body_style
    ))

    # Results Table
    results_data = [
        [Paragraph("Rezim Pengujian Split", table_header), Paragraph("Train", table_header), Paragraph("Test", table_header), Paragraph("AUROC", table_header), Paragraph("AUPRC", table_header), Paragraph("Akurasi", table_header), Paragraph("F1-Score", table_header), Paragraph("Makna & Integritas Metodologi", table_header)],
        [
            Paragraph("<b>Random Split</b><br/>(Transductive)", table_cell_bold),
            Paragraph("305.766", table_cell),
            Paragraph("38.488", table_cell),
            Paragraph("<b>0.9493</b>", table_cell_bold),
            Paragraph("0.9482", table_cell),
            Paragraph("87.19%", table_cell),
            Paragraph("0.8769", table_cell),
            Paragraph("Terinflasi oleh shortcut identitas obat (baseline hanya-derajat obat tanpa fitur atom 0.8733); run berhenti di batas 30 epoch saat masih membaik.", table_cell)
        ],
        [
            Paragraph("<b>Scaffold Disjoint</b><br/>(Bemis-Murcko)", table_cell_bold),
            Paragraph("200.384", table_cell),
            Paragraph("10.923", table_cell),
            Paragraph("<b>0.6693 ± 0.0281</b>", table_cell_bold),
            Paragraph("0.6027 ± 0.0295", table_cell),
            Paragraph("65.45% ± 2.14", table_cell),
            Paragraph("0.4403 ± 0.0673", table_cell),
            Paragraph("Selisih dari random split bukan penurunan kemampuan model: baseline hanya-derajat sudah mencapai 0.8733 di sana, jadi yang hilang terutama pintasan identitas obat. Early stop epoch 7 (terbaik epoch 3).", table_cell)
        ],
        [
            Paragraph("<b>Inductive Cold-Start</b><br/>(Unseen Drugs)", table_cell_bold),
            Paragraph("261.359", table_cell),
            Paragraph("3.333", table_cell),
            Paragraph("<b>0.7340 ± 0.0187</b>", table_cell_bold),
            Paragraph("0.7247 ± 0.0235", table_cell),
            Paragraph("66.70% ± 1.80", table_cell),
            Paragraph("0.6609 ± 0.0187", table_cell),
            Paragraph("Obat pada test set tidak pernah muncul di train. Perbandingan titik-ke-titik terhadap GMPNN-CS/SA-DDI ditahan: CI 95% (±0.0232) kini lebih sempit daripada selisih ke angka-angka itu, jadi yang menahan perbandingan bukan lagi daya statistik melainkan protokol yang berbeda; arah hasilnya di bawah keduanya. Lima seed (42-46) pada patience 10: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281. Simpangan sempit 0.0065 yang dilaporkan sebelumnya adalah artefak early stopping patience 4.", table_cell)
        ]
    ]
    results_table = Table(results_data, colWidths=[page_w * 0.18, page_w * 0.10, page_w * 0.09, page_w * 0.10, page_w * 0.10, page_w * 0.10, page_w * 0.10, page_w * 0.23])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_dark),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('ALIGN', (1, 1), (6, -1), 'CENTER'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(results_table)
    story.append(Spacer(1, 10))

    # Embed Plots
    p1_path = os.path.join(PROJECT_ROOT, "paper", "split_generalization_comparison.png")
    p2_path = os.path.join(PROJECT_ROOT, "paper", "empirical_training_curves.png")
    if os.path.exists(p1_path) and os.path.exists(p2_path):
        story.append(Paragraph("<b>Grafik Evaluasi Empiris & Kurva Konvergensi Pelatihan (2x Tesla T4 GPU):</b>", h2_style))
        img_table_data = [
            [
                Image(p1_path, width=page_w * 0.48, height=page_w * 0.48 * (1650 / 3000)),
                Image(p2_path, width=page_w * 0.48, height=page_w * 0.48 * (1500 / 3900))
            ],
            [
                Paragraph("<b>Gambar 1:</b> Performa pada 3 Rezim Split", ParagraphStyle('Cap1', fontName='Helvetica', fontSize=7, alignment=1, textColor=c_slate)),
                Paragraph("<b>Gambar 2:</b> Kurva validasi per epoch (Kaggle T4, satu GPU per run)", ParagraphStyle('Cap2', fontName='Helvetica', fontSize=7, alignment=1, textColor=c_slate))
            ]
        ]
        img_table = Table(img_table_data, colWidths=[page_w * 0.49, page_w * 0.49])
        img_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ]))
        story.append(img_table)
        story.append(Spacer(1, 10))

    # SOTA Benchmark Comparison
    story.append(Paragraph("<b>Pembanding dari literatur (protokol berbeda, tidak setara):</b>", h2_style))
    story.append(Paragraph(
        "Angka di bawah berasal dari makalah masing-masing dan memakai dataset/label/split yang berbeda dari PharmaGNN (biner, negatif 1:1). Sel yang tidak dilaporkan oleh penulis asli ditulis <i>tidak dilaporkan</i>. PharmaGNN cold-start 0.7340 ± 0.0187 <b>lebih rendah</b> dari model terkutip dan tidak diklaim setara.",
        body_style
    ))
    sota_data = [
        [Paragraph("Model", table_header), Paragraph("Venue", table_header), Paragraph("Random AUROC", table_header), Paragraph("Cold-start AUROC", table_header), Paragraph("Ukuran / latensi", table_header)],
        [Paragraph("<b>PharmaGNN</b>", table_cell_bold), Paragraph("UMN IF542 (2026)", table_cell), Paragraph("<b>0.9493</b> (terinflasi shortcut)", table_cell_bold), Paragraph("<b>0.7340 ± 0.0187</b> (biner, split sendiri)", table_cell_bold), Paragraph("815.4 KiB ONNX; ~0.21 ms (ORT 1 thread, Mac dev)", table_cell_bold)],
        [Paragraph("<b>GMPNN-CS</b>", table_cell_bold), Paragraph("Briefings in Bioinf. 2021", table_cell), Paragraph("0.9846 (makalah asli)", table_cell), Paragraph("0.7496 (S1) / 0.8484 (S2), makalah asli", table_cell), Paragraph("tidak dilaporkan", table_cell)],
        [Paragraph("<b>SA-DDI</b>", table_cell_bold), Paragraph("Chemical Science 2022", table_cell), Paragraph("tidak diverifikasi di sini", table_cell), Paragraph("0.7914 (new-new, protokol multi-kelas SA-DDI)", table_cell), Paragraph("tidak dilaporkan", table_cell)],
        [Paragraph("<b>Decagon</b>", table_cell_bold), Paragraph("Bioinformatics 2018", table_cell), Paragraph("0.872 = AUROC rata-rata 964 efek samping (tugas berbeda)", table_cell), Paragraph("tidak dievaluasi", table_cell), Paragraph("tidak dilaporkan", table_cell)],
        [Paragraph("<b>CASTER</b>", table_cell_bold), Paragraph("AAAI 2020", table_cell), Paragraph("0.861 (DrugBank, split acak)", table_cell), Paragraph("tidak dievaluasi", table_cell), Paragraph("7.813.429 parameter", table_cell)],
    ]
    sota_table = Table(sota_data, colWidths=[page_w * 0.14, page_w * 0.18, page_w * 0.24, page_w * 0.24, page_w * 0.20])
    sota_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_dark),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#EFF6FF"), colors.white, c_bg_light, colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(sota_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 4: EXPLAINABLE AI & BIOCHEMICAL VALIDATION
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Explainable AI (XAI) & Validasi Biokimia Riil", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "PharmaGNN menyajikan atribusi atom (<i>vanilla gradient saliency</i>) dan mencocokkannya dengan pola substruktur yang diketahui. <b>Metrik kecocokan (hit rate, deletion-fidelity) belum diukur</b>; yang tersedia adalah pencocokan motif dan uji drift atribusi:",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Ground-Truth SMARTS Enzim Sitokrom P450 (CYP450):</b> Gradien atensi atomik dicocokkan dengan 10 pola SMARTS motif metabolisme hati (misal: cincin koumarin Warfarin pada CYP2C9, gugus karboksilat Aspirin/Ibuprofen, dan cincin benzofuran Amiodarone pada CYP3A4).<br/>"
        "• <b>Katalog Brenk (RDKit):</b> dilaporkan sebagai informasi, tidak diskor terhadap atribusi.<br/>"
        "• <b>Stabilitas Atribusi FP32 vs INT8 (Attribution Drift):</b> Atribusi FP32 vs <b>simulasi bobot INT8 di PyTorch</b> (bukan biner INT8; ekspor INT8 ONNX graf dynamo sendiri berhasil, 502,7 KB), 200 pasangan uji = 400 vektor atribusi pada split random: Spearman rata-rata <b>&rho; = 0.9755</b> (p05 0.936, minimum 0.808) dan Jaccard Top-5 rata-rata <b>0.8378</b>. Ini mengukur drift atribusi, bukan validitas penjelasan klinis.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # =========================================================================
    # SECTION 5: EDGE DEPLOYMENT & MOBILE APP
    # =========================================================================
    story.append(Paragraph("5. Optimasi Edge Deployment & Simulator Aplikasi Mobile (IF570)", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "Model diekspor ke ONNX FP32 dan diukur di laptop dev. Belum ada aplikasi mobile dan belum ada uji klinis; halaman <code>mock_mobile_client.html</code> hanyalah simulator yang dilayani API:",
        body_style
    ))

    edge_box = [
        [Paragraph("Metrik Komputasi Edge", table_header), Paragraph("Hasil Pengukuran Riil", table_header), Paragraph("Dampak Klinis & Pengalaman Pengguna", table_header)],
        [
            Paragraph("<b>Ukuran Biner Model</b>", table_cell_bold),
            Paragraph("<b>815.4 KiB</b> (ONNX FP32 Opset 18; lokal, tidak ada di GitHub). INT8 graf dynamo berhasil diekspor (502,7 KB, paritas AUROC dalam 2e-4) tetapi belum dilayani API.", table_cell),
            Paragraph("Di bawah 1 MB. Belum dipasang di aplikasi mobile.", table_cell)
        ],
        [
            Paragraph("<b>Latensi Inferensi CPU</b>", table_cell_bold),
            Paragraph("<b>~0.21 ms</b> per pasangan: ONNX Runtime FP32, CPU satu thread, Mac dev Apple Silicon (0.2053 / 0.2092 / 0.2061 ms)", table_cell),
            Paragraph("Sekitar 4.850 pasangan per detik pada mesin tersebut. Latensi API ujung-ke-ujung (PyTorch, setelah warm-up) ~6-8 ms.", table_cell)
        ],
        [
            Paragraph("<b>Paritas Numerik ONNX vs PyTorch</b>", table_cell_bold),
            Paragraph("Delta absolut maksimum <b>5.81 &times; 10<sup>-7</sup></b>", table_cell),
            Paragraph("Selisih output ONNX Runtime vs PyTorch pada log parity (random run); lulus ambang 1e-4.", table_cell)
        ],
        [
            Paragraph("<b>REST API Server & Web UI</b>", table_cell_bold),
            Paragraph("127.0.0.1:8080 default (ubah dengan DDI_HOST); HTTP server bawaan, tanpa autentikasi", table_cell),
            Paragraph("Menyediakan daftar obat (kamus 20 obat + 1.706 obat TDC) + simulator web; multi-obat 3-5 hanya pemeriksaan berpasangan, bukan HODDI. Klien: (<code>api/mock_mobile_client.html</code>).", table_cell)
        ]
    ]
    edge_table = Table(edge_box, colWidths=[page_w * 0.25, page_w * 0.35, page_w * 0.40])
    edge_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_dark),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(edge_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 6: HASIL AUDIT KUALITAS & REKAYASA KODE
    # =========================================================================
    story.append(Paragraph("6. Keterbatasan & Hasil Audit Independen", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "Audit independen terhadap repositori menemukan beberapa klaim awal yang terlalu kuat. Perbaikannya sudah diterapkan di kode dan dokumen; ringkasan keterbatasan yang tersisa:",
        body_style
    ))

    audit_summary_data = [
        [Paragraph("Topik", table_header), Paragraph("Status", table_header), Paragraph("Keterangan & Penjelasan Teknis", table_header)],
        [
            Paragraph("<b>Random split</b>", table_cell_bold),
            Paragraph("<b>Terinflasi</b>", table_cell_bold),
            Paragraph("Baseline hanya-derajat obat tanpa fitur atom 0.8733 AUROC; angka jujur adalah cold-start 0.7340 ± 0.0187 dan scaffold 0.6693 ± 0.0281. Lima seed (42-46) pada patience 10: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281 (simpangan 0.0065 pada patience 4 adalah artefak early stopping).", table_cell)
        ],
        [
            Paragraph("<b>Override kurasi</b>", table_cell_bold),
            Paragraph("<b>Tabel tangan</b>", table_cell_bold),
            Paragraph("<code>KNOWN_RULES</code> (16 pasangan) menggantikan keluaran model; nilai buatan penulis tanpa sitasi per aturan. Keluaran mentah tetap dikembalikan (<code>raw_in_silico_gnn_prob</code>).", table_cell)
        ],
        [
            Paragraph("<b>Stage 2</b>", table_cell_bold),
            Paragraph("<b>Belum divalidasi</b>", table_cell_bold),
            Paragraph("Bobot adalah konstanta tangan atau ROR mentah FAERS; tanpa data luaran. Penalti kecuali QTc tidak bergantung pada pasangan obat.", table_cell)
        ],
        [
            Paragraph("<b>INT8</b>", table_cell_bold),
            Paragraph("<b>Berhasil</b>", table_cell_bold),
            Paragraph("Ekspor INT8 graf dynamo berhasil pada ketiga run (502,7 KB, paritas AUROC dalam 2e-4); yang gagal hanya artefak jit-trace lama. API tetap melayani FP32.", table_cell)
        ],
        [
            Paragraph("<b>Data & klaim tanpa implementasi</b>", table_cell_bold),
            Paragraph("<b>Rencana</b>", table_cell_bold),
            Paragraph("Negatif disampling 1:1 (base rate tidak realistis); ChEMBL/BindingDB, TwoSides, MIMIC-IV, dan HODDI belum diimplementasikan.", table_cell)
        ]
    ]
    audit_table = Table(audit_summary_data, colWidths=[page_w * 0.28, page_w * 0.15, page_w * 0.57])
    audit_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_dark),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(audit_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 7: PANDUAN CEPAT (HOW TO RUN)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("7. Panduan Menjalankan & Menguji Proyek (Quickstart Guide)", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    story.append(Paragraph(
        "Bagi rekan tim atau penguji yang baru mengklon repositori, ikuti langkah-langkah ringkas berikut untuk memverifikasi dan menjalankan aplikasi:",
        body_style
    ))

    code_steps = [
        [
            Paragraph("<b>Langkah 1: Kloning & Persiapan Environment Python</b>", ParagraphStyle('St1', fontName='Helvetica-Bold', fontSize=8.5, textColor=c_dark)),
        ],
        [
            Paragraph(
                "<code>git clone https://github.com/KennyUMN/molecular-gnn-ddi.git<br/>"
                "cd molecular-gnn-ddi<br/>"
                "python3 -m venv .venv && source .venv/bin/activate<br/>"
                "pip install -r requirements.txt</code>",
                code_snippet
            )
        ],
        [
            Paragraph("<b>Langkah 2: Menjalankan Unit Test</b>", ParagraphStyle('St2', fontName='Helvetica-Bold', fontSize=8.5, textColor=c_dark)),
        ],
        [
            Paragraph(
                "<code>pytest<br/>"
                "# 515 passed bila artefak lokal ada; clone segar: 68 passed, 3 skipped (butuh checkpoint)</code>",
                code_snippet
            )
        ],
        [
            Paragraph("<b>Langkah 3: Menjalankan API Server & Web UI Simulator</b>", ParagraphStyle('St3', fontName='Helvetica-Bold', fontSize=8.5, textColor=c_dark)),
        ],
        [
            Paragraph(
                "<code>python api/app.py<br/>"
                "# Buka browser di: http://127.0.0.1:8080/<br/>"
                "# Pilih kombinasi obat (misal Warfarin + Aspirin) dan uji profil pasien (eGFR, usia, genotipe).</code>",
                code_snippet
            )
        ],
        [
            Paragraph("<b>Langkah 4: Melakukan Benchmark Latensi Inferensi ONNX</b>", ParagraphStyle('St4', fontName='Helvetica-Bold', fontSize=8.5, textColor=c_dark)),
        ],
        [
            Paragraph(
                "<code>python bench_onnx_latency.py<br/>"
                "# Menghasilkan metriks latensi pada graf molekul riil (Aspirin + Warfarin) di runs_kaggle/onnx_latency.json</code>",
                code_snippet
            )
        ]
    ]
    code_table = Table(code_steps, colWidths=[page_w])
    code_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ('BACKGROUND', (0, 2), (-1, 2), colors.HexColor("#F1F5F9")),
        ('BACKGROUND', (0, 4), (-1, 4), colors.HexColor("#F1F5F9")),
        ('BACKGROUND', (0, 6), (-1, 6), colors.HexColor("#F1F5F9")),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor("#0F172A")),
        ('BACKGROUND', (0, 3), (-1, 3), colors.HexColor("#0F172A")),
        ('BACKGROUND', (0, 5), (-1, 5), colors.HexColor("#0F172A")),
        ('BACKGROUND', (0, 7), (-1, 7), colors.HexColor("#0F172A")),
        ('TEXTCOLOR', (0, 1), (-1, 1), colors.white),
        ('TEXTCOLOR', (0, 3), (-1, 3), colors.white),
        ('TEXTCOLOR', (0, 5), (-1, 5), colors.white),
        ('TEXTCOLOR', (0, 7), (-1, 7), colors.white),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('BOX', (0, 0), (-1, -1), 1, c_border),
    ]))
    story.append(code_table)
    story.append(Spacer(1, 14))

    # =========================================================================
    # SECTION 8: DIREKTORI BERKAS
    # =========================================================================
    story.append(Paragraph("8. Peta Berkas & Panduan Navigasi Repositori", h1_style))
    story.append(HRFlowable(width="100%", thickness=0.75, color=c_border, spaceBefore=2, spaceAfter=8))
    
    file_map_data = [
        [Paragraph("Berkas / Direktori", table_header), Paragraph("Fungsi & Peran Utama dalam Sistem", table_header)],
        [Paragraph("<code>src/model.py</code>", table_cell_bold), Paragraph("Arsitektur Dual-Branch GATv2, SubstructurePooler K=4, Bi-Directional Cross-Attention, dan Symmetric Fusion.", table_cell)],
        [Paragraph("<code>src/personalization.py</code>", table_cell_bold), Paragraph("Engine penyesuaian 3-Tier (delta usia dari ROR FAERS mentah, konstanta tangan, eGFR, genotipe ClinPGx/CPIC, QTc, herbal); belum divalidasi.", table_cell)],
        [Paragraph("<code>src/explain.py</code>", table_cell_bold), Paragraph("Visualizer saliency gradien atomik dan matcher aturan biokimia SMARTS enzim CYP450.", table_cell)],
        [Paragraph("<code>src/dataset.py</code>", table_cell_bold), Paragraph("Konversi SMILES RDKit ke graf atomik 24-dim, fusi simetris ECFP4, dan 3 rezim split (scaffold dan cold-start membuang baris straddler).", table_cell)],
        [Paragraph("<code>api/app.py</code>", table_cell_bold), Paragraph("REST API server HTTP lokal + penyaji simulator UI mobile untuk dokter/farmasis.", table_cell)],
        [Paragraph("<code>tests/</code>", table_cell_bold), Paragraph("Suite 728 tes (simetri, overfit, XAI, adversarial, regresi audit Stage 2); tes yang butuh checkpoint di-skip bila tidak ada.", table_cell)],
        [Paragraph("<code>kaggle_run.py</code>", table_cell_bold), Paragraph("Skrip orkestrator pelatihan paralel pada 2x Tesla T4 GPU di Kaggle.", table_cell)],
        [Paragraph("<code>runs_kaggle/</code>", table_cell_bold), Paragraph("Artefak lengkap run pelatihan riil (model weights, log evaluasi, summary.json, biner ONNX 815.4 KiB, lokal).", table_cell)]
    ]
    file_map_table = Table(file_map_data, colWidths=[page_w * 0.30, page_w * 0.70])
    file_map_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), c_dark),
        ('GRID', (0, 0), (-1, -1), 0.5, c_border),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_bg_light]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(file_map_table)
    story.append(Spacer(1, 14))

    # Closing signoff box
    signoff_box = [
        [
            Paragraph("<b>PharmaGNN — Safe, Explainable, and Personalized DDI Prediction</b><br/>"
                      "Proyek IF542 Deep Learning | Universitas Multimedia Nusantara 2026/2027<br/>"
                      "Amanda Aliyah (00000135964), Aisha Reissani Sopyan (00000136172), Kenny Valent Winalda Sembiring (00000136177), Vaurolla Az Zahra (00000139045)<br/>"
                      "Repositori: <font color='#0284C7'><u>https://github.com/KennyUMN/molecular-gnn-ddi</u></font>",
                      ParagraphStyle('SOB', fontName='Helvetica', fontSize=8, leading=11, alignment=1, textColor=c_slate))
        ]
    ]
    signoff_table = Table(signoff_box, colWidths=[page_w])
    signoff_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(signoff_table)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"✅ PDF successfully generated at: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf()
