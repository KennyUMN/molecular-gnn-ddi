"""
generate_04_architecture_pdf.py
Menghasilkan dokumen PDF publikasi akademis untuk Bagian 4:
Pengembangan Model & Arsitektur Jaringan Saraf Tiruan (PharmaGNN).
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

PROJECT_ROOT = "/Users/kennyvws/projects/molecular-gnn-ddi"
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "docs", "progress_parts", "04_model_development_architecture.pdf")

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
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, num_pages):
        w, h = A4
        self.saveState()
        
        # Header on pages > 1
        if self._pageNumber > 1:
            self.setFillColor(colors.HexColor("#18181B"))
            self.rect(36, h - 28, w - 72, 1.5, fill=1, stroke=0)
            
            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(colors.HexColor("#18181B"))
            self.drawString(36, h - 22, "PHARMAGNN: SPESIFIKASI ARSITEKTUR JARINGAN SARAF TIRUAN (STAGE 1 & STAGE 2)")
            
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawRightString(w - 36, h - 22, "UNIVERSITAS MULTIMEDIA NUSANTARA — IF542")

        # Footer on all pages
        self.setFillColor(colors.HexColor("#CBD5E1"))
        self.rect(36, 32, w - 72, 0.75, fill=1, stroke=0)
        
        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 22, "Bagian 4: Pengembangan Model & Arsitektur NN | Tim Mahasiswa IF542 UMN | Dosen: Dr. David Agustriawan, Ph.D.")
        page_str = f"Halaman {self._pageNumber} dari {num_pages}"
        self.drawRightString(w - 36, 22, page_str)
        
        self.restoreState()


def build_pdf():
    os.makedirs(os.path.dirname(OUTPUT_PDF), exist_ok=True)
    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=38,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=17,
        textColor=colors.HexColor("#18181B"),
        spaceAfter=3
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#27272A"),
        spaceAfter=4
    )

    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=6
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=12.5,
        textColor=colors.HexColor("#18181B"),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.2,
        leading=10.0,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3
    )

    body_bold = ParagraphStyle(
        'Body_Bold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.0,
        leading=9.5,
        textColor=colors.HexColor("#1E293B"),
        leftIndent=8,
        firstLineIndent=-5,
        spaceAfter=1.5
    )

    callout_style = ParagraphStyle(
        'Callout_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.0,
        leading=9.8,
        textColor=colors.HexColor("#18181B")
    )

    eq_style = ParagraphStyle(
        'Equation_Style',
        parent=styles['Normal'],
        fontName='Courier-Bold',
        fontSize=7.0,
        leading=9.5,
        textColor=colors.HexColor("#18181B"),
        alignment=1,
        spaceBefore=2,
        spaceAfter=2
    )

    code_block = ParagraphStyle(
        'Code_Block',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=6.5,
        leading=8.5,
        textColor=colors.HexColor("#1E293B")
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
        fontSize=6.3,
        leading=8.2,
        textColor=colors.HexColor("#1E293B")
    )

    td_bold = ParagraphStyle(
        'TD_Bold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=6.3,
        leading=8.2,
        textColor=colors.HexColor("#18181B")
    )

    td_center = ParagraphStyle(
        'TD_Center',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=6.3,
        leading=8.2,
        textColor=colors.HexColor("#1E293B"),
        alignment=1
    )

    story = []

    # Title & Header
    story.append(Paragraph("DOKUMEN TEKNIS PENGEMBANGAN MODEL PHARMAGNN", title_style))
    story.append(Paragraph("Bagian 4: Arsitektur Jaringan Saraf Tiruan (Two-Stage Hierarchical Architecture)", subtitle_style))
    
    meta_text = (
        "<b>Tim Peneliti Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); "
        "3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045)<br/>"
        "<b>Program:</b> Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#18181B"), spaceAfter=5))

    # Executive Summary Card
    exec_text = (
        "<b>Ringkasan Desain Arsitektur:</b> PharmaGNN menerapkan paradigma pemisahan hierarkis dua tahap (<i>Two-Stage Hierarchical Separation</i>) "
        "untuk menyelesaikan permasalahan deteksi interaksi obat-ke-obat (DDI). <b>Stage 1</b> beroperasi secara kimiawi murni menggunakan "
        "Dual-Branch Graph Attention Network v2 (GATv2) dengan bobot Siamese bersama (<i>shared weights</i>), pemetaan ke K=4 gugus farmakofor via "
        "<i>Substructure Pooling</i>, modul <i>Bi-Directional Cross-Attention</i> terbagi, dan <i>Symmetric Commutative Fusion Head</i> yang membuktikan "
        "kesetaraan invarian komutatif <b>f(A, B) = f(B, A)</b> secara analitis. <b>Stage 2</b> merupakan lapisan personalisasi fisiologis tanpa bobot latih "
        "yang memetakan probabilitas molekuler ke ruang logit dengan penalti aditif (usia dari 29.096 laporan FDA FAERS untuk 6 pasangan obat; tabel alel CPIC; sisanya bobot manual belum divalidasi), rumus filtrasi ginjal "
        "CKD-EPI, risiko interval QTc, dan interaksi jamu lokal. Model sangat ringkas (118.021 parameter, 815.4 KB) "
        "dan inferensi model saja berjalan mandiri pada CPU."
    )
    card_table = Table([[Paragraph(exec_text, callout_style)]], colWidths=[523])
    card_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F4F4F5")),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor("#18181B")),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 4.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4.5),
    ]))
    story.append(card_table)
    story.append(Spacer(1, 4))

    # Section 1
    story.append(Paragraph("1. Paradigma Hierarkis Dua Tahap (Two-Stage Hierarchical Separation)", h1_style))
    story.append(Paragraph(
        "Pendekatan konvensional yang mencampuradukkan fitur graf molekul dengan variabel klinis pasien dalam satu vektor latih rentan mengalami "
        "<i>data leakage</i> dan overfitting terhadap distribusi pasien rumah sakit tertentu. PharmaGNN memisahkan representasi kimia murni dari kondisi "
        "fisiologis pasien ke dalam dua tahap yang independen:",
        body_style
    ))

    # Diagram Table
    diag_text = (
        "<b>ALIRAN ARSITEKTUR PHARMAGNN:</b><br/>"
        "1. Molekul Obat A &amp; B (SMILES) ➔ Graf Kimia (x_i in R^24, edge_index in [2, 2E])<br/>"
        "2. <b>[STAGE 1] Pure Chemical Invariant GNN (118.021 Parameter):</b><br/>"
        "   Linear Projection (R^24 ➔ R^64) ➔ Siamese 3-Layer GATv2 Backbone ➔ Substructure Pooling (K=4 Farmakofor)<br/>"
        "   ➔ Bi-Directional Cross-Attention (MultiHeadAttn Bersama) ➔ Symmetric Commutative Fusion ➔ MLP Head ➔ <b>S_mol in [0, 1]</b><br/>"
        "3. <b>[STAGE 2] Three-Tier Graceful Degradation Clinical Layer:</b><br/>"
        "   logit(S_mol) = ln(S_mol / (1 - S_mol)) ➔ Tambahkan Delta (Demografi FAERS + Renal CKD-EPI + PGx CPIC) ➔ <b>Risk_final in [0, 1]</b>"
    )
    diag_table = Table([[Paragraph(diag_text, code_block)]], colWidths=[523])
    diag_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#71717A")),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(diag_table)
    story.append(Spacer(1, 4))

    # Section 2
    story.append(Paragraph("2. Formulasi Stage 1: Pure Chemical Invariant GNN", h1_style))
    story.append(Paragraph(
        "Stage 1 diimplementasikan pada berkas <code>src/model.py</code> melalui kelas <code>MolecularGNN_DDI</code>. "
        "Tahap ini beroperasi sepenuhnya pada struktur topologi molekuler tanpa parameter pasien eksternal.",
        body_style
    ))

    # 2.1
    story.append(Paragraph("2.1. Representasi Graf Molekuler dan Linear Atom Projection", h2_style))
    story.append(Paragraph(
        "Setiap obat dimodelkan sebagai graf tidak berarah G = (V, E). Vektor fitur simpul atom x_i in R^24 dibentuk dari 6 properti kimiawi: "
        "simbol unsur (one-hot 14 dimensi), tipe hibridisasi orbital (one-hot 6 dimensi), derajat ikatan (TotalDegree/6.0), muatan formal, "
        "status aromatisitas (1.0 aromatik, 0.0 alifatik), dan jumlah atom H (TotalNumHs/4.0). Matriks ikatan kovalen edge_index in [2, 2E] "
        "mencakup ikatan bolak-balik dua arah. Vektor atom x_i diproyeksikan ke ruang tersembunyi D = 64:",
        body_style
    ))
    story.append(Paragraph("h_i^(0) = Dropout(LeakyReLU(W_proj * x_i + b_proj, alpha=0.2), p=0.15) in R^64", eq_style))
    story.append(Paragraph(
        "Komponen proyeksi linear atom mengalokasikan 24 * 64 + 64 = 1.600 parameter.",
        body_style
    ))

    # 2.2
    story.append(Paragraph("2.2. Siamese 3-Layer GATv2 Backbone (Shared Weights)", h2_style))
    story.append(Paragraph(
        "Pembaruan pesan atom antar-tetangga dilakukan melalui 3 lapisan Dynamic Graph Attention Network v2 (<code>GATv2Layer</code>). "
        "Lapisan ini bersifat Siamese, menggunakan bobot yang sama untuk memproses molekul Obat A maupun Obat B. "
        "Koefisien perhatian dinamis alpha_ij antara atom i dan tetangganya j in N_i dirumuskan sebagai:",
        body_style
    ))
    story.append(Paragraph("alpha_ij = softmax_j(clamp(a^T * LeakyReLU(W_src * h_j^(l-1) + W_dst * h_i^(l-1)), -10, 10))", eq_style))
    story.append(Paragraph(
        "Pembaruan representasi simpul atom pada lapisan l in {1, 2, 3} memanfaatkan residual connection dan LayerNorm:",
        body_style
    ))
    story.append(Paragraph("h_i^(l) = LeakyReLU(LayerNorm(h_i^(l-1) + sum_{j in N_i} alpha_ij * W_src * h_j^(l-1)), alpha=0.2)", eq_style))
    story.append(Paragraph(
        "<b>Fitur Khusus Implementasi:</b> (1) Multi-Head Attention dengan 4 kepala (dimensi per kepala 16, total 64); "
        "(2) Operasi normalisasi dan agregasi pesan menggunakan <code>scatter_reduce</code> out-of-place (include_self=True pada tensor nol) "
        "yang kompatibel penuh dengan ONNX Opset 18 tanpa mutasi in-place; (3) Penanganan simpul terisolasi (ion atom tunggal seperti Na+ atau Cl-) "
        "yang mendeteksi in_degree = 0 dan secara otomatis meneruskan proyeksi asal W_src * h_i^(l-1). "
        "Setiap lapisan GATv2 membutuhkan 8.256 parameter dan LayerNorm membutuhkan 128 parameter. Total 3 lapisan: 3 * 8.384 = 25.152 parameter.",
        body_style
    ))

    # 2.3
    story.append(Paragraph("2.3. Soft Substructure Pharmacophore Pooling", h2_style))
    story.append(Paragraph(
        "Alih-alih meratakan graf menjadi satu vektor tunggal (global mean pooling) yang menghilangkan lokasi fungsional obat, "
        "kelas <code>SubstructurePooler</code> mengelompokkan atom ke dalam K = 4 gugus farmakofor fungsional:",
        body_style
    ))
    story.append(Paragraph("w_ik = softmax(W_assign * h_i^(3) + b_assign)_k in [0, 1],    T_k = (sum_i w_ik * h_i^(3)) / (sum_i w_ik + epsilon)", eq_style))
    story.append(Paragraph(
        "di mana W_assign in R^{4 x 64} dan b_assign in R^4 (260 parameter). Operasi diimplementasikan melalui perkalian matriks terhadap "
        "mask biner batch, bukan ScatterND, sehingga skala token invarian terhadap jumlah atom dan grafik model portabel saat ekspor ONNX. "
        "Hasil pooling adalah matriks token farmakofor T_A, T_B in R^{B x 4 x 64}.",
        body_style
    ))

    # 2.4
    story.append(Paragraph("2.4. Bi-Directional Substructure Cross-Attention", h2_style))
    story.append(Paragraph(
        "Interaksi kimiawi antar-molekul dimodelkan melalui komunikasi dua arah antar-token farmakofor Obat A dan Obat B "
        "menggunakan kelas <code>BiDirectionalCrossAttention</code>. Lapisan ini menggunakan satu modul MultiheadAttention bersama:",
        body_style
    ))
    story.append(Paragraph("Att_A = MultiHeadAttention(Q=T_A, K=T_B, V=T_B),    Att_B = MultiHeadAttention(Q=T_B, K=T_A, V=T_A)", eq_style))
    story.append(Paragraph("T_A_tilde = LayerNorm(T_A + Att_A),    T_B_tilde = LayerNorm(T_B + Att_B)", eq_style))
    story.append(Paragraph(
        "Penggunaan modul perhatian dan LayerNorm bersama menjamin bahwa representasi laten pasangan tidak bergantung pada urutan masukan. "
        "Komponen ini mengalokasikan 16.640 parameter perhatian dan 128 parameter LayerNorm (total 16.768 parameter).",
        body_style
    ))

    # 2.5
    story.append(Paragraph("2.5. Symmetric Commutative Fusion Head (Bukti f(A, B) = f(B, A))", h2_style))
    story.append(Paragraph(
        "Vektor token teratensi diratakan menjadi u_A = vec(T_A_tilde) in R^256 dan u_B = vec(T_B_tilde) in R^256 (K * D = 4 * 64). "
        "Penggabungan pasangan obat dilakukan melalui fusi simetris:",
        body_style
    ))
    story.append(Paragraph("z_pair = [ (u_A odot u_B)  ||  |u_A - u_B| ] in R^512", eq_style))
    story.append(Paragraph(
        "<b>Pembuktian Sifat Komutatif Mutlak:</b> Perkalian Hadamard bersifat komutatif element-wise: (u_A odot u_B)_k = u_{A,k} * u_{B,k} = "
        "u_{B,k} * u_{A,k} = (u_B odot u_A)_k. Selisih absolut juga bersifat komutatif: |u_A - u_B|_k = |u_{A,k} - u_{B,k}| = |u_{B,k} - u_{A,k}| = "
        "|u_B - u_A|_k. Oleh karena itu, z_pair(A, B) = z_pair(B, A) terpenuhi secara analitis tanpa galat numerik. "
        "Lapisan ini parameter-free (0 parameter).",
        body_style
    ))

    # 2.6
    story.append(Paragraph("2.6. Classification Head MLP", h2_style))
    story.append(Paragraph(
        "Vektor pasangan z_pair dipetakan ke logit dan probabilitas interaksi kimiawi murni S_mol via Multi-Layer Perceptron (MLP):",
        body_style
    ))
    story.append(Paragraph("logits = Linear_64->1(LeakyReLU(Linear_128->64(Dropout(LeakyReLU(LayerNorm(Linear_512->128(z_pair)))))))", eq_style))
    story.append(Paragraph("S_mol = sigmoid(logits) = 1 / (1 + exp(-logits)) in [0, 1]", eq_style))
    story.append(Paragraph(
        "Alokasi parameter MLP: Linear 512->128 (65.664), LayerNorm 128 (256), Linear 128->64 (8.256), Linear 64->1 (65). Total MLP: 74.241 parameter.",
        body_style
    ))

    story.append(Spacer(1, 4))

    # Section 3
    story.append(Paragraph("3. Formulasi Stage 2: Three-Tier Graceful Degradation Clinical Layer", h1_style))
    story.append(Paragraph(
        "Stage 2 diimplementasikan pada <code>src/personalization.py</code> melalui kelas <code>PatientRiskAdjustment</code>. "
        "Lapisan ini memetakan nilai S_mol dari ruang probabilitas ke ruang logit, menambahkan penalti risiko fisiologis populasi dan presisi:",
        body_style
    ))
    story.append(Paragraph("logit(S_mol) = ln( max(S_mol, eps) / max(1 - S_mol, eps) ),    eps = 10^-6", eq_style))
    story.append(Paragraph("Risk_final = sigmoid( logit(S_mol) + Delta_demo + Delta_renal + Delta_pgx + Delta_cardiac + Delta_herbal )", eq_style))

    # Degradation Tiers Details
    tier_info = (
        "<b>Mekanisme Tiga Tingkat Degradasi Fisiologis:</b><br/>"
        "• <b>Tier 1 (Fallback Kimia Murni):</b> Jika data rekam medis pasien kosong, seluruh nilai Delta = 0, sehingga Risk_final = S_mol. "
        "Sistem tidak pernah menolak kueri atau terhenti akibat absennya profil pasien.<br/>"
        "• <b>Tier 2 (Penyesuaian Demografis FDA FAERS):</b> Mengintegrasikan penalti demografi: "
        "Usia &gt;= 65 tahun (+0.4339 = ln ROR fatal FAERS dari 29.096 laporan berumur, 6 pasangan obat; luaran serius memberi arah berlawanan), Kehamilan (+0.10, manual), "
        "dan Gangguan fungsi hepar / komorbiditas (+0.12, manual). Penalti ini berlaku untuk semua pasangan obat.<br/>"
        "• <b>Tier 3 (Biomarker Kuantitatif, PGx CPIC, QTc &amp; Herbal):</b> Mengintegrasikan data klinis presisi: "
        "(1) Klirens ginjal eGFR CKD-EPI: Delta_renal = max(0, (1 - eGFR/90) * 0.25), capped pada 0.25; "
        "(2) Farmakogenomik CPIC (CYP2C9, CYP2C19, CYP2D6, CYP3A4): Poor Metabolizer (PM) = +0.45, Intermediate Metabolizer (IM) = +0.225; "
        "(3) Interval QTc CredibleMeds: baseline &gt;= 470 ms = +0.35, 450-469 ms = +0.20; "
        "(4) Suplemen herbal &amp; Jamu Indonesia (KNApSAcK / Supp.AI): Curcuma xanthorrhiza (temulawak), jahe, ginkgo (+0.15 default, max 0.40)."
    )
    story.append(Paragraph(tier_info, callout_style))
    story.append(Spacer(1, 4))

    # Section 4: Parameters & Binary Profile
    story.append(Paragraph("4. Rincian Parameter Model dan Karakteristik Komputasi", h1_style))
    story.append(Paragraph(
        "Rincian matematis pembagian parameter model Stage 1 (total 118.021 parameter) disajikan pada tabel berikut:",
        body_style
    ))

    # Parameter Table
    headers = [
        Paragraph("No", th_style),
        Paragraph("Komponen Arsitektur", th_style),
        Paragraph("Nama Modul / Lapisan", th_style),
        Paragraph("Dimensi Tensor", th_style),
        Paragraph("Parameter", th_style)
    ]
    data = [headers]

    param_rows = [
        ("1", "Atom Projection", "atom_proj.0 (Linear + Bias)", "[64, 24] | [64]", "1.600"),
        ("2", "GATv2 Layer 0", "gnn_layers.0 (lin_src, lin_dst, att) + LN", "[64, 64] | [1, 4, 16] | [64]", "8.384"),
        ("3", "GATv2 Layer 1", "gnn_layers.1 (lin_src, lin_dst, att) + LN", "[64, 64] | [1, 4, 16] | [64]", "8.384"),
        ("4", "GATv2 Layer 2", "gnn_layers.2 (lin_src, lin_dst, att) + LN", "[64, 64] | [1, 4, 16] | [64]", "8.384"),
        ("5", "Substructure Pooling", "substructure_pooler.assign_lin", "[4, 64] | [4]", "260"),
        ("6", "Cross-Attention", "cross_attention.attn + norm", "[192, 64] | [64, 64] | [64]", "16.768"),
        ("7", "Commutative Fusion", "Symmetric Hadamard &amp; Abs-Diff", "Parameter-Free", "0"),
        ("8", "Classification MLP", "classifier.0, 1, 4, 6 (Linear, LN)", "[128, 512] | [64, 128] | [1, 64]", "74.241"),
        ("TOTAL", "Seluruh Arsitektur", "Stage 1 Pure Chemical GNN (100% Trainable)", "Dimensi Laten D=64", "118.021")
    ]

    for r in param_rows:
        is_total = (r[0] == "TOTAL")
        st = td_bold if is_total else td_style
        st_c = td_bold if is_total else td_center
        data.append([
            Paragraph(r[0], st_c),
            Paragraph(r[1], st),
            Paragraph(r[2], st),
            Paragraph(r[3], st_c),
            Paragraph(r[4], st_c)
        ])

    param_table = Table(data, colWidths=[24, 110, 195, 124, 70])
    param_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('LINEBELOW', (0, -1), (-1, -1), 1.5, colors.HexColor("#18181B")),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor("#F1F5F9")),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(param_table)
    story.append(Spacer(1, 4))

    # Binary and Hardware Profile
    bin_text = (
        "<b>Profil Biner ONNX dan Karakteristik Perangkat Edge:</b><br/>"
        "• <b>Format Serialisasi:</b> ONNX Opset 18 FP32 (diuji dengan ONNX Runtime).<br/>"
        "• <b>Ukuran Berkas Binary:</b> <b>815.4 KB</b> (artefak run Kaggle) / 834.0 KB (checkpoint PyTorch lokal). Ukuran di bawah 1.000 KB; belum diuji pada perangkat mobile.<br/>"
        "• <b>Latensi Inferensi CPU:</b> <b>~0.21 ms per pasangan obat</b> (ONNX Runtime FP32, CPU single-thread, Mac pengembangan Apple Silicon arm64; runs_kaggle/onnx_latency.json). Latensi model saja; API end-to-end (PyTorch, warm) sekitar 6-8 ms."
    )
    bin_table = Table([[Paragraph(bin_text, callout_style)]], colWidths=[523])
    bin_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#64748B")),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(bin_table)
    story.append(Spacer(1, 4))

    # Section 5: Verification & Implementation
    story.append(Paragraph("5. Verifikasi Integritas Arsitektur dan Implementasi Kode", h1_style))
    story.append(Paragraph(
        "Kebenaran arsitektur telah diverifikasi secara empiris melalui serangkaian uji unit otomatis pada repositori proyek: "
        "(1) <code>tests/test_model.py</code> memverifikasi bahwa evaluasi f(A, B) dan f(B, A) menghasilkan skor logits dan probabilitas "
        "yang identik hingga toleransi floating-point 10^-6; (2) Ekspor ONNX Opset 18 berhasil divalidasi dengan selisih absolut maksimum "
        "terhadap grafik PyTorch &lt; 10^-5; (3) <code>tests/test_personalization.py</code> memvalidasi transisi degradasi mulus dari Tier 3 ke Tier 1 "
        "serta memastikan ketiadaan galat singularitas pada batas probabilitas S_mol in {0.0, 1.0}.",
        body_style
    ))

    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated PDF: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf()
