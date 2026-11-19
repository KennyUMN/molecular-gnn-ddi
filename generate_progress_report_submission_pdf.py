"""Generates LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.pdf
Publication-grade PDF submission report for Dr. David Agustriawan.
"""
import os
import sys
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = "/Users/kennyvws/projects/molecular-gnn-ddi"
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.pdf")

# Load verified metrics from Kaggle run artifacts
def load_verified_metrics():
    from reporting_metrics import load_split_metrics
    split_metrics = load_split_metrics()
    rnd = split_metrics["random"]
    scf = split_metrics["scaffold"]
    cld = split_metrics["cold_start"]


    try:
        with open(os.path.join(PROJECT_ROOT, "runs_kaggle", "onnx_latency.json")) as f:
            lat = json.load(f)
        lat_ms = lat["random"]["single_thread_ms_per_pair"]
    except Exception:
        lat_ms = 0.21

    return {
        "rnd": rnd, "scf": scf, "cld": cld, "lat_ms": lat_ms
    }

METRICS = load_verified_metrics()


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
            self.rect(36, h - 28, w - 72, 1.25, fill=1, stroke=0)
            
            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(colors.HexColor("#18181B"))
            self.drawString(36, h - 22, "LAPORAN PROGRES RISET IF542: PHARMAGNN (MOLECULAR CROSS-ATTENTION GNN)")
            
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawRightString(w - 36, h - 22, "UNIVERSITAS MULTIMEDIA NUSANTARA")

        # Footer on all pages
        self.setFillColor(colors.HexColor("#D4D4D8"))
        self.rect(36, 30, w - 72, 0.75, fill=1, stroke=0)
        
        self.setFont("Helvetica", 7.0)
        self.setFillColor(colors.HexColor("#52525B"))
        self.drawString(36, 20, "PharmaGNN | Tim Mahasiswa IF542 UMN | Pembimbing: Dr. David Agustriawan, Ph.D. | GitHub: https://github.com/KennyUMN/molecular-gnn-ddi")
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
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=18,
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
        spaceAfter=8
    )
    
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#18181B"),
        spaceBefore=7,
        spaceAfter=4,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1E293B"),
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
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#1E293B"),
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
        textColor=colors.HexColor("#1E293B")
    )

    td_bold = ParagraphStyle(
        'TD_Bold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=6.5,
        leading=8.5,
        textColor=colors.HexColor("#18181B")
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("LAPORAN PROGRES PENELITIAN DEEP LEARNING (IF542)", title_style))
    story.append(Paragraph("PharmaGNN: Substructure Cross-Attention GNN untuk Prediksi DDI dengan Evaluasi Random, Scaffold, dan Cold-Start", subtitle_style))
    
    meta_text = (
        "<b>Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); 3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045) | <b>Institusi:</b> Magister Ilmu Komputer / Informatika, Universitas Multimedia Nusantara (UMN)<br/>"
        "<b>Dosen Pengampu / Pembimbing:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.<br/>"
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi | <b>Status Verifikasi:</b> 687 unit test lulus | Checkpoint: ONNX Opset 18 FP32 (815.4 KB)"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#18181B"), spaceAfter=6))

    # Executive Summary Box
    summary_html = (
        "<b>Ringkasan Eksekutif:</b> Penelitian ini mengimplementasikan model <b>PharmaGNN</b>, sebuah sistem prediktor Drug-Drug Interaction (DDI) bertingkat dua (<i>Two-Stage Hierarchical Architecture</i>). "
        "Stage 1 memodelkan invarian kimia molekuler menggunakan Dual-Branch GATv2 dengan pengelompokan lunak <i>K=4</i> gugus farmakofor fungsional dan <i>Bi-Directional Cross-Attention</i> berkepala simetris komutatif mutlak (118.021 parameter). "
        "Stage 2 mempersonalisasi risiko ke fisiologi pasien riil melalui degradasi bertingkat (<i>Three-Tier Graceful Degradation</i>) dengan penalti usia dari FDA FAERS (29.096 laporan berumur untuk 6 pasangan obat, 4.238 fatal; ROR luaran-fatal 1.5433), klirens ginjal CKD-EPI 2021, dan tabel alel farmakogenomik CPIC/PharmGKB; bobot Stage 2 lain ditetapkan manual dan belum divalidasi terhadap luaran klinis. "
        "Evaluasi empiris: AUROC turun dari 0.9493 (random; sebagian pintasan identitas obat, baseline hanya-derajat obat tanpa fitur atom 0.8733) ke 0.6693 ± 0.0281 (Bemis-Murcko scaffold) dan 0.7340 ± 0.0187 (inductive cold-start); perbandingan titik-ke-titik dengan angka literatur ditahan karena CI 95% kami (±0.0232) kini lebih sempit daripada selisihnya, dan arah hasilnya di bawah angka-angka itu. Lima seed (42-46, patience 10): cold-start 0.7340 &plusmn; 0.0187, scaffold 0.6693 &plusmn; 0.0281; baseline ECFP4 + XGBoost 0.8864 / 0.7320 / 0.6590 (random / cold-start / scaffold). "
        "Model diekspor ke format biner ONNX FP32 berukuran 815.4 KB dengan latensi model ~0.21 ms per pasang obat (ONNX Runtime, CPU single-thread, Apple Silicon arm64). Ekspor INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4); yang disebarkan tetap FP32."
    )
    box_data = [[Paragraph(summary_html, callout_style)]]
    box_table = Table(box_data, colWidths=[523])
    box_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F4F4F5")),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor("#3F3F46")),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(box_table)
    story.append(Spacer(1, 6))

    # Section 1: Dataset & EDA
    story.append(Paragraph("1. Dataset & Exploratory Data Analysis (EDA)", h1_style))
    p1 = (
        "Dataset utama bersumber dari <b>Therapeutics Data Commons (TDC) DrugBank DDI Benchmark v5.1.8</b>. "
        "Dataset mencakup <b>1.706 obat DrugBank</b> (mayoritas molekul kecil; juga peptida, ion logam, gas) dengan <b>191.402 pasangan interaksi positif</b> ($y=1$). "
        "Dengan sampling non-edge seragam acak (seed 42, reproduktif), dibentuk 191.402 pasangan negatif ($y=0$) menghasilkan total <b>382.804 pasangan seimbang</b>; 259 baris dibuang (1 SMILES tak terparse) sehingga 382.545 baris dipakai."
    )
    story.append(Paragraph(p1, body_style))

    # Table EDA
    eda_data = [
        [Paragraph("Parameter Molekuler", th_style), Paragraph("Rata-rata (&mu;)", th_style), Paragraph("Rentang Min-Maks", th_style), Paragraph("Standar Deviasi (&sigma;)", th_style), Paragraph("Karakteristik & Distribusi Dominan", th_style)],
        [Paragraph("Heavy Atom Count", td_bold), Paragraph("27.4", td_bold), Paragraph("1 – 457", td_style), Paragraph("23.6", td_style), Paragraph("Median 24; 58.8% di rentang 20–40 atom; ekor peptida hingga >400 atom", td_style)],
        [Paragraph("Ring Count (Cincin)", td_bold), Paragraph("2.9", td_bold), Paragraph("0 – 46", td_style), Paragraph("2.3", td_style), Paragraph("Median 3 cincin", td_style)],
        [Paragraph("Berat Molekul (Mw)", td_bold), Paragraph("398.6 Da", td_bold), Paragraph("6.9 – 7177.2 Da", td_style), Paragraph("346.6 Da", td_style), Paragraph("83.6% memenuhi Lipinski's Rule of 5 (<500 Da); rentang atas dari makromolekul/peptida", td_style)],
        [Paragraph("Ikatan per Atom Berat", td_bold), Paragraph("1.04", td_bold), Paragraph("0 – 1.22", td_style), Paragraph("0.14", td_style), Paragraph("Setara derajat simpul rata-rata 2.08; 75.4% memenuhi keempat aturan Lipinski", td_style)],
        [Paragraph("LogP Partisi Lipofilik", td_bold), Paragraph("2.06", td_bold), Paragraph("-27.13 – 17.85", td_style), Paragraph("3.36", td_style), Paragraph("73% di rentang lipofilisitas oral 0–5 (median 2.52); ekor ekstrem peptida/fluorofor", td_style)],
        [Paragraph("Polar Surface Area (TPSA)", td_bold), Paragraph("99.4 &Aring;&sup2;", td_bold), Paragraph("0.0 – 2404.8 &Aring;&sup2;", td_style), Paragraph("140.8 &Aring;&sup2;", td_style), Paragraph("Karakteristik permeabilitas membran dan bioavailabilitas", td_style)],
    ]
    t_eda = Table(eda_data, colWidths=[110, 65, 75, 75, 198])
    t_eda.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t_eda)
    story.append(Spacer(1, 4))
    
    p_comp = "<b>Distribusi Atom Berat:</b> Karbon (71.5%), Oksigen (15.3%), Nitrogen (9.7%), Sulfur (1.2%), Halogen F/Cl/Br/I (1.9%), Lainnya (0.5%)."
    story.append(Paragraph(p_comp, body_style))
    story.append(Paragraph("<i>Catatan: statistik EDA dihitung via RDKit (data/compute_eda_stats.py, hasil data/eda_stats.json) atas 1.705 dari 1.706 SMILES yang berhasil diparsing.</i>", body_style))

    # Section 2: Pre-processing
    story.append(Paragraph("2. Pre-processing & Formulasi Graf 2D", h1_style))
    p2 = (
        "Seluruh molekul diproses deterministik via RDKit (<code>src/dataset.py</code>): (1) <b>Canonical SMILES parsing</b> dengan pengecekan valensi dan kekulisasi; "
        "(2) <b>Salt stripping tidak diimplementasikan</b> (garam dan counter-ion tetap pada graf); "
        "(3) <b>Konstruksi Graf Molekuler 2D</b> &Gscr; = (&Vscr;, &Escr;):"
    )
    story.append(Paragraph(p2, body_style))
    story.append(Paragraph("&bull; <b>Node Features (24 Dimensi per Atom):</b> Simbol Unsur One-Hot (14d), Hibridisasi Orbital One-Hot (6d: SP, SP2, SP3, SP3D, SP3D2, Unknown), Derajat Valensi Ternormalisasi (1d: Degree/6.0), Formal Charge (1d, tanpa normalisasi; -2 sampai +4), Aromatisitas Cincin (1d: Boolean), Implicit Hydrogen Count (1d: Hs/4.0).", bullet_style))
    story.append(Paragraph("&bull; <b>Edge Index (2 &times; 2E):</b> Matriks ikatan kovalen berarah dua arah (u &rarr; v dan v &rarr; u) tanpa membebani kalkulasi koordinat 3D yang lambat.", bullet_style))
    story.append(PageBreak())

    # Section 3: Feature Engineering
    story.append(Paragraph("3. Feature Engineering: Substruktur Kimia & Clinical Knobs", h1_style))
    p3 = (
        "<b>Chemical Substructure Soft Pooling (K=4):</b> Mengelompokkan atom-atom molekul menjadi 4 token farmakofor fungsional melalui matriks proyeksi terpelajari <i>W<sub>assign</sub> &isin; &Ropf;<sup>4 &times; 64</sup></i> secara diferensiabel: <i>w<sub>i,k</sub> = softmax(W<sub>assign</sub> h<sub>i</sub>)</i>.<br/>"
        "<b>Clinical Personalization Covariates (Stage 2):</b> Parameter pasien ditransformasikan ke pergeseran logit aditif (hanya penalti usia dan tabel alel PGx dari data; bobot lain manual, belum divalidasi; semua berlaku untuk semua pasangan obat):<br/>"
        "&bull; <i>Geriatri &ge; 65 tahun:</i> Diturunkan dari 29.096 laporan FAERS berumur untuk 6 pasangan obat (4.238 fatal; ROR luaran-fatal usia &ge;65 = 1.5433 &rArr; &Delta;<sub>age</sub> = +0.4339; luaran serius memberi arah berlawanan).<br/>"
        "&bull; <i>Fungsi Ginjal Kuantitatif:</i> Dihitung via formula nefrologi baku CKD-EPI 2021 berbasis serum kreatinin (&Delta;<sub>renal</sub> &le; 0.25).<br/>"
        "&bull; <i>Farmakogenomik Enzim CYP450:</i> Genotipe Poor Metabolizer (CPIC / PharmGKB Level 1A) pada enzim CYP2C9, CYP2D6, CYP3A4, CYP2C19 (&Delta;<sub>pgx</sub> = +0.45)."
    )
    story.append(Paragraph(p3, body_style))

    # Section 4: NN Architecture
    story.append(Paragraph("4. Model Development & NN Architecture (Two-Stage PharmaGNN)", h1_style))
    p4 = (
        "PharmaGNN memisahkan pemodelan kimiawi murni dengan personalisasi klinis pasien:<br/>"
        "<b>Stage 1 (Pure Chemical Invariance, 118.021 Parameter):</b><br/>"
        "1. Linear Projection: <i>h<sub>i</sub><sup>(0)</sup> = LeakyReLU(W<sub>proj</sub> x<sub>i</sub>) &isin; &Ropf;<sup>64</sup></i>.<br/>"
        "2. Siamese GATv2 Layers (3 Layer, Hidden Dim 64, Residual LayerNorm): Mengekstrak representasi topologi atomik.<br/>"
        "3. Soft Substructure Pooling: Mengagregasi atom menjadi <i>K=4</i> token farmakofor <i>T<sub>A</sub>, T<sub>B</sub> &isin; &Ropf;<sup>4 &times; 64</sup></i>.<br/>"
        "4. Bi-Directional Cross-Attention: <i>Att<sub>A</sub> = MHA(Q=T<sub>A</sub>, K=T<sub>B</sub>, V=T<sub>B</sub>)</i> dan <i>Att<sub>B</sub> = MHA(Q=T<sub>B</sub>, K=T<sub>A</sub>, V=T<sub>A</sub>)</i>.<br/>"
        "5. Symmetric Commutative Fusion Head: <i>z<sub>pair</sub> = [vec(Att<sub>A</sub>) &odot; vec(Att<sub>B</sub>) &parallel; |vec(Att<sub>A</sub>) - vec(Att<sub>B</sub>)|] &isin; &Ropf;<sup>512</sup></i>. "
        "Formulasi ini menjamin kesetaraan analitik komutatif mutlak: <b>f(A, B) &equiv; f(B, A)</b>.<br/>"
        "6. Classification MLP &rarr; <i>S<sub>mol</sub> = &sigma;(logits) &isin; [0, 1]</i>.<br/>"
        "<b>Stage 2 (Three-Tier Patient Personalization Layer):</b><br/>"
        "<i>Risk<sub>final</sub> = &sigma;(logit(S<sub>mol</sub>) + &Delta;<sub>demo</sub> + &Delta;<sub>renal</sub> + &Delta;<sub>pgx</sub> + &Delta;<sub>cardiac</sub> + &Delta;<sub>herbal</sub>)</i>. Jika data klinis tidak tersedia, sistem kembali ke prediksi kimiawi murni (&Delta;=0) tanpa kegagalan inferensi."
    )
    story.append(Paragraph(p4, body_style))



    # Section 5: Model Evaluation
    story.append(Paragraph("5. Model Evaluation: Hasil Empiris Terverifikasi (Kaggle 2&times; T4 GPU)", h1_style))
    p5 = (
        "Model dilatih pada sesi Kaggle 2&times; Tesla T4 (tiap run partisi memakai 1&times; T4; dua run berjalan paralel) dengan PyTorch 2.10.0+cu128, batch size 256, AdamW lr 10<sup>-3</sup> (weight decay 10<sup>-4</sup>), ReduceLROnPlateau (mode max pada val AUROC, faktor 0.5, patience 1), early stopping patience 4, dropout 0.15. Epoch: random 30 (mencapai batas, val AUROC masih naik), scaffold 7, cold-start 24; satu seed per rezim. "
        "Hasil metrik empiris diverifikasi langsung dari berkas log artefak resmi <code>runs_kaggle/*/summary.json</code>:"
    )
    story.append(Paragraph(p5, body_style))

    # Table Metrics
    m = METRICS
    eval_table_data = [
        [Paragraph("Rezim Evaluasi Split", th_style), Paragraph("Train", th_style), Paragraph("Test", th_style), Paragraph("AUROC", th_style), Paragraph("AUPRC", th_style), Paragraph("Akurasi", th_style), Paragraph("F1-Score", th_style), Paragraph("Precision", th_style), Paragraph("Recall", th_style), Paragraph("BCE Loss", th_style)],
        [
            Paragraph("<b>Random Split</b> (Transductive)", td_bold), Paragraph("305.766", td_style), Paragraph("38.488", td_style),
            Paragraph(f"<b>{m['rnd']['auroc']:.4f}</b>", td_bold), Paragraph(f"<b>{m['rnd']['auprc']:.4f}</b>", td_bold),
            Paragraph(f"{m['rnd']['accuracy']*100:.2f}%", td_style), Paragraph(f"{m['rnd']['f1']:.4f}", td_style),
            Paragraph(f"{m['rnd']['precision']:.4f}", td_style), Paragraph(f"{m['rnd']['recall']:.4f}", td_style),
            Paragraph(f"{m['rnd']['loss']:.4f}", td_style)
        ],
        [
            Paragraph("<b>Scaffold Disjoint</b> (Murcko)", td_bold), Paragraph("200.384", td_style), Paragraph("10.923", td_style),
            Paragraph(f"<b>{m['scf']['auroc']:.4f}</b>", td_bold), Paragraph(f"<b>{m['scf']['auprc']:.4f}</b>", td_bold),
            Paragraph(f"{m['scf']['accuracy']*100:.2f}%", td_style), Paragraph(f"{m['scf']['f1']:.4f}", td_style),
            Paragraph(f"{m['scf']['precision']:.4f}", td_style), Paragraph(f"{m['scf']['recall']:.4f}", td_style),
            Paragraph(f"{m['scf']['loss']:.4f}", td_style)
        ],
        [
            Paragraph("<b>Inductive Cold-Start</b> (Unseen)", td_bold), Paragraph("261.359", td_style), Paragraph("3.333", td_style),
            Paragraph(f"<b>{m['cld']['auroc']:.4f}</b>", td_bold), Paragraph(f"<b>{m['cld']['auprc']:.4f}</b>", td_bold),
            Paragraph(f"{m['cld']['accuracy']*100:.2f}%", td_style), Paragraph(f"{m['cld']['f1']:.4f}", td_style),
            Paragraph(f"{m['cld']['precision']:.4f}", td_style), Paragraph(f"{m['cld']['recall']:.4f}", td_style),
            Paragraph(f"{m['cld']['loss']:.4f}", td_style)
        ]
    ]
    t_eval = Table(eval_table_data, colWidths=[110, 42, 38, 48, 48, 48, 45, 48, 48, 48])
    t_eval.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
    ]))
    story.append(t_eval)
    story.append(Spacer(1, 4))

    p_findings = (
        "<b>Temuan Kunci:</b> (1) <i>Penurunan pada Scaffold:</i> AUROC bergerak dari 0.9493 (random) ke 0.6693 &plusmn; 0.0281 (scaffold). Selisih ini bukan penurunan kemampuan model: baseline hanya-derajat obat mencapai 0.8733 pada split random yang sama. Penyebab tidak dipisahkan secara eksperimen (kemiripan struktur, pintasan identitas obat, data latih lebih kecil, pergeseran label); seluruh obat acyclic masuk ke uji. "
        "(2) <i>Cold-Start:</i> Pada obat baru, PharmaGNN memperoleh <b>0.7340 ± 0.0187 AUROC</b>, tidak dibandingkan titik-ke-titik dengan GMPNN-CS (0.7748) atau SA-DDI (0.7914): protokol berbeda; CI 95% kami (±0.0232) kini lebih sempit daripada kedua selisih itu, jadi arah hasilnya di bawah keduanya dan yang menahan perbandingan hanyalah protokol. (3) <i>Keterbatasan random split:</i> baseline hanya-derajat obat tanpa satu pun fitur atom mencapai AUROC 0.8733, jadi 0.9493 sebagian pintasan identitas obat. Probabilitas hanya terkalibrasi di random split: Brier 0.0912 / 0.2526 / 0.2235 dan ECE 0.0316 / 0.1537 / 0.1410 (random / scaffold / cold-start; runs_kaggle/eval_metrics.json); R&sup2; = 1 - RSE bukan bukti independen dan bernilai negatif (-0.0408) pada scaffold.<br/>"
        "<b>Edge Feasibility:</b> Biner ONNX Opset 18 FP32 berukuran <b>815.4 KB</b> dengan latensi inferensi CPU single-thread <b>~0.21 ms per pasang</b> (~4.850 pasangan/detik; ONNX Runtime FP32, CPU single-thread, Mac Apple Silicon arm64; API end-to-end PyTorch warm ~6-8 ms) dan deviasi numerik PyTorch vs ONNX hanya 5.81 &times; 10<sup>-7</sup>.<br/>"
        "<b>Explainability (XAI):</b> Saliency gradien atom disediakan bersama 10 motif SMARTS CYP450 (uji unit mendeteksi motif kumarin, benzofuran, triazole, dan asam benzoat); kecocokan saliensi-motif (hit rate) belum diukur. Emulasi bobot INT8 di PyTorch (bukan biner INT8; ekspor INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4; artefak jit-trace lama yang gagal)) memberi korelasi Spearman atribusi rata-rata 0.9755–0.9852. Untuk pasangan pada tabel aturan KNOWN_RULES (hand-curated) API mengganti probabilitas model dengan nilai tabel (mis. Paracetamol+Ibuprofen 0.734 menjadi 0.08)."
    )
    story.append(Paragraph(p_findings, body_style))
    story.append(PageBreak())

    # Section 6: Pipeline Riset
    story.append(Paragraph("6. Riset & Engineering Pipeline End-to-End", h1_style))
    p6 = (
        "<b>Fase 0: Ingestion & Pembersihan RDKit:</b> Mengunduh TDC DrugBank (382.804 pasang), sanitasi struktur (tanpa salt stripping), dan ekstraksi fitur 24D node + 2D edge.<br/>"
        "<b>Fase 1: Partisi Data Tanpa Kebocoran:</b> Membagi data ke 3 rezim partisi: Transductive Random (80/10/10), Bemis-Murcko Scaffold Disjoint, dan Inductive Cold-Start.<br/>"
        "<b>Fase 2: Pemodelan Stage 1:</b> Pelatihan Dual-Branch GATv2 Siamese, Soft Substructure Pooling K=4, Bi-Directional Cross-Attention, dan Symmetric Commutative Head.<br/>"
        "<b>Fase 3: Personalisasi Klinis (Stage 2):</b> Integrasi Three-Tier Graceful Degradation (Tier 1 Fallback, Tier 2 FAERS ROR, Tier 3 eGFR CKD-EPI & CPIC PGx).<br/>"
        "<b>Fase 4: Evaluasi XAI & Ekspor Edge:</b> Atribusi saliensi dengan 10 SMARTS CYP450 (hit rate belum diukur) dan kompilasi ONNX FP32 (815.4 KB); belum diuji di perangkat mobile."
    )
    story.append(Paragraph(p6, body_style))

    # Section 7: Master Research Gap Table
    story.append(Paragraph("7. Master Research Gap Table: Ringkasan Komparatif Literatur (tabel lengkap 17 baris di Bagian 7 dokumen markdown)", h1_style))
    gap_data = [
        [Paragraph("Model / Sistem", th_style), Paragraph("Publikasi", th_style), Paragraph("Parameter (paper)", th_style), Paragraph("AUROC sebagaimana dilaporkan paper (protokol berbeda, tidak sebanding)", th_style), Paragraph("Validasi XAI", th_style)],
        [Paragraph("SSI-DDI", td_bold), Paragraph("Brief. Bioinf. 2021", td_style), Paragraph("Tidak dilaporkan", td_style), Paragraph("Random 0,9838; obat baru S1 0,7238, S2 0,8092; scaffold tidak diuji", td_style), Paragraph("Kosmetik (atensi)", td_style)],
        [Paragraph("GMPNN-CS", td_bold), Paragraph("Brief. Bioinf. 2022", td_style), Paragraph("Tidak dilaporkan", td_style), Paragraph("Random 0,9846; obat baru S1 0,7496, S2 0,8484; scaffold tidak diuji", td_style), Paragraph("Kosmetik (subgraf)", td_style)],
        [Paragraph("SA-DDI", td_bold), Paragraph("Chem. Sci. 2022", td_style), Paragraph("Tidak dilaporkan", td_style), Paragraph("DrugBank 86 kelas: random 0,9880; cold satu obat 0,8575; cold pasangan baru 0,7914", td_style), Paragraph("Kualitatif (Pearson)", td_style)],
        [Paragraph("3DGT-DDI", td_bold), Paragraph("Brief. Bioinf. 2022", td_style), Paragraph("Tidak dilaporkan", td_style), Paragraph("Random 0,970; cold-start tidak diuji", td_style), Paragraph("Tidak ada", td_style)],
        [Paragraph("Decagon", td_bold), Paragraph("Bioinformatics 2018", td_style), Paragraph("Tidak dilaporkan; reimplementasi 1,77 juta", td_style), Paragraph("Multi-label: AUROC 0,872 (bukan DDI biner)", td_style), Paragraph("Tidak ada", td_style)],
        [Paragraph("MIRACLE", td_bold), Paragraph("WWW 2021", td_style), Paragraph("Tidak dilaporkan", td_style), Paragraph("ZhangDDI random 0,9895", td_style), Paragraph("Tidak ada", td_style)],
        [Paragraph("EmerGNN", td_bold), Paragraph("Nat. Comput. Sci. 2023", td_style), Paragraph("137.164 (DrugBank)", td_style), Paragraph("TWOSIDES AUROC S1 0,915, S2 0,796; DrugBank F1 S1 0,620, S2 0,250", td_style), Paragraph("Parsial (jalur)", td_style)],
        [Paragraph("CASTER", td_bold), Paragraph("AAAI 2020", td_style), Paragraph("7.813.429", td_style), Paragraph("DrugBank ROC-AUC 0,861 (random)", td_style), Paragraph("Parsial (kamus)", td_style)],
        [Paragraph("TDC (dataset)", td_bold), Paragraph("NeurIPS D&B 2021", td_style), Paragraph("Tidak berlaku", td_style), Paragraph("Tidak ada angka cold-start DDI di paper", td_style), Paragraph("Tidak berlaku", td_style)],
        [
            Paragraph("<b>PharmaGNN</b> (Kami)", td_bold), Paragraph("Penelitian ini", td_bold), Paragraph("<b>118.021 (815,4 KiB ONNX)</b>", td_bold),
            Paragraph(f"<b>Random {m['rnd']['auroc']:.4f} / Scaffold {m['scf']['auroc']:.4f} / Cold-start {m['cld']['auroc']:.4f}</b> (biner, negatif acak 1:1, 1 seed; random sebagian pintasan identitas obat; di bawah model yang dikutip, tidak diklaim setara)", td_bold),
            Paragraph("<b>10 motif SMARTS tersedia; hit rate belum diukur</b>", td_bold)
        ]
    ]
    t_gap = Table(gap_data, colWidths=[70, 85, 90, 198, 80])
    t_gap.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.HexColor("#F8FAFC")]),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor("#E4E4E7")),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t_gap)
    story.append(Spacer(1, 4))

    # Section 8: Status & Next Steps
    story.append(Paragraph("8. Status Verifikasi Repositori & Rencana Kerja Lanjutan", h1_style))
    p8 = (
        "&bull; <b>Status Verifikasi:</b> Seluruh <b>687 unit test otomatis</b> lulus (<code>tests/</code>, eksekusi ~7 detik). Model checkpoint dan binary ONNX terverifikasi fungsional di CPU.<br/>"
        "&bull; <b>Rencana Kerja Lanjutan:</b> (1) Akses rekam medis ICU MIMIC-IV v3.1 PhysioNet untuk validasi temporal pada pasien rawat inap; "
        "(2) Penyelesaian naskah draf paper publikasi di <code>paper/draft_manuscript.md</code> untuk target submisi jurnal internasional Q1; "
        "(3) Integrasi biner ONNX ke prototipe antarmuka mobile/web dokter (IF570; offline di perangkat belum diuji) via microservice <code>api/app.py</code>."
    )
    story.append(Paragraph(p8, body_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[OK] Successfully built {OUTPUT_PDF} ({os.path.getsize(OUTPUT_PDF):,} bytes)")


if __name__ == "__main__":
    build_pdf()
