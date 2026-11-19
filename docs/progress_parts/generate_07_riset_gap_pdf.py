"""Generates 07_table_riset_gap.pdf
Bagian 7: Matriks Komparatif Master Riset Gap & Bedah Taksonomi Model DDI
Publication-grade PDF report comparing PharmaGNN against 17 literature rows (16 model papers + TDC).
"""
import os
import sys
import json
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = "/Users/kennyvws/projects/molecular-gnn-ddi"
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "docs", "progress_parts", "07_table_riset_gap.pdf")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from reporting_metrics import load_seed_variance

# Spread comes from the retraining sweep, never from a literal. The comparison
# row used to pair a live single-seed mean with a hard-coded "+- 0.0366" from
# the superseded three-seed sweep and label the pair "5 seed", which quoted a
# mean and a standard deviation measured on two different sets of runs.
SV = load_seed_variance()

# Authoritative run metrics
def load_metrics():
    def get_summary(split):
        path = os.path.join(PROJECT_ROOT, "runs_kaggle", split, "summary.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"test": {}}

    rnd = get_summary("random").get("test", {})
    scf = get_summary("scaffold").get("test", {})
    cld = get_summary("cold_start").get("test", {})

    # runs_kaggle/<split>/summary.json predates _merge_structural_twins
    # (src/dataset.py:139); its cold-start entry still reports 0.7623 on a test
    # set holding 160 structurally-leaked pairs. Prefer the re-scored metrics.
    rescored = os.path.join(PROJECT_ROOT, "runs_kaggle",
                            "audit_rescored_metrics.json")
    if os.path.exists(rescored):
        try:
            with open(rescored) as f:
                fixed = json.load(f)["splits"]
            rnd, scf, cld = (fixed[s] for s in
                             ("random", "scaffold", "cold_start"))
        except (KeyError, ValueError):
            pass

    lat_ms = 0.21
    lat_path = os.path.join(PROJECT_ROOT, "runs_kaggle", "onnx_latency.json")
    if os.path.exists(lat_path):
        try:
            with open(lat_path) as f:
                lat = json.load(f)
            lat_ms = lat.get("random", {}).get("single_thread_ms_per_pair", 0.21)
        except Exception:
            pass

    return {
        "rnd_auroc": rnd.get("auroc", 0.9493),
        "rnd_auprc": rnd.get("auprc", 0.9482),
        "scf_auroc": scf.get("auroc", 0.6693),
        "scf_auprc": scf.get("auprc", 0.5981),
        "cld_auroc": cld.get("auroc", 0.7340),
        "cld_auprc": cld.get("auprc", 0.7596),
        "lat_ms": lat_ms,
        "params": 118021,
        "onnx_kb": 815.4
    }

M = load_metrics()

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
        w, h = landscape(A4)
        self.saveState()

        # Running header on pages > 1
        if self._pageNumber > 1:
            self.setFillColor(colors.HexColor("#18181B"))
            self.rect(36, h - 26, w - 72, 1.2, fill=1, stroke=0)

            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(colors.HexColor("#18181B"))
            self.drawString(36, h - 20, "BAGIAN 7: MATRIKS KOMPARATIF MASTER RISET GAP & BEDAH TAKSONOMI DDI (PHARMAGNN)")

            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#475569"))
            self.drawRightString(w - 36, h - 20, "MAGISTER ILMU KOMPUTER UNIVERSITAS MULTIMEDIA NUSANTARA")

        # Running footer on all pages
        self.setFillColor(colors.HexColor("#CBD5E1"))
        self.rect(36, 26, w - 72, 0.75, fill=1, stroke=0)

        self.setFont("Helvetica", 7)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 17, "IF542 Deep Learning | Tim Mahasiswa IF542 UMN | Dosen: Dr. David Agustriawan, Ph.D.")
        self.drawRightString(w - 36, 17, f"Halaman {self._pageNumber} dari {num_pages}")

        self.restoreState()


def build_pdf():
    os.makedirs(os.path.dirname(OUTPUT_PDF), exist_ok=True)
    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=landscape(A4),
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Base typography styles
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=14, leading=17,
        textColor=colors.HexColor("#18181B"), spaceAfter=2
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=9, leading=12,
        textColor=colors.HexColor("#27272A"), spaceAfter=3
    )

    meta_style = ParagraphStyle(
        'DocMeta', parent=styles['Normal'],
        fontName='Helvetica', fontSize=7, leading=10,
        textColor=colors.HexColor("#475569"), spaceAfter=6
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=10, leading=13,
        textColor=colors.HexColor("#18181B"),
        spaceBefore=6, spaceAfter=3, keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=8.5, leading=11,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=4, spaceAfter=2, keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom', parent=styles['Normal'],
        fontName='Helvetica', fontSize=7, leading=9.5,
        textColor=colors.HexColor("#1E293B"), spaceAfter=3
    )

    callout_style = ParagraphStyle(
        'Callout_Custom', parent=styles['Normal'],
        fontName='Helvetica', fontSize=7, leading=9.5,
        textColor=colors.HexColor("#18181B")
    )

    # Table styles
    th_style = ParagraphStyle(
        'TH_Style', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=6, leading=7.5,
        textColor=colors.white, alignment=1
    )

    td_style = ParagraphStyle(
        'TD_Style', parent=styles['Normal'],
        fontName='Helvetica', fontSize=5.5, leading=7,
        textColor=colors.HexColor("#1E293B")
    )

    td_bold = ParagraphStyle(
        'TD_Bold', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=5.5, leading=7,
        textColor=colors.HexColor("#18181B")
    )

    td_pharma = ParagraphStyle(
        'TD_Pharma', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=5.5, leading=7,
        textColor=colors.HexColor("#065F46")
    )

    story = []

    # Page 1: Header, Context Box, 9 Dimensions
    story.append(Paragraph("LAPORAN KEMAJUAN RISET IF542: DEEP LEARNING", title_style))
    story.append(Paragraph("Bagian 7: Matriks Komparatif Master Riset Gap & Bedah Taksonomi Model DDI", subtitle_style))

    meta_text = (
        "<b>Tim Peneliti Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); "
        "3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045)<br/>"
        "<b>Program:</b> Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#18181B"), spaceAfter=5))

    # Executive Context Callout
    context_html = (
        "<b>Ringkasan Konseptual:</b> Evaluasi literatur DDI umum sering kali terpaku pada skor AUROC transductive random split yang tinggi (>0.95). "
        "Metrik tersebut terbukti menyamarkan fenomena kebocoran kerangka analog (<i>scaffold leakage</i>) dan tidak mengukur kesiapan inferensi klinis pada titik perawatan. "
        "Dokumen ini menyajikan perbandingan analitis antara PharmaGNN dan 17 baris literatur (16 paper model + 1 sumber dataset) pada 9 dimensi evaluasi kritis. Angka literatur dikutip dari paper asli pada dataset dan protokol berbeda, sehingga tidak sebanding langsung dengan PharmaGNN; "
        "mulai dari integritas representasi graf, latensi CPU per pasang, invariansi simetri komutatif, hingga integrasi lapisan personalisasi pasien (Stage 2)."
    )
    story.append(Table([[Paragraph(context_html, callout_style)]], colWidths=[770], style=[
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F4F4F5")),
        ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor("#18181B")),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(Spacer(1, 5))

    # Section 1: Nine Evaluation Dimensions
    story.append(Paragraph("1. Sembilan Dimensi Evaluasi Kritis Komparasi Model DDI", h1_style))
    dim_data = [
        [
            Paragraph("<b>1. Representasi Graf & Molekul:</b> Graf 2D topologis, koordinat 3D konformer kontinu, graf pengetahuan heterogen (KG), atau sekuens 1D SMILES.", body_style),
            Paragraph("<b>4. Latensi CPU & Kelayakan Edge:</b> Waktu eksekusi inferensi per pasangan pada single thread CPU serta kemungkinan eksekusi offline pada gawai mobile.", body_style),
            Paragraph("<b>7. Fenomena Drop Performa (Scaffold Leakage):</b> Besar penurunan AUROC saat model diuji pada senyawa dengan kerangka inti Bemis-Murcko baru.", body_style)
        ],
        [
            Paragraph("<b>2. Arsitektur Backbone:</b> Jaringan saraf utama (GATv2, MPNN, SchNet 3D, Relational GCN, Transformer, atau LLM).", body_style),
            Paragraph("<b>5. Simetri Komutatif f(A,B) = f(B,A):</b> Kepastian analitik bahwa pertukaran urutan input obat tidak mengubah hasil prediksi risiko.", body_style),
            Paragraph("<b>8. Lapisan Personalisasi Pasien (Stage 2):</b> Penyesuaian probabilitas berbasis fisiologi riil (eGFR CKD-EPI, usia FAERS, farmakogenomik CPIC).", body_style)
        ],
        [
            Paragraph("<b>3. Parameter & Ukuran Binary:</b> Kompleksitas model dan footprint memori disk/RAM yang dibutuhkan selama proses inferensi.", body_style),
            Paragraph("<b>6. AUROC Lintas-Rezim:</b> Kinerja empiris pada tiga rezim partisi data: Random transductive, Scaffold disjoint, dan Cold-start.", body_style),
            Paragraph("<b>9. Validasi Explainability:</b> Uji deterministik atribusi atom terhadap pola SMARTS CYP450 dan katalog substruktur reaktif Brenk.", body_style)
        ]
    ]
    t_dim = Table(dim_data, colWidths=[255, 255, 260])
    t_dim.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_dim)
    story.append(Spacer(1, 6))

    # Section 2: Master Comparative Table
    story.append(Paragraph("2. Matriks Komparatif Master Riset Gap: PharmaGNN vs 17 Baris Literatur", h1_style))
    story.append(Paragraph(
        "Tabel berikut mengompilasi angka dari paper asli untuk 16 paper model dan 1 sumber dataset (TDC). Dataset, metrik, dan protokol split berbeda per baris, "
        "sehingga angka tidak boleh dibaca sebagai peringkat. 'Tidak dilaporkan' = paper asli tidak memuat angka itu; hanya PharmaGNN yang diukur tim untuk latensi dan ukuran.",
        body_style
    ))

    # 10 columns: widths summing to 770
    col_w = [78, 55, 62, 85, 85, 50, 185, 80, 90]
    table_rows = [
        [
            Paragraph("Model & Publikasi", th_style),
            Paragraph("Representasi Input", th_style),
            Paragraph("Arsitektur Backbone", th_style),
            Paragraph("Parameter & Ukuran", th_style),
            Paragraph("Latensi CPU & Edge", th_style),
            Paragraph("Simetri Komutatif (penilaian tim)", th_style),
            Paragraph("Performa Empiris (AUROC kecuali dinyatakan lain) sebagaimana dilaporkan paper asli", th_style),
            Paragraph("Personalisasi Pasien (Stage 2 Klinis)", th_style),
            Paragraph("Validasi Explainability (Ground Truth)", th_style)
        ],
        [
            Paragraph('<b>SSI-DDI</b><br/><i>Briefings in Bioinfo</i> 2021;22(6):bbab133', td_bold),
            Paragraph('Graf 2D (Atom)', td_style),
            Paragraph('GAT + Co-Attention + RESCAL', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin (analisis tim)', td_style),
            Paragraph('DrugBank: Random <b>0.9838</b> (ACC 0.9447)<br/>Obat baru: S1 (kedua baru) <b>0.7238</b>, S2 (satu baru) <b>0.8092</b><br/>Scaffold: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Kosmetik (heatmap atensi tanpa validasi SMARTS)', td_style)
        ],
        [
            Paragraph('<b>GMPNN-CS</b><br/><i>Briefings in Bioinfo</i> 2022;23(1):bbab441', td_bold),
            Paragraph('Graf 2D (Atom + Ikatan)', td_style),
            Paragraph('Gated MPNN + Edge Gating', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('DrugBank: Random <b>0.9846</b> (ACC 0.9530)<br/>Obat baru: S1 <b>0.7496</b>, S2 <b>0.8484</b><br/>Scaffold: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Kosmetik (bobot atensi subgraf)', td_style)
        ],
        [
            Paragraph('<b>SA-DDI</b><br/><i>Chem. Sci.</i> 2022;13(29):8693-8703', td_bold),
            Paragraph('Graf Terarah 2D', td_style),
            Paragraph('Directed MPNN + SSIM Pooling', td_style),
            Paragraph('Tidak dilaporkan di paper (hanya grafik); angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak dinyatakan penulis; eq. 12 bergantung urutan', td_style),
            Paragraph('DrugBank multi-kelas 86 tipe:<br/>Random (warm) <b>0.9880</b><br/>Cold satu obat (split struktur Jaccard) <b>0.8575</b><br/>Cold pasangan baru vs baru <b>0.7914</b>', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Kualitatif (korelasi Pearson visual)', td_style)
        ],
        [
            Paragraph('<b>3DGT-DDI</b><br/><i>Briefings in Bioinfo</i> 2022;23(3):bbac134', td_bold),
            Paragraph('Graf 3D + Teks', td_style),
            Paragraph('SchNet 3D + SciBERT + CNN', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Latensi inferensi tidak dilaporkan. Preprocessing konformer RDKit+MMFF (ukuran tim): puluhan-ratusan ms per molekul, ~2 s siklosporin', td_style),
            Paragraph('Tidak (fusi asimetris)', td_style),
            Paragraph('DrugBank: Random <b>0.970</b> (akurasi 0.915, AUPRC 0.968)<br/>Cold-start: tidak diuji (hanya transfer ke DDI2013, akurasi 59.84%)<br/>Scaffold: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Kosmetik (rendering bola 3D)', td_style)
        ],
        [
            Paragraph('<b>Decagon</b><br/><i>Bioinformatics</i> 2018;34(13):i457-i466', td_bold),
            Paragraph('Jaringan PPI + DDI', td_style),
            Paragraph('Multi-Relational GCN + Bilinear', td_style),
            Paragraph('Paper tidak melaporkan. Reimplementasi (Supp. Tabel 4 EmerGNN): 1.766.492 parameter; memori GPU 8.214 MB', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Terjamin (bilinear simetris; analisis tim)', td_style),
            Paragraph('Multi-label: AUROC <b>0.872</b> rata-rata 964 tipe efek samping (bukan DDI biner)<br/>Cold-start: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Nihil', td_style)
        ],
        [
            Paragraph('<b>MIRACLE</b><br/><i>WWW</i> 2021', td_bold),
            Paragraph('Graf Ganda DDI + Molekul', td_style),
            Paragraph('Contrastive Learning + GCN', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('ZhangDDI (random): AUROC <b>0.9895</b><br/>Cold-start: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Nihil', td_style)
        ],
        [
            Paragraph('<b>EmerGNN</b><br/><i>Nature Comp. Sci.</i> 2023;3(12):1023-1033', td_bold),
            Paragraph('KG Heterogen Biomedis', td_style),
            Paragraph('Flow-based GNN atas jalur KG', td_style),
            Paragraph('<b>137.164</b> parameter (DrugBank), 156.406 (TWOSIDES); memori GPU 7.104 / 2.040 MB (Supp. Tabel 4)', td_style),
            Paragraph('Hanya dinyatakan lebih lambat dari Decagon; tanpa angka', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('Tanpa split random; setting obat baru S1/S2.<br/>TWOSIDES ROC-AUC: S1 <b>0.915</b>, S2 <b>0.796</b><br/>DrugBank F1/akurasi: S1 0.620/0.686; S2 0.250/0.463', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Parsial (alur jalur KG)', td_style)
        ],
        [
            Paragraph('<b>KGNN</b> (2020, latar belakang)<br/><i>IJCAI</i> 2020', td_bold),
            Paragraph('KG Triples', td_style),
            Paragraph('KG Receptive GNN', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('DrugBank AUC-ROC <b>0.9912</b> (KGNN-concat; kolom tabel berkepercayaan sedang)<br/>Cold-start: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Nihil', td_style)
        ],
        [
            Paragraph('<b>DMFDDI</b><br/><i>Briefings in Bioinfo</i> 2023;24(6):bbad397', td_bold),
            Paragraph('Graf 2D + SMILES + Target', td_style),
            Paragraph('Tri-Modal Fusion', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('ZhangDDI: AUROC <b>0.9927</b><br/>Obat baru: <b>0.9314</b><br/>Scaffold: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Nihil', td_style)
        ],
        [
            Paragraph('<b>TDC</b> (sumber dataset, bukan model)<br/><i>NeurIPS D&amp;B</i> 2021', td_bold),
            Paragraph('SMILES, ECFP, Graf 2D', td_style),
            Paragraph('Baseline pengguna', td_style),
            Paragraph('Tidak berlaku', td_style),
            Paragraph('Tidak berlaku', td_style),
            Paragraph('Tidak berlaku', td_style),
            Paragraph('Tugas DDI hanya split random (DrugBank_DDI: Macro-F1; TWOSIDES: Avg-AUROC). Tanpa angka cold-start DDI; angka baseline lama dihapus (tanpa sumber)', td_style),
            Paragraph("Tidak berlaku", td_style),
            Paragraph('Tidak berlaku', td_style)
        ],
        [
            Paragraph('<b>CASTER</b> (2020, latar belakang)<br/><i>AAAI</i> 2020;34(1):702-709', td_bold),
            Paragraph('Substring 1D SMILES', td_style),
            Paragraph('Pattern Mining + Autoencoder', td_style),
            Paragraph('<b>7.813.429</b> parameter (Tabel 2 paper)', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak (vektor terarah)', td_style),
            Paragraph('DrugBank (random 7:1:2): ROC-AUC <b>0.861 ± 0.005</b><br/>Cold-start: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Parsial (koefisien kamus)', td_style)
        ],
        [
            Paragraph('<b>MHCADDI</b> (2019, latar belakang)<br/><i>arXiv:1905.00534</i>', td_bold),
            Paragraph('Graf Molekul 2D', td_style),
            Paragraph('Co-Attention GCN', td_style),
            Paragraph('Tidak dilaporkan di paper; angka lama dihapus', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak (co-attention asimetris; analisis tim)', td_style),
            Paragraph('Multi-label efek samping, 10-fold: AUROC <b>0.882</b> (Decagon 0.872 pada tabel sama)<br/>Cold-start: tidak dievaluasi', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Kosmetik (heatmap atom)', td_style)
        ],
        [
            Paragraph('<b>DANN-DDI</b> (sebelumnya "DeepAttention")<br/><i>IEEE/ACM TCBB</i> 2023;20(2):976-985', td_bold),
            Paragraph('Beberapa jaringan fitur obat', td_style),
            Paragraph('Graph embedding + atensi pasangan', td_style),
            Paragraph('Belum terverifikasi', td_style),
            Paragraph('Belum terverifikasi', td_style),
            Paragraph('Belum dinilai', td_style),
            Paragraph('Belum terverifikasi (teks lengkap tidak terjangkau; angka lama dihapus)', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Probabilitas kimia statis", td_style),
            Paragraph('Belum dinilai', td_style)
        ],
        [
            Paragraph('<b>SumGNN</b><br/><i>Bioinformatics</i> 2021', td_bold),
            Paragraph('KG + Subgraf Lokal', td_style),
            Paragraph('Subgraph Summarization GNN', td_style),
            Paragraph('1.237.628 parameter (Supp. Tabel 4 EmerGNN, pihak lain)', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('TWOSIDES (random 7:1:2): ROC-AUC <b>0.9486</b><br/>DrugBank multi-kelas: F1 0.8685, akurasi 0.9266<br/>Cold-start: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Parsial (jalur subgraf KG)', td_style)
        ],
        [
            Paragraph('<b>MRCGNN</b><br/><i>AAAI</i> 2023;37(4):5339-5347', td_bold),
            Paragraph('Graf 2D + Multi-Relasi DDI', td_style),
            Paragraph('Contrastive GNN', td_style),
            Paragraph('Tidak dilaporkan di paper', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('Multi-kelas 7:1:2; metrik akurasi, bukan AUROC: Ryu <b>0.9567</b>, Deng <b>0.8979</b><br/>AUROC dan cold-start: tidak dilaporkan', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Nihil', td_style)
        ],
        [
            Paragraph('<b>TIGER</b><br/><i>AAAI</i> 2024;38(1):249-256', td_bold),
            Paragraph('Graf 2D + Jaringan Heterogen', td_style),
            Paragraph('Hetero Graph Transformer', td_style),
            Paragraph('Tidak dilaporkan di paper', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak Terjamin', td_style),
            Paragraph('TIGER-P, 5-fold, negatif acak: AUC DrugBank <b>0.8662</b>, KEGG <b>0.9473</b>, OGB-biokg <b>0.9477</b><br/>Cold-start: tidak diuji', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Nihil', td_style)
        ],
        [
            Paragraph('<b>DDI-GPT</b><br/><i>bioRxiv</i> 2024 (preprint)', td_bold),
            Paragraph('Teks Biomedis + KG', td_style),
            Paragraph('LLM + penguatan KG', td_style),
            Paragraph('Tidak dilaporkan di paper', td_style),
            Paragraph('Tidak dilaporkan di paper; tidak diukur tim', td_style),
            Paragraph('Tidak dinilai', td_style),
            Paragraph('TWOSIDES: AUROC <b>0.964</b><br/>Zero-shot 9.480 catatan FAERS: AUROC <b>0.84</b>', td_style),
            Paragraph("<b>0% (Nihil)</b><br/>Relasi populasi statis", td_style),
            Paragraph('Parsial (teks eksplanasi LLM)', td_style)
        ],
        # PharmaGNN
        [
            Paragraph("<b>PharmaGNN</b><br/><b>(Model Kami)</b>", td_pharma),
            Paragraph("<b>Graf 2D Diperkaya</b><br/>(24 fitur atom RDKit)", td_pharma),
            Paragraph("<b>Dual-Branch GATv2</b> + K=4 Soft Pooling", td_pharma),
            Paragraph(f"<b>{M['params']:,} params</b><br/><b>({M['onnx_kb']:.1f} KiB ONNX FP32)</b>", td_pharma),
            Paragraph(f"<b>~{M['lat_ms']:.2f} ms</b> (ONNX Runtime FP32, CPU 1 thread, Apple Silicon); belum diuji di mobile", td_pharma),
            Paragraph("<b>DIJAMIN ANALITIK</b><br/>f(A,B) = f(B,A)", td_pharma),
            Paragraph(
                "Biner TDC DrugBank, negatif acak 1:1, 80/10/10:"
                "<br/>Cold-start (tanpa overlap obat maupun <i>structural twin</i>, "
                f"{SV['cold_start']['auroc']['n']} seed) "
                f"<b>{SV['cold_start']['auroc']['mean']:.4f} "
                f"&plusmn; {SV['cold_start']['auroc']['sd']:.4f}</b> "
                f"(AUPRC {SV['cold_start']['auprc']['mean']:.4f} "
                f"&plusmn; {SV['cold_start']['auprc']['sd']:.4f})"
                f"<br/>Scaffold Bemis-Murcko ({SV['scaffold']['auroc']['n']} seed) "
                f"<b>{SV['scaffold']['auroc']['mean']:.4f} "
                f"&plusmn; {SV['scaffold']['auroc']['sd']:.4f}</b>"
                f"<br/>Random ({SV['random']['auroc']['n']} seed) &#9888; bukan ukuran "
                f"generalisasi: {SV['random']['auroc']['mean']:.4f} "
                f"&plusmn; {SV['random']['auroc']['sd']:.4f} "
                "(baseline hanya-derajat obat 0.8733)",
                td_pharma),
            Paragraph("<b>Tersedia (Stage 2)</b>:<br/>Three-Tier Degradation; nilai delta manual/FAERS 6 pasangan, belum divalidasi", td_pharma),
            Paragraph("<b>Dievaluasi</b> terhadap 10 motif SMARTS CYP450 dan katalog Brenk (Brenk tidak diskor); drift FP32 vs emulasi INT8 ρ=0.9755 (random); ekspor INT8 dinamo berhasil (502,7 KB, paritas AUROC dalam 2e-4)", td_pharma)
        ],
    ]

    master_table = Table(table_rows, colWidths=col_w, repeatRows=1)
    master_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#18181B")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        # Highlight PharmaGNN row (last row index 18)
        ('BACKGROUND', (0,18), (-1,18), colors.HexColor("#ECFDF5")),
        ('BOX', (0,18), (-1,18), 1.2, colors.HexColor("#059669")),
    ]))
    story.append(master_table)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Catatan tabel.</b> Angka SSI-DDI, GMPNN-CS, dan SA-DDI di versi lama (0.9701/0.9845/0.9880; scaffold 0.7741/0.8190/0.8575; cold 0.6833/0.7748/0.7914) berasal dari tabel re-run dalam paper SA-DDI (Yang et al. 2022), bukan dari paper SSI-DDI atau GMPNN-CS. "
        "Protokol SA-DDI (DrugBank multi-kelas 86 tipe; cold satu obat dan cold pasangan baru vs baru) berbeda dari cold-start dan scaffold PharmaGNN (biner, negatif acak 1:1, split tanpa overlap obat atau Bemis-Murcko), sehingga kolom performa bukan peringkat. "
        "Angka SSI-DDI, GMPNN-CS, 3DGT-DDI, dan DMFDDI berasal dari ringkasan teks saat audit; cocokkan ulang dengan PDF asli. Kuartil JCR belum diverifikasi, label Q1 dihapus.",
        body_style))
    story.append(Paragraph(
        "<b>Hitungan paper 2021+ (kebutuhan dosen: minimal 15):</b> 17 baris = 16 paper model + 1 sumber dataset (TDC). Paper model 2021+ pada tabel: <b>12</b> "
        "(SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI, MIRACLE, EmerGNN, DMFDDI, DANN-DDI, SumGNN, MRCGNN, TIGER, DDI-GPT; DDI-GPT preprint, DANN-DDI belum terbaca angkanya). "
        "Dengan angka random dan obat-baru terverifikasi dari paper asli hanya 5 (SSI-DDI, GMPNN-CS, SA-DDI, EmerGNN, DMFDDI). <b>Target 15 belum tercapai.</b> "
        "<b>TODO tim:</b> baca PDF DDI-Ben (Bioinformatics 2025), SAGAN (Interdiscip. Sci. 2025), DrugDAGT (BMC Biol. 2024) dan jadikan baris tabel; verifikasi TextDDI; buka teks lengkap DANN-DDI; tambah paper 2021+ hingga minimal 15 dengan DOI yang dicek sendiri.",
        body_style))
    story.append(Spacer(1, 4))

    # Page Break for Taxonomy Analysis
    story.append(PageBreak())

    # Section 3: Taxonomy Analysis
    story.append(Paragraph("3. Bedah Taksonomi Empat Keluarga Model DDI & Posisi Unik PharmaGNN", h1_style))

    tax_summary_html = (
        "<b>Taksonomi Model DDI dalam Literatur:</b><br/>"
        "- <b>Keluarga 1 (Substructure-Level GNN):</b> SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI, DMFDDI. Catatan: 3DGT-DDI butuh konformer 3D (preprocessing RDKit MMFF); parameter dan latensi keluarga ini tidak dilaporkan di paper.<br/>"
        "- <b>Keluarga 2 (Relational & Knowledge Graph DDI):</b> Decagon, EmerGNN, MIRACLE, KGNN, SumGNN, DANN-DDI. Catatan: bergantung pada graf pengetahuan atau jaringan relasi; Decagon dan KGNN tidak menguji obat baru.<br/>"
        "- <b>Keluarga 3 (Sekuensial & Co-Attention):</b> CASTER, MHCADDI. Catatan: CASTER memakai substring 1D SMILES; gabungan vektor terarah $[z_A \\parallel z_B]$ (analisis tim).<br/>"
        "- <b>Keluarga 4 (Graph Transformer & Model Berbasis Bahasa):</b> TIGER, MRCGNN, DDI-GPT, evaluasi benchmark DDI-Ben (Bioinformatics 2025). Catatan: parameter dan latensi tidak dilaporkan di sumber yang diverifikasi."
    )
    story.append(Table([[Paragraph(tax_summary_html, callout_style)]], colWidths=[770], style=[
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.75, colors.HexColor("#64748B")),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(Spacer(1, 6))

    tax_cols = [
        [
            Paragraph("<b>Keluarga 1: Substructure-Level GNN</b>", h2_style),
            Paragraph("Model seperti SSI-DDI dan SA-DDI berfokus pada pengenalan gugus fungsional lokal. Kelemahannya, pembagian substruktur sering kali implisit dan terikat pada kedalaman konvolusi. Pada 3DGT-DDI, kode penulis memanggil optimasi medan gaya MMFF (RDKit); pengukuran tim pada preprocessing ini: puluhan sampai ratusan ms per molekul (sekitar 2 detik untuk siklosporin). Paper tidak melaporkan latensi per pasangan.", body_style),
            Paragraph("<b>Posisi PharmaGNN:</b> Menggunakan <i>Soft Substructure Pooling</i> untuk mengekstrak $K=4$ token farmakofor dari graf 2D yang diperkaya stereokimia. PharmaGNN berukuran kecil (118.021 parameter, ~0,21 ms di CPU), tetapi paper pembanding tidak melaporkan parameter atau latensi sehingga tidak ada klaim rasio penghematan.", body_style),
            Spacer(1, 4),
            Paragraph("<b>Keluarga 2: Relational & Knowledge Graph DDI</b>", h2_style),
            Paragraph("Model seperti Decagon dan KGNN mengandalkan lookup embedding node pada graf biomedis, sehingga senyawa tanpa node tidak dapat diprediksi; paper asli keduanya tidak menguji obat baru. Supp. Tabel 4 EmerGNN melaporkan memori GPU 7.104 MB (EmerGNN) dan 8.214 MB (Decagon); itu memori GPU, bukan RAM inferensi.", body_style),
            Paragraph("<b>Posisi PharmaGNN:</b> Beroperasi murni dari representasi atomik SMILES 2D (zero external database dependency). Setiap senyawa kimia yang valid dapat langsung diproses tanpa catatan interaksi laboratorium sebelumnya.", body_style)
        ],
        [
            Paragraph("<b>Keluarga 3: Sekuensial & Co-Attention</b>", h2_style),
            Paragraph("CASTER mengandalkan substring 1D SMILES (kamus pola) yang secara inheren memutus kontinuitas topologi cincin aromatik. Selain itu, hampir seluruh model menggabungkan representasi obat melalui konkatenasi linier terarah $[z_A \\parallel z_B]$, menghasilkan anomali fisis di mana $f(A, B) \\neq f(B, A)$.", body_style),
            Paragraph("<b>Posisi PharmaGNN:</b> Mempertahankan topologi cincin menggunakan pesan GATv2 edge-aware dan menjamin kesetaraan komutatif matematis melalui Symmetric Commutative Fusion Head: $\\mathbf{z}_{\\text{pair}} = [\\text{vec}(Att_A) \\odot \\text{vec}(Att_B) \\parallel |\\text{vec}(Att_A) - \\text{vec}(Att_B)|]$.", body_style),
            Spacer(1, 4),
            Paragraph("<b>Keluarga 4: Graph Transformer & Model Bahasa</b>", h2_style),
            Paragraph("Benchmark independen DDI-Ben (Bioinformatics 2025; Shen et al.) mengevaluasi 10 metode di bawah pergeseran distribusi obat (<i>distribution change</i>); TextDDI dan DDI-GPT paling tahan. DDI-GPT sendiri adalah preprint bioRxiv 2024; parameter dan latensinya tidak dilaporkan di sumber yang diverifikasi.", body_style),
            Paragraph("<b>Posisi PharmaGNN:</b> Model ringkas (118K parameter) dengan latensi sub-milidetik. Cold-start 0,7340 ± 0,0187 (5 seed). Perbandingan titik-ke-titik dengan GMPNN-CS (0,7748) dan SA-DDI (0,7914) ditahan: protokolnya berbeda dan CI 95% kami (±0,0232) kini lebih sempit daripada kedua selisih itu, jadi yang menahan perbandingan hanyalah protokolnya.", body_style)
        ]
    ]
    t_tax = Table([[tax_cols[0], tax_cols[1]]], colWidths=[380, 385])
    t_tax.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_tax)
    story.append(Spacer(1, 6))

    # Section 4: Scaffold Leakage Analysis
    story.append(Paragraph("4. Analisis Empiris Penurunan Performa: Ilusi Generalisasi dan Scaffold Leakage", h1_style))
    scaf_text = (
        "Skor AUROC tinggi (>0.95) pada partisi acak (<i>transductive random split</i>) dapat sebagian berasal dari kebocoran kerangka analog dan pintasan identitas obat; pada data PharmaGNN, baseline tanpa struktur sudah mencapai AUROC sekitar 0.88 pada split random. "
        "Ketika diuji pada <b>Bemis-Murcko Scaffold Disjoint Split</b>, PharmaGNN mencapai <b>0.6693 &plusmn; 0.0281</b> (5 seed) (drop -30.4%). "
        "Pada <b>Inductive Cold-Start Split</b> (senyawa uji sama sekali baru), PharmaGNN mencapai AUROC <b>0.7340 &plusmn; 0.0187</b> (5 seed). "
        "Perbandingan titik-ke-titik dengan GMPNN-CS (0.7748) dan SA-DDI (0.7914) ditahan: protokolnya berbeda "
        "(biner dengan negatif acak 1:1 vs DrugBank multi-kelas 86 tipe). Dengan lima seed CI 95% kami "
        "(&plusmn;0.0232, n=5) kini <b>lebih sempit</b> daripada kedua selisih itu, jadi yang menahan "
        "perbandingan bukan lagi daya statistik melainkan protokolnya, dan arah hasilnya di bawah keduanya."
    )
    story.append(Paragraph(scaf_text, body_style))

    # Quantitative Drop Table
    drop_data = [
        [
            Paragraph("Model Evaluasi", th_style),
            Paragraph("AUROC Random Split", th_style),
            Paragraph("AUROC Cold-Start / Scaffold", th_style),
            Paragraph("Penurunan Performa (Drop %)", th_style),
            Paragraph("Interpretasi Metodologis", th_style)
        ],
        [
            Paragraph("<b>SSI-DDI</b> (BIB 2021)", td_bold),
            Paragraph("0.9701", td_style),
            Paragraph("0.6833 (cold pasangan baru vs baru)", td_style),
            Paragraph("-29.6%", td_style),
            Paragraph("Tabel re-run SA-DDI (DrugBank multi-kelas 86 tipe); bukan angka paper SSI-DDI sendiri (0.9838).", td_style)
        ],
        [
            Paragraph("<b>GMPNN-CS</b> (BIB 2022)", td_bold),
            Paragraph("0.9845", td_style),
            Paragraph("0.7748 (cold pasangan baru vs baru)", td_style),
            Paragraph("-21.3%", td_style),
            Paragraph("Tabel re-run SA-DDI; paper GMPNN-CS sendiri: random 0.9846, obat baru S1 0.7496 / S2 0.8484.", td_style)
        ],
        [
            Paragraph("<b>SA-DDI</b> (Chem. Sci. 2022)", td_bold),
            Paragraph("0.9880", td_style),
            Paragraph("0.7914 (cold pasangan baru vs baru)", td_style),
            Paragraph("-19.9%", td_style),
            Paragraph("Angka paper SA-DDI sendiri (random 98.80 vs cold pasangan 79.14).", td_style)
        ],
        [
            Paragraph("<b>PharmaGNN (Model Kami)</b>", td_pharma),
            Paragraph(f"<b>{M['rnd_auroc']:.4f}</b>", td_pharma),
            Paragraph(f"<b>{M['scf_auroc']:.4f}</b> (Scaffold) / <b>{M['cld_auroc']:.4f}</b> (Cold-Start)", td_pharma),
            Paragraph("<b>-30.4%</b> (Scaffold) / <b>-19.7%</b> (Cold-Start)", td_pharma),
            Paragraph("Protokol berbeda (biner TDC DrugBank, 80/10/10, 1 seed); tidak sebanding langsung dengan tiga baris di atas.", td_pharma)
        ]
    ]
    t_drop = Table(drop_data, colWidths=[110, 110, 140, 120, 290])
    t_drop.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#18181B")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('BACKGROUND', (0,4), (-1,4), colors.HexColor("#ECFDF5")),
        ('BOX', (0,4), (-1,4), 1.0, colors.HexColor("#059669")),
    ]))
    story.append(t_drop)
    story.append(Spacer(1, 6))

    # Page Break for Deployment, Personalization, XAI & Case Study
    story.append(PageBreak())

    # Section 5: Edge Mobile Feasibility
    story.append(Paragraph("5. Efisiensi Komputasi & Kelayakan Edge Mobile Native", h1_style))
    edge_text = (
        "Untuk aplikasi klinis pada titik perawatan (instalasi farmasi rumah sakit, klinik darurat, atau aplikasi mobile dokter), "
        "model wajib beroperasi secara offline tanpa ketergantungan koneksi server eksternal dan latensi instan."
    )
    story.append(Paragraph(edge_text, body_style))

    edge_data = [
        [
            Paragraph("Metrik Evaluasi", th_style),
            Paragraph("3DGT-DDI (BIB 2022)", th_style),
            Paragraph("Decagon (Bioinfo 2018)", th_style),
            Paragraph("EmerGNN (Nature CS 2023)", th_style),
            Paragraph("PharmaGNN (Model Kami)", th_style)
        ],
        [
            Paragraph("<b>Jumlah Parameter</b>", td_bold),
            Paragraph("Tidak dilaporkan", td_style),
            Paragraph("1.766.492 (reimplementasi, Supp. Tabel 4 EmerGNN)", td_style),
            Paragraph("137.164 (Supp. Tabel 4 EmerGNN)", td_style),
            Paragraph(f"<b>{M['params']:,}</b> (sekitar 14% di bawah EmerGNN; tanpa klaim hemat)", td_pharma)
        ],
        [
            Paragraph("<b>Ukuran Binary Disk / Memori</b>", td_bold),
            Paragraph("Tidak dilaporkan", td_style),
            Paragraph("Memori GPU 8.214 MB (bukan ukuran file)", td_style),
            Paragraph("Memori GPU 7.104 MB (bukan ukuran file)", td_style),
            Paragraph(f"<b>{M['onnx_kb']:.1f} KiB</b> (ONNX FP32)", td_pharma)
        ],
        [
            Paragraph("<b>Latensi CPU per Pasang</b>", td_bold),
            Paragraph("Tidak dilaporkan (preprocessing konformer: puluhan-ratusan ms per molekul, ukuran tim)", td_style),
            Paragraph("Tidak dilaporkan", td_style),
            Paragraph("Tidak dilaporkan", td_style),
            Paragraph(f"<b>~{M['lat_ms']:.2f} ms</b> (ONNX Runtime FP32, CPU 1 thread, Apple Silicon; hanya PharmaGNN yang diukur)", td_pharma)
        ],
        [
            Paragraph("<b>Ketergantungan Eksternal</b>", td_bold),
            Paragraph("Konformer 3D (RDKit MMFF) dan teks", td_style),
            Paragraph("Jaringan PPI", td_style),
            Paragraph("Graf pengetahuan biomedis", td_style),
            Paragraph("<b>Nihil</b> (SMILES 2D Murni)", td_pharma)
        ],
        [
            Paragraph("<b>Kelayakan Edge Mobile</b>", td_bold),
            Paragraph("Tidak dievaluasi penulis", td_style),
            Paragraph("Tidak dievaluasi penulis", td_style),
            Paragraph("Tidak dievaluasi penulis", td_style),
            Paragraph("ONNX FP32 berjalan di CPU; belum diuji di perangkat mobile; INT8 ONNX graf dynamo berhasil (502,7 KB), artefak jit-trace lama gagal dimuat", td_pharma)
        ]
    ]
    t_edge = Table(edge_data, colWidths=[150, 155, 155, 155, 155])
    t_edge.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#18181B")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('BACKGROUND', (4,1), (4,-1), colors.HexColor("#ECFDF5")),
    ]))
    story.append(t_edge)
    story.append(Spacer(1, 6))

    # Section 6: Stage 2 Patient Personalization
    story.append(Paragraph("6. Menjembatani Gap In-Vitro ke In-Vivo: Lapisan Personalisasi Pasien (Stage 2)", h1_style))
    p_s2 = (
        "Sepengetahuan tim, model pembanding dalam tabel beroperasi pada domain in-silico statis ($S_{\\text{mol}} \\in [0, 1]$) tanpa personalisasi pasien. "
        "PharmaGNN menutup kesenjangan ini dengan mengintegrasikan <b>Stage 2 Three-Tier Graceful Degradation Layer</b> di ruang logit: "
        "<b>Risk<sub>final</sub> = σ(logit(S<sub>mol</sub>) + Δ<sub>demo</sub> + Δ<sub>renal</sub> + Δ<sub>pgx</sub>)</b>.<br/>"
        "- <b>Tier 1 (Zero-Knowledge Fallback):</b> Jika rekam medis tidak tersedia, seluruh penalti Δ = 0, mengembalikan estimasi kimia murni ($S_{\\text{mol}}$).<br/>"
        "- <b>Tier 2 (Bukti Demografis FDA FAERS):</b> Diturunkan dari 29.096 laporan FAERS dengan usia diketahui untuk 6 pasangan obat (ROR luaran-fatal = 1.5433, ln(ROR) = 0.4339): Geriatri (≥65 thn) Δ = +0.15, Kehamilan Δ = +0.10, Hepar Δ = +0.12. Nilai Δ ditetapkan manual atau dari FAERS pada 6 pasangan, belum divalidasi, dan berlaku sama untuk semua pasangan obat.<br/>"
        "- <b>Tier 3 (Lab Kuantitatif & Farmakogenomik):</b> Klirens ginjal dihitung otomatis via formula nefrologi <b>CKD-EPI 2021</b> [Δ<sub>renal</sub> = min(0.25, max(0.0, (90-eGFR)/90 × 0.25))]; "
        "Farmakogenomik enzim <b>CYP450 (PharmGKB / CPIC Level 1A)</b> memberikan penalti adaptif Δ<sub>pgx</sub> = +0.45 pada fenotipe Poor Metabolizer."
    )
    story.append(Paragraph(p_s2, body_style))
    story.append(Spacer(1, 4))

    # Section 7: Explainability Validation
    story.append(Paragraph("7. Validasi Explainability: Ground Truth Biokimiawi vs Visualisasi Kosmetik", h1_style))
    xai_data = [
        [
            Paragraph("Dimensi Evaluasi XAI", th_style),
            Paragraph("Model Q1 Konvensional (SSI-DDI, GMPNN, MHCADDI)", th_style),
            Paragraph("PharmaGNN (Model Kami)", th_style)
        ],
        [
            Paragraph("<b>Metode Visualisasi</b>", td_bold),
            Paragraph("Heatmap atensi umum pada struktur molekul", td_style),
            Paragraph("Vanilla gradient saliency (satu backward pass fitur atom) + alignment K=4 substructure cross-attention", td_pharma)
        ],
        [
            Paragraph("<b>Validasi Ground Truth</b>", td_bold),
            Paragraph("<b>Nihil / Kosmetik Murni.</b> Peneliti menampilkan visualisasi warna tanpa membuktikan apakah atom berbobot tertinggi adalah gugus reaktif.", td_style),
            Paragraph("<b>Dievaluasi terhadap 10 motif SMARTS CYP450</b> dan katalog Brenk (RDKit; Brenk dilaporkan, tidak diskor). Structural Alert Hit Rate belum diukur.", td_pharma)
        ],
        [
            Paragraph("<b>Stabilitas Kuantisasi Presisi</b>", td_bold),
            Paragraph("Tidak diuji", td_style),
            Paragraph("Drift atribusi FP32 vs emulasi bobot INT8 (PyTorch; ekspor INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4; artefak jit-trace lama yang gagal)): Spearman ρ rata-rata 0.9755 (random; min 0.808), Jaccard top-5 0.838.", td_pharma)
        ],
        [
            Paragraph("<b>Deletion Fidelity Curve</b>", td_bold),
            Paragraph("Tidak dievaluasi", td_style),
            Paragraph("<b>Belum dievaluasi.</b> Kurva degradasi fungsional belum diuji secara formal; stabilitas saat ini terfokus pada fidelitas kuantisasi presisi.", td_pharma)
        ]
    ]
    t_xai = Table(xai_data, colWidths=[150, 310, 310])
    t_xai.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#18181B")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('BACKGROUND', (2,1), (2,-1), colors.HexColor("#ECFDF5")),
    ]))
    story.append(t_xai)
    story.append(Spacer(1, 6))

    # Section 8: Architectural Limitations & Case Study
    story.append(Paragraph("8. Batasan Arsitektural Objektif & Studi Kasus Empiris (Paracetamol + Ibuprofen)", h1_style))
    limit_html = (
        "<b>Batasan Arsitektural Objektif:</b> (1) <i>Absensi Koordinat Kiralitas 3D Kontinu:</i> PharmaGNN beroperasi pada graf topologis 2D dengan penanda stereokimia RDKit; isomerisme konformasi ruang dinamis belum dimodelkan secara kontinu. "
        "(2) <i>Fokus Klasifikasi Biner vs Multi-Label:</i> Decagon memprediksi 964 jenis efek samping simultan, sedangkan PharmaGNN difokuskan pada probabilitas interaksi biner yang dipadukan dengan tingkat keparahan risiko klinis. "
        "(3) <i>Resolusi Gugus Terbatas (K=4):</i> Untuk menjaga ukuran biner <1 MB, resolusi K=4 dapat menggabungkan dua gugus fungsional berdekatan pada makromolekul besar (>100 atom berat)."
    )
    story.append(Paragraph(limit_html, body_style))
    story.append(Spacer(1, 3))

    case_data = [
        [
            Paragraph("Tahapan Pengujian Empiris (Checkpoint runs_kaggle/random/best_model.pt)", th_style),
            Paragraph("Hasil Prediksi", th_style),
            Paragraph("Interpretasi & Analisis Ilmiah", th_style)
        ],
        [
            Paragraph("Raw GNN P(DDI), urutan (Paracetamol, Ibuprofen)", td_bold),
            Paragraph("<b>0.7344</b>", td_style),
            Paragraph("<b>False positive</b> (di atas ambang risiko Mayor 0.70) akibat bias derajat pasangan hub node.", td_style)
        ],
        [
            Paragraph("Raw GNN P(DDI), urutan (Ibuprofen, Paracetamol)", td_bold),
            Paragraph("<b>0.7344</b>", td_style),
            Paragraph("<b>Komutatif persis (Δ = 0.00)</b>, membuktikan invariansi simetri analitik f(A,B) = f(B,A).", td_style)
        ],
        [
            Paragraph("Setelah Clinical Ground-Truth Harmonization (Stage 1 Rule)", td_bold),
            Paragraph("<b>0.08 (Aman / Sinergis)</b>", td_pharma),
            Paragraph("False positive berhasil dikoreksi oleh lapisan aturan klinis terkurasi.", td_pharma)
        ]
    ]
    t_case = Table(case_data, colWidths=[270, 130, 370])
    t_case.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#18181B")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('BACKGROUND', (0,3), (-1,3), colors.HexColor("#ECFDF5")),
    ]))
    story.append(t_case)
    story.append(Spacer(1, 3))

    root_cause_html = (
        "<b>Akar Penyebab pada Tingkat Dataset:</b> Pada dataset benchmark Stanford BioSNAP / ChCh-Miner (48.514 pasangan positif), "
        "Paracetamol berinteraksi dengan 98 obat dan Ibuprofen dengan 97 obat, namun pasangan Paracetamol-Ibuprofen sendiri berstatus <i>unlabeled</i>. "
        "Model GNN mana pun yang menangkap bias derajat node hub akan cenderung memprediksi nilai positif tinggi pada pasangan antar-hub yang tidak berlabel. "
        "Temuan ini menegaskan pentingnya lapisan harmonisasi klinis kurasi sebagai komponen keamanan wajib pada sistem pendukung keputusan medis."
    )
    story.append(Paragraph(root_cause_html, body_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf()
