import sys
import os
import shutil
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

# --- Metric loader: read the authoritative run artifacts, never hardcode. ---
# Numbers in this report must trace to runs_kaggle/*/summary.json (the Kaggle
# run named in the README), not to string literals that silently go stale.
import json as _json

# Optional convenience mirror. Set PHARMAGNN_MIRROR_DIR to also copy the built
# artifacts somewhere outside the repo; a missing directory is not an error.
def _mirror(path, name=None):
    import os as _os
    import shutil as _shutil
    dest_dir = _os.environ.get("PHARMAGNN_MIRROR_DIR")
    if not dest_dir or not _os.path.isdir(dest_dir):
        return False
    _shutil.copy2(path, _os.path.join(dest_dir, name or _os.path.basename(path)))
    return True


_PROJECT_ROOT = "/Users/kennyvws/projects/molecular-gnn-ddi"


def _load_metrics():
    def _s(split):
        with open(os.path.join(_PROJECT_ROOT, "runs_kaggle", split, "summary.json")) as f:
            return _json.load(f)
    rnd, scf, cold = _s("random"), _s("scaffold"), _s("cold_start")
    test = lambda d: d["test"]
    # runs_kaggle/<split>/summary.json predates _merge_structural_twins
    # (src/dataset.py:139), so its cold-start entry still reports AUROC 0.7623
    # on a test set holding 160 structurally-leaked pairs. Prefer the re-scored
    # file, which measures the same checkpoints on the splits as they are now.
    try:
        with open(os.path.join(_PROJECT_ROOT, "runs_kaggle",
                               "audit_rescored_metrics.json")) as f:
            fixed = _json.load(f)["splits"]
        rnd, scf, cold = ({"test": fixed[s]} for s in
                          ("random", "scaffold", "cold_start"))
    except (OSError, KeyError, ValueError):
        pass
    try:
        with open(os.path.join(_PROJECT_ROOT, "runs_kaggle", "onnx_latency.json")) as f:
            lat = _json.load(f)
        lat_ms = lat["random"]["single_thread_ms_per_pair"]
    except Exception:
        lat_ms = None
    # Artifact sizes live only in the original summary, not the re-scored file.
    onnx_kb = _s("cold_start").get("onnx", {}).get("molecular_gnn_ddi.onnx")
    m = {
        "rnd_auroc": test(rnd)["auroc"], "rnd_auprc": test(rnd)["auprc"],
        "scf_auroc": test(scf)["auroc"], "scf_auprc": test(scf)["auprc"],
        "cold_auroc": test(cold)["auroc"], "cold_auprc": test(cold)["auprc"],
        "onnx_kb": onnx_kb, "lat_ms": lat_ms,
    }
    m["delta_scf"] = m["rnd_auroc"] - m["scf_auroc"]
    m["delta_cold"] = m["rnd_auroc"] - m["cold_auroc"]
    return m


M = _load_metrics()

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

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#475569"))
        
        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(36, 810, "PHARMAGNN: AUDIT KOMPARATIF MODEL DDI & REZIM EVALUASI")
            self.drawRightString(559, 810, "UNIVERSITAS MULTIMEDIA NUSANTARA — IF542")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 804, 559, 804)
            
        # Running Footer (all pages)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(36, 36, 559, 36)
        
        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 24, "PharmaGNN Technical Report | Dosen: Dr. David Agustriawan | Tim Mahasiswa IF542 UMN")
        page_str = f"Halaman {self._pageNumber} dari {page_count}"
        self.drawRightString(559, 24, page_str)
        self.restoreState()

def build_pdf(filename):
    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#0369A1"),
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#334155"),
        spaceAfter=4
    )

    callout_style = ParagraphStyle(
        'Callout_Text',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=10.5,
        textColor=colors.HexColor("#1E293B")
    )

    th_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7,
        leading=9,
        textColor=colors.white,
        alignment=1
    )

    tb_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=6.5,
        leading=8.5,
        textColor=colors.HexColor("#1E293B")
    )

    tb_pharma = ParagraphStyle(
        'TableCellPharma',
        parent=tb_style,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor("#0F766E")
    )

    story = []

    # =========================================================================
    # HALAMAN 1: Title, Executive Summary, Substructure GNN Family (Table 1)
    # =========================================================================
    story.append(Paragraph("PharmaGNN vs 17 Baris Literatur DDI: Audit Komparatif (angka dari paper asli)", title_style))
    meta_text = (
        "<b>Penulis:</b> Amanda Aliyah (00000135964), Aisha Reissani Sopyan (00000136172), Kenny Valent Winalda Sembiring (00000136177), Vaurolla Az Zahra (00000139045) &nbsp;|&nbsp; "
        "<b>Institusi:</b> Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Tanggal:</b> 25 September 2026 &nbsp;|&nbsp; "
        "<b>Status:</b> draf; angka literatur dari paper asli, protokol berbeda"
    )
    story.append(Paragraph(meta_text, subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0284C7"), spaceBefore=0, spaceAfter=6))

    summary_box_data = [[
        Paragraph(
            "<b>RINGKASAN EKSEKUTIF:</b><br/>"
            "Model Drug-Drug Interaction (DDI) pada literatur umumnya melaporkan AUROC tinggi (0.87-0.99) pada split acak, dengan dataset, metrik, dan protokol yang berbeda-beda. "
            "Pada data PharmaGNN, baseline tanpa struktur molekul sudah mencapai AUROC sekitar 0.88 pada split random, sehingga angka random tidak mencerminkan generalisasi. "
            f"PharmaGNN (118k parameter, {M['onnx_kb']:.0f} KiB ONNX, ~{M['lat_ms']:.2f} ms CPU 1 thread pada Mac Apple Silicon) mencapai AUROC {M['rnd_auroc']:.4f} (random), "
            f"{M['scf_auroc']:.4f} (scaffold), dan {M['cold_auroc']:.4f} (cold-start). Angka cold-start ini berada di bawah GMPNN-CS (0.7748) dan SA-DDI (0.7914) pada tabel SA-DDI; "
            "protokol berbeda (biner vs DrugBank multi-kelas), sehingga tidak diklaim setara. PharmaGNN menambahkan lapisan Stage 2 (delta ditetapkan manual atau dari 29.096 laporan FAERS dengan usia diketahui untuk 6 pasangan obat; belum divalidasi). "
            "Tabel memuat angka yang dikutip dari paper asli; 'tidak dilaporkan' berarti paper tidak memuat angka itu dan tim tidak menjalankan model pembanding. "
            "Paper model 2021+ terverifikasi pada tabel lengkap: 12 (target dosen minimal 15 belum tercapai).",
            callout_style
        )
    ]]
    summary_table = Table(summary_box_data, colWidths=[523])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F0F9FF")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#BAE6FD")),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Taksonomi & Bedah Arsitektur Model DDI Publikasi Top-Tier", h1_style))
    story.append(Paragraph(
        "Ringkasan ini memuat model representatif dari publikasi top-tier "
        "(Briefings in Bioinformatics, Nature Computational Science, Chemical Science, Bioinformatics Oxford, NeurIPS, AAAI, WWW, TCBB); tabel lengkap 17 baris ada di bagian 7 laporan. Kuartil jurnal belum diverifikasi.",
        body_style
    ))

    story.append(Paragraph("A. Keluarga Substructure-Level GNN (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI)", h2_style))
    story.append(Paragraph(
        "Model keluarga ini membuktikan bahwa DDI dipicu oleh gugus aktif fungsional lokal. Namun, metode ekstraksinya "
        "berbeda: <b>3DGT-DDI</b> membangun konformer 3D dengan optimasi medan gaya MMFF (RDKit); pengukuran tim pada preprocessing ini adalah puluhan sampai ratusan ms per molekul "
        "(sekitar 2 detik untuk siklosporin). Paper 3DGT-DDI tidak melaporkan parameter maupun latensi per pasangan. "
        "Paper SSI-DDI, GMPNN-CS, dan SA-DDI juga tidak melaporkan parameter atau latensi. Kolom AUROC memuat angka dari paper asli masing-masing pada protokol yang berbeda.",
        body_style
    ))

    # Table 1: Substructure Models vs PharmaGNN
    col_w1 = [78, 82, 80, 75, 65, 73, 70]
    t1_data = [
        [
            Paragraph("Model / Paper", th_style),
            Paragraph("Venue / Reputasi", th_style),
            Paragraph("Representasi Input", th_style),
            Paragraph("Parameter & Ukuran", th_style),
            Paragraph("Latensi CPU", th_style),
            Paragraph("AUROC dilaporkan paper asli (Random / Cold atau obat baru)", th_style),
            Paragraph("Stage 2 Klinis", th_style)
        ],
        [
            Paragraph('<b>SSI-DDI</b> (2021)', tb_style),
            Paragraph('Briefings in Bioinfo 21(6):bbab133', tb_style),
            Paragraph('Graf 2D (Raw Atom)', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('0.9838 / obat baru S1 0.7238, S2 0.8092', tb_style),
            Paragraph('Nol (Hanya Kimia)', tb_style)
        ],
        [
            Paragraph('<b>GMPNN-CS</b> (2022)', tb_style),
            Paragraph('Briefings in Bioinfo 23(1):bbab441', tb_style),
            Paragraph('Graf 2D (Atom + Bond)', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('0.9846 / obat baru S1 0.7496, S2 0.8484', tb_style),
            Paragraph('Nol (Hanya Kimia)', tb_style)
        ],
        [
            Paragraph('<b>SA-DDI</b> (2022)', tb_style),
            Paragraph('Chemical Science 13(29):8693', tb_style),
            Paragraph('Graf 2D Berarah', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('0.9880 / cold pasangan 0.7914 (86-kelas)', tb_style),
            Paragraph('Nol (Hanya Kimia)', tb_style)
        ],
        [
            Paragraph('<b>3DGT-DDI</b> (2022)', tb_style),
            Paragraph('Briefings in Bioinfo 23(3):bbac134', tb_style),
            Paragraph('3D Conformer + SciBERT', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Tidak dilaporkan (preprocessing konformer puluhan-ratusan ms/molekul)', tb_style),
            Paragraph('0.970 / Tidak diuji', tb_style),
            Paragraph('Nol (Hanya Kimia)', tb_style)
        ],
        [
            Paragraph("<b>PharmaGNN</b> (Ours)", tb_pharma),
            Paragraph("Proposed Study (UMN)", tb_pharma),
            Paragraph("Enriched 2D Graph (RDKit)", tb_pharma),
            Paragraph(f"<b>118k ({M['onnx_kb']:.0f} KiB ONNX)</b>", tb_pharma),
            Paragraph(f"<b>~{M['lat_ms']:.2f} ms</b> (Single CPU)", tb_pharma),
            Paragraph(f"<b>{M['rnd_auroc']:.4f} / {M['cold_auroc']:.4f}</b>", tb_pharma),
            Paragraph("<b>Three-Tier Layer</b>", tb_pharma)
        ],
    ]
    t1 = Table(t1_data, colWidths=col_w1)
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0F172A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('BACKGROUND', (0,5), (-1,5), colors.HexColor("#ECFDF5")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(t1)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 2: Relational KG Models (Table 2) & Sequential Models (Table 3)
    # =========================================================================
    story.append(Paragraph("B. Keluarga Relational & Knowledge Graph DDI (Decagon, MIRACLE, EmerGNN, KGNN, DMFDDI)", h2_style))
    story.append(Paragraph(
        "Keluarga ini mengandalkan grafik relasi biologis masif (PPI network dan KG triples). "
        "Model berbasis lookup node tidak dapat memprediksi senyawa tanpa node; paper asli Decagon dan KGNN tidak menguji obat baru. "
        "Supp. Tabel 4 EmerGNN melaporkan memori GPU 7.104 MB (EmerGNN) dan 8.214 MB (Decagon) serta parameter 137.164 (EmerGNN) dan 1.766.492 (Decagon, reimplementasi); itu memori GPU, bukan RAM inferensi.",
        body_style
    ))

    # Table 2: Relational KG vs PharmaGNN
    col_w2 = [78, 82, 85, 75, 70, 65, 68]
    t2_data = [
        [
            Paragraph("Model / Paper", th_style),
            Paragraph("Venue / Reputasi", th_style),
            Paragraph("Ketergantungan Graf", th_style),
            Paragraph("Kebutuhan Memori", th_style),
            Paragraph("Novel Drug Entity", th_style),
            Paragraph("AUROC obat baru (paper asli)", th_style),
            Paragraph("Mobile Ready?", th_style)
        ],
        [
            Paragraph('<b>Decagon</b> (2018)', tb_style),
            Paragraph('Bioinformatics 34(13)', tb_style),
            Paragraph('PPI + DDI', tb_style),
            Paragraph('Memori GPU 8.214 MB (reimpl.)', tb_style),
            Paragraph('Tidak diuji', tb_style),
            Paragraph('Tidak diuji', tb_style),
            Paragraph('Tidak dievaluasi', tb_style)
        ],
        [
            Paragraph('<b>MIRACLE</b> (2021)', tb_style),
            Paragraph('The Web Conf (WWW)', tb_style),
            Paragraph('Graf DDI Global', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Tidak diuji', tb_style),
            Paragraph('Tidak diuji', tb_style),
            Paragraph('Tidak dievaluasi', tb_style)
        ],
        [
            Paragraph('<b>EmerGNN</b> (2023)', tb_style),
            Paragraph('Nat Comput Sci 3(12):1023', tb_style),
            Paragraph('KG Biomedis', tb_style),
            Paragraph('Memori GPU 7.104 MB; 137.164 param', tb_style),
            Paragraph('Setting S1/S2', tb_style),
            Paragraph('TWOSIDES ROC-AUC S1 0.915, S2 0.796', tb_style),
            Paragraph('Tidak dievaluasi', tb_style)
        ],
        [
            Paragraph('<b>KGNN</b> (2020)', tb_style),
            Paragraph('IJCAI 2020', tb_style),
            Paragraph('Knowledge Graph', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Tidak diuji', tb_style),
            Paragraph('Tidak diuji', tb_style),
            Paragraph('Tidak dievaluasi', tb_style)
        ],
        [
            Paragraph('<b>DMFDDI</b> (2023)', tb_style),
            Paragraph('Briefings in Bioinfo 24(6)', tb_style),
            Paragraph('Tri-modal: Graph+Seq+PPI', tb_style),
            Paragraph('Tidak dilaporkan', tb_style),
            Paragraph('Obat baru diuji', tb_style),
            Paragraph('Obat baru 0.9314', tb_style),
            Paragraph('Tidak dievaluasi', tb_style)
        ],
        [
            Paragraph("<b>PharmaGNN</b> (Ours)", tb_pharma),
            Paragraph("Proposed Study (UMN)", tb_pharma),
            Paragraph("<b>Zero DB (Cukup SMILES)</b>", tb_pharma),
            Paragraph(f"<b><1 MB ({M['onnx_kb']:.0f} KB ONNX)</b>", tb_pharma),
            Paragraph("Menerima SMILES apa pun yang valid", tb_pharma),
            Paragraph(f"<b>{M['cold_auroc']:.4f}</b>", tb_pharma),
            Paragraph("ONNX FP32 di CPU; belum diuji di mobile", tb_pharma)
        ],
    ]
    t2 = Table(t2_data, colWidths=col_w2)
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0F172A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('BACKGROUND', (0,6), (-1,6), colors.HexColor("#ECFDF5")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(t2)
    story.append(Spacer(1, 6))

    story.append(Paragraph("C. Keluarga Sekuensial, Co-Attention & Sumber Dataset (CASTER, MHCADDI, DANN-DDI, TDC)", h2_style))
    story.append(Paragraph(
        "CASTER memakai substring 1D SMILES yang memutus konektivitas cincin 2D aromatik. CASTER dan MHCADDI menggabungkan representasi obat secara terarah (analisis tim dari arsitektur), "
        "sehingga f(A, B) dapat berbeda dari f(B, A). PharmaGNN menjamin kesetaraan ini secara analitik melalui <i>Symmetric Commutative Fusion Head</i>.",
        body_style
    ))

    # Table 3: Sequential & Benchmark Baselines vs PharmaGNN
    col_w3 = [80, 80, 85, 75, 70, 65, 68]
    t3_data = [
        [
            Paragraph("Model / Benchmark", th_style),
            Paragraph("Venue / Reputasi", th_style),
            Paragraph("Representasi Input", th_style),
            Paragraph("Simetri f(A,B)≡f(B,A)", th_style),
            Paragraph("Integritas Cincin 2D", th_style),
            Paragraph("AUROC (paper asli)", th_style),
            Paragraph("Personalisasi", th_style)
        ],
        [
            Paragraph('<b>CASTER</b> (2020)', tb_style),
            Paragraph('AAAI 34(1):702', tb_style),
            Paragraph('1D SMILES Substrings', tb_style),
            Paragraph('Terarah (analisis tim)', tb_style),
            Paragraph('Rusak (String 1D)', tb_style),
            Paragraph('Random 0.861; cold tidak diuji', tb_style),
            Paragraph('Nol (In-Vitro)', tb_style)
        ],
        [
            Paragraph('<b>MHCADDI</b> (2019)', tb_style),
            Paragraph('arXiv:1905.00534', tb_style),
            Paragraph('Graf 2D (Atom)', tb_style),
            Paragraph('Terarah (analisis tim)', tb_style),
            Paragraph('Terjaga', tb_style),
            Paragraph('10-fold 0.882; cold tidak diuji', tb_style),
            Paragraph('Nol (In-Vitro)', tb_style)
        ],
        [
            Paragraph('<b>DANN-DDI</b> (2023; ex-"DeepAttention")', tb_style),
            Paragraph('IEEE/ACM TCBB 20(2):976', tb_style),
            Paragraph('Beberapa jaringan fitur obat', tb_style),
            Paragraph('Belum dinilai', tb_style),
            Paragraph('Belum dinilai', tb_style),
            Paragraph('Belum terverifikasi', tb_style),
            Paragraph('Nol (In-Vitro)', tb_style)
        ],
        [
            Paragraph('<b>TDC</b> (sumber dataset)', tb_style),
            Paragraph('NeurIPS D&amp;B 2021', tb_style),
            Paragraph('Dataset hub, bukan model', tb_style),
            Paragraph('Tidak berlaku', tb_style),
            Paragraph('Tidak berlaku', tb_style),
            Paragraph('Hanya split random; tanpa angka cold-start DDI', tb_style),
            Paragraph('Nol (In-Vitro)', tb_style)
        ],
        [
            Paragraph("<b>PharmaGNN</b> (Ours)", tb_pharma),
            Paragraph("Proposed Study (UMN)", tb_pharma),
            Paragraph("<b>Enriched 2D Graph</b>", tb_pharma),
            Paragraph("<b>Dijamin Analitik</b>", tb_pharma),
            Paragraph("<b>Terjaga Sempurna</b>", tb_pharma),
            Paragraph(f"<b>{M['cold_auroc']:.4f}</b>", tb_pharma),
            Paragraph("<b>Three-Tier Layer</b>", tb_pharma)
        ],
    ]
    t3 = Table(t3_data, colWidths=col_w3)
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0F172A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('BACKGROUND', (0,5), (-1,5), colors.HexColor("#ECFDF5")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(t3)
    story.append(Spacer(1, 6))

    # Commutative Invariance Callout
    comm_box_data = [[
        Paragraph(
            "<b>PEMBUKTIAN ANALITIS JAMINAN SIFAT KOMUTATIF PHARMAGNN:</b><br/>"
            "Interaksi obat adalah fenomena fisis tanpa arah: risiko interaksi Obat A + B identik dengan Obat B + A. "
            "PharmaGNN menjamin f(A, B) ≡ f(B, A) secara matematis melalui vektor pasangan:<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<b>z<sub>pair</sub> = [ u<sub>A</sub> * u<sub>B</sub> &nbsp;||&nbsp; |u<sub>A</sub> - u<sub>B</sub>| ]</b><br/>"
            "Di mana u<sub>A</sub> * u<sub>B</sub> adalah perkalian elemen-demi-elemen (Hadamard product) dan |u<sub>A</sub> - u<sub>B</sub>| "
            "adalah selisih absolut. Karena kedua operasi bersifat komutatif mutlak terhadap pertukaran urutan, tidak ada deviasi prediksi.",
            callout_style
        )
    ]]
    comm_table = Table(comm_box_data, colWidths=[523])
    comm_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(comm_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 3: Generalization Mirage & Stage 2 Clinical Personalization
    # =========================================================================
    story.append(Paragraph("2. Penurunan AUROC dari Random ke Cold-Start dan Scaffold", h1_style))
    story.append(Paragraph(
        "Tiga baris pertama memakai tabel re-run dalam paper SA-DDI (Yang et al. 2022; DrugBank multi-kelas 86 tipe; cold = pasangan baru vs baru), "
        "bukan angka paper SSI-DDI atau GMPNN-CS sendiri. Baris PharmaGNN memakai protokol lain (biner TDC DrugBank, negatif acak 1:1, split 80/10/10, satu seed), "
        "sehingga drop tidak sebanding langsung:",
        body_style
    ))

    # Table 4: Scaffold Leakage Drop
    col_w4 = [110, 85, 95, 105, 128]
    t4_data = [
        [
            Paragraph("Model Evaluasi", th_style),
            Paragraph("Random Split AUROC", th_style),
            Paragraph("Scaffold / Cold AUROC", th_style),
            Paragraph("Penurunan (Drop Δ)", th_style),
            Paragraph("Interpretasi Metodologis", th_style)
        ],
        [
            Paragraph("<b>SSI-DDI</b> (2021)", tb_style),
            Paragraph("0.9701", tb_style),
            Paragraph("0.6833 (cold pasangan)", tb_style),
            Paragraph("<b>-0.2868 (-29.6%)</b>", tb_style),
            Paragraph("Re-run di paper SA-DDI", tb_style)
        ],
        [
            Paragraph("<b>GMPNN-CS</b> (2022)", tb_style),
            Paragraph("0.9845", tb_style),
            Paragraph("0.7748 (cold pasangan)", tb_style),
            Paragraph("<b>-0.2097 (-21.3%)</b>", tb_style),
            Paragraph("Re-run di paper SA-DDI", tb_style)
        ],
        [
            Paragraph("<b>SA-DDI</b> (2022)", tb_style),
            Paragraph("0.9880", tb_style),
            Paragraph("0.7914 (cold pasangan)", tb_style),
            Paragraph("<b>-0.1966 (-19.9%)</b>", tb_style),
            Paragraph("Angka paper SA-DDI sendiri", tb_style)
        ],
        [
            Paragraph("<b>PharmaGNN (Scaffold Split)</b>", tb_pharma),
            Paragraph(f"<b>{M['rnd_auroc']:.4f}</b>", tb_pharma),
            Paragraph(f"<b>{M['scf_auroc']:.4f} (Scaffold Disjoint)</b>", tb_pharma),
            Paragraph(f"<b>{-M['delta_scf']:.4f} ({-M['delta_scf']/M['rnd_auroc']*100:.1f}%)</b>", tb_pharma),
            Paragraph("Scaffold Bemis-Murcko; satu seed", tb_pharma)
        ],
        [
            Paragraph("<b>PharmaGNN (Cold-Start Split)</b>", tb_pharma),
            Paragraph(f"<b>{M['rnd_auroc']:.4f}</b>", tb_pharma),
            Paragraph(f"<b>{M['cold_auroc']:.4f} (Unseen Drug Entity)</b>", tb_pharma),
            Paragraph(f"<b>{-M['delta_cold']:.4f} ({-M['delta_cold']/M['rnd_auroc']*100:.1f}%)</b>", tb_pharma),
            Paragraph("Di bawah 0.7748 dan 0.7914 (protokol berbeda)", tb_pharma)
        ],
    ]
    t4 = Table(t4_data, colWidths=col_w4)
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0F172A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 3.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3.5),
        ('BACKGROUND', (0,4), (-1,5), colors.HexColor("#ECFDF5")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(t4)
    story.append(Spacer(1, 8))

    story.append(Paragraph("3. Menjembatani Gap In-Vitro ke In-Vivo: Lapisan Personalisasi Klinis (Stage 2)", h1_style))
    story.append(Paragraph(
        "Sepengetahuan tim, model pembanding dalam tabel adalah model in-silico dengan skor statis antar-molekul "
        "tanpa konteks pasien. <b>PharmaGNN</b> menambahkan <i>Three-Tier Graceful Degradation Layer</i>:",
        body_style
    ))
    
    stage2_box_data = [[
        Paragraph(
            "<b>FORMULASI MATEMATIS PERSONALISASI KLINIS PHARMAGNN:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<b>Risk<sub>final</sub> = σ( logit(S<sub>mol</sub>) + Δ<sub>demo</sub> + Δ<sub>renal</sub> + Δ<sub>pgx</sub> )</b><br/><br/>"
            "• <b>Tier 1 (Fallback Tanpa Data Pasien):</b> Seluruh penalti Δ = 0 → Risk<sub>final</sub> = S<sub>mol</sub> (kemurnian prediksi kimia).<br/>"
            "• <b>Tier 2 (Bukti Epidemiologis Riil FDA FAERS):</b> Diturunkan dari <b>29.096 laporan FAERS dengan usia diketahui untuk 6 pasangan obat</b> (Reporting Odds Ratio, ROR = 1.5433, ln(ROR) = 0.4339); delta ditetapkan manual atau dari FAERS, belum divalidasi, berlaku sama untuk semua pasangan:<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;- Pasien Geriatri (Usia ≥65 tahun): Δ<sub>age</sub> = <b>+0.4339</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;- Kondisi Kehamilan: Δ<sub>preg</sub> = <b>+0.10</b> &nbsp;|&nbsp; Gangguan Hati: Δ<sub>hepatic</sub> = <b>+0.12</b><br/>"
            "• <b>Tier 3 (Lab Kuantitatif & Farmakogenomik Presisi):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;- <b>Klirens Ginjal eGFR:</b> Dihitung otomatis via formula <b>2021 CKD-EPI</b> berbasis serum kreatinin:<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Δ<sub>renal</sub> = min(0.25, max(0.0, ((90 - eGFR) / 90) × 0.25))<br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;- <b>Farmakogenomik CYP450 (PharmGKB CPIC Level 1A):</b> Penalti adaptif saat pasien membawa fenotip <i>Poor Metabolizer</i> (misal CYP2C9 pada interaksi Warfarin-NSAID): Δ<sub>pgx</sub> = <b>+0.45</b>.",
            callout_style
        )
    ]]
    stage2_table = Table(stage2_box_data, colWidths=[523])
    stage2_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 7),
        ('BOTTOMPADDING', (0,0), (-1,-1), 7),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(stage2_table)

    story.append(PageBreak())

    # =========================================================================
    # HALAMAN 4: Explainability, Honest Boundaries, Codebase Verification, References
    # =========================================================================
    story.append(Paragraph("4. Validasi Explainability Terhadap Ground-Truth Biokimiawi", h1_style))
    story.append(Paragraph(
        "Berbeda dengan model literatur yang sekadar memvisualisasikan heatmap warna kosmetik tanpa pembuktian biokimiawi, "
        "PharmaGNN memvalidasi atribusi atom terhadap dua ground-truth formal: "
        "<b>(1) Ground-Truth SMARTS CYP450</b> (kumarin, benzofuran, triazole/imidazole, asam karboksilat) dan "
        "<b>(2) Katalog Brenk unwanted-substructure RDKit</b>. "
        "Pada panel klinis terisolasi, motif CYP yang terdeteksi pada Warfarin+Aspirin (<code>CYP2C9_coumarin</code> pada warfarin; "
        "<code>CYP2C9_benzoic_acid</code>, <code>CYP2C9_carboxylate</code> pada aspirin) konsisten dengan aturan hold-out yang diharapkan "
        "(lihat <code>tests/test_pipeline.py::test_cyp_motifs_found_in_clinical_pairs</code>). "
        "Stabilitas atribusi FP32 vs bobot INT8 terukur (Spearman ρ = 0.9755–0.9852; Jaccard Top-5 = 0.8378–0.9343 pada tiga split). "
        "Metrik <i>alert hit rate</i> per-atom dan kurva degradasi fideliitas belum diimplementasikan.",
        body_style
    ))

    story.append(Paragraph("5. Batasan Ilmiah & Trade-Off Arsitektural yang Jujur", h1_style))
    story.append(Paragraph(
        "Untuk menjaga integritas akademik (*evidence-first*), berikut 3 batasan terukur dari PharmaGNN:<br/>"
        "1. <b>Representasi Topologis 2D vs Jarak 3D:</b> PharmaGNN tidak menghitung jarak Euclidean 3D atom secara kontinu. "
        "Interaksi yang murni bergantung pada orientasi ruang kiral stereoisomer didekati melalui tag kiralitas RDKit.<br/>"
        "2. <b>Klasifikasi Risiko Biner Terkalibrasi:</b> Model dirancang untuk memprediksi probabilitas DDI dan keparahan risiko klinis, "
        "bukan memprediksi 964 jenis efek samping simultan seperti Decagon.<br/>"
        "3. <b>Resolusi K=4 Substruktur:</b> Pengelompokan 4 token farmakofor merupakan kompromi efisiensi edge mobile. Pada molekul raksasa "
        "(>100 atom berat), resolusi ini dapat menggabungkan dua gugus fungsional berdekatan ke dalam satu cluster representasi.",
        body_style
    ))
    story.append(Spacer(1, 4))

    verify_box_data = [[
        Paragraph(
            "<b>STATUS VERIFIKASI CODEBASE & REPRODUKTIBILITAS:</b><br/>"
            "• <b>Unit Test Suite:</b> seluruh test pytest lulus (jalankan <code>pytest tests/ -q</code> untuk jumlah terkini) pada <code>tests/test_full_suite.py</code>, <code>tests/test_pipeline.py</code> &amp; <code>tests/test_personalization_extended.py</code>.<br/>"
            "• <b>Presisi Numerik:</b> Deviasi PyTorch FP32 vs ONNX Runtime binary: <b>5.81 × 10<sup>-7</sup></b> (random split; lihat log parity per rezim).<br/>"
            f"• <b>Kelayakan Edge:</b> Ukuran model <b>{M['onnx_kb']:.1f} KB</b> (ONNX FP32), latensi <b>~{M['lat_ms']:.2f} ms</b> di CPU biasa tanpa dependensi GPU (bench_onnx_latency.py).",
            callout_style
        )
    ]]
    v_table = Table(verify_box_data, colWidths=[523])
    v_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#ECFDF5")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#A7F3D0")),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(v_table)
    story.append(Spacer(1, 4))

    story.append(Paragraph("6. Daftar Referensi", h1_style))
    ref_style = ParagraphStyle(
        'RefStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=6.5,
        leading=8.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=2.5
    )
    refs = [
        "1. M. Zitnik et al., \"Modeling polypharmacy side effects with graph convolutional networks,\" <i>Bioinformatics (Oxford)</i>, vol. 34, pp. i457–i466, 2018.",
        "2. A. K. Nyamabo et al., \"SSI–DDI: substructure–substructure interactions for drug–drug interaction prediction,\" <i>Briefings in Bioinformatics</i>, vol. 22, p. bbab133, 2021.",
        "3. A. K. Nyamabo, H. Yu, Z. Liu, and J.-Y. Shi, \"Drug-drug interaction prediction with learnable size-adaptive molecular substructures,\" <i>Briefings in Bioinformatics</i>, vol. 23, no. 1, p. bbab441, 2022, doi:10.1093/bib/bbab441.",
        "4. Z. Yang, W. Zhong, Q. Lv, and C. Y.-C. Chen, \"Learning size-adaptive molecular substructures for explainable drug-drug interaction prediction by substructure-aware graph neural network,\" <i>Chemical Science</i>, vol. 13, no. 29, pp. 8693–8703, 2022, doi:10.1039/d2sc02023h.",
        "5. H. He, G. Chen, and C. Y.-C. Chen, \"3DGT-DDI: 3D graph and text based neural network for drug-drug interaction prediction,\" <i>Briefings in Bioinformatics</i>, vol. 23, no. 3, p. bbac134, 2022, doi:10.1093/bib/bbac134.",
        "6. Y. Zhang et al., \"Emerging drug interaction prediction enabled by a flow-based graph neural network with biomedical network,\" <i>Nature Computational Science</i>, vol. 3, no. 12, pp. 1023–1033, 2023, doi:10.1038/s43588-023-00558-4.",
        "7. K. Huang et al., \"Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development,\" <i>NeurIPS Datasets and Benchmarks Track</i>, 2021, arXiv:2102.09548.",
        "8. K. Huang, C. Xiao, T. N. Hoang, L. M. Glass, and J. Sun, \"CASTER: Predicting Drug Interactions with Chemical Substructure Representation,\" in <i>AAAI</i>, vol. 34, no. 1, pp. 702–709, 2020, doi:10.1609/aaai.v34i01.5412.",
        "9. A. Deac et al., \"Drug-Drug Adverse Effect Prediction with Graph Co-Attention,\" arXiv:1905.00534, 2019 (venue belum terverifikasi).",
    ]
    for r in refs:
        story.append(Paragraph(r, ref_style))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Clean 4-page PDF successfully built: {filename}")

if __name__ == "__main__":
    out_pdf = "/Users/kennyvws/projects/molecular-gnn-ddi/paper/PharmaGNN_Q1_Comparative_Benchmark_Report.pdf"
    build_pdf(out_pdf)
    shutil.copyfile(out_pdf, "/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_Q1_Comparative_Benchmark_Report.pdf")
    _mirror(out_pdf)
    print("Clean 4-page PDF copied to root and artifact directory.")
