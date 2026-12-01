import os
import sys
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

PROJECT_ROOT = "/Users/kennyvws/projects/molecular-gnn-ddi"
PDF_PATH = os.path.join(PROJECT_ROOT, "presentation", "PharmaGNN_Progress_Presentation_Slides.pdf")

# Custom Canvas for Header & Footer on Landscape A4
class LandscapeSlideCanvas(canvas.Canvas):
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
            self.draw_slide_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_slide_decorations(self, num_pages):
        w, h = landscape(A4)
        
        # Don't draw running header on cover slide (page 1)
        if self._pageNumber > 1:
            # Header bar
            self.setFillColor(colors.HexColor("#0F172A"))
            self.rect(0, h - 36, w, 36, fill=1, stroke=0)
            
            # Header accent line
            self.setFillColor(colors.HexColor("#0284C7"))
            self.rect(0, h - 38, w, 2, fill=1, stroke=0)
            
            # Header text
            self.setFont("Helvetica-Bold", 10)
            self.setFillColor(colors.white)
            self.drawString(36, h - 23, "PharmaGNN — IF542 Deep Learning Progress Presentation")
            
            self.setFont("Helvetica", 9)
            self.setFillColor(colors.HexColor("#94A3B8"))
            self.drawRightString(w - 36, h - 23, "Universitas Multimedia Nusantara")

        # Running Footer (all pages)
        self.setFillColor(colors.HexColor("#0F172A"))
        self.rect(0, 0, w, 26, fill=1, stroke=0)
        self.setFillColor(colors.HexColor("#334155"))
        self.rect(0, 26, w, 1, fill=1, stroke=0)
        
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#94A3B8"))
        self.drawString(36, 9, "Amanda Aliyah, Aisha Reissani Sopyan, Kenny Valent Winalda Sembiring, Vaurolla Az Zahra | Pembimbing: Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.")
        
        page_str = f"Slide {self._pageNumber} of {num_pages}"
        self.drawRightString(w - 36, 9, page_str)

def build_pdf():
    os.makedirs(os.path.dirname(PDF_PATH), exist_ok=True)
    doc = SimpleDocTemplate(
        PDF_PATH,
        pagesize=landscape(A4),
        leftMargin=36,
        rightMargin=36,
        topMargin=46,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Base Colors
    c_primary = colors.HexColor("#0F172A")
    c_blue = colors.HexColor("#0284C7")
    c_emerald = colors.HexColor("#059669")
    c_dark = colors.HexColor("#1E293B")
    c_muted = colors.HexColor("#64748B")
    c_light = colors.HexColor("#F8FAFC")
    c_danger = colors.HexColor("#DC2626")

    # Typography Styles
    title_style = ParagraphStyle(
        "CoverTitle",
        fontName="Helvetica-Bold",
        fontSize=28,
        leading=34,
        textColor=c_primary,
        alignment=1, # Center
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        fontName="Helvetica",
        fontSize=13,
        leading=18,
        textColor=c_muted,
        alignment=1,
        spaceAfter=25
    )

    slide_heading = ParagraphStyle(
        "SlideHeading",
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=22,
        textColor=c_primary,
        spaceAfter=2
    )

    slide_subheading = ParagraphStyle(
        "SlideSubheading",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=c_blue,
        spaceAfter=12
    )

    body_style = ParagraphStyle(
        "SlideBody",
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=c_dark
    )

    bullet_style = ParagraphStyle(
        "SlideBullet",
        fontName="Helvetica",
        fontSize=9,
        leading=13.5,
        textColor=c_dark,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=5
    )

    quote_style = ParagraphStyle(
        "SlideQuote",
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12.5,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=4,
        spaceAfter=4
    )

    card_header_style = ParagraphStyle(
        "CardHeader",
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.white
    )

    story = []

    # =========================================================================
    # SLIDE 1: COVER
    # =========================================================================
    story.append(Spacer(1, 35))
    tag_p = Paragraph(
        "<font color='#0284C7'><b>UNIVERSITAS MULTIMEDIA NUSANTARA — IF542 DEEP LEARNING (3 SKS)</b></font>",
        ParagraphStyle("CoverTag", alignment=1, fontSize=11, fontName="Helvetica-Bold", spaceAfter=15)
    )
    story.append(tag_p)
    story.append(Paragraph("PharmaGNN", title_style))
    story.append(Paragraph(
        "Substructure Cross-Attention Graph Neural Network untuk Prediksi Interaksi Obat (DDI):<br/>"
        "Evaluasi Split Random, Scaffold, dan Cold-Start, XAI Motif SMARTS CYP450, dan Personalisasi Pasien Dua Tahap (Prototipe)",
        subtitle_style
    ))
    story.append(Spacer(1, 10))

    meta_table_data = [
        [
            Paragraph("<b>Tim Peneliti (4 Anggota):</b><br/>Amanda Aliyah (00000135964)<br/>Aisha Reissani Sopyan (00000136172)<br/>Kenny Valent Winalda Sembiring (00000136177)<br/>Vaurolla Az Zahra (00000139045)", body_style),
            Paragraph("<b>Dosen Pembimbing / Koordinator:</b><br/>Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.<br/><font color='#64748B'>Ahli Komputasi Biomedis</font>", body_style),
            Paragraph("<b>Verifikasi Sistem & Status:</b><br/><font color='#059669'><b>728/515 Unit Tests Lolos</b></font><br/><font color='#64748B'>815 KB ONNX FP32 | 0.21 ms (CPU 1 thread, arm64)</font>", body_style),
        ]
    ]
    t_meta = Table(meta_table_data, colWidths=[240, 240, 240])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), c_light),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E1")),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('PADDING', (0,0), (-1,-1), 10),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(t_meta)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 2: MASALAH FUNDAMENTAL LITERATUR Q1
    # =========================================================================
    story.append(Paragraph("1. Masalah Fundamental pada Literatur DDI Top-Tier (Q1)", slide_heading))
    story.append(Paragraph("Telaah Model Terkemuka & Temuan pada Split yang Lebih Ketat", slide_subheading))

    s1_col1 = [
        Paragraph("<b>⚠️ The Generalization Mirage (Scaffold Leakage)</b>", ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=c_danger)),
        Spacer(1, 6),
        Paragraph("• <b>Angka Tinggi:</b> SSI-DDI, GMPNN-CS, dan SA-DDI melaporkan AUROC sekitar <b>0.98</b> pada split transduktif (DrugBank multi-kelas).", bullet_style),
        Paragraph("• <b>Dugaan Penyebab:</b> Evaluasi standar memakai <i>random split</i> yang membocorkan kerangka analog kimia (<i>Bemis-Murcko scaffold</i>) antara data latih dan uji.", bullet_style),
        Paragraph("• <b>Fakta Empiris:</b> Saat diuji pada senyawa baru (<i>inductive cold-start</i>), performa turun tajam (SSI-DDI 0.9838 vs 0.7238 pada uji obat baru S1, angka makalah asli; protokol berbeda dari kami). Pada data kami AUROC random 0.9493 sebagian berasal dari shortcut identitas obat (baseline hanya-derajat obat tanpa fitur atom 0.8733).", bullet_style),
        Paragraph("• <b>Dugaan:</b> model menghafal analogi cincin atau identitas obat; penyebab pastinya belum kami buktikan secara kausal.", bullet_style)
    ]

    s1_col2 = [
        Paragraph("<b>🔬 The Translational Disconnect (In-Vitro ke In-Vivo)</b>", ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=c_blue)),
        Spacer(1, 6),
        Paragraph("• <b>Model Buta Fisiologi:</b> model literatur yang kami telaah beroperasi sebagai sebagai fungsi in-silico statis <i>S<sub>mol</sub> &isin; [0, 1]</i>.", bullet_style),
        Paragraph("• <b>Abaikan Kondisi Klinis:</b> Tidak memperhitungkan fungsi ginjal pasien (eGFR), enzim CYP450, usia geriatri, atau kardiotoksisitas QTc.", bullet_style),
        Paragraph("• <b>Jurang Risiko:</b> Prediksi interaksi yang 'aman' di tabung reaksi virtual dapat berakibat fatal bagi pasien geriatri dengan klirens ginjal rendah.", bullet_style),
        Paragraph("• <b>Solusi PharmaGNN:</b> Merancang sistem <b>Dua Tahap (Two-Stage)</b> yang memisahkan graf kimia murni dari lapisan klinis dengan delta heuristik atau dari FAERS (belum divalidasi).", bullet_style)
    ]

    t_s1 = Table([[s1_col1, s1_col2]], colWidths=[370, 370])
    t_s1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#FEF2F2")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0F9FF")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#FECACA")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BAE6FD")),
        ('PADDING', (0,0), (-1,-1), 12),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_s1)

    story.append(Spacer(1, 14))
    script_box1 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 1):</b>", ParagraphStyle("N1", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Dari telaah literatur Q1, kami menduga bahwa klaim akurasi tinggi pada split transduktif sebagian ditopang oleh kebocoran kerangka analog kimia dan identitas obat. Selain itu, model-model tersebut hanya memprediksi interaksi molekul di tabung reaksi virtual secara statis tanpa memperhitungkan fisiologi pasien nyata.\"", quote_style)
    ]
    t_sc1 = Table([[script_box1]], colWidths=[745])
    t_sc1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc1)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 3: ARSITEKTUR TEKNIS PHARMAGNN
    # =========================================================================
    story.append(Paragraph("2. Arsitektur Teknis PharmaGNN (Two-Stage Architecture)", slide_heading))
    story.append(Paragraph("Dual-Branch GATv2, Soft Substructure Pooling (K=4), & Jaminan Simetri Komutatif", slide_subheading))

    s2_col1 = [
        Paragraph("<b>Stage 1: Pure Chemical Graph Neural Network</b>", ParagraphStyle("S2H1", fontName="Helvetica-Bold", fontSize=10.5, textColor=c_primary)),
        Spacer(1, 4),
        Paragraph("• <b>Enriched 2D Graph:</b> 24 fitur per atom (unsur, hibridisasi, derajat, formal charge, aromatisitas, jumlah H) via RDKit; tanpa fitur ikatan.", bullet_style),
        Paragraph("• <b>Dual-Branch GATv2 Backbone:</b> Parameter-shared 3-layer GATv2 (dimensi 64) menangkap topologi lokal molekul.", bullet_style),
        Paragraph("• <b>Soft Substructure Pooling (K=4):</b> Mengelompokkan atom menjadi 4 token farmakofor fungsional melalui learned assignment matrix.", bullet_style),
        Paragraph("• <b>Bi-Directional Cross-Attention:</b> Menghitung interaksi antar-gugus aktif obat A dan B.", bullet_style),
        Paragraph("• <b>Jaminan Simetri Komutatif Analitik:</b><br/>"
                  "&nbsp;&nbsp;<b>z</b><sub>pair</sub> = [ <b>u</b><sub>A</sub> &odot; <b>u</b><sub>B</sub> &nbsp;&parallel;&nbsp; |<b>u</b><sub>A</sub> - <b>u</b><sub>B</sub>| ]<br/>"
                  "&nbsp;&nbsp;Terbukti analitik: <i>f(A, B) &equiv; f(B, A)</i>.", bullet_style)
    ]

    s2_col2 = [
        Paragraph("<b>Stage 2: Three-Tier Graceful Degradation Clinical Layer</b>", ParagraphStyle("S2H2", fontName="Helvetica-Bold", fontSize=10.5, textColor=c_emerald)),
        Spacer(1, 4),
        Paragraph("• <b>Prinsip Logit Shift:</b><br/>"
                  "&nbsp;&nbsp;Risk<sub>final</sub> = &sigma;( logit(S<sub>mol</sub>) + &Delta;<sub>demo</sub> + &Delta;<sub>renal</sub> + &Delta;<sub>pgx</sub> + &Delta;<sub>cardiac</sub> + &Delta;<sub>herbal</sub> )", bullet_style),
        Paragraph("• <b>Tier 1 (Zero Data):</b> Graceful degradation murni mengandalkan <i>S<sub>mol</sub></i> kimiawi jika pasien tidak memiliki data klinis.", bullet_style),
        Paragraph("• <b>Tier 2 (Demografi):</b> Delta usia (&ge;65) dari ln(ROR) FDA FAERS pada 6 pasangan obat (belum divalidasi).", bullet_style),
        Paragraph("• <b>Tier 3 (Lab & Farmakogenomik):</b> Klirens ginjal kuantitatif CKD-EPI 2021 (&Delta; &le; 0.25), alel CPIC Level 1A (&Delta; = +0.45), CredibleMeds QTc (&Delta; = +0.35), dan jamu lokal KNApSAcK (&Delta; &le; 0.40).", bullet_style)
    ]

    t_s2 = Table([[s2_col1, s2_col2]], colWidths=[370, 370])
    t_s2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#F8FAFC")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0FDF4")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#CBD5E1")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BBF7D0")),
        ('PADDING', (0,0), (-1,-1), 10),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_s2)

    story.append(Spacer(1, 12))
    script_box2 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 2):</b>", ParagraphStyle("N2", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Kami merancang PharmaGNN dengan pemisahan tegas dua tahap. Stage 1 mengekstrak interaksi gugus aktif menggunakan GATv2 dan cross-attention, di mana simetri fisis interaksi dijamin secara analitik melalui perkalian Hadamard dan selisih absolut. Stage 2 mengimplementasikan graceful degradation tiga tingkat sehingga sistem tetap adaptif di segala fasilitas kesehatan.\"", quote_style)
    ]
    t_sc2 = Table([[script_box2]], colWidths=[745])
    t_sc2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc2)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 4: EVALUASI EMPIRIS & BENCHMARK HEAD-TO-HEAD
    # =========================================================================
    story.append(Paragraph("3. Hasil Evaluasi Empiris & Benchmark Head-to-Head", slide_heading))
    story.append(Paragraph("Hasil Pelatihan Riil pada TDC DrugBank (382.804 Pasangan Obat) dan Konteks Angka Model Lain", slide_subheading))

    # Metrics table
    bench_data = [
        [Paragraph("<b>Model</b>", body_style), Paragraph("<b>Venue / Tahun</b>", body_style), Paragraph("<b>Random / Transduktif AUROC</b>", body_style), Paragraph("<b>Obat Baru AUROC</b>", body_style), Paragraph("<b>Parameter</b>", body_style)],
        [Paragraph("SSI-DDI", body_style), Paragraph("Brief Bioinform '21", body_style), Paragraph("0.9838", body_style), Paragraph("0.7238 (S1, makalah asli)", body_style), Paragraph("Tidak dilaporkan", body_style)],
        [Paragraph("GMPNN-CS", body_style), Paragraph("Brief Bioinform '22", body_style), Paragraph("0.9846", body_style), Paragraph("0.7496 (S1, makalah asli)", body_style), Paragraph("Tidak dilaporkan", body_style)],
        [Paragraph("SA-DDI", body_style), Paragraph("Chemical Science '22", body_style), Paragraph("0.9880", body_style), Paragraph("0.7914 (new-new, tabel SA-DDI)", body_style), Paragraph("Tidak dilaporkan", body_style)],
        [Paragraph("<b>PharmaGNN (Ours)</b>", body_style), Paragraph("<b>IF542 / UMN</b>", body_style), Paragraph("<b>0.9493</b>", body_style), Paragraph("<b>0.7340 ± 0.0187 cold-start (scaffold 0.6693 ± 0.0281)</b>", body_style), Paragraph("<b>118.021</b>", body_style)]
    ]
    t_bench = Table(bench_data, colWidths=[150, 160, 120, 195, 110])
    t_bench.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0F172A")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.white, colors.HexColor("#F8FAFC")]),
        ('BACKGROUND', (0,-1), (-1,-1), colors.HexColor("#E0F2FE")),
        ('PADDING', (0,0), (-1,-1), 6),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))

    story.append(t_bench)
    story.append(Spacer(1, 10))

    s3_findings = [
        Paragraph("<b>Temuan Ilmiah Utama:</b>", ParagraphStyle("F1", fontName="Helvetica-Bold", fontSize=9.5, textColor=c_primary)),
        Paragraph("• <b>Scaffold Disjoint:</b> AUROC scaffold PharmaGNN <b>0.6693 &plusmn; 0.0281</b> (5 seed). AUROC random 0.9493 terinflasi shortcut identitas obat; angka yang sah adalah cold-start dan scaffold. Lima seed per split entitas (42/43/44, patience 10).", bullet_style),
        Paragraph("• <b>Inductive Cold-Start:</b> Pada obat yang sepenuhnya baru, PharmaGNN mencapai AUROC <b>0.7340 ± 0.0187</b> dan AUPRC <b>0.7247 ± 0.0235</b>. Angka model lain berasal dari makalah masing-masing dengan protokol berbeda (multi-kelas), jadi tidak sebanding langsung dan kami tidak mengklaim kesetaraan.", bullet_style)
    ]
    t_s3f = Table([[s3_findings]], colWidths=[745])
    t_s3f.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F0FDF4")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#BBF7D0")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_s3f)

    story.append(Spacer(1, 10))
    script_box3 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 3):</b>", ParagraphStyle("N3", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Pada evaluasi skala penuh, model mencapai AUROC 0.9493 pada random split, tetapi angka ini terinflasi shortcut identitas obat. Pada scaffold disjoint split performa turun ke 0.6693 ± 0.0281, dan pada cold-start 0.7340 ± 0.0187. Angka model lain di tabel memakai protokol berbeda, jadi kami tidak mengklaim setara. Lima seed (42-46) pada patience 10: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281 (simpangan 0.0065 pada patience 4 adalah artefak early stopping).\"", quote_style)
    ]
    t_sc3 = Table([[script_box3]], colWidths=[745])
    t_sc3.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc3)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 5: PROFIL DEPLOYMENT EDGE MOBILE NATIVE
    # =========================================================================
    story.append(Paragraph("4. Profil Deployment Edge Mobile Native", slide_heading))
    story.append(Paragraph("Biner Ringan, Bebas GPU, dan Eksekusi Instan untuk Point-of-Care Medis", slide_subheading))

    edge_col1 = [
        Paragraph("<b>Efisiensi Parameter & Biner</b>", ParagraphStyle("EH1", fontName="Helvetica-Bold", fontSize=11, textColor=c_blue)),
        Spacer(1, 4),
        Paragraph("• <b>Total Parameter:</b> <b>118.021 parameter</b> (sebagai konteks, EmerGNN melaporkan 137.164 parameter dan Decagon 1,77 juta).", bullet_style),
        Paragraph("• <b>Format Binary:</b> ONNX FP32 Opset 18 dengan ukuran biner hanya <b>815.4 KB</b> (&lt;1 MB).", bullet_style),
        Paragraph("• <b>Tanpa Graf Biomedis:</b> Input hanya dua SMILES; tidak memerlukan graf pengetahuan di memori.", bullet_style),
    ]

    edge_col2 = [
        Paragraph("<b>Kecepatan & Presisi Numerik</b>", ParagraphStyle("EH2", fontName="Helvetica-Bold", fontSize=11, textColor=c_emerald)),
        Spacer(1, 4),
        Paragraph("• <b>Latensi Inferensi:</b> <b>0.21 milidetik</b> per pasangan obat (ONNX Runtime FP32, CPU 1 thread, Apple Silicon arm64; ~4.871 pasangan per detik).", bullet_style),
        Paragraph("• <b>Integritas Numerik:</b> Selisih maksimum probabilitas PyTorch vs ONNX Runtime hanya <b>5.81 &times; 10<sup>-7</sup></b>.", bullet_style),
        Paragraph("• <b>Batasan:</b> Ekspor INT8 graf dynamo berhasil di ketiga run (502,7 KB, paritas AUROC dalam 2e-4); yang gagal hanya artefak jit-trace lama. Belum diuji di perangkat mobile.", bullet_style),
    ]

    t_edge = Table([[edge_col1, edge_col2]], colWidths=[370, 370])
    t_edge.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#F0F9FF")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0FDF4")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#BAE6FD")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BBF7D0")),
        ('PADDING', (0,0), (-1,-1), 12),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_edge)

    story.append(Spacer(1, 16))
    script_box4 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 4):</b>", ParagraphStyle("N4", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Untuk implementasi klinis nyata, model harus dapat berjalan lokal di perangkat mobile dokter atau instalasi farmasi rumah sakit tanpa jaringan internet. Dengan hanya 118 ribu parameter dan ukuran biner 815 KB, latensi ONNX di CPU satu thread pada Mac Apple Silicon (arm64) adalah 0.21 milidetik per pasangan obat. Ekspor INT8 graf dynamo berhasil pada ketiga split, berukuran 502,7 kilobita dengan paritas AUROC dalam dua per sepuluh ribu; klaim lama bahwa INT8 gagal berasal dari anggaran ukuran yang keliru. Belum diuji di perangkat mobile.\"", quote_style)
    ]
    t_sc4 = Table([[script_box4]], colWidths=[745])
    t_sc4.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc4)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 6: VALIDASI GROUND-TRUTH EXPLAINABILITY
    # =========================================================================
    story.append(Paragraph("5. Validasi Ground-Truth Explainability (XAI)", slide_heading))
    story.append(Paragraph("Motif SMARTS CYP450 sebagai Ground Truth Terbatas", slide_subheading))

    xai_col1 = [
        Paragraph("<b>Ground Truth Biokimia (Terbatas)</b>", ParagraphStyle("XH1", fontName="Helvetica-Bold", fontSize=11, textColor=c_primary)),
        Spacer(1, 4),
        Paragraph("• <b>Tujuan:</b> menguji apakah atom yang disorot saliensi sejalan dengan motif biokimia, bukan hanya heatmap warna.", bullet_style),
        Paragraph("• <b>10 Pola SMARTS CYP450</b> (src/explain.py) dan katalog Brenk RDKit (dilaporkan, tidak diskor).", bullet_style),
        Paragraph("• <b>Status:</b> hit rate saliensi terhadap motif <b>belum diukur</b>. Motif terdeteksi pada panel: coumarin (Warfarin); benzoat dan karboksilat (Aspirin).", bullet_style),
    ]

    xai_col2 = [
        Paragraph("<b>Konsistensi Atribusi & Fidelitas</b>", ParagraphStyle("XH2", fontName="Helvetica-Bold", fontSize=11, textColor=c_emerald)),
        Spacer(1, 4),
        Paragraph("• <b>Uji Fidelitas Penghapusan Atom:</b> belum diukur; belum ada bukti kuantitatif bahwa atensi sejalan dengan mekanisme.", bullet_style),
        Paragraph("• <b>Drift Atribusi:</b> Spearman rata-rata FP32 vs emulasi bobot INT8 di PyTorch <b>&rho; = 0.975</b> (random). Ekspor INT8 ONNX dengan graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4), tetapi yang dilayani API tetap FP32.", bullet_style),
        Paragraph("• <b>Batasan:</b> S<sub>mol</sub> Warfarin+Aspirin 0.8851 berasal dari model split random.", bullet_style),
    ]

    t_xai = Table([[xai_col1, xai_col2]], colWidths=[370, 370])
    t_xai.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#F8FAFC")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0FDF4")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#CBD5E1")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BBF7D0")),
        ('PADDING', (0,0), (-1,-1), 12),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_xai)

    story.append(Spacer(1, 16))
    script_box5 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 5):</b>", ParagraphStyle("N5", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Kami tidak berhenti pada visualisasi warna-warni molekul. Kami memakai 10 pola SMARTS CYP450 sebagai ground truth terbatas. Hit rate saliensi terhadap motif dan uji fidelitas penghapusan atom belum kami ukur, jadi kami belum mengklaim atensi sejalan dengan mekanisme farmakologi.\"", quote_style)
    ]
    t_sc5 = Table([[script_box5]], colWidths=[745])
    t_sc5.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc5)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 7: PERLUASAN LAPISAN PERSONALISASI PASIEN
    # =========================================================================
    story.append(Paragraph("6. Perluasan Lapisan Personalisasi Pasien (Stage 2)", slide_heading))
    story.append(Paragraph("FDA FAERS (6 Pasangan Obat), CKD-EPI 2021, CPIC Level 1A, CredibleMeds QTc, & Jamu Lokal", slide_subheading))

    p2_col1 = [
        Paragraph("<b>Sumber Data & Delta Klinis</b>", ParagraphStyle("P2H1", fontName="Helvetica-Bold", fontSize=11, textColor=c_primary)),
        Spacer(1, 4),
        Paragraph("• <b>FDA FAERS Demografi:</b> 29.096 laporan berusia diketahui pada 6 pasangan obat, 4.238 fatal (3.133 dari 19.228 usia &ge;65; 1.105 dari 9.868 usia 0-64); ROR = 1.5433, &Delta;<sub>age_65</sub> = +0.4339 (belum divalidasi).", bullet_style),
        Paragraph("• <b>Klirens Ginjal CKD-EPI 2021:</b> Formula kuantitatif berbasis serum kreatinin (&Delta;<sub>renal</sub> &le; 0.25).", bullet_style),
        Paragraph("• <b>Farmakogenomik CPIC:</b> CYP450 (120+ alel), transporter statin <i>SLCO1B1</i> (*5 myopathy), dan varian risiko Asia Tenggara <i>HLA-B*15:02</i> (Carbamazepine SJS alert).", bullet_style),
        Paragraph("• <b>Kardiotoksisitas CredibleMeds:</b> Risiko perpanjangan QTc dan aritmia TdP (&Delta;<sub>cardiac</sub> = +0.35 untuk EKG baseline &ge; 470 ms).", bullet_style),
        Paragraph("• <b>Interaksi Jamu Lokal (KNApSAcK):</b> Interaksi jamu Indonesia (Kunyit, Sambiloto, Jahe) dan suplemen terhadap CYP3A4/P-gp (&Delta;<sub>herbal</sub> &le; 0.40).", bullet_style),
        Paragraph("• <b>Keterbatasan:</b> delta heuristik atau dari FAERS, belum divalidasi hasil klinis; penalti berlaku independen dari pasangan obat.", bullet_style)
    ]

    p2_col2 = [
        Paragraph("<b>Verifikasi Codebase & Software Quality</b>", ParagraphStyle("P2H2", fontName="Helvetica-Bold", fontSize=11, textColor=c_emerald)),
        Spacer(1, 4),
        Paragraph("• <b>Status Test Suite:</b> <font color='#059669'><b>728 / 515 Unit Tests Passed</b></font> (pytest tests/).", bullet_style),
        Paragraph("• <b>Uji Degradasi Graceful:</b> Terbukti kembali ke prediksi kimia murni saat data rekam medis pasien kosong tanpa menghasilkan error.", bullet_style),
        Paragraph("• <b>Uji Monotonik Ginjal:</b> Pemburukan fungsi ginjal terbukti secara monoton menaikkan probabilitas risiko akhir.", bullet_style),
        Paragraph("• <b>REST API Contract:</b> Endpoint <code>/predict</code> FastAPI (prototipe); tabel aturan manual KNOWN_RULES menimpa keluaran model untuk pasangan tertentu.", bullet_style)
    ]

    t_p2 = Table([[p2_col1, p2_col2]], colWidths=[370, 370])
    t_p2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#F8FAFC")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0FDF4")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#CBD5E1")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BBF7D0")),
        ('PADDING', (0,0), (-1,-1), 10),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_p2)

    story.append(Spacer(1, 12))
    script_box6 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 6):</b>", ParagraphStyle("N6", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Pada Stage 2, kami memperluas knob risiko pasien sebagai prototipe: delta usia geriatri dari 29 ribu laporan FDA FAERS (6 pasangan obat), klirens ginjal CKD-EPI, farmakogenomik CPIC termasuk alel etnis Asia HLA-B*15:02, kardiotoksisitas CredibleMeds, serta interaksi jamu lokal seperti kunyit dan sambiloto. Delta bersifat heuristik atau dari FAERS dan belum divalidasi hasil klinis; modul diuji dengan 728 unit test yang lulus.\"", quote_style)
    ]
    t_sc6 = Table([[script_box6]], colWidths=[745])
    t_sc6.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc6)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 8: RENCANA KERJA BERIKUTNYA
    # =========================================================================
    story.append(Paragraph("7. Rencana Kerja Berikutnya (Next Steps & Milestones)", slide_heading))
    story.append(Paragraph("Validasi Longitudinal Rekam Medis ICU MIMIC-IV, Publikasi Q1, & Microservice Polifarmasi", slide_subheading))

    next_col1 = [
        Paragraph("<b>1. Validasi ICU Pasien Riil (MIMIC-IV v3.1)</b>", ParagraphStyle("NH1", fontName="Helvetica-Bold", fontSize=10.5, textColor=c_blue)),
        Spacer(1, 4),
        Paragraph("• <b>Ujian Etik CITI Program:</b> Mengambil sertifikasi <i>Data or Specimens Only Research</i> untuk membuka akses PhysioNet (&gt;70.000 pasien ICU).", bullet_style),
        Paragraph("• <b>Validasi Fluktuasi Lab Serial:</b> Memvalidasi kurva pergeseran kreatinin dan enzim hati saat pasien ICU menerima kombinasi obat nefrotoksik/hepatotoksik.", bullet_style),
    ]

    next_col2 = [
        Paragraph("<b>2. Finalisasi Naskah Publikasi Ilmiah</b>", ParagraphStyle("NH2", fontName="Helvetica-Bold", fontSize=10.5, textColor=c_emerald)),
        Spacer(1, 4),
        Paragraph("• <b>Draf Manuskrip Paper:</b> Melengkapi <code>paper/draft_manuscript.md</code> dengan visualisasi t-SNE kluster farmakofor.", bullet_style),
        Paragraph("• <b>Target Submisi:</b> Menyiapkan submisi ke jurnal internasional bereputasi (Q1) / konferensi computational biology.", bullet_style),
    ]

    next_col3 = [
        Paragraph("<b>3. Ekstensi Polifarmasi & Mobile</b>", ParagraphStyle("NH3", fontName="Helvetica-Bold", fontSize=10.5, textColor=c_primary)),
        Spacer(1, 4),
        Paragraph("• <b>Higher-Order DDI (HODDI):</b> Demo web saat ini memeriksa 3 hingga 5 obat secara berpasangan (pairwise), bukan HODDI; ekstensi HODDI masih rencana.", bullet_style),
        Paragraph("• <b>Integrasi Microservice:</b> Menghubungkan biner ONNX ke UI aplikasi mobile dokter untuk pengujian klinis langsung.", bullet_style),
    ]

    t_next = Table([[next_col1, next_col2, next_col3]], colWidths=[245, 245, 245])
    t_next.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#F0F9FF")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0FDF4")),
        ('BACKGROUND', (2,0), (2,0), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#BAE6FD")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BBF7D0")),
        ('BOX', (2,0), (2,0), 1, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 10),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_next)

    story.append(Spacer(1, 14))
    script_box7 = [
        Paragraph("<b>Naskah Bicara ke Dr. David Agustriawan (Slide 7):</b>", ParagraphStyle("N7", fontName="Helvetica-Bold", fontSize=9, textColor=c_primary)),
        Paragraph("\"Untuk langkah selanjutnya, ada tiga prioritas utama: pertama, menyelesaikan pelatihan dan ujian CITI Program agar dapat membuka rekam medis ICU MIMIC-IV untuk validasi kurva lab serial pasien riil; kedua, menyelesaikan naskah publikasi ilmiah yang drafnya sudah kami susun; dan ketiga, menguji integrasi REST API ONNX ke antarmuka aplikasi mobile dokter.\"", quote_style)
    ]
    t_sc7 = Table([[script_box7]], colWidths=[745])
    t_sc7.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_sc7)
    story.append(PageBreak())

    # =========================================================================
    # SLIDE 9: DEFENSE CHEAT SHEET (ANTISIPASI TANYA JAWAB)
    # =========================================================================
    story.append(Paragraph("8. Antisipasi Tanya Jawab Dosen (Pertahanan Riset)", slide_heading))
    story.append(Paragraph("Tanya Jawab Kritis Berbasis Bukti yang Kemungkinan Diajukan Dr. David Agustriawan, Ph.D.", slide_subheading))

    q1_cell = [
        Paragraph("<b>Q1: Drop Scaffold Split</b>", ParagraphStyle("QH1", fontName="Helvetica-Bold", fontSize=10, textColor=c_danger)),
        Paragraph("<i>\"Kenapa AUROC scaffold disjoint turun ke 0.6693 ± 0.0281 padahal random split 0.9493?\"</i>", quote_style),
        Spacer(1, 3),
        Paragraph("<b>Jawaban:</b> Skor random terinflasi shortcut identitas obat (baseline hanya-derajat obat tanpa fitur atom 0.8733). Angka jujur: cold-start <b>0.7340 ± 0.0187</b>, scaffold 0.6693 ± 0.0281. Protokol berbeda dari model lain, jadi kami tidak mengklaim setara. Lima seed per split entitas (42/43/44, patience 10).", bullet_style)
    ]

    q2_cell = [
        Paragraph("<b>Q2: Dasar Angka Penalti Pasien</b>", ParagraphStyle("QH2", fontName="Helvetica-Bold", fontSize=10, textColor=c_blue)),
        Paragraph("<i>\"Apakah penalti Stage 2 pasien itu cuma tebak-tebakan angka?\"</i>", quote_style),
        Spacer(1, 3),
        Paragraph("<b>Jawaban:</b> Sebagian. Delta usia (&Delta; = +0.4339) = ln(ROR) dari 29.096 laporan FAERS berusia diketahui pada 6 pasangan obat. Ginjal memakai CKD-EPI 2021 dan alel merujuk CPIC, tetapi besaran penalti heuristik, belum divalidasi, dan independen dari pasangan obat.", bullet_style)
    ]

    q3_cell = [
        Paragraph("<b>Q3: Ketergantungan Server GPU</b>", ParagraphStyle("QH3", fontName="Helvetica-Bold", fontSize=10, textColor=c_emerald)),
        Paragraph("<i>\"Apakah model ini bisa dijalankan tanpa GPU server mahal?\"</i>", quote_style),
        Spacer(1, 3),
        Paragraph("<b>Jawaban:</b> Ya untuk CPU. ONNX FP32 <b>815.4 KB</b> berjalan <b>0.21 ms</b> per pasang (CPU 1 thread, Apple Silicon arm64). Belum diuji di smartphone. INT8 berhasil diekspor (502,7 KB, paritas AUROC dalam 2e-4).", bullet_style)
    ]

    t_qa = Table([[q1_cell, q2_cell, q3_cell]], colWidths=[245, 245, 245])
    t_qa.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,0), colors.HexColor("#FEF2F2")),
        ('BACKGROUND', (1,0), (1,0), colors.HexColor("#F0F9FF")),
        ('BACKGROUND', (2,0), (2,0), colors.HexColor("#F0FDF4")),
        ('BOX', (0,0), (0,0), 1, colors.HexColor("#FECACA")),
        ('BOX', (1,0), (1,0), 1, colors.HexColor("#BAE6FD")),
        ('BOX', (2,0), (2,0), 1, colors.HexColor("#BBF7D0")),
        ('PADDING', (0,0), (-1,-1), 10),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_qa)

    # Build the document
    doc.build(story, canvasmaker=LandscapeSlideCanvas)
    print(f"Successfully generated PDF slide deck at: {PDF_PATH}")

if __name__ == "__main__":
    build_pdf()
