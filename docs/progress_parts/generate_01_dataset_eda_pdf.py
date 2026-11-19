#!/usr/bin/env python3
"""Script untuk menghasilkan dokumen PDF Bagian 1: Dataset & EDA Proyek PharmaGNN.

Dokumen ini menyajikan karakteristik dataset primer TDC DrugBank v5.1.8,
analisis statistik deskriptif molekuler (EDA), komposisi elemen kimia,
taksonomi pasangan interaksi klinis dominan, serta ekosistem dataset pendukung
(FDA FAERS, CPIC/PharmGKB, CredibleMeds QTDrugs, dan KNApSAcK/Supp.AI).
"""

import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable, KeepTogether
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Canvas dua-lintasan untuk menambahkan nomor halaman total dan running header/footer."""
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

        # Running Header (Halaman 2 ke atas)
        if self._pageNumber > 1:
            self.drawString(36, 810, "PHARMAGNN: DATASET & EXPLORATORY DATA ANALYSIS (EDA)")
            self.drawRightString(559, 810, "MAGISTER ILMU KOMPUTER UMN — IF542")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(36, 804, 559, 804)

        # Running Footer (Seluruh halaman)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(36, 36, 559, 36)

        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(36, 24, "PharmaGNN Technical Report: Bagian 1 | Tim Mahasiswa IF542 UMN | Dosen: Dr. David Agustriawan, Ph.D.")
        page_text = f"Halaman {self._pageNumber} dari {page_count}"
        self.drawRightString(559, 24, page_text)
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

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#18181B"),
        spaceAfter=3
    )

    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=6
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14.5,
        textColor=colors.HexColor("#18181B"),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#27272A"),
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.8,
        leading=10.8,
        textColor=colors.HexColor("#334155"),
        spaceAfter=3.5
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
        fontSize=6.8,
        leading=8.8,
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

    tb_bold = ParagraphStyle(
        'TableCellBold',
        parent=tb_style,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor("#18181B")
    )

    tb_center = ParagraphStyle(
        'TableCellCenter',
        parent=tb_style,
        alignment=1
    )

    story = []

    # =========================================================================
    # HEADER & METADATA
    # =========================================================================
    story.append(Paragraph("PharmaGNN: Dataset & Exploratory Data Analysis (EDA)", title_style))
    meta_text = (
        "<b>Tim Peneliti Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); "
        "3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045)<br/>"
        "<b>Program:</b> Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#18181B"), spaceBefore=0, spaceAfter=5))

    # Ringkasan Eksekutif
    summary_box_data = [[
        Paragraph(
            "<b>RINGKASAN BAGIAN 1: KARAKTERISTIK DATASET & ANALISIS EKSPLORATIF:</b><br/>"
            "Penelitian PharmaGNN beroperasi di atas kumpulan data terstandarisasi Therapeutics Data Commons (TDC) "
            "DrugBank v5.1.8 yang mencakup 1.706 obat DrugBank (mayoritas molekul kecil), 191.402 pasangan interaksi positif unik, "
            "dan 191.402 pasangan negatif sampel acak ber-seed (total 382.804 pasangan berimbang 1:1; 259 baris dibuang karena "
            "satu SMILES tak terparse, sehingga 382.545 baris dipakai). "
            "Evaluasi sifat fisikokimia (data/eda_stats.json) menunjukkan bahwa 83.6% molekul bermassa < 500 Da dan 75.4% memenuhi keempat aturan Lipinski, "
            "dengan rata-rata berat molekul 398.63 Da dan derajat simpul rata-rata 2.08 per atom. "
            "Untuk menjembatani evaluasi in-silico menuju konteks in-vivo, tahap kedua memakai penalti usia dari FDA FAERS "
            "(29.096 laporan berumur untuk 6 pasangan obat, 4.238 di antaranya fatal), katalog genotipe enzim sitokrom CPIC/PharmGKB, "
            "stratifikasi interval QTc CredibleMeds, serta interaksi fitofarmaka/jamu lokal Indonesia (KNApSAcK/Supp.AI).",
            callout_style
        )
    ]]
    summary_table = Table(summary_box_data, colWidths=[523])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F4F4F5")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#3F3F46")),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 7),
        ('RIGHTPADDING', (0,0), (-1,-1), 7),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 4))

    # =========================================================================
    # 1.1 SUMBER DATASET PRIMER & KARAKTERISTIK PASANGAN
    # =========================================================================
    story.append(Paragraph("1.1 Sumber Dataset Primer & Karakteristik Pasangan", h1_style))
    story.append(Paragraph(
        "Dataset primer bersumber dari DrugBank v5.1.8 yang diakses melalui pustaka Therapeutics Data Commons (TDC) "
        "pada modul prediktor interaksi obat multi-instans (tdc.multi_pred, kelas DDI). Dataset ini merepresentasikan interaksi biner antar obat DrugBank; "
        "himpunan obatnya mayoritas molekul kecil, tetapi juga memuat peptida, ion logam, dan gas.",
        body_style
    ))

    # Tabel Parameter Dataset
    dataset_param_data = [
        [
            Paragraph("Parameter Dataset", th_style),
            Paragraph("Nilai Kuantitatif", th_style),
            Paragraph("Metodologi dan Konvensi Pemrosesan", th_style)
        ],
        [
            Paragraph("Jumlah Obat Unik", tb_bold),
            Paragraph("1.706 obat", tb_center),
            Paragraph("Obat DrugBank (mayoritas molekul kecil; juga peptida, ion logam, gas). 1 obat (DB11630) bermasalah SMILES-nya: 259 baris dibuang, 382.545 baris dipakai.", tb_style)
        ],
        [
            Paragraph("Pasangan Positif (y = 1)", tb_bold),
            Paragraph("191.402 pasangan", tb_center),
            Paragraph("Pasangan interaksi terdokumentasi setelah deduplikasi kanonikal tak berarah; f(A,B) dan f(B,A) disatukan.", tb_style)
        ],
        [
            Paragraph("Pasangan Negatif (y = 0)", tb_bold),
            Paragraph("191.402 pasangan", tb_center),
            Paragraph("Sampel non-edge seragam acak (seed 42, reproduktif) dari satu himpunan obat; pasangan tanpa catatan interaksi DrugBank, bukan bukti ketiadaan interaksi.", tb_style)
        ],
        [
            Paragraph("Total Pasangan", tb_bold),
            Paragraph("382.804 pasangan", tb_center),
            Paragraph("Rasio kelas berimbang sempurna 1:1 guna menghindari bias mayoritas pada fungsi kerugian Binary Cross-Entropy.", tb_style)
        ],
        [
            Paragraph("Pembersihan Kimiawi (RDKit)", tb_bold),
            Paragraph("Sanitasi Penuh", tb_center),
            Paragraph("Pengecekan valensi dan kekulisasi cincin aromatik. Salt stripping TIDAK diimplementasikan: garam dan counter-ion tetap ada pada graf.", tb_style)
        ]
    ]
    t_param = Table(dataset_param_data, colWidths=[120, 85, 318])
    t_param.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_param)
    story.append(Spacer(1, 4))

    # =========================================================================
    # 1.2 ANALISIS STATISTIK EXPLORATORY DATA ANALYSIS (EDA) MOLEKULER
    # =========================================================================
    story.append(Paragraph("1.2 Analisis Statistik Exploratory Data Analysis (EDA) Molekuler", h1_style))
    story.append(Paragraph(
        "Pemetaan statistik terhadap 1.706 struktur molekul (dihitung oleh data/compute_eda_stats.py, hasil data/eda_stats.json) untuk memahami sebaran ukuran graf, "
        "kepadatan cincin, serta profil fisikokimia:",
        body_style
    ))

    eda_table_data = [
        [
            Paragraph("Parameter Molekuler", th_style),
            Paragraph("Rata-rata (&mu;)", th_style),
            Paragraph("Rentang Min–Maks", th_style),
            Paragraph("Std Dev (&sigma;)", th_style),
            Paragraph("Relevansi Biofisika dan Representasi Graf", th_style)
        ],
        [
            Paragraph("Heavy Atom Count", tb_bold),
            Paragraph("27.39", tb_center),
            Paragraph("1 &ndash; 457", tb_center),
            Paragraph("23.59", tb_center),
            Paragraph("Menentukan jumlah node graf |V|; median 24 atom, ekor panjang akibat peptida dan biomolekul besar.", tb_style)
        ],
        [
            Paragraph("Ring Count (Cincin)", tb_bold),
            Paragraph("2.92", tb_center),
            Paragraph("0 &ndash; 46", tb_center),
            Paragraph("2.25", tb_center),
            Paragraph("Cincin benzena, piridina, piperidina, dan indol; sasaran utama substructure attention pooling.", tb_style)
        ],
        [
            Paragraph("Berat Molekul (Mw, Da)", tb_bold),
            Paragraph("398.63 Da", tb_center),
            Paragraph("6.94 &ndash; 7.177,25 Da", tb_center),
            Paragraph("346.62 Da", tb_center),
            Paragraph("Median 339.33 Da. 83.6% molekul bermassa < 500 Da; 75.4% memenuhi keempat aturan Lipinski Rule of 5.", tb_style)
        ],
        [
            Paragraph("Ikatan per Atom Berat", tb_bold),
            Paragraph("1.04", tb_center),
            Paragraph("0.00 &ndash; 1.22", tb_center),
            Paragraph("0.14", tb_center),
            Paragraph("Setara derajat simpul rata-rata 2.08 pada graf; dominasi rantai dan cincin dengan percabangan terbatas.", tb_style)
        ],
        [
            Paragraph("Koefisien Partisi (LogP)", tb_bold),
            Paragraph("2.06", tb_center),
            Paragraph("-27.13 &ndash; 17.85", tb_center),
            Paragraph("3.36", tb_center),
            Paragraph("Mengukur lipofilisitas; nilai ekstrem berasal dari peptida dan biomolekul besar.", tb_style)
        ],
        [
            Paragraph("Topological Polar Surface Area (TPSA)", tb_bold),
            Paragraph("99.42 &Aring;&sup2;", tb_center),
            Paragraph("0.0 &ndash; 2.404,82 &Aring;&sup2;", tb_center),
            Paragraph("140.76 &Aring;&sup2;", tb_center),
            Paragraph("Penetrasi membran sel (<140 &Aring;&sup2;) dan kemampuan melintasi sawar darah otak (<90 &Aring;&sup2;).", tb_style)
        ]
    ]
    t_eda = Table(eda_table_data, colWidths=[110, 60, 75, 55, 223])
    t_eda.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0,0), (-1,-1), 2.8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.8),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_eda)
    story.append(Spacer(1, 4))

    # =========================================================================
    # 1.3 KOMPOSISI UNSUR KIMIAWI ATOM BERAT
    # =========================================================================
    story.append(Paragraph("1.3 Komposisi Unsur Atom Berat & Desain Fitur Node", h1_style))
    story.append(Paragraph(
        "Karakterisasi frekuensi unsur dari seluruh atom berat pada dataset mendasari penyusunan 14 dimensi "
        "one-hot encoding fitur atom pada model GNN:",
        body_style
    ))

    elem_table_data = [
        [
            Paragraph("Elemen Atom", th_style),
            Paragraph("Proporsi (%)", th_style),
            Paragraph("Simbol Kimia", th_style),
            Paragraph("Peran Kimiawi dan Pemetaan Fitur Node GNN", th_style)
        ],
        [
            Paragraph("Karbon", tb_bold),
            Paragraph("71.47%", tb_center),
            Paragraph("C", tb_center),
            Paragraph("Kerangka utama molekul obat organik, rantai alifatik, dan cincin aromatik.", tb_style)
        ],
        [
            Paragraph("Oksigen", tb_bold),
            Paragraph("15.26%", tb_center),
            Paragraph("O", tb_center),
            Paragraph("Gugus fungsional polar (hidroksil, karbonil, eter, ester, karboksilat) sebagai akseptor ikatan H.", tb_style)
        ],
        [
            Paragraph("Nitrogen", tb_bold),
            Paragraph("9.73%", tb_center),
            Paragraph("N", tb_center),
            Paragraph("Pusat basa, cincin heteroaromatik (piridina, imidazol), amina, dan amida.", tb_style)
        ],
        [
            Paragraph("Sulfur", tb_bold),
            Paragraph("1.16%", tb_center),
            Paragraph("S", tb_center),
            Paragraph("Gugus sulfonamida, tioeter, dan cincin tiofen yang reaktif secara farmakofor.", tb_style)
        ],
        [
            Paragraph("Halogen", tb_bold),
            Paragraph("1.90%", tb_center),
            Paragraph("F, Cl, Br, I", tb_center),
            Paragraph("Meningkatkan lipofilisitas dan stabilitas metabolik terhadap degradasi enzimatik.", tb_style)
        ],
        [
            Paragraph("Lainnya", tb_bold),
            Paragraph("0.48% (sisa)", tb_center),
            Paragraph("P, B, Si, Na, K, dll.", tb_center),
            Paragraph("P, B, Si, Na, K punya slot sendiri; unsur lain (logam, gas) dipetakan ke token Unknown.", tb_style)
        ]
    ]
    t_elem = Table(elem_table_data, colWidths=[75, 60, 60, 328])
    t_elem.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_elem)
    story.append(Spacer(1, 4))

    # Page Break untuk Halaman 2: Taksonomi Pasangan Klinis & Ekosistem Data Multi-Sumber
    story.append(PageBreak())

    # =========================================================================
    # 1.4 TAKSONOMI PASANGAN INTERAKSI KLINIS DOMINAN
    # =========================================================================
    story.append(Paragraph("1.4 Taksonomi Pasangan Interaksi Klinis Dominan", h1_style))
    story.append(Paragraph(
        "Contoh ilustratif pasangan yang ada pada dataset DrugBank (label 1). Tingkat keparahan dan mekanisme berasal dari ringkasan farmakologi penulis, bukan dari dataset "
        "(kolom severity dataset hanya \"Known DDI\"/\"None\"), dan mekanisme belum dirujuk ke sumber spesifik. "
        "Mekanisme interaksi melibatkan jalur farmakokinetik (inhibisi/induksi enzim sitokrom P450 dan transporter efluks) "
        "serta jalur farmakodinamik (efek aditif atau antagonistik pada organ target):",
        body_style
    ))

    clin_table_data = [
        [
            Paragraph("Kelas Terapi", th_style),
            Paragraph("Pasangan Obat", th_style),
            Paragraph("Mekanisme Farmakologis", th_style),
            Paragraph("Dampak Toksisitas Klinis", th_style),
            Paragraph("Tingkat Keparahan", th_style)
        ],
        [
            Paragraph("Antikoagulan & Antiplatelet", tb_bold),
            Paragraph("Warfarin + Aspirin", tb_style),
            Paragraph("Aspirin menghambat agregasi trombosit COX-1 dan mendesak ikatan protein plasma Warfarin.", tb_style),
            Paragraph("Pendarahan lambung masif dan elevasi nilai rasio INR.", tb_style),
            Paragraph("Major / Kontraindikasi", tb_center)
        ],
        [
            Paragraph("Kardiovaskular & Statin", tb_bold),
            Paragraph("Simvastatin + Amiodaron", tb_style),
            Paragraph("Amiodaron menghambat isoenzim CYP3A4 hati yang memetabolisme Simvastatin.", tb_style),
            Paragraph("Peningkatan kadar statin plasma, rhabdomyolisis, dan gagal ginjal akut.", tb_style),
            Paragraph("Major", tb_center)
        ],
        [
            Paragraph("Kardiologi & Hemodinamik", tb_bold),
            Paragraph("Sildenafil + Nitrogliserin", tb_style),
            Paragraph("Sildenafil menghambat PDE-5 sementara Nitrogliserin meningkatkan kadar cyclic GMP.", tb_style),
            Paragraph("Vasodilatasi masif yang memicu hipotensi refrakter fatal.", tb_style),
            Paragraph("Kontraindikasi Absolut", tb_center)
        ],
        [
            Paragraph("Glikosida & Anti-aritmia", tb_bold),
            Paragraph("Digoksin + Amiodaron", tb_style),
            Paragraph("Amiodaron menghambat transporter efluks P-glikoprotein (P-gp/ABCB1) di ginjal.", tb_style),
            Paragraph("Klirens ginjal Digoksin turun 50%, memicu toksisitas digitalis dan aritmia ventrikel.", tb_style),
            Paragraph("Major", tb_center)
        ],
        [
            Paragraph("SSP & Analgesik Opioid", tb_bold),
            Paragraph("Tramadol + Flukonazol", tb_style),
            Paragraph("Flukonazol menghambat CYP2D6 dan CYP3A4, menghambat bioaktivasi Tramadol ke M1.", tb_style),
            Paragraph("Sindrom serotonin, akumulasi obat induk, dan depresi pernapasan.", tb_style),
            Paragraph("Moderate", tb_center)
        ],
        [
            Paragraph("Onkologi & Imunologi", tb_bold),
            Paragraph("Metotreksat + Ibuprofen", tb_style),
            Paragraph("Ibuprofen menghambat sekresi tubular ginjal Metotreksat via transporter OAT1/OAT3.", tb_style),
            Paragraph("Toksisitas sitotoksik parah, supresi sumsum tulang belakang, dan pansitopenia.", tb_style),
            Paragraph("Major", tb_center)
        ],
        [
            Paragraph("Kardiologi & Antijamur", tb_bold),
            Paragraph("Amiodaron + Flukonazol", tb_style),
            Paragraph("Hambatan repolarisasi saluran kalium hERG I_Kr jantung ditambah inhibisi CYP3A4.", tb_style),
            Paragraph("Pemanjangan interval QTc aditif dan risiko aritmia Torsades de Pointes.", tb_style),
            Paragraph("Major", tb_center)
        ]
    ]
    t_clin = Table(clin_table_data, colWidths=[90, 85, 140, 138, 70])
    t_clin.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#18181B")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 3.5),
        ('RIGHTPADDING', (0,0), (-1,-1), 3.5),
    ]))
    story.append(t_clin)
    story.append(Spacer(1, 4))

    # =========================================================================
    # 1.5 EKOSISTEM DATASET PENDUKUNG MULTI-SUMBER
    # =========================================================================
    story.append(Paragraph("1.5 Ekosistem Dataset Pendukung Multi-Sumber (Translasi Klinis)", h1_style))
    story.append(Paragraph(
        "Untuk melengkapi model graf in-silico dengan realitas fisiologis pasien in-vivo, "
        "PharmaGNN menghubungkan prediksi struktur dengan empat pilar dataset rujukan empiris:",
        body_style
    ))

    eco_table_data = [
        [
            Paragraph("Dataset Pendukung", th_style),
            Paragraph("Sumber Rujukan", th_style),
            Paragraph("Cakupan & Ukuran Data", th_style),
            Paragraph("Peran Matematis dalam Personalisasi Tahap 2", th_style)
        ],
        [
            Paragraph("FDA FAERS", tb_bold),
            Paragraph("FDA Adverse Event Reporting System", tb_style),
            Paragraph("29.096 laporan berumur untuk 6 pasangan obat saja; 4.238 di antaranya fatal.", tb_style),
            Paragraph("Kalibrasi penalti umur geriatri: ROR = 1.5433, ln(ROR) = +0.4339 pada logit space untuk pasien usia &ge; 65 tahun.", tb_style)
        ],
        [
            Paragraph("CPIC & PharmGKB", tb_bold),
            Paragraph("Clinical Pharmacogenetics Consortium", tb_style),
            Paragraph("Katalog alel varian enzim CYP450, SLCO1B1, dan HLA-B*15:02.", tb_style),
            Paragraph("Penalti genotipe metabolizer: Poor Metabolizer (+0.45), Intermediate (+0.225), serta alert risiko sindrom SJS/TEN.", tb_style)
        ],
        [
            Paragraph("CredibleMeds QTDrugs", tb_bold),
            Paragraph("AZCERT International Registry", tb_style),
            Paragraph("Stratifikasi risiko pemanjangan interval QTc dan aritmia TdP.", tb_style),
            Paragraph("Penalti kardiotoksisitas: Known Risk / QTc &ge; 470 ms (+0.35); Conditional Risk / QTc 450-469 ms (+0.20).", tb_style)
        ],
        [
            Paragraph("KNApSAcK & Supp.AI", tb_bold),
            Paragraph("Metabolomik Bahan Alam & Jamu", tb_style),
            Paragraph("Profil senyawa aktif Kunyit, Sambiloto, Jahe, Grapefruit, St. John's Wort.", tb_style),
            Paragraph("Deteksi interaksi jamu-obat: modulasi CYP3A4, CYP2C9, CYP1A2, dan P-gp dengan penalti default +0.15.", tb_style)
        ]
    ]
    t_eco = Table(eco_table_data, colWidths=[85, 105, 145, 188])
    t_eco.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#27272A")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
        ('LEFTPADDING', (0,0), (-1,-1), 4),
        ('RIGHTPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_eco)
    story.append(Spacer(1, 4))

    # Rincian Kalibrasi FAERS & Jamu Lokal
    faers_box_data = [[
        Paragraph(
            "<b>DETAIL EMPIRIS KALIBRASI POPULASI RIIL:</b><br/>"
            "<b>1. Analisis Fatalitas FDA FAERS:</b> Dari 29.096 laporan kejadian buruk dengan data umur untuk 6 pasangan obat (warfarin+aspirin, warfarin+acetaminophen, warfarin+ibuprofen, simvastatin+amiodarone, clopidogrel+omeprazole, digoxin+amiodarone), kelompok usia "
            "0–64 tahun mencatat 1.105 kejadian fatal dari 9.868 laporan (11.2%), sedangkan kelompok geriatri (&ge; 65 tahun) "
            "mencatat 3.133 kejadian fatal dari 19.228 laporan (16.3%). Menghasilkan Reporting Odds Ratio (ROR) = 1.5433 "
            "(95% CI: 1.43–1.66) yang menetapkan bobot penalti logit &Delta;<sub>age_65</sub> = +0.4339. Keterbatasan: ROR kasar tanpa kontrol perancu, dari 6 pasangan saja, luaran fatal dipilih (luaran serius memberi arah berlawanan, ln ROR = -0.2367), dan diterapkan ke semua pasangan.<br/>"
            "<b>2. Farmakofor Jamu Tradisional Indonesia (KNApSAcK):</b> Kurkumin pada kunyit menghambat CYP3A4 dan P-gp sehingga "
            "dapat melipatgandakan bioavailabilitas obat kardiovaskular; andrografolid pada sambiloto menginduksi CYP1A2 yang "
            "mempercepat eliminasi teofilin; sedangkan gingerol pada jahe memperkuat efek antiplatelet yang meningkatkan risiko pendarahan.",
            callout_style
        )
    ]]
    faers_table = Table(faers_box_data, colWidths=[523])
    faers_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(faers_table)
    story.append(Spacer(1, 4))

    # =========================================================================
    # 1.6 KESIMPULAN KARAKTERISTIK DATASET
    # =========================================================================
    story.append(Paragraph("1.6 Sintesis Karakteristik Dataset", h1_style))
    story.append(Paragraph(
        "Dataset molekuler TDC DrugBank menyediakan topologi graf untuk lapisan pertama (prediksi interaksi kimiawi). "
        "Lapisan kedua menyesuaikan skor dengan faktor pasien; hanya penalti usia (FAERS) dan tabel fungsi alel farmakogenomik yang diturunkan dari data, "
        "sedangkan bobot lain ditetapkan manual dan belum divalidasi terhadap luaran klinis.",
        body_style
    ))

    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[OK] PDF berhasil dibuat di: {output_pdf_path}")
    print(f"[OK] Ukuran file: {os.path.getsize(output_pdf_path):,} bytes")


if __name__ == '__main__':
    out_dir = "/Users/kennyvws/projects/molecular-gnn-ddi/docs/progress_parts"
    os.makedirs(out_dir, exist_ok=True)
    out_pdf = os.path.join(out_dir, "01_dataset_eda.pdf")
    build_pdf(out_pdf)
