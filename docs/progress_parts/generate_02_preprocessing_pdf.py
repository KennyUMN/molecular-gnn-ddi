"""Generate publication-quality PDF for Section 02: Pre-processing & Clean Dataset.
Uses ReportLab with a clean two-pass canvas for exact total page count numbering.
"""

import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and display total page count."""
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

    def draw_page_decorations(self, total_pages):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Header (Pages >= 2)
        if self._pageNumber > 1:
            self.drawString(
                20 * mm, 282 * mm,
                "PharmaGNN — Laporan Progres Riset: Pre-processing & Sanitasi Dataset"
            )
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(20 * mm, 280 * mm, 190 * mm, 280 * mm)

        # Footer (All pages)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(20 * mm, 15 * mm, 190 * mm, 15 * mm)
        self.drawString(
            20 * mm, 11 * mm,
            "PharmaGNN Pre-processing | Tim Mahasiswa IF542 UMN | Dosen: Dr. David Agustriawan, Ph.D."
        )
        page_str = f"Halaman {self._pageNumber} dari {total_pages}"
        self.drawRightString(190 * mm, 11 * mm, page_str)
        self.restoreState()


def build_pdf(filename):
    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#18181B"),
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "DocMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#18181B"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#27272A"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3,
    )
    code_style = ParagraphStyle(
        "Code_Custom",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#18181B"),
        spaceBefore=4,
        spaceAfter=6,
    )
    th_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=TA_CENTER,
    )
    td_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
    )
    td_center = ParagraphStyle(
        "TableCellCenter",
        parent=td_style,
        alignment=TA_CENTER,
    )

    story = []

    # Title & Metadata
    story.append(Paragraph("Bagian 02: Pre-processing & Sanitasi Dataset", title_style))
    meta_text = (
        "<b>Tim Peneliti Mahasiswa:</b> 1. Amanda Aliyah (00000135964); 2. Aisha Reissani Sopyan (00000136172); "
        "3. Kenny Valent Winalda Sembiring (00000136177); 4. Vaurolla Az Zahra (00000139045)<br/>"
        "<b>Program:</b> Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN) &nbsp;|&nbsp; "
        "<b>Mata Kuliah:</b> IF542 Deep Learning<br/>"
        "<b>Dosen Pengampu:</b> Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. &nbsp;|&nbsp; "
        "<b>Repositori GitHub:</b> https://github.com/KennyUMN/molecular-gnn-ddi"
    )
    story.append(Paragraph(meta_text, meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#18181B"), spaceAfter=10))

    # Section 1: Overview
    story.append(Paragraph("1. Gambaran umum pipa pemrosesan data", h1_style))
    story.append(Paragraph(
        "Pemodelan interaksi antar-obat (<i>drug-drug interaction</i> atau DDI) berbasis graf "
        "memerlukan konversi string kimiawi teks menjadi struktur graf komputasional yang bebas anomali. "
        "Pada PharmaGNN, data mentah bersumber dari basis data DrugBank yang diakses melalui repositori "
        "Therapeutics Data Commons (TDC). Dataset memuat 191.402 pasangan interaksi positif yang "
        "tercatat pada DrugBank, mencakup 1.706 obat DrugBank unik (mayoritas molekul kecil; juga peptida, ion logam, gas). "
        "Satu SMILES (DB11630) tak terparse sehingga 259 baris dibuang dan 382.545 baris dipakai.",
        body_style
    ))
    story.append(Paragraph(
        "Pipa pemrosesan data diimplementasikan pada modul <code>src/dataset.py</code> dan "
        "<code>data/build_tdc_dataset.py</code>. Rangkaian kerja terdiri dari tiga tahapan utama: "
        "sanitasi struktur kimia melalui RDKit, formulasi graf molekuler dua dimensi (2D) dengan "
        "vektor fitur 24 dimensi per simpul atom, serta prosedur pengambilan sampel negatif non-edge seragam acak (seed 42) "
        "untuk menghasilkan pasangan non-interaksi seimbang berasio 1:1.",
        body_style
    ))

    # Section 2: Chemical Structure Sanitation
    story.append(Paragraph("2. Sanitasi struktur kimia berbasis RDKit", h1_style))
    story.append(Paragraph(
        "Data molekuler di dalam repositori publik memuat variasi notasi SMILES, ketidaksesuaian isomeri stereo, "
        "serta garam counter-ion sisa formulasi. Modul pembersih menerapkan validasi parsing dan valensi RDKit "
        "sebelum struktur dikonversi menjadi graf (pemisahan garam tidak diimplementasikan, lihat 2.3).",
        body_style
    ))

    story.append(Paragraph("2.1. Parsing dan standardisasi canonical SMILES", h2_style))
    story.append(Paragraph(
        "Setiap string SMILES diproses dengan fungsi <code>Chem.MolFromSmiles(smiles, sanitize=True)</code> "
        "dari pustaka RDKit. Proses sanitasi mengeksekusi operasi standar: pembersihan cache properti, standardisasi "
        "ikatan resonansi dan sistem cincin terkecil (SSSR), penetapan ulang aromatisitas cincin berdasarkan kaidah "
        "Hückel (4n + 2 elektron π), serta penetapan hibridisasi orbital setiap atom.",
        body_style
    ))
    story.append(Paragraph(
        "Setelah tervalidasi, representasi dikonversi kembali ke string kanonikal non-stereokimia melalui "
        "<code>Chem.MolToSmiles(mol, isomericSmiles=False)</code>. Pengabaian stereokimia dilakukan secara sengaja "
        "karena entri dataset TDC memuat konfigurasi kiralitas eksplisit <code>[H][C@]</code>, sementara basis data "
        "formulasi klinis menggunakan string terdelokalisasi datar. Standardisasi ini menjamin konsistensi "
        "pencocokan identitas obat antar-dataset. Untuk menekan latensi saat memproses 382.804 baris pasangan interaksi, "
        "fungsi <code>canonical_smiles()</code> menggunakan mekanisme memoizasi kamus memori lokal.",
        body_style
    ))

    story.append(Paragraph("2.2. Validasi valensi kimia dan kekulisasi cincin heteroaromatik", h2_style))
    story.append(Paragraph(
        "Pemeriksaan kekulisasi (<i>kekulization</i>) memastikan cincin aromatik dapat didekomposisi "
        "menjadi struktur resonansi ikatan tunggal dan ganda yang stabil. Prosedur ini memvalidasi valensi atom heteroaromatik: "
        "nitrogen netral dibatasi pada valensi 3, nitrogen kuaterner bermuatan formal +1 diizinkan memiliki valensi 4, "
        "sulfur divalidasi pada status valensi 2, 4, atau 6, serta atom oksigen dan halogen diverifikasi agar "
        "tidak melampaui koordinasi kovalen fisibel. Molekul dengan struktur cacat akan gagal disanitasi dan "
        "langsung mengembalikan nilai <code>None</code>.",
        body_style
    ))

    story.append(Paragraph("2.3. Fragmen garam dan counter-ion (salt stripping): tidak diimplementasikan", h2_style))
    story.append(Paragraph(
        "Senyawa aktif sering diformulasikan sebagai garam kristalin, seperti hidroklorida "
        "(HCl), natrium (Na+), tartrat, maleat, atau sitrat. Kode saat ini TIDAK melakukan salt stripping: "
        "<code>smiles_to_graph_rdkit()</code> mengonversi seluruh SMILES apa adanya, sehingga garam dan counter-ion yang tertulis "
        "sebagai fragmen terpisah tetap menjadi simpul pada graf. Memilih fragmen terbesar adalah perbaikan yang direncanakan, "
        "belum dikerjakan, dan dampaknya terhadap hasil belum diukur.",
        body_style
    ))

    # Code Box
    code_text = (
        "def smiles_to_graph(smiles):<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;from rdkit import Chem<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;mol = Chem.MolFromSmiles(smiles or \"\")<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;if mol is None or mol.GetNumAtoms() == 0:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;raise ValueError(f\"unparsable or empty SMILES: {smiles!r}\")<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;return smiles_to_graph_rdkit(smiles)"
    )
    code_table = Table([[Paragraph(code_text, code_style)]], colWidths=[170 * mm])
    code_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))

    # Section 2.4 wrapped in KeepTogether to prevent orphan heading/code block
    sec24_elements = [
        Paragraph("2.4. Penanganan molekul korup dan penolakan fallback diam-diam", h2_style),
        Paragraph(
            "Fungsi <code>smiles_to_graph</code> pada modul <code>src/dataset.py</code> menolak fallback diam-diam "
            "(<i>silent fallback</i>). Jika sebuah string SMILES tidak dapat diparsing atau menghasilkan nol atom, fungsi "
            "melemparkan pengecualian eksplisit <code>ValueError</code>:",
            body_style
        ),
        code_table,
        Spacer(1, 4),
        Paragraph(
            "Pada tingkat dataset (<code>DDIDataset</code> dan <code>split_dataset</code>), baris data tidak valid "
            "langsung dieliminasi secara terhitung (<code>dropped_unparsable</code>): 1 obat (DB11630) tak terparse, 259 baris dibuang, 382.545 dari 382.804 baris dipakai. Desain ini mencegah injeksi "
            "vektor nol palsu yang dapat menyamarkan data cacat sebagai molekul riil dan merusak konvergensi pelatihan.",
            body_style
        ),
    ]
    story.append(KeepTogether(sec24_elements))

    # Section 3: 2D Molecular Graph Formulation
    story.append(Paragraph("3. Formulasi graf molekuler 2D G = (V, E)", h1_style))
    story.append(Paragraph(
        "Struktur molekul obat dimodelkan sebagai graf topologi kovalen tidak berarah G = (V, E), "
        "di mana V adalah himpunan simpul atom berat dan E adalah himpunan ikatan kovalen.",
        body_style
    ))

    story.append(Paragraph("3.1. Konstruksi topologi tanpa kalkulasi medan gaya 3D", h2_style))
    story.append(Paragraph(
        "PharmaGNN memodelkan molekul pada dimensi topologi 2D tanpa menghitung konformasi tiga dimensi (3D). "
        "Perhitungan medan gaya mekanika molekular (seperti MMFF94 atau UFF) memerlukan waktu ratusan milidetik "
        "per molekul dan rentan terhadap ketidakstabilan konformasional dalam larutan. Sebaliknya, ekstraksi graf 2D "
        "dari representasi SMILES jauh lebih singkat (tidak diukur terpisah). Efisiensi ini memungkinkan "
        "PharmaGNN diintegrasikan pada perangkat edge dan sistem inferensi klinis berlatensi rendah.",
        body_style
    ))

    story.append(Paragraph("3.2. Spesifikasi matriks fitur simpul 24-dimensi", h2_style))
    story.append(Paragraph(
        "Setiap atom v dipetakan ke dalam vektor fitur riil x_v berdimensi 24. Fitur mencakup lambang unsur, "
        "hibridisasi orbital, derajat koordinasi, muatan formal, aromatisitas, dan jumlah hidrogen implisit:",
        body_style
    ))

    # Feature Breakdown Table
    table_data = [
        [
            Paragraph("No", th_style),
            Paragraph("Komponen Fitur", th_style),
            Paragraph("Dimensi", th_style),
            Paragraph("Skema Pengkodean", th_style),
            Paragraph("Rentang Nilai", th_style)
        ],
        [
            Paragraph("1", td_center),
            Paragraph("Simbol Unsur Kimia", td_style),
            Paragraph("14", td_center),
            Paragraph("One-Hot: [C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown]", td_style),
            Paragraph("{0, 1}^14", td_center)
        ],
        [
            Paragraph("2", td_center),
            Paragraph("Hibridisasi Orbital", td_style),
            Paragraph("6", td_center),
            Paragraph("One-Hot: [SP, SP2, SP3, SP3D, SP3D2, Unknown]", td_style),
            Paragraph("{0, 1}^6", td_center)
        ],
        [
            Paragraph("3", td_center),
            Paragraph("Derajat Valensi Atom", td_style),
            Paragraph("1", td_center),
            Paragraph("Normalisasi Skalar: TotalDegree / 6.0", td_style),
            Paragraph("[0.0, 1.0]", td_center)
        ],
        [
            Paragraph("4", td_center),
            Paragraph("Muatan Formal Atom", td_style),
            Paragraph("1", td_center),
            Paragraph("Nilai Muatan Ionik Asli (integer, tidak dinormalisasi)", td_style),
            Paragraph("{-2, ..., +4}", td_center)
        ],
        [
            Paragraph("5", td_center),
            Paragraph("Aromatisitas Cincin", td_style),
            Paragraph("1", td_center),
            Paragraph("Boolean: 1.0 jika aromatik, 0.0 jika alifatik", td_style),
            Paragraph("{0.0, 1.0}", td_center)
        ],
        [
            Paragraph("6", td_center),
            Paragraph("Atom Hidrogen Implisit", td_style),
            Paragraph("1", td_center),
            Paragraph("Normalisasi Skalar: TotalNumHs / 4.0", td_style),
            Paragraph("[0.0, 1.0]", td_center)
        ],
    ]
    feat_table = Table(table_data, colWidths=[10 * mm, 38 * mm, 16 * mm, 74 * mm, 32 * mm])
    feat_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#18181B")),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F8FAFC")]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(feat_table)
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "Total dimensi vektor fitur adalah 14 + 6 + 1 + 1 + 1 + 1 = 24. Unsur kimia di luar 13 elemen yang punya slot sendiri "
        "diarahkan ke kategori <code>Unknown</code> pada indeks ke-14. Derajat valensi dan jumlah atom hidrogen "
        "dinormalisasi ke [0.0, 1.0]; muatan formal diteruskan apa adanya (pada 1.706 obat berkisar -2 sampai +4).",
        body_style
    ))

    story.append(Paragraph("3.3. Matriks konektivitas sisi (edge index)", h2_style))
    story.append(Paragraph(
        "Konektivitas ikatan kovalen disimpan dalam format Coordinate List (COO) dengan dimensi 2 x 2E, "
        "di mana E merupakan total ikatan kovalen. Mengingat ikatan kimia bersifat tidak berarah, setiap ikatan "
        "antara atom u dan v didekomposisi menjadi dua directed edge bolak-balik: (u -> v) dan (v -> u). "
        "Karena lapisan <code>GATv2Layer</code> menghitung koefisien atensi langsung dari fitur simpul, "
        "vektor atribut ikatan tidak dihitung, menghemat alokasi memori tensor secara terukur.",
        body_style
    ))

    story.append(Paragraph("3.4. Penanganan molekul atom tunggal", h2_style))
    story.append(Paragraph(
        "Untuk molekul berupa satu atom terisolasi atau ion monoatomik, himpunan ikatan bernilai kosong (E = 0). "
        "Pipa pemrosesan menginisialisasi matriks sisi sebagai tensor kosong bertipe <code>torch.long</code> "
        "dengan bentuk <code>torch.empty((2, 0), dtype=torch.long)</code>, mencegah galat pemanggilan batch graf.",
        body_style
    ))

    # Section 4: Deterministic Bipartite Negative Sampling
    story.append(Paragraph("4. Prosedur negative sampling non-edge seragam acak", h1_style))
    story.append(Paragraph(
        "Basis data klinis seperti DrugBank beroperasi di bawah asumsi dunia terbuka (<i>open-world assumption</i>), "
        "di mana ketiadaan laporan interaksi bukan bukti bahwa dua obat sepenuhnya bebas interaksi. "
        "Untuk melatih klasifikasi biner terawasi, diperlukan prosedur penarikan sampel negatif dari pasangan non-edge.",
        body_style
    ))

    story.append(Paragraph("4.1. Algoritma non-edge sampling 1:1", h2_style))
    story.append(Paragraph(
        "Prosedur penarikan sampel negatif diimplementasikan pada <code>data/build_tdc_dataset.py</code>. "
        "Dari himpunan obat unik D dan himpunan pasangan interaksi positif E+, himpunan negatif E- dibentuk dengan langkah:",
        body_style
    ))
    story.append(Paragraph("• Ekstraksi seluruh pasangan positif kanonikal terurut (d_i, d_j) dengan d_i < d_j.", bullet_style))
    story.append(Paragraph("• Inisialisasi generator bilangan acak dengan nilai benih tetap (<code>seed = 42</code>), sehingga hasil dapat direproduksi.", bullet_style))
    story.append(Paragraph("• Penarikan sampel dua obat acak d_a, d_b dari D dengan syarat d_a != d_b.", bullet_style))
    story.append(Paragraph("• Pasangan diterima ke himpunan E- jika dan hanya jika belum tercatat di E+ maupun E-.", bullet_style))
    story.append(Paragraph("• Pengulangan penarikan hingga jumlah sampel negatif tepat sama dengan jumlah positif (|E-| = |E+| = 191.402).", bullet_style))
    story.append(Paragraph(
        "Hasil akhir menghasilkan dataset seimbang berukuran 382.804 pasangan obat (50% positif dan 50% negatif).",
        body_style
    ))

    story.append(Paragraph("4.2. Bias derajat topologi (pintasan identitas obat)", h2_style))
    story.append(Paragraph(
        "Distribusi derajat simpul pada graf interaksi obat biologis mengikuti hukum pangkat (<i>power-law distribution</i>). "
        "Obat antikoagulan dan kardiovaskular umum seperti Warfarin, Aspirin, dan Simvastatin memiliki derajat interaksi "
        "sangat tinggi, sementara obat langka memiliki konektivitas rendah. Jika sampel negatif diambil dari entitas di luar "
        "semesta obat positif, model berisiko mempelajari pintasan topologi (<i>shortcut learning</i>) dengan sekadar "
        "menghafal popularitas obat. Sampel negatif memang dibatasi pada semesta obat yang sama, tetapi ini TIDAK "
        "menyeimbangkan frekuensi per obat antar kelas (rata-rata derajat sama hanya karena konstruksi; korelasi derajat per obat "
        "positif vs negatif sekitar -0.91). Identitas obat saja sudah prediktif: baseline tanpa struktur kimia mencapai AUROC "
        "sekitar 0.88 pada random split, sehingga skor random split 0.9493 sebagian merupakan pintasan dan angka cold-start/scaffold "
        "lebih jujur.",
        body_style
    ))

    story.append(Paragraph("4.3. Keterbatasan metodologis negatif sintetis", h2_style))
    story.append(Paragraph(
        "Keseimbangan 1:1 pada dataset latih merupakan rancangan sintetis untuk stabilisasi optimasi fungsi rugi "
        "<i>binary cross-entropy</i>. Pada praktik klinis rumah sakit, prevalensi interaksi DDI merugikan berkisar "
        "antara 1:4 hingga 1:20. Konsekuensinya, metrik AUPRC (0.9482) dan F1-score (0.8769) diukur terhadap base rate 50%. "
        "Jika diuji pada populasi dengan prevalensi interaksi rendah, nilai presisi empiris akan mengalami penurunan "
        "sesuai hukum probabilitas Bayes. Keterbatasan ini dicatat secara terbuka sebagai batasan metodologis dataset.",
        body_style
    ))

    # Section 5: Verification
    story.append(Paragraph("5. Verifikasi implementasi kode dan integritas data", h1_style))
    story.append(Paragraph(
        "Keandalan pipa sanitasi diuji secara komprehensif pada modul pengujian unit <code>tests/test_pipeline.py</code>. "
        "Pengujian mencakup: verifikasi pelemparan galat saat menerima string SMILES kosong, keberhasilan konversi "
        "ion monoatomik dan garam terpisah, eliminasi baris cacat tanpa substitusi vektor nol, independensi hash split "
        "terhadap variasi seed, serta pembuktian invarian komutatif f(A, B) = f(B, A) pada representasi pasangan.",
        body_style
    ))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"✅ Generated PDF successfully at: {filename}")


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_pdf = os.path.join(out_dir, "02_preprocessing_clean_dataset.pdf")
    build_pdf(out_pdf)
