#!/usr/bin/env python3
"""Script untuk menghasilkan PDF Tabel Dataset dan Tautan Unduhan Proyek PharmaGNN.

Dirancang sesuai instruksi:
- HANYA tabel dataset saja, tanpa teks/narasi tambahan ("gausah tambahkan aneh aneh pokoknya tabel dataset").
- Tautan langsung mengunduh dataset / raw files ("link yang langsung ke mengunduh datasetnya").
- TANPA running footer, nomor halaman, atau dekorasi footer ("gausah tambah footer dll").
- Tepat muat dalam 1 halaman A4 portrait yang rapi dan profesional.
"""

import os
import sys
import shutil
import pymupdf
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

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


PROJECT_DIR = "/Users/kennyvws/projects/molecular-gnn-ddi"
DOWNLOADS_DIR = "/Users/kennyvws/Downloads"

def build_pdf(output_pdf_path):
    # Margin kompak 20pt agar seluruh 16 baris tabel + judul pas sempurna dalam 1 halaman
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=A4,
        leftMargin=20,
        rightMargin=20,
        topMargin=20,
        bottomMargin=20
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12.5,
        leading=15,
        textColor=colors.HexColor("#000000"),
        alignment=1, # Center
        spaceAfter=2
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#333333"),
        alignment=1, # Center
        spaceAfter=6
    )

    th_style = ParagraphStyle(
        'TH',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.8,
        leading=9.8,
        textColor=colors.HexColor("#000000"),
        alignment=1 # Center
    )

    tc_style = ParagraphStyle(
        'TC',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.2,
        leading=9.0,
        textColor=colors.HexColor("#000000")
    )

    tc_bold = ParagraphStyle(
        'TCBold',
        parent=tc_style,
        fontName='Helvetica-Bold'
    )

    link_primary_style = ParagraphStyle(
        'TCLinkPrimary',
        parent=tc_style,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor("#0000EE")
    )

    story = [
        Paragraph("Tabel Dataset dan Tautan Unduhan Proyek PharmaGNN", title_style),
        Paragraph("IF542 Deep Learning | Dosen Pengampu: Dr. David Agustriawan, S.Kom., M.Sc., Ph.D. | Tim: Amanda Aliyah, Aisha Reissani S., Kenny Valent W. S., Vaurolla Az Zahra", subtitle_style),
    ]

    headers = [
        Paragraph("<b>No</b>", th_style),
        Paragraph("<b>Nama Dataset / Entitas</b>", th_style),
        Paragraph("<b>Kategori & Tipe</b>", th_style),
        Paragraph("<b>Skala & Dimensi</b>", th_style),
        Paragraph("<b>Peran di PharmaGNN</b>", th_style),
        Paragraph("<b>Tautan Unduhan</b>", th_style)
    ]
    rows = [headers]

    datasets = [
        (
            "1",
            "TDC DrugBank DDI<br/>(Therapeutics Data Commons)",
            "Benchmark DDI<br/>(akses terbuka)",
            "1.706 obat DrugBank<br/>382.804 pasangan seimbang 1:1 (382.545 dipakai)",
            "DIPAKAI KODE: pelatihan dan evaluasi dengan 3 split (random, scaffold, cold-start); diakses via tdc.multi_pred",
            "https://dataverse.harvard.edu/api/access/datafile/4139573",
            "Unduh drugbank.tab",
            "https://tdcommons.ai/multi_pred_tasks/ddi/",
            "tdcommons.ai/ddi"
        ),
        (
            "2",
            "DrugBank Official Portal<br/>(Release v5.1.8)",
            "Ensiklopedia farmakologi<br/>(lisensi akademik)",
            "> 14.000 entri obat<br/>deskripsi mekanisme biokimia",
            "Rujukan nama obat dan DB-ID; sumber, bukan dataset terpisah yang dibaca kode",
            "https://go.drugbank.com/releases/latest",
            "go.drugbank.com/releases",
            None, None
        ),
        (
            "3",
            "Harvard Dataverse TDC<br/>(arsip mentah)",
            "Repositori publikasi<br/>(data terbuka, CC0)",
            "Arsip file CSV mentah<br/>seluruh benchmark TDC",
            "Sumber data mentah TDC (drugbank.tab); bukan dataset terpisah",
            "https://dataverse.harvard.edu/api/access/datafile/4139573",
            "dataverse.harvard.edu",
            None, None
        ),
        (
            "4",
            "FDA FAERS<br/>(sistem pelaporan efek samping)",
            "Farmakovigilans<br/>(API publik OpenFDA)",
            "29.096 laporan berumur<br/>untuk 6 pasangan obat; 4.238 fatal",
            "DIPAKAI KODE: penalti usia >=65 tahun dari ROR fatal 1,5433 (+0,4339); hanya 6 pasangan obat, dipakai untuk semua pasangan",
            "https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html",
            "Unduh FAERS ZIP",
            "https://open.fda.gov/apis/drug/event/",
            "open.fda.gov/event"
        ),
        (
            "5",
            "FDA FAERS Public Dashboard<br/>(analitik visual)",
            "Dashboard interaktif<br/>(portal FDA)",
            "Data adverse event global<br/>sejak 1968",
            "Sumber rujukan visual; tidak dibaca kode",
            "https://fis.fda.gov/faers-dashboard",
            "fis.fda.gov/faers-dashboard",
            None, None
        ),
        (
            "6",
            "CPIC Guidelines<br/>(Pharmacogenetics Consortium)",
            "Pedoman genomik klinis<br/>(CPIC level 1A)",
            "Katalog genetik CYP450<br/>(CYP2C9, 2D6, 3A4, 2C19)",
            "DIPAKAI KODE: tabel fungsi alel (via ClinPGx); bobot PM +0,45 dan IM +0,225 ditetapkan manual",
            "https://cpicpgx.org/guidelines/",
            "cpicpgx.org/guidelines",
            None, None
        ),
        (
            "7",
            "PharmGKB Knowledgebase<br/>(Stanford & NIH/NIGMS)",
            "Basis data farmakogenomik<br/>(API ClinPGx)",
            "> 700 pedoman obat-gen<br/>kurasi haplotipe alel",
            "DIPAKAI KODE: tabel fungsi haplotipe alel (ClinPGx/CPIC) di delta_calibration.json",
            "https://www.clinpgx.org/downloads",
            "Unduh data PGx",
            None, None
        ),
        (
            "8",
            "CredibleMeds QTDrugs<br/>(AZCERT Reference List)",
            "Registri kardiotoksisitas<br/>(portal kesehatan)",
            "> 200 obat berisiko pemanjangan<br/>interval QTc / TdP",
            "Daftar obat dimasukkan manual ke crediblemeds_qtc.json; bobot QTc konstanta manual",
            "https://crediblemeds.org/index.php/drugsearch",
            "crediblemeds.org/drugsearch",
            None, None
        ),
        (
            "9",
            "MIMIC-IV Clinical Database<br/>(MIT & PhysioNet)",
            "EHR pasien<br/>(akses terkredensial)",
            "> 70.000 pasien rawat inap;<br/>laboratorium dan serum kreatinin",
            "TIDAK DIPAKAI: tidak ada kode yang membaca MIMIC-IV; formula eGFR tidak divalidasi dengan data ini (rencana)",
            "https://physionet.org/content/mimiciv/",
            "physionet.org/content/mimiciv",
            None, None
        ),
        (
            "10",
            "ChEMBL Database 34<br/>(EMBL-EBI)",
            "Bioaktivitas molekuler<br/>(data terbuka, CC-BY-SA)",
            "> 2,4 juta senyawa<br/>15 juta nilai Ki / IC50",
            "TIDAK DIPAKAI kode saat ini (rencana riset lanjutan)",
            "https://ftp.ebi.ac.uk/pub/databases/chembl/",
            "Unduh ChEMBL FTP",
            None, None
        ),
        (
            "11",
            "TwoSides Database<br/>(Columbia Univ / Tatonetti Lab)",
            "Efek samping fenotipik<br/>(MedDRA)",
            "1.318 efek samping spesifik<br/>63.473 kombinasi obat",
            "TIDAK DIPAKAI kode saat ini (rencana)",
            "https://dataverse.harvard.edu/api/access/datafile/4139574",
            "Unduh twosides.csv",
            "http://tatonettilab.org/resources/nsides/",
            "tatonettilab.org"
        ),
        (
            "12",
            "KNApSAcK & Supp.AI<br/>(interaksi obat-herbal)",
            "Interaksi jamu/herbal<br/>(akses terbuka)",
            "Konstituen fitokimia bioaktif<br/>(kurkumin, jahe, dll)",
            "Nilai herbal dimasukkan manual ke herbal_interactions.json (bobot manual)",
            "http://www.knapsackfamily.com/KNApSAcK_Family/",
            "knapsackfamily.com",
            None, None
        ),
        (
            "13",
            "PubChem Compound<br/>(NCBI/NIH)",
            "Repositori kimia publik<br/>(domain publik)",
            "> 115 juta molekul<br/>(canonical SMILES)",
            "Rujukan sumber struktur; tidak dibaca kode",
            "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/",
            "Unduh PubChem FTP",
            None, None
        ),
        (
            "14",
            "Repositori GitHub PharmaGNN<br/>(proyek tim mahasiswa)",
            "Kode sumber terbuka<br/>(lisensi MIT)",
            "Pipeline lengkap dan notebook;<br/>687 tes lulus, ekspor ONNX FP32",
            "Implementasi penuh model, dataset, dan serving",
            "https://github.com/KennyUMN/molecular-gnn-ddi/archive/refs/heads/main.zip",
            "Unduh kode ZIP",
            "https://github.com/KennyUMN/molecular-gnn-ddi",
            "github.com/KennyUMN/molecular-gnn-ddi"
        ),
        (
            "15",
            "File kalibrasi delta klinis<br/>(artefak repositori)",
            "Data kalibrasi JSON<br/>(internal)",
            "Hasil FAERS (usia) dan tabel alel CPIC;<br/>bobot lain manual",
            "DIPAKAI KODE: ln ROR usia dan tabel alel; belum divalidasi terhadap luaran klinis",
            "https://raw.githubusercontent.com/KennyUMN/molecular-gnn-ddi/main/data/delta_calibration.json",
            "Unduh delta_calibration.json",
            None, None
        ),
        (
            "16",
            "Stanford BioSNAP ChCh-Miner<br/>(Drug-Drug Interaction Graph)",
            "Graf jaringan DDI<br/>(akses terbuka)",
            "48.514 interaksi DDI<br/>terverifikasi DrugBank",
            "Diunduh oleh data/download_dataset.py; tidak dibaca pelatihan atau evaluasi",
            "https://snap.stanford.edu/biodata/datasets/10001/files/ChCh-Miner_durgbank-chem-chem.tsv.gz",
            "Unduh ChCh-Miner (.tsv.gz)",
            None, None
        )
    ]

    for item in datasets:
        no, name, kat, skala, peran, u1, d1, u2, d2 = item
        link_str = f'<a href="{u1}"><font color="#0000EE"><u>{d1}</u></font></a>'
        if u2:
            link_str += f'<br/><a href="{u2}"><font color="#0000EE"><u>{d2}</u></font></a>'
        row = [
            Paragraph(no, tc_bold),
            Paragraph(name, tc_bold),
            Paragraph(kat, tc_style),
            Paragraph(skala, tc_style),
            Paragraph(peran, tc_style),
            Paragraph(link_str, tc_style)
        ]
        rows.append(row)

    col_widths = [18, 108, 88, 104, 120, 117] # total = 555 pt (A4 width 595.27 - 40 margin = 555.27 pt)
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#D9D9D9")),
        ('ALIGN', (0,0), (0,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 2.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2.5),
        ('LEFTPADDING', (0,0), (-1,-1), 3),
        ('RIGHTPADDING', (0,0), (-1,-1), 3),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#000000")),
    ]))

    story.append(table)
    doc.build(story)

    # Verifikasi dengan PyMuPDF
    pdf = pymupdf.open(output_pdf_path)
    page_count = len(pdf)
    total_links = sum(len(p.get_links()) for p in pdf)
    print(f"Generated {output_pdf_path}: {page_count} page(s), {total_links} clickable links.")
    return page_count, total_links

if __name__ == "__main__":
    pdf_path_1 = os.path.join(PROJECT_DIR, "Tabel_Dataset_DDI_PharmaGNN.pdf")
    pdf_path_2 = os.path.join(PROJECT_DIR, "PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf")
    
    p1, l1 = build_pdf(pdf_path_1)
    p2, l2 = build_pdf(pdf_path_2)

    # Sync to Downloads
    shutil.copy2(pdf_path_1, os.path.join(DOWNLOADS_DIR, "Tabel_Dataset_DDI_PharmaGNN.pdf"))
    shutil.copy2(pdf_path_2, os.path.join(DOWNLOADS_DIR, "PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf"))

    # Sync to Brain
    _mirror(pdf_path_1, "Tabel_Dataset_DDI_PharmaGNN.pdf")
    _mirror(pdf_path_2, "PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf")
    print("Files successfully synced to Downloads and Brain!")
