# Archive (Frozen — Do Not Edit)

> **Catatan untuk agent & kontributor:** Seluruh isi folder `archive/` berstatus **beku (frozen)**. Mata kuliah IF542 (UTS/UAS) sudah selesai; fokus aktif repositori ini hanya pada penyusunan, verifikasi, submisi, dan publikasi manuskrip **JMIR Bioinformatics and Biotechnology** di [`paper/jmir/`](../paper/jmir/). **Jangan menyunting, memperbaiki, menyinkronkan jumlah tes, atau membangun ulang berkas di dalam `archive/`** kecuali diminta secara eksplisit oleh pemilik proyek.

Folder ini menampung seluruh artefak non-aktif (presentasi progres ke dosen, slide UTS/UAS, pengumpulan tugas kuliah, laporan progres, generator sekali pakai, dan draf jurnal pesaing yang sudah tidak dipakai). Tidak ada berkas yang dihapus; semuanya dipindahkan agar ruang kerja tetap rapi dan terfokus pada publikasi JMIR.

## Struktur

### `presentation/`
Seluruh slide presentasi kelas, presentasi progres ke dosen, naskah presentasi, panduan belajar, dan video demo (asal: `presentation/`):
- `progress_pak_david/` — dek presentasi progres & skrip 1-on-1 untuk Dr. David Agustriawan
- `uts/` — slide, PDF, PPTX, naskah, dan demo UTS
- `uas/`, `uas_kelas/`, `uas_kelas_html/` — dek presentasi UAS dan versi kelas HTML
- `prototype_video/` — skrip render dan video demo prototipe (direktori `frames_*` dan `verify_mid_frame.png` di-*gitignore*)
- `canva_20_slide/`, `panduan_belajar/` *(gitignored)* — skrip slide Canva 20-slide dan panduan belajar UAS lokal
- `index.html`, `PharmaGNN_Progress_Presentation_Slides.pdf`

### `uas_submission/` *(gitignored)*
Bundel pengumpulan akhir UAS mata kuliah IF542 beserta generator dan evaluasi *peer review* lokal (asal: `submission/`):
- `PharmaGNN_IF542_Final_Submission/`, `PharmaGNN_IF542_Final_Submission.zip`
- `Peer_Review_Evaluation_Kelompok5_PharmaGNN.{docx,pdf}`, `PharmaGNN_UAS_Final_Pipeline.ipynb`, `PharmaGNN_UAS_Presentasi_Canva.pdf`
- `build_peer_review_docx.py`, `build_submission_zip.py`, `build_uas_notebook.py`

### `progress_parts/`
Tujuh bagian laporan progres IF542 beserta PDF dan skrip generatornya (asal: `docs/progress_parts/`):
- `01_dataset_eda` hingga `07_table_riset_gap` (`.md`, `.pdf`, `generate_*.py`, `eval_curves_chart.png`)

### `legacy_papers/`
Draf manuskrip untuk venue lain yang sudah tidak dikejar (target tunggal sekarang adalah `paper/jmir/`) beserta dokumen/gambar lama di `paper/`:
- `csbj/` — draf *Computational and Structural Biotechnology Journal*
- `elsevier/` — draf *Computational Biology and Chemistry* (Elsevier) & `AUDIT_AND_VENUE_BRIEF.md`
- `ieee/` — draf konferensi IEEE
- `scientific_reports/` — draf *Scientific Reports*
- `draft_manuscript.md`, `PRESENTASI_PROGRESS_DEEP_LEARNING.md`, `Q1_DDI_BENCHMARK_COMPILATION_AND_COMPARISON.md`, `PharmaGNN_Q1_Comparative_Benchmark_Report.pdf`, `validasi_eksternal.html`
- `empirical_training_curves.png`, `scaffold_leakage_diagram.png`, `split_generalization_comparison.png`

### `progress_deliverables/`
Laporan progres, PDF, PPTX, HTML, notebook, dan dokumen pengumpulan IF542 sebelumnya:
- `LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.{md,pdf}`
- `PRESENTASI_PROGRESS_DEEP_LEARNING.md`, `presentation_slides.html`
- `PharmaGNN_Comprehensive_Project_Guide.pdf`
- `PharmaGNN_DDI_Master_Pipeline.ipynb`
- `PharmaGNN_Katalog_Dataset_dan_Tautan_Akses_IF542.pdf`
- `PharmaGNN_Presentasi_Progres_IF542.pptx`
- `PharmaGNN_Progress_Presentation_Slides.pdf`
- `PharmaGNN_Q1_Comparative_Benchmark_Report.pdf`
- `PharmaGNN_Validasi_Tingkat_Kemungkinan_Interaksi.pdf`
- `Q1_DDI_BENCHMARK_COMPILATION_AND_COMPARISON.md`
- `Tabel_Dataset_DDI_PharmaGNN.pdf`
- `PATIENT_DATASETS.md`, `PROBLEM_LIST.md`

### `generators/`
Skrip generator PDF/PPTX/ZIP/notebook sekali pakai yang menghasilkan deliverable progres di atas:
- `build_full_zip.py`, `update_submission_zip.py`
- `build_master_notebook.py`, `execute_master_notebook.py`
- `build_openslide_presentation.py`, `verify_presentation.py`
- `generate_comprehensive_project_guide_pdf.py`
- `generate_dataset_catalog_pdf.py`
- `generate_pdf_report.py`
- `generate_presentation_plots.py`
- `generate_progress_report_submission_pdf.py`
- `generate_slide_deck_pdf.py`
- `generate_table_only_pdf.py`
- `generate_threshold_validation_pdf.py`

### `deprecated_scripts/`
Skrip/artefak lama yang sudah digantikan atau tidak lagi dirujuk pipeline aktif:
- `build_presentation_deck.py` — deprecated, digantikan oleh `build_openslide_presentation.py`
- `kaggle_notebook.ipynb` & `generate_notebook.py` — demo 30 pasangan (audit NB-01), digantikan oleh `PharmaGNN_DDI_Master_Pipeline.ipynb`
- `Tabel_Dataset_DDI_PharmaGNN.png` — pratinjau raster lama yang tidak dirujuk dokumen maupun kode
- `dispatch_telegram.py` & `dispatch_presentation_telegram.py` *(gitignored)* — skrip kirim Telegram lokal sekali pakai (HYG-01)

### `unrelated_ecg_project/` *(gitignored)*
Berkas dari proyek lain (Lead-Attention / NC-GAT ECG, catatan audit HYG-05/HYG-16) dan berkas scratch awal:
- `AUDIT_REPORT_LEAD_ATTN_ECG.md`, `best_lead_attn_model.pt`, `nc_gat_kaggle.py`, `train_rescue_kaggle.py`
- `scratch_docx.txt`, `scratch_pptx.txt`
- `docs/lead_attn_ecg_architecture.{html,png,svg}` (asal: `docs/`)
- `archify/architecture-lead-attn-ecg-20261004/` (asal: `.archify/`)

### `scratch_probes/` *(gitignored)*
Skrip percobaan layout ReportLab sekali pakai dan hasil render ujinya:
- `test_render_table.py`, `test_table_layout.py`, `test_portrait.pdf`, `test_portrait.png`

### `legacy_bundles/` *(gitignored)*
Bundel pengumpulan progres lama dan salinan duplikat Finder:
- `PharmaGNN_Laporan_Progres_IF542/`, `PharmaGNN_Laporan_Progres_IF542 2/`, `PharmaGNN_Laporan_Progres_IF542.zip`

### `legacy_runs/` *(gitignored)*
Artefak run Kaggle 15-epoch lama yang sudah digantikan oleh `runs_kaggle/`:
- `kaggle_artifacts/`
