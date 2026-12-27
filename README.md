# 🧬 PharmaGNN: Substructure Cross-Attention GNN untuk Drug-Drug Interaction

> **Bahasa:** **Bahasa Indonesia** · [English](README.en.md)

> **Final Project — IF542 Deep Learning (3 SKS)**  
> **Universitas Multimedia Nusantara (UMN) — Semester Ganjil 2026/2027**  
> **Dosen Pengampu:** Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.  
> **Evaluation Weight:** 50% Final Grade  
> **Anggota Kelompok:**  
> 1. Amanda Aliyah (00000135964)  
> 2. Aisha Reissani Sopyan (00000136172)  
> 3. Kenny Valent Winalda Sembiring (00000136177)  
> 4. Vaurolla Az Zahra (00000139045)  
>
> **Repositori:** https://github.com/KennyUMN/molecular-gnn-ddi  

[![Architecture Diagram](https://img.shields.io/badge/Architecture-Animated%20Trace-8B5CF6?style=for-the-badge&logo=github-actions)](docs/architecture.gif)
[![JMIR Manuscript PDF](https://img.shields.io/badge/JMIR%20Manuscript-PDF%20Proof-0284C7?style=for-the-badge&logo=adobe-acrobat-reader)](paper/jmir/PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.pdf)
[![Coursework Archive](https://img.shields.io/badge/Archive-Slides%20%26%20Coursework-64748B?style=for-the-badge)](archive/README.md)
[![Test Suite](https://img.shields.io/badge/Tests-1065%20Passed-10B981?style=for-the-badge&logo=pytest)](tests/)

---

## 📌 Ringkasan Eksekutif & Pembaruan Arsitektur
**PharmaGNN** adalah framework Deep Learning hierarkis dua tahap (*Two-Stage Hierarchical GNN*) untuk memprediksi interaksi obat (*Drug-Drug Interaction* / DDI) langsung dari representasi graf kimiawi molekul 2D (SMILES), yang kemudian dipersonalisasi ke kondisi spesifik pasien di rumah sakit:

1. **Stage 1 (Pure Chemical GNN):**
   - Menggunakan **Dual-Branch GATv2** dengan *out-of-place scatter reduce* untuk memperbarui representasi **24 fitur atom** (indeks ikatan kimiawi *edge_index* saja — fitur ikatan tidak dipakai oleh layer GATv2).
   - **Substructure Pooling ($K=4$):** Mengelompokkan atom secara lunak (*soft clustering*) menjadi token farmakofor fungsional.
   - **Bi-Directional Cross-Attention:** Memodelkan interaksi kimiawi dua arah antar gugus aktif obat A dan obat B.
   - **Symmetric Commutative Fusion:** Menggabungkan representasi dengan selisih absolut $|A - B|$ dan perkalian Hadamard $A \odot B$ agar memenuhi hukum fisika komutatif: $f(A, B) \equiv f(B, A)$.
2. **Stage 2 (Patient Personalization Layer — Three-Tier Graceful Degradation):**
   - Menyesuaikan probabilitas kimiawi murni ($S_{\text{mol}}$) dengan faktor risiko pasien via pergeseran logit:
     $$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}\right)$$
   - **Tier 1 (Fallback):** Prediksi kimia murni saat data rekam medis tidak tersedia ($\Delta = 0$).
   - **Tier 2 (Demografis):** Penalti usia lanjut $\ge 65$ tahun ($\Delta_{\text{age}} = +0.4339$ = $\ln(\text{ROR})$ mentah endpoint *fatal* dari snapshot openFDA 2026-09-22, 6 pasangan obat, tanpa penyesuaian *confounder*), kehamilan ($+0.10$, konstanta tangan), gangguan fungsi hati ($+0.12$, hanya untuk `hepatic_impairment`; konstanta tangan).
   - **Tier 3:** Penalti ginjal linear $(1 - \text{eGFR}/90) \times 0.25$ (eGFR diberikan sebagai input), genotipe CYP450 / transporter ($+0.45$ poor, $+0.225$ intermediate; tabel fungsi alel dari ClinPGx/CPIC, bobot adalah konstanta tangan), risiko QTc ($+0.35$ / $+0.20$; disaring dengan berkas lokal CredibleMeds *known/possible risk* milik pengguna bila tersedia, atau dipertahankan secara konservatif tanpa penyaringan bila tidak tersedia — lihat `data/THIRD_PARTY_DATA.md`), dan interaksi Jamu/herbal ($\le 0.40$, cocok nama persis).
   - **Status validasi:** bobot Stage 2 adalah konstanta tangan atau hasil kalibrasi kasar, **belum divalidasi** terhadap data luaran pasien mana pun, dan tidak ada metrik Stage 2 di `runs_kaggle/`. Penalti usia, kehamilan, hati, ginjal, dan PGx berlaku untuk **pasangan obat apa pun** (tidak bergantung pada pasangan); hanya penalti QTc yang disaring oleh pasangan obat.

---

## 🗺️ Diagram Arsitektur

![Diagram arsitektur PharmaGNN: pipeline training Stage 1 (GATv2, ekspor ONNX) dan serving API dengan personalisasi Tier 1-3](docs/architecture.gif)

> Diagram dibuat langsung dari kode repositori pada revisi `3209e25`; animasi menelusuri alur dari build dataset → training → ekspor ONNX → serving API. Jalur **Offline** menghasilkan `best_model.pt` dan `molecular_gnn_ddi.onnx`; jalur **Serving** adalah runtime yang dilayani `api/app.py` di `:8080`.
>
> Versi diam: [`docs/architecture.png`](docs/architecture.png) · interaktif (tema terang/gelap, search, zoom, export): [`docs/architecture.html`](docs/architecture.html)

---

## 📚 Ekosistem 12 Dataset Penelitian

| No | Nama Dataset | Sumber / Lisensi | Peran dalam Pipeline | Skala Data / Entitas |
|:--:|:---|:---|:---|:---|
| 1 | **TDC DrugBank DDI** | Therapeutics Data Commons | Dataset primer training Stage 1 | 382.804 pasangan (1.706 obat, seed 42) |
| 2 | **PubChem Compound / ChEMBL SMILES** | NIH / EMBL-EBI Open Access | Struktur kanonikal & rumus 2D | 1.706 molekul terstandarisasi |
| 3 | **RDKit Topological Graph** | Open-source Chemoinformatics | Ekstraksi fitur atom & indeks ikatan | 24 fitur atom (tanpa fitur ikatan) |
| 4 | **ChEMBL 34 / BindingDB** ❌ | EMBL-EBI / UCSD | *Rencana:* afinitas basah kuantitatif ($K_i, IC_{50}$) — **belum diimplementasikan** (nol kode/artefak) | — |
| 5 | **FDA FAERS** | US FDA Spontaneous Reports | Kalibrasi penalti demografis Tier 2 | 6 pasangan obat: 29.096 laporan berusia diketahui, 4.238 di antaranya fatal (`data/delta_calibration.json`) |
| 6 | **TwoSides** ⚠️ | Tatonetti et al. / Nature Biotech | **Dipakai sebagai validasi eksternal, bukan pelatihan.** 43.363 pasangan diuji; *yardstick* pra-spesifikasi **gagal** (DrugBank-known AUROC 0,5357 < 0,55) sehingga *outcome*-nya tidak informatif — label tersaturasi 98,9% positif dan volume laporan `log(n_ab)` sendirian memberi AUROC 0,8915. Klasifikasi multi-task efek samping tetap belum diimplementasikan. | `data/validate_twosides.py`, `data/twosides_validation.json` |
| 7 | **MIMIC-IV EHR** ⚠️ | PhysioNet / MIT (v3.1, credentialed) | Kalibrasi kasar `DELTA_HEPATIC` (interaction ln OR kematian rawat inap, 49.209 admisi ko-preskripsi vs 378.805 komparator): **0,266 [0,141; 0,391], diadopsi**. Kehamilan: n tidak cukup → tetap placeholder 0,10. Tidak disesuaikan (*unadjusted*), satu senter, **bukan validasi**. Data tidak ikut di repo. | `data/download_mimic.py`, `data/calibrate_mimic.py` |
| 8 | **CPIC Guidelines** | Clinical Pharmacogenetics Cons. | Aturan klinis penyesuaian dosis genetik | Pedoman Level A/B terstandarisasi |
| 9 | **PharmGKB** | NIH Pharmacogenomics KB | Knowledge graph genotipe-ke-fenotipe | *VKORC1, CYP2C9, SLCO1B1, DPYD, TPMT* |
| 10 | **Brenk Alerts (RDKit)** | Toksikologi Kimia Komputasi | Kamus gugus toksikofor reaktif | Katalog *unwanted-substructure* Brenk RDKit |
| 11 | **Panel SMARTS CYP450** ⚠️ | Literatur Biokimia & PDB | Pola substruktur pembanding Explainable AI — **bukan *ground truth***, lihat `AUDIT_REPORT.md` §6 | 10 pola SMARTS CYP450 (`src/explain.py`); skor motif-saja AUROC 0,574 |
| 12 | **HODDI (Higher-Order DDI)** ❌ | Literatur Polifarmasi 2024 | *Rencana:* ekstensi Hyper-Cross-Attention multi-obat — **belum diimplementasikan** (modul di notebook tidak terhubung ke training) | — |

> **Keterangan:** ❌ = dataset/klaim tanpa implementasi kode di repo ini (hanya rencana atau kutipan literatur). Baris tanpa ❌ terverifikasi ada di kode/artefak: TDC (dataset primer), PubChem/SMILES (mapping), RDKit Graph, FAERS (kalibrasi Tier 2), CPIC/PharmGKB (`calibrate_deltas.py`), Brenk/SMARTS (`explain.py`).

---

## 📊 Hasil Evaluasi Empiris Skala Penuh (Kaggle 2× Tesla T4 GPU)

Evaluasi dilakukan pada 382.804 pasangan obat dari benchmark TDC DrugBank di bawah tiga rezim pengujian ketat. **Urutan tabel ini disengaja:** angka utama proyek ini adalah cold-start dan scaffold, bukan random split. Random split dicantumkan terakhir karena sebagian besar nilainya dapat direproduksi oleh baseline yang tidak melihat satu atom pun (lihat catatan audit di bawah tabel).

| Rezim Pengujian Split | Jumlah Train | Jumlah Test | AUROC | AUPRC | Akurasi | F1-Score | Keterangan & Makna Ilmiah |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Inductive Cold-Start** (angka utama) | 261.359 | 3.333 | **0.7340 ± 0.0187** | **0.7247 ± 0.0235** | **66.70% ± 1.80** | **0.6609 ± 0.0187** | Obat pada test set tidak pernah muncul di train — rezim paling relevan secara klinis. Rata-rata ± sd atas **5 seed** (42–46), `--epochs 60 --patience 10`, split pasca-perbaikan kebocoran kembar struktural. Baseline ECFP4+XGBoost 5 seed pada split yang sama: 0.7234 ± 0.0027 → selisih +0.0106, Welch `t=1.255` lawan kritis 2.776 → **tidak signifikan** (`AUDIT_REPORT.md` §4.1.2). |
| **Bemis-Murcko Scaffold Disjoint** | 200.384 | 10.923 | **0.6693 ± 0.0281** | **0.6027 ± 0.0295** | **65.45% ± 2.14** | **0.4403 ± 0.0673** | Kerangka molekul test tidak pernah muncul di train. Rata-rata ± sd atas **5 seed** (42–46). Baseline ECFP4+XGBoost 5 seed 0.6566 ± 0.0071 → selisih +0.0127, Welch `t=0.979` → juga **tidak signifikan**. Perhatikan sd F1 0.0673 atas mean 0.4403: pada potongan ambang 0,5 bawaan, F1 di sini berderau 3,4× lebih besar daripada AUROC-nya. |
| **Random Split (Transductive)** ⚠️ | 305.766 | 38.488 | **0.9640 ± 0.0007** | **0.9632 ± 0.0008** | **89.61% ± 0.12** | **0.8991 ± 0.0011** | **Bukan ukuran generalisasi dan tidak dipakai sebagai angka utama.** Baseline derajat-obat-saja (tanpa satu atom pun) mencapai 0.8733 pada split yang sama, jadi skor ini **dapat** direproduksi sebagian besar tanpa kimia. Perhatikan apa yang itu tidak berarti: ketika pintasan derajat benar-benar dihapus (tabel struktur-keyed dengan negatif *degree-matched*, `AUDIT_REPORT.md` §2.4.1), baseline derajat jatuh 0.2143 sementara model hanya jatuh 0.0244 pada epoch yang sama — jadi pintasan itu **cukup**, bukan **diperlukan**, dan marjin model di atasnya tumbuh dari +0.0718 ke +0.2617. Rata-rata ± sd atas 5 seed (42-46); **ketiganya terpotong batas 60 epoch dengan val AUROC masih naik**, jadi ini batas bawah, bukan angka konvergen. sd 0.0007 adalah 27× lebih sempit daripada cold-start — tanda tugas yang mudah, bukan model yang stabil. |

> **Status audit (2026-11-16, lihat [`AUDIT_REPORT.md`](AUDIT_REPORT.md)).** Tiga koreksi berlaku atas tabel di atas.
> 1. **Baseline tanpa struktur diukur presisi, bukan "~0.88".** Baseline derajat obat saja (tidak memakai satu atom pun) mencapai AUROC **0.8733** pada random split, **0.5000** pada cold-start, dan **0.5000** pada scaffold. Jadi kontribusi kimia pada random split hanya sekitar 0.07 AUROC, sementara pada cold-start dan scaffold seluruh skor di atas 0.5 berasal dari struktur.
> 2. **Angka cold-start 0.7623 berasal dari split yang bocor.** Audit menemukan empat obat uji dengan struktur kanonik identik dengan obat latih (160 dari 3.493 pasangan uji); AUROC pada subset terkontaminasi 0.8208 versus 0.7590 pada sisanya. Setelah perbaikan (`_merge_structural_twins`), test set cold-start menjadi 3.333 pasangan dan checkpoint yang sama menghasilkan **0.7590**. **Ketiga rezim sudah dilatih ulang (19 November 2026) dengan kode pasca-audit pada split bersih**, dan tabel di atas memakai hasil itu: 5 seed untuk kedua split entitas, 3 seed untuk random. Artefak per seed di `runs_kaggle/seeds/`, agregat di [`runs_kaggle/seed_variance.json`](runs_kaggle/seed_variance.json). Checkpoint di `runs_kaggle/<split>/` tetap yang pra-pelatihan-ulang karena jalur penyajian dan koefisien kalibrasinya diukur terhadap berkas itu; angka tabel tidak lagi berasal darinya.
> 3. **Ekspor INT8 tidak gagal**; lihat bagian kuantisasi di bawah.
>
> **Tabel pembanding: dataset yang dibangun ulang dengan kunci struktur (19 November 2026, `AUDIT_REPORT.md` §2.4, §2.4.1).** Tabel yang dikirim memakai kunci accession DrugBank dan negatif seragam, yang meninggalkan tiga cacat: 580 pasangan kimia identik berlabel **bertentangan**, 17 "interaksi" yang sebenarnya satu molekul dengan dirinya sendiri, dan frekuensi obat yang masih memprediksi label. [`data/rebuild_structure_keyed_dataset.py`](data/rebuild_structure_keyed_dataset.py) membangun tabel kedua yang nol untuk ketiganya, dengan baseline derajat-saja turun 0.8852 → **0.6709**. Dilatih ulang di sana (artefak di `runs_kaggle/seeds_structkeyed/`, agregat [`runs_kaggle/seed_variance_structkeyed.json`](runs_kaggle/seed_variance_structkeyed.json)):
>
> | Rezim | n uji | Tabel dikirim | Tabel struktur-keyed |
> |:---|:---:|:---:|:---:|
> | Cold-start | 3.469 | 0.7340 ± 0.0187 (5 seed) | **0.6967 ± 0.0162** (5 seed) |
> | Scaffold | 8.871 | 0.6693 ± 0.0281 (5 seed) | **0.6260 ± 0.0087** (5 seed) |
> | Random ⚠️ | 37.291 | 0.9640 ± 0.0007 (60 ep) | **0.9330 ± 0.0033** (40 ep) |
>
> Angkanya lebih rendah, dan itu yang diharapkan: tabel baru adalah tugas yang lebih jujur. Sebaran scaffold justru **menyempit 3×** (sd 0.0281 → 0.0087), jadi rezim tersulit proyek ini menjadi yang paling stabil begitu pasangan ganda dibuang. Tabel ini belum dijadikan tabel utama karena memindahkannya berarti mengganti setiap angka terbit, melatih ulang jalur yang dilayani beserta koefisien Platt-nya, dan menerbitkan ulang setiap PDF — keputusan pemilik proyek, dengan angkanya kini lengkap. Satu catatan reproduksibilitas yang keluar dari sini: split scaffold pada tabel baru **berbeda antar versi rdkit** (2025.09.3 memberi 199.496 baris latih, 2025.09.6 memberi 199.369), jadi versi rdkit harus dilaporkan bersama angka scaffold mana pun.

Metrik kalibrasi (`runs_kaggle/eval_metrics.json`, dihitung ulang oleh [`evaluate_checkpoints.py`](evaluate_checkpoints.py) dari `test_predictions.npz`):

| Split | Brier | RSE | R² | MAE | ECE (10 bin) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Random | 0.0912 | 0.3649 | 0.6351 | 0.1805 | 0.0316 |
| Cold-Start | 0.2235 | 0.8942 | 0.1058 | 0.3413 | 0.1410 |
| Scaffold | 0.2526 | 1.0408 | -0.0408 | 0.3860 | 0.1537 |

> **Apa arti ECE itu pada pita yang dilihat pengguna (audit 2026-11-16, `runs_kaggle/calibration_audit.json`):** `likelihood_band()` memetakan p ≤ 0,4 ke `"Safe"`. Laju positif **sebenarnya** di dalam pita itu adalah 7,1% pada random, tetapi **31,8%** pada cold-start dan **33,1%** pada scaffold — dan pada scaffold pita "Safe" menelan 71,9% seluruh test set. Untuk obat yang belum pernah dilihat model, `"Safe"` berarti "kira-kira satu dari tiga tetap berinteraksi". Kesalahan kalibrasi terburuk per bin mencapai 0,3027 (cold-start), dan Brier scaffold (0,2526) lebih buruk daripada menebak laju dasar (0,2427). Regresi isotonik menurunkan ECE ke 0,0 (in-sample, jadi batas atas optimistis) dan Brier cold-start ke 0,1954, sehingga miskalibrasi ini sebagian besar monoton dan dapat diperbaiki pasca-hoc dari *validation set* — belum dipasang. Rinci di `AUDIT_REPORT.md` §7.2.

> R² di sini didefinisikan $1 - \text{Brier}/\text{Var}(y) = 1 - \text{RSE}$, sehingga bukan bukti independen. Tingkat positif test berbeda per split (0.499 / 0.415 / 0.505). Angka di atas seed 42. Tiga seed (42/43/44) pada `patience 4`: cold-start AUROC 0.7559 ± 0.0065, scaffold 0.6792 ± 0.0163 — **tetapi sebaran sempit itu artefak early stopping**. Pelatihan ulang 2026-11-16 dengan `patience 10` memberi cold-start 0.7340 ± 0.0187 dan scaffold 0.6693 ± 0.0281 atas 3 seed. **Sweep 5 seed (19 November 2026, `runs_kaggle/seed_variance.json`) menggantikan keduanya sebagai angka yang dilaporkan: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281, random 0.9640 ± 0.0007 atas 3 seed.** Perbandingan 3 versus 5 seed itu sendiri temuannya: sd cold-start **menyempit separuh** karena sd dari n=3 didominasi satu outlier (seed 43 di 0.6986), sementara sd scaffold **melebar 1.7×** sehingga `± 0.0163` yang terdokumentasi untuk scaffold juga tidak andal (`AUDIT_REPORT.md` §8.3.1). Baseline ECFP4 + XGBoost pada split lama: random 0.8864, cold-start 0.7320, scaffold 0.6590 (`runs_kaggle/baseline_ecfp4_xgb.json`). **Dihitung ulang pada split bersih dengan 5 seed (`runs_kaggle/baseline_ecfp4_xgb_seeds.json`): cold-start 0.7234 ± 0.0027, scaffold 0.6566 ± 0.0071.** Perbandingan simetris 5 seed di kedua sisi dengan uji Welch: cold-start +0.0106 (`t=1.255`), scaffold +0.0127 (`t=0.979`), keduanya melawan nilai kritis 2.776 — **tidak signifikan**, dengan margin lebar. Jadi pada obat yang belum pernah dilihat maupun kerangka yang belum pernah dilihat, GNN belum terbukti mengalahkan Morgan fingerprint + XGBoost (`AUDIT_REPORT.md` §4.1.2). Nilainya terletak pada komplementaritas: korelasi galat kedua model hanya 0.51–0.69, dan ansambelnya mengalahkan masing-masing (§11.2).

### Epoch yang benar-benar dijalankan

| Split | Epoch dijalankan | Epoch terbaik (val AUROC) | Status |
|:---|:---:|:---:|:---|
| Random | 30 (batas `--epochs 30`) | 30 (val AUROC 0.9493) | **Terhenti oleh batas epoch saat masih membaik; belum konvergen** |
| Scaffold | 7 | 3 (val AUROC 0.7087) | *Early stop* (patience 4) |
| Cold-Start | 24 | 20 (val AUROC 0.7321) | *Early stop* (patience 4) |

Hyperparameter (`kaggle_train.py`, `src/model.py`): AdamW lr 1e-3 wd 1e-4, `ReduceLROnPlateau(mode=max, factor=0.5, patience=1)` pada val AUROC, *early stop* patience 4, BCEWithLogits, batch 256, hidden 64, 3 layer GATv2, dropout 0.15; 118.021 parameter. Torch 2.10.0+cu128, Kaggle 2x T4 (satu GPU per run).

### Cara mereproduksi run Kaggle

Dari `runs_kaggle/logs/gpu0_chain.log` dan `gpu1_chain.log` (perintah persis yang dijalankan `kaggle_run.py`, dataset dibangun dulu oleh `data/build_tdc_dataset.py`):

```bash
# GPU 0 (random lalu cold_start)
CUDA_VISIBLE_DEVICES=0 python -u kaggle_train.py --split random     --data data/tdc_drugbank_ddi.csv --epochs 30 --workers 2 --out runs/random
CUDA_VISIBLE_DEVICES=0 python -u kaggle_train.py --split cold_start --data data/tdc_drugbank_ddi.csv --epochs 30 --workers 2 --out runs/cold_start
# GPU 1
CUDA_VISIBLE_DEVICES=1 python -u kaggle_train.py --split scaffold   --data data/tdc_drugbank_ddi.csv --epochs 30 --workers 2 --out runs/scaffold
```

Argumen lain memakai default (`--seed 42 --patience 4 --batch_size 256 --lr 1e-3 --hidden_dim 64 --layers 3`). Berkas `data/tdc_drugbank_ddi.csv` (68 MB) tidak ada di GitHub; bangun ulang dengan `python data/build_tdc_dataset.py` (butuh PyTDC).

> Angka akurasi/AUROC/AUPRC/F1 di atas diambil dari artefak run Kaggle 2×T4 terakhir: [`runs_kaggle/random/summary.json`](runs_kaggle/random/summary.json), [`runs_kaggle/scaffold/summary.json`](runs_kaggle/scaffold/summary.json), [`runs_kaggle/cold_start/summary.json`](runs_kaggle/cold_start/summary.json). (Berbeda dari berkas lama `kaggle_artifacts/*_summary.json` yang berasal dari run 15 epoch sebelumnya.)

> ⚠️ **Akurasi dan F1 di atas adalah potongan ambang 0,5 yang belum pernah di-*tuning*** (`src/utils.py:59`, dan semua pemanggil memakai nilai bawaan itu). Pada split entitas, ambang itu bukan ambang yang tepat: audit 8.11 mengukur bahwa ambang yang dipilih di *validation* (0,16 untuk cold-start, 0,18 untuk scaffold) menaikkan F1 cold-start 0,6658 → 0,7136 dan scaffold 0,4691 → 0,5632, sambil menurunkan akurasi 0,021 dan 0,059 — jadi angka F1 yang dilaporkan **merendahkan** model dan angka akurasinya melebihkan titik operasi yang bisa dipakai. Pada split random ambang 0,5 praktis optimal (+0,0002 F1). Karena itu **hanya AUROC yang sebanding antar makalah**; F1 hanya bisa dibandingkan jika ambangnya ikut dilaporkan. Rinciannya di [`runs_kaggle/decision_threshold.json`](runs_kaggle/decision_threshold.json).

> **Rencana (belum diimplementasikan, belum diukur):** fitur afinitas enzim ($K_i / IC_{50}$) dari ChEMBL; target AUROC Cold-Start >0.82 adalah hipotesis (lihat MASTER_PROJECT_SPECIFICATION.md §9).

---

## ⚡ Profil Komputasi Edge Deployment & Analisis Kuantisasi

Model diekspor ke ONNX FP32 dan diukur di laptop dev. **Belum ada aplikasi mobile**: API (`api/app.py`) menyajikan model lewat PyTorch di server, dan klien web (`api/mock_mobile_client.html`) hanyalah halaman simulasi yang dilayani API itu.
* **Binary Format:** ONNX Opset 18 (FP32).
* **Ukuran Binary:** **815.4 KiB** (`runs_kaggle/random/molecular_gnn_ddi.onnx`, SHA256 `164bb1b2701b0db29babcff5c61400d97247fe25ba92334a3ac88eb00cfd734b`). **Berkas ONNX/`.pt` tidak ada di GitHub** (di-*gitignore*); tersedia lokal di mesin penulis atau dihasilkan ulang dengan `python -m src.export_onnx --checkpoint runs/random/best_model.pt --output molecular_gnn_ddi.onnx` dari checkpoint hasil training. Rilis GitHub belum dibuat.
* **Latensi Inferensi CPU:** **~0.21 ms per pasangan obat** pada ONNX Runtime FP32, CPU satu *thread*, Mac dev Apple Silicon (arm64) (≈4.800 pasangan per detik). Diukur oleh [`bench_onnx_latency.py`](bench_onnx_latency.py) → [`runs_kaggle/onnx_latency.json`](runs_kaggle/onnx_latency.json) (0.2053 / 0.2092 / 0.2061 ms). Sejak 19 Desember 2026 `api/app.py` **melayani berkas ONNX yang diukur itu juga** (`DDI_STAGE1_RUNTIME=torch` mengembalikannya ke PyTorch), jadi angka latensi di atas menggambarkan artefak yang benar-benar dipakai API, bukan ekspor terpisah. Saat memuat, API membandingkan probabilitas ONNX terhadap *checkpoint*-nya pada satu pasangan uji di kedua urutan dan **menolak** berkas ONNX yang selisihnya >1e-4 (terukur 4,2e-07), lalu jatuh kembali ke PyTorch — pelindung terhadap ONNX hasil ekspor bobot lain (audit §8.9). Setiap respons membawa `stage1_runtime` (`onnxruntime` / `pytorch`). Atribusi atom tetap PyTorch karena ONNX tidak menyimpan gradien. Latensi API ujung-ke-ujung (setelah *warm-up*) ~6-8 ms. Angka itu adalah inferensi ONNX saja pada pasangan 36 atom (di bawah median dataset, yang 48 atom). Pengukuran atas 300 pasangan nyata (audit §3.2, `runs_kaggle/latency_distribution.json`): inferensi rata-rata 0.2305 ms / p95 0.3153 ms / maks 0.8133 ms (pasangan 260 atom), featurization RDKit rata-rata 0.4093 ms / p95 0.6826 ms, **ujung-ke-ujung p95 ~1.11 ms** ditambah pemanasan RDKit sekali ~0.22 s pada panggilan pertama. Semuanya masih jauh di bawah anggaran <15 ms.
* **Presisi Numerik:** Selisih output PyTorch vs ONNX Runtime tercatat pada log run: **$5.81 \times 10^{-7}$** (random), **$5.22 \times 10^{-8}$** (scaffold), **$2.24 \times 10^{-8}$** (cold-start) — semuanya lulus ambang parity $10^{-4}$.
* **Kuantisasi INT8 (berhasil setelah audit; lihat `AUDIT_REPORT.md` §3):**
  - `onnx_int8_ok = false` di setiap `summary.json` **bukan** kegagalan kuantisasi. Penyebabnya adalah `INT8_SIZE_BUDGET_KB = 60.0` di `src/export_onnx.py` — konstanta tanpa sumber yang berada di bawah ukuran bobot model itu sendiri, sementara anggaran di spesifikasi (§7.1) adalah 1 MB. Setelah anggaran dikoreksi, ketiga run terkuantisasi ke **502.7 KB**.
  - Yang memang rusak adalah artefak lama `models/molecular_gnn_ddi_int8.onnx` (518.3 KB), hasil graf jit-trace yang sudah diganti: ONNX Runtime menolaknya dengan `Node (node_linear_7_MatMul_quant) Op (MatMulInteger) [ShapeInferenceError]`. Pada graf `dynamo=True` yang dipakai sekarang, error itu tidak muncul.
  - Paritas INT8 vs FP32 diukur pada test set penuh: AUROC random 0.94923 vs 0.94923, scaffold 0.66062 vs 0.66052, cold-start 0.75892 vs 0.75897. Selisih AUPRC terbesar 0.0003; label flip pada ambang 0.5 di bawah 0.51%.
  - Angka atribusi di bawah tetap berasal dari **simulasi bobot INT8 di PyTorch** (`emulate_int8_weights`, hanya *fake-quant* bobot), bukan dari biner INT8: pada 200 pasangan uji (400 vektor atribusi), Spearman $\rho$ rata-rata FP32 vs simulasi **0.9755** (random; p05 0.936, min 0.808), **0.9852** (scaffold; min 0.50), **0.9781** (cold-start; min 0.4985); *Jaccard* Top-5 rata-rata **0.8378** / **0.9343** / **0.8504**. Rata-rata melewati ambang $\rho \ge 0.85$, tetapi ada pasangan individual dengan $\rho$ rendah.

---

## 📂 Struktur Repositori & Berkas Utama

```
molecular-gnn-ddi/
├── PharmaGNN_DDI_Master_Pipeline.ipynb  # Master Jupyter Notebook 15 Bagian Lengkap
├── MASTER_PROJECT_SPECIFICATION.md      # Spesifikasi Teknis & Teori Komprehensif
├── README.md                            # Dokumentasi ringkasan repositori (Bahasa Indonesia)
├── README.en.md                         # Dokumentasi ringkasan repositori (English)
├── pytest.ini                           # testpaths=tests; `pytest` polos dari akar repo berfungsi
├── requirements.txt                     # Dependensi yang dapat dipasang (PyTDC==1.0.0, setuptools<81)
├── data/
│   ├── download_dataset.py              # Skrip pengunduh data TDC & preprocessing
│   └── sample_ddi.csv                   # Dataset pilot klinis terverifikasi
├── src/
│   ├── dataset.py                       # Ekstraktor graf molekuler RDKit (24 fitur atom; edge_index tanpa fitur ikatan)
│   ├── model.py                         # Dual-Branch GATv2 + Cross-Attention
│   ├── explain.py                       # Engine saliency gradien (vanilla gradient saliency) + anotasi SMARTS CYP450 (pembanding, bukan validator)
│   ├── export_onnx.py                   # Modul ekspor ONNX FP32
│   └── utils.py                         # Metrik evaluasi, split, & early stopping
├── runs_kaggle/                         # Artefak run training riil GPU T4 (sumber angka benchmark README)
│   ├── random/       {best_model.pt, history.json, summary.json, molecular_gnn_ddi.onnx}
│   ├── scaffold/     {best_model.pt, history.json, summary.json, molecular_gnn_ddi.onnx}
│   ├── cold_start/   {best_model.pt, history.json, summary.json, molecular_gnn_ddi.onnx}
│   └── logs/                            # Log training + parity ONNX per rezim
├── kaggle_artifacts/                    # Arsip run Kaggle 15-epoch sebelumnya (angka benchmark lama)
│   ├── random_best_model.pt
│   ├── scaffold_best_model.pt
│   ├── cold_start_best_model.pt
│   ├── random_summary.json
│   ├── scaffold_summary.json
│   └── cold_start_summary.json
├── api/
│   ├── app.py                           # Microservice REST API (PyTorch GNN Stage 1 + personalisasi Stage 2)
│   └── mock_mobile_client.html          # Simulator aplikasi smartphone IF570
├── paper/
│   └── jmir/                            # Manuskrip aktif JMIR Bioinformatics and Biotechnology (builder, angka, figur, paket submit)
├── archive/                             # Arsip beku presentasi, laporan progres, UAS, dan draf jurnal lama (lihat archive/README.md)
└── tests/
    ├── test_full_suite.py               # Unit test & overfit learning capacity (12 tes)
    ├── test_pipeline.py                 # Pengujian integrasi pipeline & adversarial (36 tes)
    ├── test_personalization_extended.py # Pengujian CredibleMeds QTc, Jamu, SLCO1B1 & HLA-B (6 tes)
    └── test_audit_stage2_fixes.py       # Regresi perbaikan audit Stage 2 / API (17 tes)
```

> Total 1065 unit test (`make check` / `pytest -q`): seluruh tes lulus bila artefak lokal (checkpoint `runs_kaggle/random/best_model.pt`, dataset penuh) ada. Pada *clone* segar dari GitHub (artefak di-*gitignore*), tes yang membutuhkan checkpoint lokal otomatis di-*skip* dengan alasan jelas.

---

## 🚀 Panduan Menjalankan Proyek

### 1. Menjalankan Master Jupyter Notebook
Buka dan eksekusi notebook utama:
* Local: [`PharmaGNN_DDI_Master_Pipeline.ipynb`](PharmaGNN_DDI_Master_Pipeline.ipynb)

### 2. Menjalankan Unit Test
```bash
pip install -r requirements.txt     # Python 3.12 — model, API, dan test suite
make check                          # gerbang verifikasi tunggal (pytest -q)
make coverage                       # cakupan src/ + api/ (saat ini 83%)
```
Untuk membangun ulang PDF, slide deck, atau notebook master, pasang juga
dependensi *deliverable*: `pip install -r requirements-docs.txt` (memuat
`reportlab`, `pymupdf`, `python-pptx`, `nbformat`, `playwright`).
Tes yang membutuhkan checkpoint terlatih akan di-*skip* otomatis bila `runs_kaggle/random/best_model.pt` tidak ada.

### 3. Menjalankan Simulator Mobile App (Integrasi IF570)
```bash
# Jalankan backend API server
.venv/bin/python api/app.py
```
Akses di peramban: `http://127.0.0.1:8080`. Server hanya mendengarkan *loopback* secara default (tanpa autentikasi, CORS `*`: demo kelas, bukan layanan klinis). Ubah dengan `DDI_HOST=0.0.0.0 DDI_PORT=8080`.

Panel **Regimen Screen** (kolom kiri) menerima 2–5 obat, memanggil `POST /api/screen`, lalu menampilkan matriks risiko semua pasangan, daftar berperingkat, dan ekspor CSV. Klik satu sel untuk membuka laporan lengkap pasangan itu.

---

## 🏆 Kepatuhan Capaian Pembelajaran (RPKPS IF542 UMN)
* **SubCLO0504 (Level Taksonomi Bloom C6: Create):** Mengembangkan arsitektur Deep Learning orisinal yang menggabungkan graf perhatian (GATv2), *soft substructure pooling*, dan modul atensi silang dua arah dengan fusi komutatif.
* **Integritas Metodologi & Pencegahan Kebocoran Data:** Secara eksplisit mengidentifikasi fenomena *scaffold leakage* dan merumuskan rezim pengujian *Inductive Cold-Start*.
* **Relevansi Kepakaran Pembimbing (Dr. David Agustriawan, Ph.D.):** Berpijak pada bioinformatika komputasional, validasi substruktur farmakofor biokimiawi SMARTS, serta farmakogenomik presisi CPIC.

---

## ⚠️ Keterbatasan (Limitations) — Wajib Dibaca Sebelum Mengutip Metrik

1. **Negatif disampling sintetis 1:1 (base rate tidak realistis).** Label negatif pada `data/tdc_drugbank_ddi.csv` adalah pasangan obat acak hasil *negative sampling* seragam, bukan interaksi yang dikonfirmasi absen. Hasilnya tepat **191.402 positif : 191.402 negatif** (50/50). DrugBank DDI riil ~1:4 (dan jauh lebih jarang dalam skrining klinis nyata). Karena itu **AUPRC 0.9482 dan F1 0.8769** diukur terhadap *base rate* 50% yang tidak akan pernah terjadi secara klinis; nilainya akan turun tajam pada prevalensi riil.
2. **Split scaffold membuang 43% data.** Untuk jaminan bebas kebocoran, **166.621 dari 382.804 baris** (43,5%) dibuang sebagai *straddler* (obat yang scaffold-nya muncul di train & test). Artinya rezim scaffold hanya dilatih pada ~200k baris sedangkan random pada ~306k — perbandingan tiga rezim **tidak apple-to-apple pada volume training**. Split cold-start membuang 117.455 baris; random tidak membuang satupun.
3. **Kalibrasi *threshold* & risiko belum dari val set.** Ambang 0,5 dan batas `risk_level` 0,7/0,4 masih hardcoded, bukan dikalibrasi dari distribusi val set. Biayanya kini terukur, bukan dugaan: audit 8.11 (`runs_kaggle/decision_threshold.json`) menunjukkan ambang dari val set menaikkan F1 scaffold 0,4691 → 0,5632 dan cold-start 0,6658 → 0,7136 dengan ongkos akurasi 0,059 dan 0,021, sementara audit 7.5 (`runs_kaggle/calibration_from_validation.json`) menunjukkan kalibrasi probabilitas **tidak** memperbaiki pemisahan band sama sekali. Batas itu kini dilabeli sebagai *kemungkinan interaksi* tinggi/sedang/rendah, bukan keparahan: pada data uji 74–90% pasangan di atas 0,7 memang interaksi tercatat, tetapi tidak ada bukti bahwa skor lebih tinggi berarti lebih berbahaya (lihat `PharmaGNN_Validasi_Tingkat_Kemungkinan_Interaksi.pdf`). Nilai API `risk_level: "Safe"` berarti kemungkinan rendah, bukan jaminan aman. Seberapa jauh dari jaminan, kini terukur: audit 8.12 (`runs_kaggle/probability_shift.json`) mendapati bahwa pada scaffold yang belum pernah dilihat, probabilitas rata-rata untuk pasangan yang **benar-benar** berinteraksi hanya 0,3670 — di bawah batas 0,4 — sehingga band yang dikirim melabeli interaksi riil rata-rata sebagai "Safe". Penyebabnya pergeseran skor, bukan pergeseran label: skor model merosot 0,2441 dari train ke test sedangkan base rate hanya turun 0,1022.
4. **Klaim tanpa implementasi.** Fitur afinitas ChEMBL/BindingDB dan polifarmasi HODDI **belum diimplementasikan**; MIMIC-IV baru dipakai untuk kalibrasi kasar satu delta (hepatik), bukan validasi Stage 2 (lihat tabel dataset di atas dan `MASTER_PROJECT_SPECIFICATION.md` §9). Angka Cold-Start yang sahih adalah **0.7590** (setelah perbaikan kebocoran struktur pada audit 2026-11-16) — bukan 0.7623 dan bukan >0.82.
5. **Lapisan override hasil kurasi tangan.** `KNOWN_RULES` di `api/app.py` **mengganti** keluaran model untuk 16 pasangan (mis. Paracetamol+Ibuprofen: mentah 0.734 menjadi 0.08). Nilainya adalah tabel kurasi penulis tanpa sitasi per aturan (bidang `source` = *author-curated*), bukan hasil belajar model dan bukan data klinis tervalidasi; keluaran mentah tetap dikembalikan sebagai `raw_in_silico_gnn_prob`. Metrik model di atas dihitung tanpa override ini.
6. **Random split terinflasi oleh *shortcut* identitas obat** (baseline derajat-saja tanpa struktur 0.8733 AUROC); angka yang sah adalah cold-start 0.7340 ± 0.0187 dan scaffold 0.6693 ± 0.0281 (5 seed; checkpoint tunggal yang diskor ulang memberi 0.7590). Run random belum konvergen bahkan pada 60 epoch. Keunggulan atas ECFP4 + XGBoost **tidak terbukti pada cold-start**: baseline yang dihitung ulang pada split bersih mencapai 0.7234 ± 0.0027 lawan GNN 0.7340 ± 0.0187 (+0.0106, Welch `t=1.255`, tidak signifikan). Keunggulan jelas hanya pada split random (+0.0624), yaitu split yang justru paling terinflasi.
7. **Stage 2 belum divalidasi.** Bobot penalti adalah konstanta tangan atau kalibrasi kasar (usia: ROR mentah FAERS 6 pasangan), tanpa data luaran. Kecuali penalti QTc, semua penalti berlaku untuk pasangan obat apa pun. `tier` yang diminta klien dapat membatasi input; input yang diabaikan dilaporkan di `patient_factors_used.tier_cap_ignored_inputs`.
8. **Multi-obat (2–5 obat) di klien web = pemeriksaan berpasangan saja**: panel *Regimen Screen* (`POST /api/screen`) menilai setiap pasangan C(n,2) secara independen dengan pipeline yang sama seperti `/api/predict`, bukan model *higher-order* (HODDI tidak diimplementasikan).
9. **Klaim XAI — sudah diukur, hasilnya terbelah (audit 2026-11-16):** *deletion fidelity* **lulus** — menopengi 3 atom ber-atribusi tertinggi menggeser probabilitas 0,2114 vs 0,1344 untuk 3 atom acak (random), 0,2168 vs 0,1602 (cold-start), 0,1544 vs 0,1136 (scaffold) (`data/attribution_deletion_fidelity.py`). *Alert hit rate* terhadap motif CYP **gagal** — 0,3778 vs laju peluang 0,3856 (random), 0,3529 vs 0,4147 (cold-start), 0,3815 vs 0,4406 (scaffold) (`data/attribution_alert_hit_rate.py`). Klaim lama "kecocokan motif 100%" tidak berdasar. Panel SMARTS itu sendiri lemah (AUROC motif-saja 0,574; `CYP2D6_basic_amine_5_7A` cocok pada 46,5% obat) sehingga tidak lagi disebut *ground truth*. Kesimpulan: atribusi setia pada model, **bukan** tervalidasi biokimia. Rincian: `AUDIT_REPORT.md` §6.1.
10. **Belum ada validasi eksternal yang informatif (audit 2026-11-16).** Empat validasi eksternal **sudah dijalankan** dan artefaknya ada di repo: TwoSides (`data/twosides_validation.json`, 43.363 pasangan), laporan interaksi FAERS (`data/faers_ddi_reports_validation.json`, 28.009), kematian FAERS (`data/faers_validation.json`, 28.834), dan perubahan INR dalam-pasien pada MIMIC-IV (`data/mimic_inr_validation.json`, 27.233 *event*). Setiap skrip lebih dahulu menguji apakah label "DDI yang sudah diketahui DrugBank" saja dapat memprediksi *outcome*-nya (*yardstick*, ambang pra-spesifikasi 0,55). **Keempatnya gagal** (0,5357 / 0,4814 / 0,4922 / 0,5058), jadi performa model di atas *outcome* itu tidak dapat ditafsirkan — bukan bukti model gagal, melainkan bukti *outcome*-nya tidak mengandung sinyal DDI. Dua sebab terukur: label TwoSides tersaturasi (98,9% positif) dan volume laporan `log(n_ab)` sendirian memberi AUROC 0,8915, mengalahkan segalanya. Kontrol positif MIMIC-IV benar secara farmakologis (fluconazole *excess* ln INR 0,0913 [0,0215; 0,161]), jadi yang gagal adalah *yardstick* tingkat-populasinya. **Kesimpulan: kemampuan klinis Stage 1 masih belum tervalidasi secara eksternal.** Rincian: `AUDIT_REPORT.md` §4.2.
11. **Model yang dilayani API bukan model yang diukur (audit 2026-11-16).** `api/app.py` menyajikan `runs_kaggle/random/best_model.pt` — *checkpoint* split **random**, bukan *checkpoint* cold-start/scaffold yang memproduksi setiap angka generalisasi di atas (md5-nya berbeda). Diskor ulang, model yang dilayani memberi AUROC **0,9612** pada test cold_start dan **0,9636** pada scaffold, tetapi itu hafalan: **89,8%** pasangan test cold_start (2.994/3.333) dan **89,6%** scaffold (9.784/10.923) ada di train/val-nya sendiri, karena split entitas mem-partisi *obat* bukan *pasangan*. Pada sisa yang betul-betul belum pernah dilihat pun (n=339 dan n=1.139) skornya tetap 0,9513 / 0,9549 — sebab **339/339 dan 1.139/1.139 pasangan itu masih punya kedua obatnya dikenal** model random (ia melatih 1.705 dari 1.706 obat), jadi pintasan identitas obat tetap utuh. Dari 20 obat yang ditawarkan `data/drugs_database.json`, 19 ada di data latih pada level kerangka InChIKey; **Lisinopril tidak ada sama sekali**. Untuk dua obat yang dikenal, melayani model random adalah pilihan yang benar (regime transduktif). Yang salah adalah mengutip 0,9493 sebagai performa produk: ekspektasi jujur untuk obat yang belum pernah dilihat adalah **0,7340 ± 0,0187**. Setiap respons prediksi sekarang membawa blok `regime` (`transductive` / `partially_inductive` / `inductive`) beserta AUROC yang berlaku, sehingga klien tidak lagi harus menebak. Lebih dari itu, regime sekarang **memilih bobot dan kalibratornya**: pasangan yang memuat obat di luar himpunan latih dilayani ansambel 3-seed cold-start (AUROC 0,7686 vs 0,7614 seed tunggal dan 0,7243 ECFP4+XGBoost; `stage1_backend = "gnn_fp32_cold_start_bag3"`, lengkap dengan probabilitas tiap seed), dan probabilitas terkalibrasi Platt diambil dari split yang sesuai. Rincian: `AUDIT_REPORT.md` §8.4, §8.5, §8.6, dan §7.6.
12. **Keamanan:** skrip lokal `dispatch_*telegram.py` memuat token bot yang tertanam; keduanya di-*gitignore* dan token wajib dicabut lewat @BotFather.
