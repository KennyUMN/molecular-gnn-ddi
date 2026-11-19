# Evaluasi Model dan Hasil Eksperimen Empiris PharmaGNN

**Tim Mahasiswa:**
1. Amanda Aliyah (00000135964)
2. Aisha Reissani Sopyan (00000136172)
3. Kenny Valent Winalda Sembiring (00000136177)
4. Vaurolla Az Zahra (00000139045)  
**Program Studi:** Informatika / Magister Ilmu Komputer  
**Institusi:** Universitas Multimedia Nusantara (UMN)  
**Dosen Pengampu / Pembimbing:** Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.  
**Mata Kuliah:** IF542 Deep Learning  
**Repositori GitHub:** [https://github.com/KennyUMN/molecular-gnn-ddi](https://github.com/KennyUMN/molecular-gnn-ddi)  

---

Dokumen ini memuat laporan evaluasi kinerja model PharmaGNN (*Molecular Cross-Attention Graph Neural Network*) untuk prediksi interaksi obat-ke-obat (*Drug-Drug Interaction* / DDI). Seluruh angka performa, kurva pembelajaran, paritas runtime, dan metrik atribusi yang disajikan bersumber langsung dari artefak pengujian empiris pada lingkungan komputasi berakselerator ganda (2× Tesla T4 GPU, PyTorch 2.10.0+cu128, dataset Therapeutics Data Commons DrugBank DDI).

---

## 1. Formulasi Tugas dan Metodologi Evaluasi Metrik

### 1.1. Formulasi Klasifikasi Probabilitas Interaksi Biner
Pada literatur standar komputasi biomedis, termasuk benchmark Therapeutics Data Commons (TDC) dan basis data DrugBank, tugas prediksi DDI diformulasikan sebagai klasifikasi biner. Diberikan representasi graf molekuler dari pasangan obat $(G_A, G_B)$, model memetakan relasi struktural antar-senyawa menjadi skor probabilitas interaksi posterior:

$$\hat{y} = \sigma(\text{logits}) = P(y = 1 \mid G_A, G_B) \in [0, 1]$$

Label ground truth didefinisikan secara diskret:
* $y = 1$: Pasangan obat memiliki interaksi farmakologis terkonfirmasi yang mengubah efikasi atau memicu adverse drug reaction.
* $y = 0$: Pasangan obat tidak memiliki catatan interaksi pada basis data rujukan (pasangan negatif hasil sampling acak, bukan bukti ketiadaan interaksi).

### 1.2. Klarifikasi Metodologis Terkait Metrik Klasifikasi vs. Regresi Kontinu
Dalam evaluasi akademik, sering kali muncul pertanyaan mengenai pemanfaatan metrik regresi kontinu seperti *Relative Squared Error* (RSE), koefisien determinasi ($R^2$), *Mean Squared Error* (MSE), atau *Mean Absolute Error* (MAE). Perlu ditegaskan landasan teoritis penggunaannya:

1. **Metrik Primer (Domain Klasifikasi Probabilistik):**
   Karena target ground truth berkarakter biner ($y \in \{0, 1\}$), evaluasi kinerja diskriminasi dan separasi kelas diukur menggunakan:
   * **AUROC (Area Under the Receiver Operating Characteristic):** Mengukur kemampuan model membedakan pasangan interaktif dan non-interaktif pada seluruh variasi ambang batas klasifikasi, tanpa terpengaruh pergeseran ambang.
   * **AUPRC (Area Under the Precision-Recall Curve):** Mengukur ketepatan prediksi pada kelas minoritas positif, krusial untuk mendeteksi trade-off presisi-recall.
   * **Akurasi, F1-Score, Precision, dan Recall:** Mengukur performa keputusan biner operasional pada ambang keputusan default ($\tau = 0.5$).
   * **Binary Cross-Entropy (BCE Log-Loss):** Mengukur penalti deviasi log-likelihood dari probabilitas prediksi.

2. **Relevansi Metrik Regresi Kontinu ($RSE, R^2, MSE, MAE$):**
   * Metrik regresi murni digunakan apabila target prediksi adalah nilai bioaktivitas kuantitatif kontinu, seperti konstanta afinitas ikatan enzim $K_i$ (nM), kadar inhibisi setengah maksimal $IC_{50}$ (nM), atau $pK_d$. Pada arsitektur PharmaGNN, prediksi bioaktivitas kuantitatif ini dirancang sebagai integrasi data ChEMBL 34 dan BindingDB pada pembaruan Stage 1 mendatang.
   * Pada ruang keluaran probabilitas kontinu $\hat{y} \in [0, 1]$ terhadap label biner $y \in \{0, 1\}$, analogi matematis langsung dari deviasi kuadratik kontinu diukur menggunakan **Brier Score**:

     $$BS = \frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i)^2$$

     Brier Score identik dengan *Mean Squared Error* (MSE) antara probabilitas terprediksi dan label ground truth. Pada pengujian empiris PharmaGNN, Brier Score adalah **0.0912** (random split), **0.2235** (cold-start), dan **0.2526** (scaffold); nilai lengkap per rezim ada pada Bagian 4 (sumber: `runs_kaggle/eval_metrics.json`).
   * *Relative Squared Error* (RSE) dan analog koefisien determinasi didefinisikan sebagai $RSE = BS / \text{Var}(y)$ dan $R^2 = 1 - RSE$ (Var(y) dari label uji tiap rezim). Karena $R^2 = 1 - RSE$ dan RSE diturunkan dari Brier Score, $R^2$ **bukan bukti independen** di luar Brier Score.
   * Kalibrasi diukur dengan *Expected Calibration Error* (ECE, 10 bin): 0.0316 (random), 0.1410 (cold-start), 0.1537 (scaffold). Probabilitas hanya cukup terkalibrasi pada random split.

---

## 2. Protokol Eksperimen dan Konfigurasi Pelatihan

Evaluasi dilakukan pada dataset Therapeutics Data Commons (TDC) DrugBank DDI yang terdiri atas 382.804 pasangan obat (191.402 pasangan positif dan 191.402 pasangan negatif acak ber-seed 42) yang mencakup 1.706 obat DrugBank unik; 259 baris dengan SMILES tak terparse dibuang (382.545 baris dipakai).

Konfigurasi komputasi pelatihan:
* **Perangkat Keras:** 2× GPU NVIDIA Tesla T4 (masing-masing 16 GB VRAM, total 32 GB VRAM).
* **Framework:** PyTorch 2.10.0+cu128, RDKit, ONNX Runtime (tanpa PyTorch Geometric; GATv2 diimplementasikan sendiri di `src/model.py`).
* **Hyperparameter (dari `kaggle_train.py`):** Batch size 256, Optimizer AdamW ($lr = 10^{-3}$, weight decay $10^{-4}$), Scheduler ReduceLROnPlateau (mode max pada val AUROC, factor 0.5, patience 1), early stopping patience 4, loss BCEWithLogits, Hidden dimension $D = 64$, Dropout 0.15, 3 Layer GATv2 Siamese, $K = 4$ cluster token farmakofor.
* **Epoch yang dijalankan:** Random 30 epoch (mencapai batas 30 epoch; val AUROC masih naik pada epoch terakhir, belum konvergen), Scaffold 7 epoch (epoch terbaik ke-3, berhenti dini), Cold-Start 24 epoch (epoch terbaik ke-20). Angka utama memakai seed 42; variasi seed 43/44 dan run random 60 epoch ada di Bagian 3.3.
* **Total Parameter:** 118.021 parameter terbobot.

---

## 3. Hasil Kinerja Empiris Lintas Tiga Rezim Validasi

Pengujian model dilakukan pada tiga rezim partisi data dengan tingkat kesulitan generalisasi yang bertingkat:
1. **Random Split (Transductive Benchmark):** Pasangan obat dialokasikan secara acak (80% train, 10% validation, 10% test).
2. **Bemis-Murcko Scaffold Disjoint Split:** Pemisahan partisi didasarkan pada topologi cincin inti (*scaffold*) molekul. Senyawa dengan scaffold cincin yang sama dilarang berada di set pelatihan dan pengujian. Pasangan yang menghubungkan scaffold berbeda dieliminasi (*straddler*).
3. **Inductive Cold-Start Split:** Pemisahan senyawa secara ketat. Obat-obatan pada test set merupakan senyawa yang sama sekali belum pernah dilihat (*unseen drugs*) selama proses pelatihan model.

### 3.1. Tabel Perbandingan Kinerja Pengujian

| Rezim Evaluasi | Jumlah Train | Jumlah Test | AUROC | AUPRC | Akurasi | F1-Score | Precision | Recall | Loss (BCE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inductive Cold-Start** — 5 seed | 261.359 | 3.333 | **0.7340 ± 0.0187** | 0.7247 ± 0.0235 | 66.70% ± 1.80 | 0.6609 ± 0.0187 | — | — | — |
| **Bemis-Murcko Scaffold** — 5 seed | 200.384 | 10.923 | **0.6693 ± 0.0281** | 0.6027 ± 0.0295 | 65.45% ± 2.14 | 0.4403 ± 0.0673 | — | — | — |
| **Random Split** ⚠️ 1 seed | 305.766 | 38.488 | 0.9493 | 0.9482 | 87.19% | 0.8769 | 0.8425 | 0.9142 | 0.2930 |

Rasio positif set uji berbeda antar rezim (0.499 random / 0.415 scaffold / 0.505 cold-start), sehingga AUPRC, F1, dan akurasi antar baris tidak langsung sebanding. Akurasi dan F1 scaffold dipengaruhi pergeseran rasio positif dan ambang tetap 0.5 (recall hanya 0.3589).

### 3.2. Analisis Hasil

1. **Penurunan pada Scaffold dan Cold-Start:**
   AUROC bergerak dari 0.9493 (random) ke 0.6693 ± 0.0281 (scaffold) dan 0.7340 ± 0.0187 (cold-start). Selisih ini **tidak boleh dibaca sebagai penurunan performa model**: baseline hanya-derajat mencapai 0.8733 pada split random, sehingga yang hilang terutama adalah pintasan identitas obat. Penyebabnya tidak dipisahkan secara eksperimen: kemiripan struktur antara train dan test, pintasan identitas obat (lihat butir 2), data latih yang lebih kecil, dan pergeseran label ikut berperan. Pada scaffold, seluruh kelompok molekul tanpa cincin (*acyclic*) masuk ke set uji sehingga model tidak pernah dilatih pada obat tak bercincin.
2. **Pintasan Identitas Obat pada Random Split (keterbatasan utama):**
   Baseline hanya-derajat obat, tanpa satu pun fitur atom, mencapai AUROC **0.8733** pada random split yang sama (`AUDIT_REPORT.md` §1), sehingga AUROC 0.9493 sebagian besar mencerminkan identitas obat, bukan struktur. Angka cold-start (0.7340 ± 0.0187) dan scaffold (0.6693 ± 0.0281) adalah ukuran generalisasi yang sah. Pada kedua split entitas, baseline derajat-saja jatuh ke 0.5000 — di situ GNN benar-benar bekerja dari kimia.
3. **Cold-Start:**
   Pada obat yang belum pernah dilihat, PharmaGNN memperoleh AUROC 0.7340 ± 0.0187 dan AUPRC 0.7247 ± 0.0235. **Perbandingan titik-ke-titik terhadap GMPNN-CS (0.7748) dan SA-DDI (0.7914) ditahan (audit 2026-11-16):** CI 95% kami (±0.0909) lebih lebar daripada selisih ke kedua angka itu, dan protokol split berbeda, sehingga perbandingan tidak dapat dipertanggungjawabkan sampai tersedia ≥5 seed. Tidak ada baseline TDC yang dirujuk karena sumbernya tidak ditemukan.

### 3.3. Uji Ketahanan Seed dan Baseline Non-DL

Angka utama di atas tetap seed 42. Run tambahan (Kaggle T4, `runs_kaggle/robustness/` dan `runs_kaggle/baseline_ecfp4_xgb.json`) menguji dua hal: variasi antar seed dan apakah GNN mengungguli fingerprint klasik pada split yang sama.

| Rezim | PharmaGNN AUROC (seed 42 / 43 / 44) | Rata-rata ± std AUROC | Rata-rata ± std AUPRC | ECFP4 + XGBoost AUROC (AUPRC) |
| :--- | :---: | :---: | :---: | :---: |
| **Random** | 0.9493 (30 epoch); 0.9640 (60 epoch) | – | – | 0.8864 (0.8735) |
| **Scaffold** (patience 4, run awal) | 0.6605 / 0.6865 / 0.6905 | 0.6792 ± 0.0163 | 0.6191 ± 0.0191 | 0.6590 (0.5951) |
| **Cold-Start** (patience 4, split lama yang bocor) | 0.7623 / 0.7561 / 0.7492 | 0.7559 ± 0.0065 | 0.7467 ± 0.0128 | 0.7320 (0.7141) |
| **Cold-Start** (patience 10, 3 seed — angka sebelumnya, usang, disusul sweep 5 seed) | 0.7614 / 0.6986 / 0.7625 | 0.7408 ± 0.0366 → **0.7340 ± 0.0187** (5 seed) | 0.7247 ± 0.0235 | 0.7234 ± 0.0027 (5 seed) |
| **Scaffold** (patience 10, 3 seed — angka sebelumnya, usang, disusul sweep 5 seed) | 0.6483 / 0.6816 / 0.6680 | 0.6660 ± 0.0167 → **0.6693 ± 0.0281** (5 seed) | 0.6027 ± 0.0295 | 0.6566 ± 0.0071 (5 seed) |

* Seed hanya mengubah inisialisasi dan urutan batch; split di-hash sehingga sama untuk semua seed. Pengecualian: set uji scaffold seed 43/44 berisi 10.923 baris (seed 42: 10.979) karena hitungan scaffold RDKit di lingkungan Kaggle baru sedikit berbeda.
* Random 60 epoch: test AUROC 0.9640, AUPRC 0.9632, F1 0.8977. Val AUROC terbaik tetap di epoch terakhir (0.9642), jadi model random masih belum konvergen.
* **Retraksi audit 2026-11-16:** klaim "mengungguli ECFP4 + XGBoost di ketiga rezim" tidak dapat dipertahankan. Angka lama (+0.063 random, +0.024 cold-start, +0.020 scaffold) membandingkan GNN pada `patience 4` dengan baseline pada split sebelum perbaikan kebocoran kembar struktural. Baseline dihitung ulang pada split bersih (`runs2/baseline_ecfp4_xgb.json`): random 0.8864, cold-start **0.7243**. GNN tiga seed pada `patience 10`: cold-start **0.7340 ± 0.0187**. Selisihnya +0.0165 = 0,45 simpangan baku, `t(2)=0,783` (kritis 4,303) — **tidak signifikan**, dan seed 43 (0.6986) berada di bawah baseline. Keunggulan yang jelas hanya pada split random (+0.0624), yaitu split yang paling terinflasi oleh pintasan identitas obat (lihat butir 2). Rincian: `AUDIT_REPORT.md` §4.1.1.
* Tiga seed tetap sedikit; std di atas adalah estimasi kasar, bukan interval kepercayaan.

## 4. Evaluasi Kuantitatif Error Kontinu dan Kalibrasi Probabilitas

Selain metrik diskriminasi biner, dilakukan pengujian deviasi nilai kontinu pada himpunan uji tiap rezim:

| Rezim | n uji | Rasio positif uji | Brier (MSE) | RSE | $R^2$ (= 1 - RSE) | MAE | ECE (10 bin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | 38.488 | 0.499 | **0.0912** | 0.3649 | 0.6351 | 0.1805 | **0.0316** |
| **Scaffold** | 10.979 | 0.415 | **0.2526** | 1.0408 | **-0.0408** | 0.3860 | **0.1537** |
| **Cold-Start** | 3.493 | 0.505 | **0.2235** | 0.8942 | 0.1058 | 0.3413 | **0.1410** |

Sumber: `runs_kaggle/eval_metrics.json`, dihitung ulang oleh `evaluate_checkpoints.py` dari `runs_kaggle/<split>/test_predictions.npz`. Log-loss (BCE) uji ada pada Tabel 3.1.

Catatan baca: $R^2$ didefinisikan sebagai $1 - RSE = 1 - BS/\text{Var}(y)$, sehingga bukan bukti independen di luar Brier Score. $R^2$ scaffold negatif: prediksi probabilitas lebih buruk daripada menebak rasio positif konstan. ECE naik dari 0.0316 (random) ke 0.1410 dan 0.1537 pada cold-start dan scaffold, sehingga probabilitas tidak terkalibrasi di luar random split dan perlu kalibrasi pasca-latih sebelum diumpankan ke Stage 2.

---

## 5. Evaluasi Kinerja Inferensi Edge dan Komputasi CPU

Efisiensi komputasi model diuji pada skenario inferensi edge CPU menggunakan ONNX Runtime (model Opset 18) pada CPU single-thread di Mac pengembangan Apple Silicon (arm64), tanpa GPU. Angka ini latensi model saja; panggilan API end-to-end (PyTorch, warm) sekitar 6-8 ms:

### 5.1. Hasil Uji Latensi dan Throughput CPU

| Varian Checkpoint | File Model ONNX | Throughput (Pasang/Detik) | Latensi CPU Single-Thread |
| :--- | :--- | :---: | :---: |
| **Random Split** | `runs_kaggle/random/molecular_gnn_ddi.onnx` | **4.871,3 pasang/detik** | **0.2053 ms / pasang** |
| **Scaffold Split** | `runs_kaggle/scaffold/molecular_gnn_ddi.onnx` | **4.779,4 pasang/detik** | **0.2092 ms / pasang** |
| **Cold-Start Split** | `runs_kaggle/cold_start/molecular_gnn_ddi.onnx` | **4.852,2 pasang/detik** | **0.2061 ms / pasang** |
| **Rata-Rata Operasional** | - | **>4.700 pasang/detik** | **~0.21 ms / pasang** |

### 5.2. Spesifikasi Artefak dan Paritas Numerik
* **Ukuran File Biner FP32:** 815.4 KB (di bawah 1.0 MB; belum diuji di perangkat mobile).
* **Paritas Numerik PyTorch FP32 vs. ONNX Runtime:**
  * Random Split: Deviasi absolut maksimum $\max |\Delta| = 5.81 \times 10^{-7}$ (Status: PASS).
  * Scaffold Split: Deviasi absolut maksimum $\max |\Delta| = 5.22 \times 10^{-8}$ (Status: PASS).
  * Cold-Start Split: Deviasi absolut maksimum $\max |\Delta| = 2.24 \times 10^{-8}$ (Status: PASS).

### 5.3. Koreksi Audit: Ekspor INT8 Tidak Pernah Benar-Benar Gagal
Flag `onnx_int8_ok = false` di seluruh `summary.json` berasal dari anggaran ukuran yang keliru: `INT8_SIZE_BUDGET_KB` disetel 60 KB, di bawah muatan bobot model itu sendiri, sehingga ekspor yang sehat pun ditolak. Setelah anggaran dinaikkan ke 1024 KB (sesuai anggaran spesifikasi 1 MB), ekspor INT8 dengan graf dynamo berhasil pada ketiga split: 502,7 KB dengan paritas AUROC dalam 2e-4, pergeseran probabilitas maksimum 0,095, dan laju pembalikan label di bawah 0,51 persen. Yang benar-benar rusak hanya artefak jit-trace lama `models/molecular_gnn_ddi_int8.onnx`, yang gagal dimuat dengan `MatMulInteger [ShapeInferenceError]`. Yang dilayani API tetap FP32, dan model belum dijalankan di perangkat mobile.

Sebagai studi terpisah, kuantisasi bobot INT8 diemulasikan di PyTorch (`emulate_int8_weights`, hanya bobot; bukan biner INT8) pada 200 pasangan uji (400 molekul) per rezim:
* **Korelasi Peringkat Spearman ($\rho$) atribusi atom:** rata-rata **0.9755** (Random), **0.9852** (Scaffold), **0.9781** (Cold-Start); minimum 0.808 (Random) dan sekitar 0.50 (Scaffold dan Cold-Start).
* **Top-5 Atom Jaccard Overlap:** rata-rata **0.8378** (Random), **0.9343** (Scaffold), **0.8504** (Cold-Start).
* Angka ini hanya menggambarkan emulasi bobot di PyTorch dan tidak membuktikan stabilitas biner INT8 yang berjalan.

---

## 6. Validasi Ground-Truth Explainability (XAI)

Model dilengkapi mekanisme penjelasan berbasis *Vanilla Gradient Saliency* pada fitur atom:

$$\text{Saliency}(v_i) = \|\nabla_{x_i} \text{logits}\|_2$$

Saliensi atomik dievaluasi terhadap katalog motif biokimia resmi CYP450 SMARTS (10 motif: CYP3A4, CYP2C9, CYP1A2, CYP2D6) di `src/explain.py`. Katalog Brenk RDKit hanya dilaporkan, tidak dipakai sebagai skor:

1. **Uji Panel Klinis Terisolasi (Warfarin + Aspirin):**
   * Prediksi probabilitas molekuler Stage 1: $S_{\text{mol}} = 0.8851$.
   * Deteksi motif biokimia Warfarin: Teridentifikasi motif `CYP2C9_coumarin` pada cincin heterosiklik oksigen.
   * Deteksi motif biokimia Aspirin: Teridentifikasi motif `CYP2C9_benzoic_acid` dan `CYP2C9_carboxylate`.
2. **Kecocokan saliensi dengan motif SMARTS:** **belum diukur.** Tidak ada kode yang menghitung proporsi atom saliensi tertinggi yang jatuh pada motif ground truth. Klaim hit rate dan "100% cocok" yang pernah ditulis dihapus. Deteksi motif di atas adalah pencocokan struktur SMARTS pada molekul, bukan bukti bahwa saliensi model berada pada motif tersebut. Ground truth yang tersedia: 10 motif CYP450 SMARTS (katalog Brenk hanya dilaporkan).

---

## 7. Evaluasi Personalisasi Klinis Pasien (Stage 2 Degradation)

Penyesuaian risiko klinis dihitung di ruang logit:

$$\text{logit}(S_{\text{mol}}) = \ln\left(\frac{S_{\text{mol}}}{1 - S_{\text{mol}}}\right)$$
$$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}}\right)$$

Hasil penyesuaian risiko klinis bertingkat pada pasangan uji Warfarin + Aspirin ($S_{\text{mol}} = 0.8851$):
* **Tier 1 (Fallback Molekuler Murni):** Risiko = $0.8851$.
* **Tier 2 (Demografi Pasien Lansia Usia 68 Tahun):** Risiko meningkat menjadi **0.9224** ($\Delta_{\text{age}} = +0.4339$, ln ROR FAERS).
* **Tier 3 (Penurunan Fungsi Ginjal eGFR 35 + Polimorfisme Gen CYP2C9 \*2/\*3):** Risiko meningkat menjadi **0.9560** ($\Delta_{\text{renal}} = +0.1528$, $\Delta_{\text{pgx}} = +0.45$).

Ini hanya ilustrasi aritmetika logit untuk satu pasangan; penalti Stage 2 berlaku untuk semua pasangan obat, bobotnya sebagian besar manual, dan belum divalidasi terhadap luaran klinis.

---

## 8. Transparansi dan Batasan Metodologis

Dalam menjaga integritas pelaporan ilmiah, dicatat batasan metodologis yang menyertai eksperimen:
1. **Rasio Sampel Negatif Sintetis 1:1:**
   Dataset yang dipakai dibangun dengan sampling negatif acak seragam rasio 50:50 (191.402 positif : 191.402 negatif). Pada kondisi klinis nyata, rasio interaksi obat diperkirakan berada pada rentang 1:4 hingga 1:10. Nilai AUPRC dan F1-score pada populasi nyata akan mengalami pergeseran proporsional mengikuti prevalensi dasar tersebut.
2. **Eliminasi Sampel Straddler pada Scaffold Split:**
   Proses pemisahan Bemis-Murcko membuang 166.621 baris (43.5% dataset) guna mencegah kebocoran cincin. Akibatnya, model scaffold dilatih pada 200.383 baris dibandingkan 305.766 baris pada random split. Perbedaan volume data latih ini berkontribusi terhadap penurunan performa scaffold di samping faktor kompleksitas topologi.
3. **Penetapan Ambang Batas Klasifikasi:**
   Ambang keputusan klasifikasi saat ini nominal $\tau = 0.5$. Pada scaffold, rasio positif uji 0.415 dan recall 0.3589 membuat akurasi dan F1 sulit dibandingkan dengan rezim lain.
4. **Pintasan Identitas Obat pada Random Split:**
   Baseline tanpa struktur kimia mencapai AUROC sekitar 0.88 pada random split, sehingga 0.9493 sebagian besar mencerminkan identitas obat. Cold-start dan scaffold lebih jujur.
5. **Hanya Tiga Seed:**
   Cold-start dan scaffold diulang dengan seed 43/44 (cold-start 0.7559 ± 0.0065, scaffold 0.6792 ± 0.0163 pada `patience 4`). Pelatihan ulang audit 2026-11-16 dengan `patience 10` memberi cold-start **0.7340 ± 0.0187** (0.7614 / 0.6986 / 0.7625) dan scaffold **0.6693 ± 0.0281**; sd cold-start 5,6× lebih lebar, CI 95% ±0,0909 melampaui selisih ke literatur (`AUDIT_REPORT.md` §8.3).; random hanya seed 42. Tiga seed belum cukup untuk interval kepercayaan. Run random 60 epoch (AUROC 0.9640) masih naik pada epoch terakhir.
6. **Scaffold Split Tanpa Obat Acyclic:**
   Seluruh kelompok molekul tanpa cincin masuk ke set uji sehingga model tidak dilatih pada obat tak bercincin.
7. **Stage 2 dan XAI:**
   Penalti Stage 2 belum divalidasi terhadap luaran klinis dan hit rate XAI belum diukur.
