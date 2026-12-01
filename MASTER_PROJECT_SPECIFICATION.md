# MASTER PROJECT SPECIFICATION: SUBSTRUCTURE CROSS-ATTENTION GNN FOR DRUG-DRUG INTERACTION
## Kursus IF542 Deep Learning — Magister Ilmu Komputer, Universitas Multimedia Nusantara (UMN)

> **Dokumen Spesifikasi Konteks Penuh (Master AI Context Prompt & Engineering Blueprints) — Versi Mutakhir**  
> **Status:** Ide penelitian dan perluasan ekosistem dataset telah disetujui secara resmi oleh Dosen Pengampu (**Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.**).  
> **Anggota Kelompok:** Amanda Aliyah (00000135964), Aisha Reissani Sopyan (00000136172), Kenny Valent Winalda Sembiring (00000136177), Vaurolla Az Zahra (00000139045).  
> **Tujuan Dokumen:** Memberikan spesifikasi teknis, arsitektur, formulasi matematis, dataset terintegrasi (EHR, Farmakogenomik, Afinitas Enzim), kode sumber, hasil eksperimen empiris, dan desain basis data relasional lengkap agar agen AI atau peneliti lain dapat melanjutkan pengerjaan proyek tanpa kehilangan konteks.

---

## 1. Ringkasan Eksekutif & Definisi Masalah

### 1.1. Latar Belakang Klinis
Pasien dengan penyakit kronis dan populasi lanjut usia sering kali menerima lebih dari satu resep obat secara bersamaan (**polifarmasi**). Fenomena **Drug-Drug Interaction (DDI)** terjadi ketika satu obat mengubah efek farmakokinetik atau farmakodinamik dari obat lain di dalam tubuh. Dampak DDI dapat berupa hilangnya efektivitas terapi hingga toksisitas fatal, seperti:
* **Warfarin (Antikoagulan) + Aspirin (Antiplatelet):** Sinergisme antikoagulasi dan kompetisi enzim metabolisme CYP2C9 memicu risiko perdarahan lambung mayor (*gastrointestinal hemorrhage*).
* **Simvastatin (Statin Penurun Kolesterol) + Amiodarone (Anti-aritmia):** Amiodarone menghambat kuat enzim CYP3A4, menyebabkan konsentrasi simvastatin di plasma melonjak hingga memicu *rhabdomyolysis* (kehancuran jaringan otot) dan gagal ginjal akut.

Dokter manusia tidak mungkin menghafal jutaan kombinasi pasangan obat dari ribuan senyawa yang disetujui FDA. Sistem AI berbasis Graph Neural Network (GNN) dikembangkan sebagai asisten skrining presisi tinggi sebelum resep diserahkan ke pasien.

### 1.2. Empat Celah Penelitian (Translational Research Gaps)
Sebagian besar literatur DDI deep learning sebelumnya memiliki kelemahan metodologis mendasar yang diperbaiki dalam riset ini:
1. **Over-Optimistic Evaluation (Scaffold Leakage):** Literatur umum membagi data latih dan uji menggunakan *Transductive Random Split*. Ini membiarkan senyawa obat dengan kerangka cincin kimiawi yang sama (*chemical analogs*) muncul di kedua set. Akibatnya, skor AUROC tinggi (~0.93) dapat mencerminkan hafalan identitas/pola cincin, bukan pemahaman kimiawi. Pada proyek ini, baseline tanpa struktur (hanya identitas obat) sudah mencapai AUROC ~0.88 pada random split.
2. **Unverified Explainability (XAI Kosmetik):** Visualisasi saliency map atau bobot atensi jarang diuji terhadap acuan farmakofor kimiawi atau *structural alerts* biokimia yang sudah terbukti di laboratorium.
3. **Deployment Disconnect:** Arsitektur graf yang sangat rumit jarang diuji kelayakan *runtime*-nya pada prosesor mobile / edge (CPU klinik) dengan batasan memori (<1 MB) dan latensi instan (<15 ms).
4. **Pengabaian Faktor Pasien:** Model kimia memprediksi probabilitas obat secara statis, padahal tingkat bahaya suatu kombinasi obat sangat bergantung pada fungsi ginjal (eGFR) dan profil DNA enzim hati pasien (*CYP450 Pharmacogenomics*).

---

## 2. Empat Pilar Kontribusi Ilmiah Proyek

1. **Two-Stage Hierarchical Separation:**
   * **Stage 1 (Invarian Kimia Murni):** GNN Dual-Branch GATv2 memodelkan struktur atom, mengelompokkan atom menjadi $K=4$ gugus farmakofor via *Substructure Pooling*, lalu mencocokkan interaksi gugus Obat A dan B melalui *Bi-Directional Cross-Attention*. Memenuhi sifat komutatif mutlak: $f(A, B) \equiv f(B, A)$.
   * **Stage 2 (Personalisasi Pasien Bertingkat):** Menyesuaikan probabilitas kimia dasar menggunakan pergeseran logit adaptif (*Three-Tier Graceful Degradation*) berbasis usia/kehamilan (Tier 2 FAERS / MIMIC-IV) dan DNA/eGFR (Tier 3 CPIC / PharmGKB).
2. **Evaluasi Empiris Bebas Kebocoran (3-Partitioning Regimes):**
   * Menguji model pada tiga rezim partisi: *Random Transductive*, *Bemis-Murcko Scaffold-Disjoint*, dan *Inductive Cold-Start*.
   * **Angka utama proyek adalah cold-start AUROC 0.7340 ± 0.0187** (5 seed, `patience 10`, split pasca-perbaikan kebocoran *structural twin*), dengan scaffold **0.6693 ± 0.0281**. Angka ini di bawah model terkutip (mis. GMPNN-CS 0.7748, SA-DDI 0.7914), protokol split berbeda, dan CI 95% (±0.0232, n=5) kini **lebih sempit** daripada selisih ke GMPNN-CS (0.0408) maupun SA-DDI (0.0574), jadi arahnya dapat disimpulkan: PharmaGNN berada **di bawah keduanya**. Yang menahan perbandingan sekarang bukan lagi daya statistik melainkan protokol yang berbeda (biner dengan negatif acak 1:1 vs multi-kelas 86 tipe, dan split Jaccard-ECFP4 vs split per obat) — sehingga **tidak diklaim setara SOTA dan perbandingan literatur tetap ditahan** (`AUDIT_REPORT.md` §8.3).
   * Random split memberi 0.9493, tetapi itu **bukan ukuran generalisasi**: baseline hanya-derajat tanpa fitur atom apa pun mencapai 0.8733 pada split yang sama, jadi mayoritas skornya adalah *shortcut* identitas obat (`AUDIT_REPORT.md` §1). Selisih random → cold-start (−0.1903) karenanya tidak boleh dibaca sebagai "penurunan performa model".
   * Catatan metodologis: run awal memakai `patience 4` dan melaporkan cold-start 0.7559 ± 0.0065. Simpangan sempit itu artefak *early stopping* yang menghentikan setiap seed sama-sama belum konvergen; pada `patience 10` simpangan sebenarnya 5,6× lebih lebar.
3. **Explainable AI (XAI) — setia pada model, bukan tervalidasi biokimia:**
   * Menggunakan *vanilla gradient saliency* (satu *backward pass* pada fitur atom) untuk atribusi atom penting, lalu mencocokkannya dengan 10 pola SMARTS CYP450 (`src/explain.py`) dan katalog *Brenk* RDKit (dilaporkan, tidak diskor).
   * Audit 2026-11-16 mengukur kedua metrik yang sebelumnya kosong. **Deletion fidelity lulus** (`data/attribution_deletion_fidelity.py`): menopengi 3 atom ber-atribusi tertinggi menggeser probabilitas 0.2114 vs 0.1344 untuk 3 atom acak (random), 0.2168 vs 0.1602 (cold-start), 0.1544 vs 0.1136 (scaffold). **Hit rate terhadap motif CYP gagal** (`data/attribution_alert_hit_rate.py`): 0.3778 vs laju peluang 0.3856 (random), 0.3529 vs 0.4147 (cold-start), 0.3815 vs 0.4406 (scaffold).
   * Panel SMARTS itu sendiri lemah dan **tidak lagi disebut *ground truth***: skor motif-saja hanya AUROC 0.574 (random), `CYP2D6_basic_amine_5_7A` cocok pada 46.5% dari 1.706 obat, `CYP1A2_flavone` tidak pernah cocok (`data/cyp_motif_prevalence.py`), dan panel hanya memuat motif *inhibitor* sehingga obat substrat tidak terwakili. Rincian: `AUDIT_REPORT.md` §6 dan §6.1.
4. **Edge Feasibility & Quantization Stability:**
   * Binary ONNX FP32 berukuran **815.4 KiB** (artefak run Kaggle terakhir; lokal, tidak ada di GitHub) dengan latensi **~0.21 ms per pasang** pada ONNX Runtime FP32, CPU satu *thread*, Mac dev Apple Silicon (arm64), diukur oleh `bench_onnx_latency.py` → `runs_kaggle/onnx_latency.json`. Latensi API ujung-ke-ujung (PyTorch) ~6-8 ms. Angka itu adalah inferensi ONNX saja pada pasangan 36 atom (di bawah median dataset, yang 48 atom). Pengukuran atas 300 pasangan nyata (audit §3.2, `runs_kaggle/latency_distribution.json`): inferensi rata-rata 0.2305 ms / p95 0.3153 ms / maks 0.8133 ms (pasangan 260 atom), featurization RDKit rata-rata 0.4093 ms / p95 0.6826 ms, **ujung-ke-ujung p95 ~1.11 ms** ditambah pemanasan RDKit sekali ~0.22 s pada panggilan pertama. Semuanya masih jauh di bawah anggaran <15 ms. Belum ada aplikasi mobile. Angka itu adalah inferensi ONNX saja pada pasangan 36 atom (di bawah median dataset, yang 48 atom). Pengukuran atas 300 pasangan nyata (audit §3.2, `runs_kaggle/latency_distribution.json`): inferensi rata-rata 0.2305 ms / p95 0.3153 ms / maks 0.8133 ms (pasangan 260 atom), featurization RDKit rata-rata 0.4093 ms / p95 0.6826 ms, **ujung-ke-ujung p95 ~1.11 ms** ditambah pemanasan RDKit sekali ~0.22 s pada panggilan pertama. Semuanya masih jauh di bawah anggaran <15 ms.
   * **Ekspor INT8 berhasil** setelah audit 2026-11-16. `onnx_int8_ok = false` pada `summary.json` disebabkan oleh anggaran ukuran yang salah (`INT8_SIZE_BUDGET_KB = 60.0`, di bawah ukuran bobot model; anggaran §7.1 adalah 1 MB), bukan oleh kuantisasi. Ketiga run kini terkuantisasi ke 502.7 KB dengan AUROC yang praktis identik dengan FP32 (selisih AUPRC terbesar 0.0003). Rincian: `AUDIT_REPORT.md` §3. Simulasi bobot INT8 di PyTorch (bukan biner INT8) memberi Spearman $\rho$ rata-rata $0.9755$–$0.9852$ dan Jaccard Top-5 $83.8\%$–$93.4\%$ pada 200 pasangan uji, tetapi ada vektor individual dengan $\rho$ rendah (min 0.4985–0.808); ini bukan bukti ketahanan model INT8 yang di-*deploy*.

---

## 3. Arsitektur Pipeline End-to-End & Formulasi Matematis

```
[Raw SMILES A & B] ──► [Tahap 0: Preprocessing RDKit] 
                              │ (Node x [N, 24]; edge_index [2, 2E] — tanpa edge_attr)
                              ▼
                       [Tahap 1: Molecular GNN]
                       • GATv2 Layers (3 Layer, D=64) ──► h [N, 64]
                       • Substructure Pooling (K=4) ──► Tokens [4, 64]
                       • Bi-Directional Cross-Attention ──► Attended Tokens
                       • Symmetric Commutative Fusion: [A*B, |A-B|]
                       • Classifier Head ──► S_mol ∈ [0, 1]
                       • (Rencana: ChEMBL Ki/IC50 CYP450 features — belum diimplementasikan)
                              │
                              ▼
                       [Tahap 2: Personalisasi Klinis Pasien (MIMIC-IV, FAERS, CPIC, PharmGKB)]
                       • Risk = σ(logit(S_mol) + Δ_demo + Δ_renal + Δ_pgx + Δ_cardiac + Δ_herbal)
                         - Tier 1: S_mol murni (Fallback zero-knowledge)
                         - Tier 2: Usia (FAERS ROR mentah, +0.4339) / Hamil +0.10 / Hepar +0.12 (konstanta tangan)
                         - Tier 3: Ginjal eGFR, DNA Enzim CPIC (+0.45), QTc, herbal (bobot konstanta tangan, belum divalidasi)
                              │
                              ▼
                       [Tahap 3: Output & Audit Klinis]
                       • Skor Risiko Akhir Pasien (heuristik, bukan probabilitas klinis tervalidasi)
                       • Saliency Map Atom Pemicu Bahaya
                       • File ONNX Ringkas (815.4 KiB, ~0.21 ms/pasang, ORT 1 thread)
```

### 3.1. Formulasi Preprocessing (Level 1: SMILES ➔ Graf)
Setiap molekul obat direpresentasikan sebagai graf tidak berarah $\mathcal{G} = (\mathcal{V}, \mathcal{E})$:
* **Node Feature Vector ($x_v \in \mathbb{R}^{24}$):**
  1. *Simbol Unsur (One-hot 14 dimensi):* `[C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown]`.
  2. *Hibridisasi Orbital (One-hot 6 dimensi):* `[SP, SP2, SP3, SP3D, SP3D2, Unknown]`.
  3. *Derajat Valensi (1 dimensi):* $\text{TotalDegree} / 6.0$.
  4. *Muatan Formal (1 dimensi):* Nilai muatan ionik asli (misal $-1, 0, +1$).
  5. *Aromatisitas Cincin (1 dimensi):* $1$ jika aromatik, $0$ jika alifatik.
  6. *Jumlah Hidrogen (1 dimensi):* $\text{TotalNumHs} / 4.0$.
* **Edge Representation:** Graf saat ini hanya memakai **indeks ikatan** (`edge_index` $[2, 2E]$), bukan vektor fitur ikatan. Setiap ikatan kimia kovalen diduplikasi bolak-balik: $(u \rightarrow v)$ dan $(v \rightarrow u)$. (`GATv2Layer` tidak membaca `edge_attr`, sehingga `smiles_to_graph_rdkit` sengaja tidak menghitungnya; vektor fitur ikatan 6-dimensi — tipe ikatan, konjugasi, status cincin — adalah rencana, bukan implementasi aktif.)

### 3.2. Formulasi Stage 1: Dual-Branch Cross-Attention GNN
1. **Linear Atom Projection:**
   $$h_i^{(0)} = \text{LeakyReLU}\left(W_{\text{proj}} x_i\right) \in \mathbb{R}^{64}$$
2. **GATv2 Message Passing (3 Layer, Shared Siamese Weights):**
   $$\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(a^T [W_{\text{src}} h_i + W_{\text{dst}} h_j]\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\text{LeakyReLU}\left(a^T [W_{\text{src}} h_i + W_{\text{dst}} h_k]\right)\right)}$$
   $$h_i^{(l)} = \text{LeakyReLU}\left(\text{LayerNorm}\left(h_i^{(l-1)} + \sum_{j \in \mathcal{N}_i} \alpha_{ij} W_{\text{src}} h_j^{(l-1)}\right)\right)$$
3. **Substructure Pooling (Soft Pharmacophore Clustering):**
   Atom-atom di molekul dikelompokkan ke dalam $K=4$ token farmakofor fungsional:
   $$w_{i, k} = \text{softmax}\left(W_{\text{assign}} h_i\right) \in \mathbb{R}^K$$
   $$T_k = \frac{\sum_{i \in \mathcal{V}} w_{i, k} \cdot h_i}{\sum_{i \in \mathcal{V}} w_{i, k} + \epsilon} \in \mathbb{R}^{64} \implies \text{Tokens} \in \mathbb{R}^{K \times 64}$$
4. **Bi-Directional Cross-Attention:**
   $$\text{Att}_A = \text{MultiHeadAttn}\left(Q=T_A, K=T_B, V=T_B\right)$$
   $$\text{Att}_B = \text{MultiHeadAttn}\left(Q=T_B, K=T_A, V=T_A\right)$$
5. **Symmetric Commutative Fusion:**
   Menjamin $f(A, B) \equiv f(B, A)$ secara matematis:
   $$z_{\text{pair}} = \left[ \text{vec}(\text{Att}_A) \odot \text{vec}(\text{Att}_B) \;\parallel\; |\text{vec}(\text{Att}_A) - \text{vec}(\text{Att}_B)| \right] \in \mathbb{R}^{2 \cdot K \cdot D} = \mathbb{R}^{512}$$
6. **Classification Head:**
   $$\text{logits} = \text{MLP}(z_{\text{pair}}), \quad S_{\text{mol}} = \sigma(\text{logits})$$

### 3.3. Formulasi Stage 2: Personalisasi Klinis Pasien (Three-Tier Degradation)
Penyesuaian risiko dilakukan di ruang logit:
$$\text{logit}(S_{\text{mol}}) = \ln\left(\frac{S_{\text{mol}}}{1 - S_{\text{mol}}}\right)$$
$$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}\right)$$
> **Status:** hanya $\Delta_{\text{age}}$ (ln ROR mentah FAERS, 6 pasangan) dan tabel fungsi alel (ClinPGx/CPIC) berasal dari data; semua bobot lain adalah konstanta tangan. Tidak ada validasi luaran Stage 2. Kecuali $\Delta_{\text{cardiac}}$ (hanya bila salah satu obat ada di daftar CredibleMeds known/possible risk), penalti berlaku untuk pasangan obat apa pun.
* **Tier 1 (Fallback / Data Pasien Nihil):**
  $$\Delta_{\text{demo}} = \Delta_{\text{renal}} = \Delta_{\text{pgx}} = 0 \implies \text{Risk}_{\text{final}} = S_{\text{mol}}$$
* **Tier 2 (Demografis FAERS / MIMIC-IV):**
  * Usia $\ge 65$ tahun: $\Delta_{\text{age}} = +0.4339$ ($\ln$ ROR mentah endpoint fatal FAERS, snapshot 2026-09-22; placeholder spek awal 0.15 hanya dipakai bila berkas kalibrasi tidak ada)
  * Kehamilan: $\Delta_{\text{preg}} = +0.10$
  * Gangguan fungsi hati (`hepatic_impairment`): $\Delta_{\text{hep}} = +0.12$
* **Tier 3 (Farmakogenomik CPIC, PharmGKB & Klirens Ginjal MIMIC-IV):**
  * Penurunan fungsi ginjal: $\Delta_{\text{renal}} = \min\left(0.25, \max\left(0, \left(1 - \frac{\text{eGFR}}{90}\right) \times 0.25\right)\right)$
  * Genotipe *Poor Metabolizer* enzim CYP450 (misal *CYP2C9 \*2/\*3, CYP2C19 \*2/\*2, CYP2D6 \*4/\*4, CYP3A4 \*22/\*22*): $\Delta_{\text{pgx}} = +0.45$

---

## 4. Ekosistem Dataset Terpadu (12 Dataset Multi-Sumber)

Proyek ini mengintegrasikan ekosistem data komprehensif yang mencakup tingkat molekul, uji aktivitas enzim, pelaporan efek samping populasi, hingga rekam medis elektronik pasien nyata:

| No | Kategori | Nama Dataset | Sumber Data | Ukuran / Cakupan | Peran Spesifik dalam Sistem |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | **Molekuler** | **TDC DrugBank DDI** | Therapeutics Data Commons | 191.402 pos ➔ 382.804 balanced (seed 42); 259 baris tak terparse dibuang ➔ 382.545 terpakai | Dataset latih dan uji skala penuh GNN (1.706 obat DrugBank, mayoritas molekul kecil; modul `tdc.multi_pred`). |
| 2 | **Topologi** | **Stanford BioSNAP** | Stanford SNAP (`ChCh-Miner`) | 48.514 pasangan | Rencana: verifikasi edgelist & degree centrality (belum diimplementasikan; file tidak disimpan di repo, unduh via `data/download_dataset.py`). |
| 3 | **Kamus Molekul** | **Kamus Molekul FDA** | `drugs_database.json` | 20 obat inti | Autocomplete instan antarmuka klinis & API lookup. |
| 4 | **Benchmark** | **Pilot Terkurasi** | `sample_ddi.csv` | 30 pasangan | Evaluasi cepat unit test & verifikasi hold-out klinis. |
| 5 | **Farmakovigilans** | **FDA FAERS Sample** | openFDA FAERS (`data/delta_calibration.json`) | 6 pasangan obat: 29.096 laporan berusia diketahui, 4.238 fatal | Kalibrasi kasar $\Delta_{\text{age}}$ (ROR mentah, tanpa penyesuaian). |
| 6 | **Farmakogenomik** | **CPIC Guidelines** | CPIC Level A Tables | 10 panduan alel | Aturan dosis berbasis genotipe alel enzim hati (Stage 2 Tier 3). |
| 7 | **Ground Truth XAI** | **CYP450 / Brenk SMARTS** | Aturan Biokimia Laboratorium | 10 pola SMARTS CYP450 + katalog Brenk RDKit | Pembuktian validitas atribusi atom (vanilla gradient saliency). |
| 8 | **EHR Pasien Riil** | **MIMIC-IV v2.2 / v3.0** | PhysioNet / MIT & BIDMC | >70.000 Pasien ICU | v3.1 terunduh (tabel `hosp` terpilih + `labevents` tersaring). `DELTA_HEPATIC` = 0,266 dari interaction ln OR kematian rawat inap (`data/calibrate_mimic.py`); kehamilan n tidak cukup; usia & eGFR hanya cross-check. Kasar, *unadjusted*, bukan validasi. |
| 9 | **Farmakogenomik** | **PharmGKB** | NIH & Stanford University | >4.500 Variant-Drug | Memperluas pemetaan alel genetik pasien di luar 4 enzim CYP. |
| 10 | **Bioaktivitas Kuantitatif**| **ChEMBL 34 & BindingDB** | EMBL-EBI | Jutaan nilai Ki / IC50 | *Rencana*: nilai afinitas ikatan enzim CYP450 untuk fusion head Stage 1 (belum diimplementasikan — lihat §9). |
| 11 | **Validasi Eksternal** | **TwoSides Dataset** | Tatonetti Lab, Columbia | 43.363 pasang diuji | **Dijalankan sebagai validasi eksternal** (`data/validate_twosides.py`): *yardstick* pra-spesifikasi gagal (0,5357 < 0,55), label 98,9% positif, `log(n_ab)` 0,8915 — *outcome* tidak informatif. Pemetaan ke jenis efek samping tetap *rencana*. |
| 12 | **Polifarmasi Tingkat Tinggi**| **HODDI Dataset (2024)** | Riset DDI Multiobat | Interaksi 3–5 obat | *Rencana*, belum diimplementasikan. Panel *Regimen Screen* di klien web (`POST /api/screen`, 2–5 obat) hanya memeriksa pasangan satu per satu (pairwise), bukan HODDI/higher-order. |

---

## 5. Hasil Eksperimen Empiris (Full-Scale 2× Tesla T4 GPU)

Model dilatih pada Kaggle environment (2× Tesla T4 16GB, satu GPU per run, PyTorch 2.10.0+cu128, batch size 256, AdamW lr $10^{-3}$ wd $10^{-4}$, `ReduceLROnPlateau(mode=max, factor=0.5, patience=1)` pada val AUROC, hidden 64, 3 layer GATv2, dropout 0.15, 118.021 parameter). Run awal memakai *early stop* patience 4 dan satu seed (42) per split; audit 2026-11-16 menunjukkan patience 4 menghentikan setiap seed sama-sama belum konvergen dan menyembunyikan variansi seed sebesar 5,6×, sehingga angka split entitas di bawah berasal dari pelatihan ulang dengan `--epochs 60 --patience 10` atas 3 seed (42/43/44).

### 5.1. Tabel Performa Lintas-Rezim Evaluasi

Urutan baris di bawah ini sengaja dibalik dari versi sebelumnya: rezim yang
mengukur generalisasi ke obat baru diletakkan lebih dulu, dan random split —
yang bukan ukuran generalisasi — diletakkan terakhir dengan peringatan. Dua
baris pertama adalah rata-rata ± simpangan baku atas **3 seed** (42/43/44,
`--patience 10`) hasil pelatihan ulang pasca-audit pada split yang sudah bebas
kebocoran *structural twin*.

| Rezim Evaluasi | Jumlah Train | Jumlah Test | AUROC | AUPRC | Akurasi | F1-Score | Catatan / Temuan Ilmiah |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Inductive Cold-Start** (5 seed) | 261.359 | 3.333 | **0.7340 ± 0.0187** | 0.7247 ± 0.0235 | 66.70% ± 1.80 | 0.6609 ± 0.0187 | Ukuran utama proyek. Sweep 5 seed (42-46) 19 Nov 2026 menggantikan 3 seed: sd menyempit 0.0366 -> 0.0187 karena sd dari n=3 didominasi satu outlier, dan CI 95% (±0.0265) kini **lebih sempit** daripada jarak ke GMPNN-CS (0.0408) dan SA-DDI (0.0574), jadi arah hasilnya di bawah keduanya. Baseline ECFP4+XGBoost 5 seed 0.7234 ± 0.0027; Welch `t=1.255` lawan kritis 2.776 -> tidak signifikan (AUDIT_REPORT.md §8.3.1, §4.1.2). |
| **Scaffold Disjoint (Murcko)** (5 seed) | 200.384 | 10.923 | **0.6693 ± 0.0281** | 0.6027 ± 0.0295 | 65.45% ± 2.14 | 0.4403 ± 0.0673 | Rezim tersulit: kerangka cincin uji tidak pernah dilihat saat latih. Pada n=5 sd **melebar 1.7×** (0.0167 -> 0.0281), jadi klaim lama bahwa scaffold tereproduksi sementara cold-start tidak, gugur. Baseline ECFP4+XGBoost 5 seed 0.6566 ± 0.0071; Welch `t=0.979` -> tidak signifikan. sd F1 0.0673 atas mean 0.4403 adalah akibat ambang 0,5 yang tak pernah ditala. |
| **Random Split (Transductive)** ⚠️ (3 seed) | 305.766 | 38.488 | 0.9640 ± 0.0007 | 0.9632 ± 0.0008 | 89.61% ± 0.12 | 0.8991 ± 0.0011 | ⚠️ **Bukan ukuran generalisasi.** Baseline hanya-derajat tanpa satu pun fitur atom mencapai AUROC **0.8733** pada split ini, jadi sebagian besar skornya adalah *shortcut* identitas obat. Satu seed; pelatihan ulang 3 seed sedang berjalan. |

Kalibrasi (`runs_kaggle/eval_metrics.json`): Brier 0.0912 / 0.2235 / 0.2526 dan ECE (10 bin) 0.0316 / 0.1410 / 0.1537 untuk random / cold-start / scaffold. R² = 1 − Brier/Var(y) = 1 − RSE (0.6351 / 0.1058 / −0.0408), bukan bukti independen.

> Sumber angka: `runs_kaggle/{random,scaffold,cold_start}/summary.json` (run Kaggle 2×T4 terakhir). Berkas lama `kaggle_artifacts/*_summary.json` (Random 0.9307 / Scaffold 0.6912 / Cold-Start 0.7648) berasal dari run 15-epoch sebelumnya dan tidak lagi dipakai sebagai rujukan benchmark.

### 5.2. Hasil Uji Panel Klinis Terisolasi (Held-Out Clinical Panel)
Panel kuantitatif ini dihitung oleh `kaggle_train.py` dan tersimpan di `clinical_panel` setiap `summary.json`. Untuk rezim Random: pasangan **Warfarin + Aspirin** (satu-satunya pasangan hold-out yang SMILES-nya cocok dengan dataset) → Stage 1 $S_{\text{mol}} = 0.8851$; Tier 2 (usia 68, terkalibrasi FAERS) $= 0.9224$; Tier 3 (usia 68, eGFR 35, genotipe CYP2C9 \*2/\*3) $= 0.9560$. Motif CYP yang terdeteksi: `CYP2C9_coumarin` (warfarin) dan `CYP2C9_benzoic_acid`, `CYP2C9_carboxylate` (aspirin). Pasangan Simvastatin+Amiodarone **ada** di dataset (satu baris, masuk test set random) tetapi **tidak muncul** di panel run Kaggle ini: panel memakai kunci SMILES isomerik sedangkan pencocokan hold-out memakai SMILES non-isomerik, sehingga log mencatat *"absent from dataset (no SMILES match)"* secara keliru. `kaggle_train.py` sudah diperbaiki (kunci non-isomerik, log `WARNING ... SKIPPED`), dan **pelatihan ulang pada audit 2026-11-16 memverifikasinya: kedua pasangan kini muncul di ketiga rezim** (Warfarin+Aspirin $S_{\text{mol}}$ = 0,9672 random / 0,9610 cold-start / 0,8518 scaffold; Simvastatin+Amiodarone = 0,9940 / 0,8650 / 0,9223).

> **Batasan panel (audit 2026-11-16).** Hold-out hanya menahan baris pasangan klinisnya, bukan obatnya, sehingga tiap obat tetap muncul saat latih lewat pasangan lain: pada cold-start Warfarin ada di 582 pasangan latih, Simvastatin 500, Amiodarone 804, sedangkan Aspirin 0. **Simvastatin+Amiodarone karenanya adalah prediksi transduktif penuh**, dan panel ini tidak boleh dibaca sebagai bukti generalisasi ke obat baru — itu diukur oleh angka cold-start. `clinical_panel` sekarang menyimpan `train_pairs_drug1`/`train_pairs_drug2` agar batasan ini melekat pada artefak.

---

## 6. Entity-Relationship Diagram (ERD) & Desain Database Diperluas

Sistem didukung skema relasional 11 entitas yang menghubungkan struktur atom, afinitas enzim kuantitatif (ChEMBL), rekam medis pasien ICU (MIMIC-IV), profil genetik (CPIC/PharmGKB), serta log audit inferensi AI:

```mermaid
erDiagram
    DRUG ||--o{ MOLECULAR_GRAPH : "memiliki"
    DRUG ||--o{ DDI_PAIR : "sebagai Drug 1"
    DRUG ||--o{ DDI_PAIR : "sebagai Drug 2"
    DRUG ||--o{ ENZYME_BIOACTIVITY_ASSAY : "diuji pada"
    
    MOLECULAR_GRAPH ||--|{ GRAPH_NODE_ATOM : "terdiri dari"
    MOLECULAR_GRAPH ||--|{ GRAPH_EDGE_BOND : "terdiri dari"
    
    DDI_PAIR ||--o{ PREDICTION_AUDIT_LOG : "dievaluasi"
    DDI_PAIR ||--o{ FAERS_ADVERSE_REPORT : "dilaporkan di"
    DDI_PAIR ||--o{ TWOSIDES_PHENOTYPE_EFFECT : "memiliki efek"
    
    PATIENT_CLINICAL_PROFILE ||--o{ PREDICTION_AUDIT_LOG : "menerima resep"
    PATIENT_CLINICAL_PROFILE ||--o{ PATIENT_GENOTYPE : "memiliki alel"
    PATIENT_CLINICAL_PROFILE ||--o{ MIMIC_EHR_PRESCRIPTION : "tercatat di"
    PATIENT_CLINICAL_PROFILE ||--o{ MIMIC_EHR_LAB_EVENT : "memiliki hasil lab"

    DRUG {
        string drugbank_id PK "Contoh: DB00682"
        string common_name "Warfarin, Aspirin"
        string canonical_smiles "Rumus teks standar"
        string murcko_scaffold_hash "Hash MD5 cincin"
        float molecular_weight
    }
    ENZYME_BIOACTIVITY_ASSAY {
        int assay_id PK
        string drugbank_id FK
        string target_enzyme "CYP3A4, CYP2C9, P-gp"
        float ic50_nm "Kadar inhibisi IC50"
        float ki_nm "Konstanta inhibisi Ki"
        string source_database "ChEMBL 34, BindingDB"
    }
    MOLECULAR_GRAPH {
        int graph_id PK
        string drugbank_id FK
        int num_nodes "Jumlah atom"
        int num_edges "Jumlah ikatan x 2"
        float graph_density
    }
    GRAPH_NODE_ATOM {
        int atom_id PK
        int graph_id FK
        int atom_index
        string symbol "C, N, O, S, dll"
        string hybridization "SP, SP2, SP3"
        int degree
        float formal_charge
        boolean is_aromatic
        int hydrogen_count
    }
    GRAPH_EDGE_BOND {
        int edge_id PK
        int graph_id FK
        int src_node_idx
        int dst_node_idx
        string bond_type "SINGLE, DOUBLE, AROMATIC"
        boolean is_conjugated
        boolean is_in_ring
    }
    DDI_PAIR {
        int pair_id PK
        string drug1_id FK
        string drug2_id FK
        int interaction_label "1 = Bahaya, 0 = Aman"
        string split_regime "random, scaffold, cold_start"
        boolean is_clinical_holdout
    }
    TWOSIDES_PHENOTYPE_EFFECT {
        int effect_id PK
        int pair_id FK
        string adverse_event_name "Gastrointestinal hemorrhage"
        float mean_reporting_ratio
    }
    FAERS_ADVERSE_REPORT {
        int report_id PK
        int pair_id FK
        int patient_age
        string patient_gender
        string adverse_event_term
        float reporting_odds_ratio
    }
    PATIENT_CLINICAL_PROFILE {
        int patient_id PK
        string medical_record_no UK "Nomor Rekam Medis"
        int age
        boolean is_pregnant
        float egfr_value "Laju filtrasi ginjal"
        string renal_stage "Stage 1 s/d 5"
        boolean hepatic_impairment
    }
    MIMIC_EHR_PRESCRIPTION {
        int prescription_id PK
        int patient_id FK
        string drug_name
        datetime start_time
        datetime stop_time
        string dose_val_rx
    }
    MIMIC_EHR_LAB_EVENT {
        int lab_event_id PK
        int patient_id FK
        string test_item "Serum Creatinine, ALT, AST"
        float test_value
        datetime chart_time
    }
    PATIENT_GENOTYPE {
        int genotype_id PK
        int patient_id FK
        string gene_symbol "CYP2C9, CYP2D6, SLCO1B1"
        string diplotype "*1/*3, *4/*4, 521T>C"
        string phenotype "Poor, Intermediate, Normal"
        string source_knowledgebase "CPIC, PharmGKB"
    }
    PREDICTION_AUDIT_LOG {
        int log_id PK
        int patient_id FK
        int pair_id FK
        float stage1_mol_prob
        float stage2_adjusted_risk
        int tier_applied
        json top_atom_attributions
        datetime timestamp
    }
```

---

## 7. Rekayasa Komputasi Edge & Keputusan Kuantisasi

### 7.1. Mengapa Binary Deployment Mempertahankan FP32?
1. **Ukuran File Sangat Ringkas:** Total parameter model hanya 118.021 parameter ($D=64$). File binary ONNX utuh berukuran **815.4 KiB** (artefak run Kaggle terakhir; `models/molecular_gnn_ddi.onnx` = 834.0 KiB adalah run lama/usang) — di bawah anggaran 1 MB. Berkas ONNX tidak ada di GitHub (di-*gitignore*).
2. **Latensi CPU Instan:** **~0.21 ms per pasangan obat** pada ONNX Runtime FP32, CPU satu *thread*, Mac dev Apple Silicon (arm64) (≈4.800 pasangan per detik; `bench_onnx_latency.py`). API ujung-ke-ujung (PyTorch) ~6-8 ms.
3. **Kompatibilitas Runtime Graf:** Error `MatMulInteger [ShapeInferenceError]` yang tercatat di sini hanya berlaku untuk artefak lama hasil graf **jit-trace** (`models/molecular_gnn_ddi_int8.onnx`, 518.3 KB). Pada graf `dynamo=True` yang dipakai sekarang, kuantisasi dinamis INT8 berhasil dimuat dan dijalankan ONNX Runtime 1.32.0. FP32 tetap artefak utama, tetapi INT8 bukan lagi jalur yang gagal.
4. **Presisi Numerik:** Selisih output antara PyTorch dan ONNX Runtime tercatat pada log parity run: $5.81 \times 10^{-7}$ (random), $5.22 \times 10^{-8}$ (scaffold), $2.24 \times 10^{-8}$ (cold-start).

### 7.2. Studi Ablasi Simulasi Bobot INT8
* Catatan audit: ekspor INT8 ONNX **tidak** gagal; `onnx_int8_ok = false` berasal dari anggaran ukuran yang salah (lihat §7.1 dan `AUDIT_REPORT.md` §3). Simulasi di bawah hanya *fake-quant* bobot di PyTorch (`emulate_int8_weights`), tidak memodelkan kuantisasi aktivasi dinamis ORT.
* Dilakukan pada 200 pasangan test set per rezim (400 vektor atribusi).
* **Spearman Rank Correlation ($\rho$) rata-rata:** **0.9755** (random), **0.9852** (scaffold), **0.9781** (cold-start) — semuanya di atas batas minimum $0.85$.
* **Top-5 Atom Jaccard Overlap rata-rata:** **0.8378** (random), **0.9343** (scaffold), **0.8504** (cold-start).
* **Rentang:** min Spearman $\rho$ per vektor 0.808 (random), 0.50 (scaffold), 0.4985 (cold-start); p05 random 0.936.
* **Kesimpulan terbatas:** rata-rata atribusi stabil terhadap *fake-quant* bobot; ini bukan bukti untuk biner INT8 yang di-*deploy* dan bukan validasi XAI.

---

## 8. Struktur Direktori Proyek Lokal & Artefak Tersedia

Struktur direktori proyek (repositori: https://github.com/KennyUMN/molecular-gnn-ddi):

```
molecular-gnn-ddi/
├── MASTER_PROJECT_SPECIFICATION.md    # Dokumen master konteks proyek ini
├── PharmaGNN_DDI_Master_Pipeline.ipynb # Master Jupyter Notebook siap jalan (Colab/Kaggle)
├── README.md                          # Dokumentasi instruksi instalasi & CLI
├── train.py                           # CLI training pipeline lokal
├── kaggle_train.py                    # Script eksekutor training skala penuh Kaggle
├── kaggle_run.py                      # Orkestrator run Kaggle 2×T4 (dataset + 3 split)
├── models/
│   ├── best_model.pt                  # Bobot run lama/usang (lokal, di-gitignore)
│   ├── molecular_gnn_ddi.onnx         # ONNX FP32 run lama (834.0 KiB; lokal, di-gitignore)
│   └── molecular_gnn_ddi_int8.onnx    # Artefak INT8 lama & rusak (518.3 KB, graf jit-trace; hapus setelah ekspor ulang)
├── runs_kaggle/                       # Artefak run training riil 3 split dari Kaggle 2×T4
│   ├── random/summary.json            # Metrik lengkap Random split (AUROC 0.9493)
│   ├── scaffold/summary.json          # Metrik lengkap Scaffold split (AUROC 0.6693 ± 0.0281, 3 seed)
│   ├── cold_start/summary.json        # Metrik lengkap Cold-Start split (AUROC 0.7340 ± 0.0187, 3 seed)
│   └── logs/                          # Log training + parity ONNX per rezim
├── kaggle_artifacts/                  # Arsip run Kaggle 15-epoch sebelumnya
│   ├── random_summary.json            # Random split (AUROC 0.9307)
│   ├── scaffold_summary.json          # Scaffold split (AUROC 0.6912)
│   ├── cold_start_summary.json        # Cold-Start split (AUROC 0.7648)
│   └── random_molecular_gnn_ddi.onnx  # Binary ONNX hasil run Kaggle (826.5 KB)
├── src/
│   ├── model.py                       # GATv2Layer, SubstructurePooler, CrossAttention, GNN
│   ├── dataset.py                     # smiles_to_graph, hashed split, DDIDataset, collate
│   ├── personalization.py             # PatientRiskAdjustment (Tier 1, 2, 3 logit shifts)
│   ├── explain.py                     # Vanilla gradient saliency & CYP450 SMARTS validator
│   ├── export_onnx.py                 # ONNX export wrapper & INT8 weight emulator
│   └── utils.py                       # Metrik AUROC, AUPRC, Akurasi, F1, seed setup
├── tests/
│   ├── test_full_suite.py             # Test suite lengkap (jalankan: pytest)
│   ├── test_pipeline.py               # Acceptance test 2-stage DDI pipeline
│   ├── test_personalization_extended.py
│   └── test_audit_stage2_fixes.py     # Regresi perbaikan audit Stage 2 / API
└── data/
    ├── sample_ddi.csv                 # 30 pasangan terkurasi
    ├── drugs_database.json            # Kamus 20 obat FDA
    └── ChCh-Miner_durgbank-chem-chem.tsv.gz # Edgelist BioSNAP 48.514 baris (terkompresi)
```

---

## 9. Rencana Kerja & Integrasi Lanjutan (Next Execution Steps)

1. **Integrasi Kohort Rekam Medis MIMIC-IV (sebagian selesai):**
   * Selesai: kalibrasi kasar `DELTA_HEPATIC` dari MIMIC-IV 3.1 (`data/calibrate_mimic.py`).
   * Belum: model yang disesuaikan kovariat (keparahan penyakit, SOFA), jendela waktu ko-preskripsi, dan validasi Stage 2 (AUROC/kalibrasi skor akhir pada kohort MIMIC).
2. **Injeksi Fitur Bioaktivitas Enzim ChEMBL 34:**
   * Mengintegrasikan nilai afinitas pengikatan kuantitatif ($K_i$ / $IC_{50}$) pada enzim CYP3A4, CYP2C9, dan transporter P-gp ke dalam fusion head Stage 1 untuk mendorong AUROC Cold-Start dari **0.7340 ± 0.0187** menuju target **>0.820** (belum diimplementasikan; angka target adalah hipotesis, bukan hasil terukur).
3. **Penulisan Manuskrip Paper Konferensi IEEE (8–10 Halaman):**
   * Menyusun naskah lengkap menggunakan format standar *IEEE Transactions on Computational Biology and Bioinformatics* / IEEE BIBM.

### 9.0. Status Manuskrip Paper (Angka Belum Final)

* Draf paper format IEEE conference ada di `paper/ieee/` (LaTeX). **Semua angka di draf ini BELUM FINAL**: diambil dari hasil saat ini (seed 42 / tiga seed, kalibrasi MIMIC-IV kasar) dan akan diperbarui setelah eksperimen lanjutan.
* Setiap angka hasil didefinisikan sebagai makro di satu file, `paper/ieee/numbers.tex`. Untuk mengganti angka, ubah file itu saja; jangan menulis angka langsung di badan naskah.

### 9.1. Keterbatasan Metodologis (Disclosure Wajib)

* **Negatif sintetis 1:1.** Label negatif adalah pasangan obat acak (*uniform negative sampling*), bukan interaksi terkonfirmasi absen — tepat **191.402:191.402 (50/50)**. DrugBank DDI riil ~1:4. **AUPRC/F1 diukur pada *base rate* 50% yang tidak klinis**; akan turun tajam pada prevalensi riil.
* **Split scaffold membuang 43,5% data.** 166.621 dari 382.804 baris dibuang sebagai *straddler*; split scaffold dilatih pada ~200k vs random ~306k → **perbandingan antar-rezim tidak setara pada volume training**. Cold-start membuang 117.455 baris.
* **Threshold belum dikalibrasi.** Ambang 0,5 dan batas risiko 0,7/0,4 hardcoded, bukan diturunkan dari val set.
* **Klaim tanpa implementasi.** ChEMBL/BindingDB dan HODDI belum diimplementasikan (lihat §4 dan README). TwoSides **sudah** dipakai — sebagai validasi eksternal, bukan pelatihan multi-task.
* **Belum ada validasi eksternal yang informatif (audit 2026-11-16).** Empat validasi dijalankan: TwoSides (43.363 pasangan), laporan interaksi FAERS (28.009), kematian FAERS (28.834), INR dalam-pasien MIMIC-IV (27.233 *event*). Keempatnya memakai *yardstick* pra-spesifikasi — apakah label DrugBank-known saja memprediksi *outcome*-nya, ambang 0,55 — dan **keempatnya gagal** (0,5357 / 0,4814 / 0,4922 / 0,5058). AUROC model pada *unseen-drug*: 0,5018 / 0,489 / 0,4714 / tidak dihitung (berhenti sesuai pra-registrasi). Hasil ini **tidak dapat ditafsirkan sebagai kegagalan model**: label TwoSides tersaturasi 98,9% positif dan volume laporan `log(n_ab)` sendirian memberi AUROC 0,8915. Kontrol positif MIMIC-IV benar secara farmakologis (fluconazole 0,0913 [0,0215; 0,161]; amiodarone 0,054; metronidazole 0,0618; trimethoprim tidak signifikan). Kesimpulan: kemampuan klinis Stage 1 masih belum tervalidasi secara eksternal (`AUDIT_REPORT.md` §4.2).
* **Kalibrasi MIMIC-IV kasar.** `DELTA_HEPATIC` = selisih ln OR (hepatik → kematian rawat inap) antara admisi dengan kedua obat pasangan vs satu obat saja. Tanpa penyesuaian kovariat, satu senter (BIDMC), ko-preskripsi per admisi tanpa cek tumpang-tindih waktu, pencocokan nama obat substring (omeprazole juga menangkap esomeprazole). Cross-check usia (−0,175) dan eGFR<60 (−0,255) berarah negatif, jadi FAERS (usia) dan rumus spesifikasi (ginjal) tetap dipakai; arah negatif ini kemungkinan efek kohort ICU, bukan bukti bahwa usia/ginjal menurunkan risiko.
* **Override kurasi tangan.** `KNOWN_RULES` (`api/app.py`, 16 pasangan) mengganti keluaran model (mis. Paracetamol+Ibuprofen mentah 0.734 menjadi 0.08); nilainya author-curated tanpa sitasi per aturan, bukan hasil model.
* **Stage 2 belum divalidasi** (lihat §3.3); penalti kecuali QTc berlaku untuk pasangan obat apa pun. Tidak ada metrik Stage 2.
* **Angka entitas memakai lima seed (42-46) pada `patience 10`: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281**; simpangan 0.0065 yang dilaporkan pada `patience 4` adalah artefak early stopping; run random berhenti di batas 30 epoch saat masih membaik.
* **Sebaran antar-seed yang dilaporkan terlalu optimis (audit 2026-11-16).** Pelatihan ulang 3 seed dengan `patience 10` memberi cold-start **0.7408 ± 0.0366** (0.7614 / 0.6986 / 0.7625, epoch berhenti 28/12/34) dan scaffold **0.6660 ± 0.0167**. Sd cold-start 5,6× lebih lebar dari yang terdokumentasi: `patience 4` menghentikan setiap seed pada keadaan belum konvergen yang sama sehingga ketiganya berdekatan. CI 95% cold-start (±0,0909) **lebih lebar daripada selisih ke GMPNN-CS (0,0340) dan SA-DDI (0,0506)**, sehingga perbandingan apa pun ke literatur pada split ini tidak dapat dipertahankan secara statistik (`AUDIT_REPORT.md` §8.3). Sweep 5 seed 19 November 2026 menggantikan angka itu: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281 (`runs_kaggle/seed_variance.json`).
