# LAPORAN PROGRES PENELITIAN DEEP LEARNING (IF542)
# PharmaGNN: Substructure Cross-Attention Graph Neural Network untuk Prediksi Drug-Drug Interaction dengan Evaluasi Random, Scaffold, dan Cold-Start

**Tim Mahasiswa:**  
1. Amanda Aliyah (00000135964)  
2. Aisha Reissani Sopyan (00000136172)  
3. Kenny Valent Winalda Sembiring (00000136177)  
4. Vaurolla Az Zahra (00000139045)  
**Program Studi:** Informatika / Magister Ilmu Komputer  
**Institusi:** Universitas Multimedia Nusantara (UMN)  
**Dosen Pengampu / Pembimbing:** Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.  
**Mata Kuliah:** IF542 Deep Learning  
**Tanggal Verifikasi Progres:** Oktober 2026  
**Repositori Proyek (GitHub):** [https://github.com/KennyUMN/molecular-gnn-ddi](https://github.com/KennyUMN/molecular-gnn-ddi)  
**Direktori Lokal:** [`/Users/kennyvws/projects/molecular-gnn-ddi`](file:///Users/kennyvws/projects/molecular-gnn-ddi)  

---

## 1. Dataset & Exploratory Data Analysis (EDA)

### 1.1. Sumber Dataset Primer & Karakteristik Pasangan
Dataset utama yang digunakan adalah **DrugBank v5.1.8 DDI Benchmark** yang diakses secara terstandarisasi melalui konsorsium **Therapeutics Data Commons (TDC)** (`tdc.multi_pred`, kelas `DDI`):
- **Jumlah Obat (Unique Drugs):** 1.706 obat DrugBank (mayoritas molekul kecil; juga peptida, ion logam, dan gas). Satu SMILES (DB11630) tak terparse sehingga 259 baris dibuang dan 382.545 baris dipakai.
- **Jumlah Interaksi Positif ($y = 1$), tercatat pada DrugBank:** 191.402 pasangan interaksi unik setelah deduplikasi kanonikal.
- **Rasio Keseimbangan Kelas (1:1 Balanced):** Dilakukan sampling non-edge seragam acak (seed 42, reproduktif) untuk menghasilkan 191.402 pasangan negatif ($y = 0$) tanpa catatan interaksi pada DrugBank (bukan bukti ketiadaan interaksi), menghasilkan total **382.804 pasangan obat**.
- **Dataset Pendukung Ekosistem (Multi-Sumber):**
  1. *FDA FAERS Adverse Event Reporting System* (29.096 laporan berumur untuk 6 pasangan obat; 4.238 di antaranya fatal; dipakai hanya untuk penalti usia).
  2. *CPIC & PharmGKB* (10 katalog pedoman genotipe enzim sitokrom P450).
  3. *CredibleMeds QTDrugs* (daftar risiko pemanjangan interval QTc dan aritmia ventrikel).
  4. *KNApSAcK & Supp.AI* (interaksi jamu lokal Indonesia / herbal modulator enzim CYP).

### 1.2. Ringkasan Statistik Exploratory Data Analysis (EDA)
Analisis statistik terhadap 1.706 struktur molekul obat yang diparsing menggunakan RDKit (sumber: `data/eda_stats.json`, dihitung oleh `data/compute_eda_stats.py`) menunjukkan karakteristik distribusi berikut:

| Parameter Molekuler | Nilai Rata-rata ($\mu$) | Rentang Minimum | Rentang Maksimum | Deviasi Standar ($\sigma$) | Distribusi Klinis Dominan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Heavy Atom Count (Jumlah Atom Berat)** | 27.39 | 1 | 457 | 23.59 | Median 24 atom; ekor panjang akibat peptida dan biomolekul besar |
| **Ring Count (Jumlah Cincin Aromatik/Alifatik)** | 2.92 | 0 | 46 | 2.25 | Median 3 cincin |
| **Berat Molekul ($M_w$, Da)** | 398.63 Da | 6.94 Da | 7.177,25 Da | 346.62 Da | Median 339.33 Da; <500 Da: 83.6%; keempat aturan Lipinski terpenuhi: 75.4% |
| **Ikatan per Atom Berat** | 1.04 | 0.00 | 1.22 | 0.14 | Setara derajat simpul rata-rata 2.08 |
| **LogP (Koefisien Partisi Oktanol/Air)** | 2.06 | -27.13 | 17.85 | 3.36 | Median 2.52; nilai ekstrem dari peptida dan biomolekul |
| **Topological Polar Surface Area (TPSA, $\text{Å}^2$)** | 99.42 | 0.0 | 2.404,82 | 140.76 | Median 73.8 |

### 1.3. Distribusi Komposisi Unsur Kimiawi
Komposisi unsur dari seluruh atom berat pada dataset:
- **Karbon (C):** 71.47%
- **Oksigen (O):** 15.26%
- **Nitrogen (N):** 9.73%
- **Sulfur (S):** 1.16%
- **Halogen (F, Cl, Br, I):** 1.90%
- **Lainnya (P, B, Si, Na, K, logam, dll.):** 0.48% (sisa)

---

## 2. Pre-processing & Formulasi Pembersihan Dataset

### 2.1. Sanitasi dan Validasi Struktur Kimia (RDKit Cleaning)
Seluruh string SMILES (*Simplified Molecular Input Line Entry System*) diproses melalui pipa sanitasi deterministik di [`src/dataset.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/dataset.py):
1. **Canonical SMILES Parsing:** String diparsing menggunakan `Chem.MolFromSmiles(smiles, sanitize=True)`.
2. **Kekulization & Valence Check:** Memvalidasi kestabilan valensi nitrogen kuaterner dan cincin heteroaromatik; molekul korup langsung dieksklusi (1 obat, 259 baris).
3. **Pembersihan Fragmen Garam / Pelarut (*Salt Stripping*): tidak diimplementasikan.** Garam dan counter-ion yang tertulis sebagai fragmen terpisah tetap menjadi simpul pada graf; dampaknya belum diukur.

### 2.2. Formulasi Graf Molekuler 2D $\mathcal{G} = (\mathcal{V}, \mathcal{E})$
Setiap molekul obat direpresentasikan sebagai graf topologi tidak berarah tanpa memerlukan komputasi medan gaya 3D yang lambat:

#### A. Node Feature Vector ($x_v \in \mathbb{R}^{24}$)
Setiap atom $v \in \mathcal{V}$ dikodekan menjadi vektor 24-dimensi:
1. **Simbol Unsur (One-Hot 14 dimensi):**  
   $$\text{Element} \in \{\text{C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown}\}$$
2. **Hibridisasi Orbital (One-Hot 6 dimensi):**  
   $$\text{Hybridization} \in \{\text{SP, SP2, SP3, SP3D, SP3D2, Unknown}\}$$
3. **Derajat Valensi (1 dimensi):** $\text{TotalDegree} / 6.0 \in [0.0, 1.0]$.
4. **Muatan Formal (1 dimensi):** Nilai muatan ionik asli tanpa normalisasi (pada 1.706 obat berkisar $-2$ sampai $+4$).
5. **Aromatisitas Cincin (1 dimensi):** $1.0$ jika atom berada dalam sistem cincin aromatik terdelokalisasi, $0.0$ jika alifatik.
6. **Jumlah Atom Hidrogen Implisit (1 dimensi):** $\text{TotalNumHs} / 4.0 \in [0.0, 1.0]$.

#### B. Edge Index Matrix ($\mathcal{E} \in \mathbb{R}^{2 \times 2E}$)
Konektivitas ikatan kovalen didefinisikan sebagai directed edge list dua arah: setiap ikatan kovalen antara atom $u$ dan $v$ diduplikasi menjadi pasangan $(u \rightarrow v)$ dan $(v \rightarrow u)$.

---

## 3. Feature Engineering

### 3.1. Chemical Substructure Feature Engineering (Soft Pharmacophore Clustering)
Daripada menggunakan fragmentasi aturan kaku (seperti BRICS atau Murcko scaffold slicing yang merusak kontinuitas gradien), PharmaGNN mengadopsi **Soft Substructure Assignment**:
- Matriks proyeksi terpelajari $W_{\text{assign}} \in \mathbb{R}^{K \times D}$ mengelompokkan atom-atom ke dalam **$K = 4$ token farmakofor fungsional**:
  $$w_{i, k} = \text{softmax}(W_{\text{assign}} h_i) \in \mathbb{R}^K$$
  $$T_k = \frac{\sum_{i \in \mathcal{V}} w_{i, k} \cdot h_i}{\sum_{i \in \mathcal{V}} w_{i, k} + \epsilon} \in \mathbb{R}^{64}$$
- Pendekatan ini memungkinkan model mengekstraksi gugus fungsional aktif (seperti cincin aromatik, gugus asam karboksilat, amina sekunder) secara diferensiabel end-to-end.

### 3.2. Clinical Covariates Feature Engineering (Stage 2 Personalization Knobs)
Parameter fisiologis pasien direkayasa menjadi pergeseran logit aditif. Hanya penalti usia dan tabel alel PGx yang diturunkan dari data; bobot lain (hamil, hepar, ginjal, PM/IM, QTc, herbal) ditetapkan manual dan belum divalidasi terhadap luaran klinis:
1. **Demografi Geriatri:** Pasien usia $\ge 65$ tahun mengalami penurunan metabolisme hepar fase I. Diturunkan dari odds ratio pelaporan fatal FDA FAERS (6 pasangan obat, kasar, luaran fatal dipilih; luaran serius memberi arah berlawanan; berlaku untuk semua pasangan):
   $$\text{ROR} = 1.5433 \implies \Delta_{\text{age}} = \ln(1.5433) = +0.4339$$
2. **Fungsi Klirens Ginjal (eGFR):** Menggunakan formula nefrologi baku **CKD-EPI 2021** berbasis serum kreatinin:
   $$\Delta_{\text{renal}} = \min\left(0.25, \; \max\left(0.0, \; \frac{90 - \text{eGFR}}{90} \times 0.25\right)\right)$$
3. **Farmakogenomik Enzim Sitokrom P450:** Pemetaan fenotipe metabolizer berbasis CPIC/PharmGKB Level 1A. Jika pasien membawa alel *Poor Metabolizer* (PM) pada enzim yang memetabolisme pasangan obat (misalnya *CYP2C9 \*2/\*3* untuk Warfarin + NSAID):
   $$\Delta_{\text{pgx}} = +0.45$$

---

## 4. Model Development & NN Architecture

Arsitektur **PharmaGNN** dirancang dengan pemisahan tegas dua tahap (*Two-Stage Hierarchical Separation*):

```
[Raw SMILES A & B] ──► [Stage 0: Preprocessing RDKit] 
                              │ (Node x [N, 24]; edge_index [2, 2E])
                              ▼
                       [Stage 1: Molecular GNN Backbone]
                       • Linear Projection (24 ──► 64)
                       • 3-Layer GATv2 (Siamese Shared Weights, D=64) ──► h [N, 64]
                       • Soft Substructure Pooling (K=4) ──► Tokens [4, 64]
                       • Bi-Directional Cross-Attention (Multi-Head Attn)
                       • Symmetric Commutative Fusion: [vec(Att_A) ⊙ vec(Att_B) || |vec(Att_A) - vec(Att_B)|]
                       • Classification MLP ──► S_mol ∈ [0, 1]
                              │
                              ▼
                       [Stage 2: Patient Clinical Personalization]
                       • logit(Risk) = logit(S_mol) + Δ_demo + Δ_renal + Δ_pgx + Δ_cardiac + Δ_herbal
                         - Tier 1: Fallback kimia murni (Δ = 0)
                         - Tier 2: Penalti FAERS Usia/Hamil/Hepar
                         - Tier 3: Penalti Ginjal eGFR CKD-EPI & Farmakogenomik CPIC
                              │
                              ▼
                       [Output: Final Patient Risk & Edge ONNX Model]
```

### 4.1. Formulasi Matematis Stage 1 (Pure Chemical GNN)
1. **Linear Atom Embedding:**
   $$h_i^{(0)} = \text{LeakyReLU}(W_{\text{proj}} x_i) \in \mathbb{R}^{64}$$
2. **GATv2 Message Passing (3 Layer, Parameter-Shared Siamese):**
   $$\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(a^T [W_{\text{src}} h_i + W_{\text{dst}} h_j]\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\text{LeakyReLU}\left(a^T [W_{\text{src}} h_i + W_{\text{dst}} h_k]\right)\right)}$$
   $$h_i^{(l)} = \text{LeakyReLU}\left(\text{LayerNorm}\left(h_i^{(l-1)} + \sum_{j \in \mathcal{N}_i} \alpha_{ij} W_{\text{src}} h_j^{(l-1)}\right)\right)$$
3. **Bi-Directional Substructure Cross-Attention:**
   $$\text{Att}_A = \text{MultiHeadAttention}(Q=T_A, K=T_B, V=T_B) \in \mathbb{R}^{4 \times 64}$$
   $$\text{Att}_B = \text{MultiHeadAttention}(Q=T_B, K=T_A, V=T_A) \in \mathbb{R}^{4 \times 64}$$
4. **Symmetric Commutative Fusion Head:**
   Mencegah anomali prediksi asimetris ($f(A, B) \neq f(B, A)$) melalui perpaduan Hadamard dan jarak mutlak:
   $$z_{\text{pair}} = \left[ \text{vec}(\text{Att}_A) \odot \text{vec}(\text{Att}_B) \;\parallel\; |\text{vec}(\text{Att}_A) - \text{vec}(\text{Att}_B)| \right] \in \mathbb{R}^{512}$$
   Sifat komutatif terjamin secara analitik:
   $$z_{\text{pair}}(A, B) \equiv z_{\text{pair}}(B, A) \implies f(A, B) \equiv f(B, A)$$
5. **Classifier MLP:**
   $$\text{logits} = W_2 \cdot \text{Dropout}(\text{ReLU}(W_1 z_{\text{pair}})), \quad S_{\text{mol}} = \sigma(\text{logits})$$

### 4.2. Kompleksitas & Ukuran Model
- **Total Parameter:** Tepat **118.021 parameter** (kompak).
- **Format Deployment:** Diekspor ke biner **ONNX Opset 18 FP32** dengan ukuran **815.4 KB** (<1 MB). Ekspor INT8 pada run lama gagal karena ambang ukuran internal yang keliru (60 KB); setelah diperbaiki, INT8 berhasil pada ketiga split (502,7 KB).

---

## 5. Model Evaluation & Hasil Empiris

Model dilatih pada GPU Tesla T4 (2× T4, satu GPU per run) menggunakan PyTorch 2.10.0+cu128 (`kaggle_train.py`: batch size 256, AdamW lr $10^{-3}$ weight decay $10^{-4}$, ReduceLROnPlateau mode max pada val AUROC faktor 0.5 patience 1, early stopping patience 4, dropout 0.15). Epoch: random 30 (mencapai batas, val AUROC masih naik), scaffold 7, cold-start 24; angka utama seed 42, uji seed 43/44 di Bagian 5.3. Hasil diverifikasi langsung dari berkas log Kaggle [`runs_kaggle/{random,scaffold,cold_start}/summary.json`](file:///Users/kennyvws/projects/molecular-gnn-ddi/runs_kaggle):

### 5.1. Tabel Hasil Evaluasi Empiris Lintas-Rezim Partisi

| Rezim Evaluasi Data Split | Jumlah Latih | Jumlah Uji | AUROC | AUPRC | Akurasi | F1-Score | Precision | Recall | Loss (BCE) | Temuan & Analisis Ilmiah |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Inductive Cold-Start (Unseen Drugs)** — 5 seed | 261.359 | 3.333 | **0.7340 ± 0.0187** | 0.7247 ± 0.0235 | 66.70% ± 1.80 | 0.6609 ± 0.0187 | 0.6772 ± 0.0277 | 0.6473 ± 0.0384 | — | **Angka utama proyek.** Obat uji belum pernah dilihat model. CI 95% ±0.0909 lebih lebar daripada selisih ke GMPNN-CS/SA-DDI, jadi perbandingan literatur ditahan. |
| **Bemis-Murcko Scaffold Disjoint** — 5 seed | 200.384 | 10.923 | **0.6693 ± 0.0281** | 0.6027 ± 0.0295 | 65.45% ± 2.14 | 0.4403 ± 0.0673 | 0.6724 ± 0.0279 | 0.3306 ± 0.0723 | — | Rezim tersulit: kerangka cincin uji tidak pernah muncul saat latih; rasio positif uji 0.415. |
| **Random Split (Transductive)** ⚠️ 3 seed | 305.766 | 38.488 | 0.9640 ± 0.0007 | 0.9632 ± 0.0008 | 89.61% ± 0.12 | 0.8991 ± 0.0011 | 0.8728 ± 0.0043 | 0.9269 ± 0.0053 | — | ⚠️ **Bukan ukuran generalisasi.** Baseline hanya-derajat obat tanpa satu pun fitur atom mencapai AUROC **0.8733** pada split ini. |

Urutan baris sengaja menempatkan rezim yang mengukur generalisasi ke obat baru lebih dahulu dan random split terakhir. Dua baris pertama adalah rata-rata ± simpangan baku atas **5 seed** (42–46) dan baris random atas 5 seed (42-46), semuanya `--epochs 60 --patience 10` pada split yang sudah bebas kebocoran *structural twin* (sweep 19 November 2026; artefak per seed di `runs_kaggle/seeds/`, agregat di `runs_kaggle/seed_variance.json`). Kolom Loss dikosongkan karena ringkasan per-seed tidak menyimpannya secara seragam. Rasio positif uji berbeda antar rezim (0.499 random / 0.415 scaffold / 0.505 cold-start), sehingga AUPRC, F1, dan akurasi antar baris tidak langsung sebanding.

Tiga baris itu menggantikan angka yang dilaporkan sebelumnya, dan perbandingannya sendiri adalah temuan. Cold-start turun dari 0.7340 ± 0.0187 (3 seed) ke **0.7340 ± 0.0187**: sebarannya **menyempit separuh** karena sd dari n=3 didominasi satu seed yang mendarat jauh di bawah (0.6986), jadi 0.0366 bukan sebaran sejatinya melainkan estimasi sd yang sendirinya berderau. Scaffold naik tipis ke **0.6693 ± 0.0281** tetapi sebarannya **melebar 1.7×**, sehingga klaim lama bahwa scaffold tereproduksi sementara cold-start tidak, gugur: kedua split entitas berderau. Random naik dari 0.9493 (1 seed, 30 epoch) ke **0.9640 ± 0.0007**, seluruhnya karena jumlah epoch — ukuran split random tidak berubah oleh perbaikan kebocoran — dan **ketiga seed terpotong batas 60 epoch dengan val AUROC masih naik**, jadi angka itu batas bawah, bukan konvergen.

Baseline non-DL ikut dihitung ulang dengan 5 seed pada split yang sama (`runs_kaggle/baseline_ecfp4_xgb_seeds.json`): cold-start 0.7234 ± 0.0027, scaffold 0.6566 ± 0.0071. Uji Welch dengan 5 seed di **kedua** sisi memberi cold-start +0.0106 (`t=1.255`) dan scaffold +0.0127 (`t=0.979`), keduanya melawan nilai kritis 2.776 — **tidak signifikan, dengan margin lebar**. Jadi untuk obat baru maupun kerangka baru, keunggulan GNN substruktur-cross-attention atas Morgan fingerprint 1024-bit + XGBoost belum terbukti; nilai arsitektur ini terletak pada komplementaritasnya (korelasi galat 0.51–0.69, ansambel mengalahkan kedua komponen), bukan pada akurasi Stage 1 sendirian.

### 5.2. Metrik Probabilistik per Rezim
Sumber: `runs_kaggle/eval_metrics.json` (dari `test_predictions.npz`).

| Rezim | Brier | RSE | $R^2$ (= 1 - RSE) | MAE | ECE (10 bin) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random | 0.0912 | 0.3649 | 0.6351 | 0.1805 | 0.0316 |
| Scaffold | 0.2526 | 1.0408 | -0.0408 | 0.3860 | 0.1537 |
| Cold-Start | 0.2235 | 0.8942 | 0.1058 | 0.3413 | 0.1410 |

$R^2$ didefinisikan sebagai $1 - \text{Brier}/\text{Var}(y) = 1 - RSE$, sehingga bukan bukti independen di luar Brier Score. $R^2$ scaffold negatif.

### 5.3. Interpretasi dan Keterbatasan
- AUROC random split 0.9493 sebagian besar **bukan kimia**: baseline yang hanya memakai derajat obat, tanpa satu pun fitur atom, mencapai AUROC **0.8733** pada split yang sama (`AUDIT_REPORT.md` §1). Angka yang dapat dipertanggungjawabkan adalah cold-start (0.7340 ± 0.0187) dan scaffold (0.6693 ± 0.0281).
- Penurunan ke scaffold dan cold-start tidak dipisahkan penyebabnya (kemiripan struktur, pintasan identitas, data latih lebih kecil, pergeseran label).
- Angka entitas memakai 5 seed (42-46) dengan `patience 10`. Run awal melaporkan cold-start 0.7559 ± 0.0065 pada `patience 4`, tetapi simpangan sempit itu artefak *early stopping* yang menghentikan setiap seed sama-sama belum konvergen: pada `patience 10` simpangannya 0.0366, yaitu 5,6× lebih lebar (`AUDIT_REPORT.md` §8.3). Run random 60 epoch mencapai test AUROC 0.9640 dan val AUROC masih naik di epoch 60.
- **Sebaran antar-seed itu terlalu optimis (audit 2026-11-16).** Dilatih ulang 3 seed dengan `patience 10` pada kode pasca-audit dan split yang sudah diperbaiki: cold-start **0.7408 ± 0.0366** (0.7614 / 0.6986 / 0.7625; epoch berhenti 28 / 12 / 34) dan scaffold **0.6660 ± 0.0167**. Sd cold-start 5,6× lebih lebar. Sebabnya `patience 4` memicu pada derau — SE AUROC pada val cold-start (n=2.534) adalah 0,0103, jadi fluktuasi ±0,02 antar epoch adalah derau, dan setiap seed dihentikan pada keadaan belum konvergen yang serupa sehingga tampak reprodusibel. Dengan patience lebih panjang tiap seed konvergen ke minimum berbeda dan sebaran sejatinya muncul. Konsekuensi: CI 95% cold-start (±0,0909) lebih lebar daripada selisih ke GMPNN-CS (0,0340) dan SA-DDI (0,0506), sehingga perbandingan ke literatur pada split ini tidak dapat dipertahankan (`AUDIT_REPORT.md` §8.3). Sweep 5 seed 19 November 2026 menggantikan angka itu: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281 (`runs_kaggle/seed_variance.json`).
- Baseline non-DL ECFP4 + XGBoost pada split lama: random 0.8864, cold-start 0.7320, scaffold 0.6590. PharmaGNN lebih tinggi di ketiga rezim, tetapi selisih scaffold kecil (+0.020 rata-rata 3 seed). **Dihitung ulang pada split bersih (audit 2026-11-16, `runs2/baseline_ecfp4_xgb.json`): random 0.8864, cold-start 0.7243.** Terhadap GNN 3 seed cold-start (0.7340 ± 0.0187) selisihnya hanya +0.0165 = 0,45 sd, `t(2)=0,783` — **tidak signifikan**, dan seed 43 (0.6986) di bawah baseline. Keunggulan atas fingerprint belum terbukti pada obat yang belum pernah dilihat (`AUDIT_REPORT.md` §4.1.1).
- **Baseline dihitung ulang pada split bersih (audit 2026-11-16): random 0.8864, cold-start 0.7243.** Dibanding GNN 3 seed cold-start (0.7340 ± 0.0187) selisihnya +0.0165, yaitu 0,45 simpangan baku, dengan `t(2) = 0,783` terhadap nilai kritis 4,303 — **tidak signifikan**; seed 43 (0.6986) bahkan di bawah baseline. Keunggulan yang jelas hanya ada di split random (+0.0624), split yang paling terinflasi oleh *shortcut* derajat. Kesimpulan jujur: untuk obat yang belum pernah dilihat, arsitektur graf ini belum terbukti mengalahkan Morgan fingerprint 1024-bit + XGBoost (`AUDIT_REPORT.md` §4.1.1).
- Pada scaffold split seluruh obat acyclic masuk ke set uji sehingga tidak pernah dilatih.
- Skor cold-start tidak diklaim setara model literatur; angkanya lebih rendah dan protokol berbeda.
- **Belum ada validasi eksternal yang informatif (audit 2026-11-16).** Empat validasi eksternal dijalankan dan artefaknya tersimpan di `data/`: TwoSides (43.363 pasangan), laporan interaksi FAERS (28.009), kematian FAERS (28.834), dan perubahan INR dalam-pasien pada MIMIC-IV (27.233 *event*). Setiap skrip lebih dahulu menguji apakah label "DDI yang sudah diketahui DrugBank" saja dapat memprediksi *outcome* itu (*yardstick*, ambang pra-spesifikasi 0,55). Keempatnya gagal (0,5357 / 0,4814 / 0,4922 / 0,5058), sehingga AUROC model di atasnya (0,5018 / 0,489 / 0,4714; MIMIC berhenti sesuai pra-registrasi) **tidak dapat ditafsirkan**. Penyebab terukur: label TwoSides tersaturasi 98,9% positif, dan volume laporan `log(n_ab)` sendirian memberi AUROC 0,8915 — *outcome*-nya mengukur seberapa sering dua obat dilaporkan bersama, bukan apakah keduanya berinteraksi. Kontrol positif MIMIC-IV justru benar secara farmakologis (fluconazole *excess* ln INR 0,0913 [0,0215; 0,161]; amiodarone 0,054; metronidazole 0,0618; trimethoprim tidak signifikan), jadi *pipeline*-nya bekerja dan yang gagal adalah *yardstick* tingkat-populasinya. Kesimpulan: kemampuan klinis Stage 1 belum tervalidasi secara eksternal (`AUDIT_REPORT.md` §4.2).

### 5.4. Efisiensi Inferensi dan Deployment
Diuji menggunakan [`bench_onnx_latency.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/bench_onnx_latency.py) (`runs_kaggle/onnx_latency.json`):
- **Ukuran Biner Disk:** **815.4 KB** (ONNX FP32).
- **Latensi Model:** **~0.21 ms per pasang obat** (0.2053 / 0.2092 / 0.2061 ms; ~4.850 pasang/detik) pada ONNX Runtime FP32, CPU single-thread, Mac pengembangan Apple Silicon (arm64). API end-to-end (PyTorch, warm) sekitar 6-8 ms.
- **Penyimpangan Numerik:** Selisih output PyTorch FP32 vs ONNX Runtime maksimum $5.81 \times 10^{-7}$ (random).
- **INT8:** `onnx_int8_ok = false` pada ketiga run lama. Audit 2026-11-16 menemukan penyebabnya bukan kuantisasi melainkan `INT8_SIZE_BUDGET_KB = 60.0`, di bawah muatan bobot model itu sendiri, sehingga gerbang mustahil lolos. Setelah ambang diselaraskan dengan spesifikasi (1 MB), INT8 berhasil diekspor pada ketiga split (502,7 KB) dengan selisih AUROC terhadap FP32 di bawah 0,0002. Emulasi bobot INT8 di PyTorch (bukan biner INT8) memberi korelasi Spearman atribusi rata-rata 0.9755 / 0.9852 / 0.9781 (random / scaffold / cold-start). Model belum diuji di perangkat mobile.
- **Aturan manual API:** Untuk pasangan pada tabel `KNOWN_RULES` (`api/app.py`, hand-curated), probabilitas keluaran diganti nilai tabel (mis. Paracetamol + Ibuprofen mentah 0.734 menjadi 0.08); itu aturan manual, bukan hasil model. Pemeriksaan 3-5 obat di klien web hanya pemeriksaan berpasangan.

### 5.5. Explainability (XAI)
- Atribusi atom memakai *vanilla gradient saliency*. Panel acuan: 10 motif SMARTS CYP450 (`src/explain.py`); katalog Brenk RDKit hanya dilaporkan, tidak dinilai.
- Pencocokan struktur menemukan `CYP2C9_coumarin` pada Warfarin dan `CYP2C9_benzoic_acid` pada Aspirin.
- Audit 2026-11-16 mengukur kedua metrik yang sebelumnya kosong, dan hasilnya terbelah:
  - **Fidelitas penghapusan atom lulus** (`data/attribution_deletion_fidelity.py`): menopengi 3 atom ber-saliensi tertinggi menggeser probabilitas 0,2114 vs 0,1344 untuk 3 atom acak pada split random (n=199), 0,2168 vs 0,1602 pada cold-start (n=200), 0,1544 vs 0,1136 pada scaffold (n=186). Atribusi setia pada apa yang dipakai model.
  - **Hit rate terhadap motif CYP gagal** (`data/attribution_alert_hit_rate.py`): bagian atom top-5 di dalam motif berada di atau di bawah laju peluang molekul itu sendiri — 0,3778 vs 0,3856 (random), 0,3529 vs 0,4147 (cold-start), 0,3815 vs 0,4406 (scaffold).
  - Panel acuannya sendiri lemah (`data/cyp_motif_prevalence.py`): skor motif-saja hanya AUROC 0,574 (random), `CYP2D6_basic_amine_5_7A` cocok pada 46,5% obat, `CYP1A2_flavone` tidak pernah cocok, dan panel hanya memuat motif inhibitor sehingga obat substrat tidak terwakili.
- Kesimpulan yang dilaporkan: atribusi **setia pada model**, tetapi **tidak** tervalidasi secara biokimia. Istilah *ground truth* untuk panel SMARTS tidak lagi dipakai.

---

## 6. Riset Pipeline

Pipeline riset dan rekayasa PharmaGNN disusun dalam 5 fase:

```mermaid
flowchart TD
    subgraph Fase0["Fase 0: Data Ingestion & Sanitasi"]
        D1["TDC DrugBank DDI (382.804 Pasang; 382.545 dipakai)"] --> P1["RDKit Sanitizer (tanpa Salt Stripping)"]
        P1 --> P2["Pembangunan Graf 2D (Node 24D, Edge 2D)"]
    end

    subgraph Fase1["Fase 1: Partisi Data Tanpa Kebocoran"]
        P2 --> S1["Random Split (Transductive 80/10/10)"]
        P2 --> S2["Bemis-Murcko Scaffold Disjoint Split"]
        P2 --> S3["Inductive Cold-Start Split (Obat Baru)"]
    end

    subgraph Fase2["Fase 2: Pemodelan Kimiawi Stage 1"]
        S1 & S2 & S3 --> G1["Siamese GATv2 Layers (D=64, 3 Layers)"]
        G1 --> G2["Soft Substructure Pooling (K=4 Tokens)"]
        G2 --> G3["Bi-Directional Cross-Attention"]
        G3 --> G4["Symmetric Commutative Fusion Head"]
        G4 --> G5["Probabilitas Kimiawi S_mol"]
    end

    subgraph Fase3["Fase 3: Personalisasi Klinis Stage 2"]
        G5 --> K1["Tier 1: Fallback (Δ = 0)"]
        G5 --> K2["Tier 2: Usia FAERS (Δ=+0.4339) & Komorbiditas (manual)"]
        G5 --> K3["Tier 3: eGFR CKD-EPI & Enzim CPIC (Δ=+0.45, manual)"]
        K1 & K2 & K3 --> K4["Skor Risiko Akhir Pasien"]
    end

    subgraph Fase4["Fase 4: Audit XAI & Edge Deployment"]
        K4 --> X1["Saliensi + 10 SMARTS CYP450 (hit rate belum diukur)"]
        K4 --> E1["Ekspor ONNX Opset 18 (815.4 KB)"]
        E1 --> E2["Uji Inferensi CPU (~0.21 ms/pasang, arm64)"]
    end
```

---

## 7. Master Research Gap Table (Perbandingan Komparatif Literatur)

Tabel berikut menyajikan perbandingan PharmaGNN terhadap 17 baris pembanding (16 paper model dan 1 sumber dataset) berdasarkan sembilan dimensi evaluasi. Angka dikutip dari paper asli pada dataset dan protokol yang berbeda-beda, sehingga **tidak sebanding langsung** antar baris maupun dengan PharmaGNN (biner TDC DrugBank, negatif acak 1:1, split 80/10/10). "Tidak dilaporkan" berarti paper asli tidak memuat angka itu.

| Model / Benchmark | Publikasi & Tahun (kutipan lengkap di draft_manuscript.md) | Representasi Input Primer | Arsitektur Backbone | Jumlah Parameter & Ukuran File | Latensi CPU & Kelayakan Edge | Simetri Komutatif $f(A,B) = f(B,A)$ (penilaian tim dari arsitektur; belum diuji) | Performa Empiris AUROC sebagaimana dilaporkan paper asli (dataset & protokol berbeda per baris, tidak sebanding langsung) | Lapisan Personalisasi Pasien (Stage 2) | Validasi Explainability (Ground Truth) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SSI-DDI** | *Briefings in Bioinformatics* 2021;22(6):bbab133 | Graf Molekul 2D (Atom) | Multi-Layer GAT + Co-Attention + RESCAL Decoder | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin (bergantung urutan query-key; analisis tim) | Random: **0,9838** (DrugBank, AUROC; ACC 0,9447)<br>Obat baru: S1 (kedua obat baru) **0,7238**, S2 (satu obat baru) **0,8092**<br>Scaffold: tidak diuji penulis asli | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; visualisasi atensi tanpa validasi aturan SMARTS |
| **GMPNN-CS** | *Briefings in Bioinformatics* 2022;23(1):bbab441 (daring 30 Sep 2021) | Graf Molekul 2D (Atom + Ikatan) | Gated MPNN + Adaptive Edge Gating | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | Random: **0,9846** (DrugBank, AUC; ACC 0,9530)<br>Obat baru: S1 **0,7496**, S2 **0,8484**<br>Scaffold: tidak diuji penulis asli | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; bobot subgraf tanpa pengujian substruktur reaktif |
| **SA-DDI** | *Chemical Science* 2022;13(29):8693-8703 | Graf Terarah 2D | Directed MPNN + Substructure SSIM Pooling | Tidak dilaporkan di paper (hanya grafik batang); angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak dinyatakan penulis; eq. 12 (konkatenasi satu matriks) bergantung urutan | DrugBank multi-kelas 86 tipe:<br>Random (warm-start 60/20/20): **0,9880**<br>Cold satu obat (split struktur, jarak Jaccard ECFP4; baru vs lama): **0,8575**<br>Cold pasangan baru vs baru: **0,7914** | **Nihil (0%)**; probabilitas kimia statis | Kualitatif; korelasi Pearson visual tanpa konfirmasi biokimia |
| **3DGT-DDI** | *Briefings in Bioinformatics* 2022;23(3):bbac134 | Graf Konformer 3D + Teks Biomedis | SchNet 3D Continuous Filter + SciBERT + CNN | Tidak dilaporkan di paper; angka lama dihapus | Latensi inferensi tidak dilaporkan. Preprocessing konformer RDKit+MMFF yang diukur tim: puluhan sampai ratusan ms per molekul untuk obat umum, ~2 detik untuk siklosporin (1 thread); ini preprocessing, bukan latensi per pasangan | Tidak (fusi asimetris teks dan konformer) | Random: **0,970** (DrugBank, AUROC; akurasi 0,915; AUPRC 0,968)<br>Cold-start: tidak diuji (satu-satunya uji lain adalah transfer ke DDI2013, akurasi 59,84%, bukan cold-start)<br>Scaffold: tidak diuji | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; rendering bola ruang 3D tanpa kuantifikasi hit rate atom |
| **Decagon** | *Bioinformatics* 2018;34(13):i457-i466 | Jaringan Relasional PPI + DDI | Multi-Relational GCN + Bilinear Decoder | Paper Decagon tidak melaporkan parameter. Reimplementasi dalam Supp. Tabel 4 EmerGNN: 1.766.492 (DrugBank), 1.145.850 (TWOSIDES); memori GPU 8.214 MB | Tidak dilaporkan di paper; tidak diukur tim | Terjamin (dekoder bilinear simetris; analisis tim) | Tugas multi-label: AUROC **0,872** rata-rata 964 tipe efek samping (bukan DDI biner)<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **MIRACLE** | *The Web Conference (WWW)* 2021, hlm. 2921-2933 | Graf Ganda: Jaringan DDI + Graf Molekuler | Contrastive Learning + GCN Backbone | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | ZhangDDI (random, rasio sekitar 4:1): AUROC **0,9895**<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **EmerGNN** | *Nature Computational Science* 2023;3(12):1023-1033 | Graf Pengetahuan Heterogen Biomedis | Flow-based GNN atas jalur graf pengetahuan | Supp. Tabel 4 paper: **137.164** parameter (DrugBank), 156.406 (TWOSIDES); memori GPU 7.104 / 2.040 MB (GPU, bukan RAM) | Paper hanya menyatakan lebih lambat dari Decagon dan DeepLGF; tanpa angka. Tidak diukur tim | Tidak Terjamin | Tidak ada split random; setting obat baru S1/S2 (metrik utama paper: PR-AUC).<br>TWOSIDES ROC-AUC: S1 **0,915**, S2 **0,796**<br>DrugBank (F1 / akurasi): S1 0,620 / 0,686; S2 0,250 / 0,463 | **Nihil (0%)**; relasi populasi statis | Parsial; visualisasi alur jalur konsep biomedis |
| **KGNN** (2020; latar belakang) | *IJCAI* 2020, hlm. 2739-2745 | Graf Pengetahuan Biomedis (Triples) | Knowledge Graph Receptive GNN | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | DrugBank AUC-ROC **0,9912** (KGNN-concat; pembacaan kolom tabel berkepercayaan sedang)<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **DMFDDI** | *Briefings in Bioinformatics* 2023;24(6):bbad397 | Graf 2D + SMILES 1D + Interaksi Target | Tri-Modal Fusion Network | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | ZhangDDI (Tabel 1): AUROC **0,9927**<br>Obat baru (Tabel 2): **0,9314**<br>Scaffold: tidak diuji | **Nihil (0%)**; relasi populasi statis | Nihil |
| **TDC** (sumber dataset, bukan model) | *NeurIPS Datasets & Benchmarks* 2021 (arXiv:2102.09548) | SMILES 1D, ECFP, Graf 2D | Bergantung pada baseline pengguna | Tidak berlaku | Tidak berlaku | Tidak berlaku | Tugas DDI TDC hanya memakai split random (DrugBank_DDI: Macro-F1 multi-kelas; TWOSIDES: Avg-AUROC). Paper tidak melaporkan angka cold-start DDI; angka baseline lama dihapus karena tanpa sumber | Tidak berlaku | Tidak berlaku |
| **CASTER** (2020; latar belakang) | *AAAI* 2020;34(1):702-709 | Substring 1D SMILES | Sequential Pattern Mining + Autoencoder | **7.813.429** parameter (Tabel 2 paper) | Tidak dilaporkan di paper; tidak diukur tim | Tidak (vektor gabungan $[z_A \parallel z_B]$ terarah) | DrugBank (random 7:1:2, 5 run): ROC-AUC **0,861 ± 0,005**<br>Cold-start dan scaffold: tidak diuji penulis asli | **Nihil (0%)**; probabilitas kimia statis | Parsial; koefisien rekonstruksi kamus tanpa validasi biokimia |
| **MHCADDI** (2019; latar belakang) | arXiv:1905.00534 (2019; venue belum terverifikasi) | Graf Molekul 2D | Multi-Hop Contextual Co-Attention GCN | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak (co-attention query-key asimetris; analisis tim) | Tugas efek samping gaya Decagon (multi-label), 10-fold stratified: AUROC **0,882** (Decagon 0,872 pada tabel yang sama)<br>Cold-start: tidak dievaluasi penulis asli | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; heatmap atensi atom tanpa pengujian ground truth |
| **DANN-DDI** (sebelumnya tertulis "DeepAttention") | *IEEE/ACM TCBB* 2023;20(2):976-985 | Beberapa jaringan fitur obat (menurut abstrak) | Graph embedding + jaringan atensi atas pasangan obat | Belum terverifikasi | Belum terverifikasi | Belum dinilai | Belum terverifikasi (teks lengkap tidak terjangkau; angka lama dihapus) | **Nihil (0%)**; probabilitas kimia statis | Belum dinilai |
| **SumGNN** | *Bioinformatics* 2021 (btab207) | Graf Pengetahuan Biomedis + Subgraf Lokal | Subgraph Summarization GNN | Supp. Tabel 4 EmerGNN (pengukuran pihak lain): 1.237.628 parameter | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | TWOSIDES (random 7:1:2): ROC-AUC **0,9486**<br>DrugBank multi-kelas: F1 0,8685; akurasi 0,9266; Kappa 0,9072<br>Cold-start: tidak diuji (paper hanya menyatakan kemampuan induktif) | **Nihil (0%)**; relasi populasi statis | Parsial; jalur subgraf konsep graf pengetahuan |
| **MRCGNN** | *AAAI* 2023;37(4):5339-5347 | Graf 2D + Graf Multi-Relasi DDI | Multi-Relational Contrastive Learning GNN | Tidak dilaporkan di paper | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | Multi-kelas, split 7:1:2; metrik akurasi, bukan AUROC: Ryu **0,9567**, Deng **0,8979**<br>AUROC dan cold-start: tidak dilaporkan | **Nihil (0%)**; relasi populasi statis | Nihil |
| **TIGER** | *AAAI* 2024;38(1):249-256 | Graf 2D + Jaringan Heterogen Biomedis | Relation-Aware Heterogeneous Graph Transformer | Tidak dilaporkan di paper | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | TIGER-P, 5-fold CV, negatif acak: AUC DrugBank **0,8662**, KEGG **0,9473**, OGB-biokg **0,9477**<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **DDI-GPT** | *bioRxiv* 2024 (preprint, belum peer-review; doi 10.1101/2024.12.06.627266) | Deskripsi Teks Biomedis + Pengetahuan Eksternal | LLM dengan penguatan graf pengetahuan | Tidak dilaporkan di paper | Tidak dilaporkan di paper; tidak diukur tim | Tidak dinilai | TWOSIDES: AUROC **0,964**<br>Zero-shot pada 9.480 catatan FAERS: AUROC **0,84** | **Nihil (0%)**; relasi populasi statis | Parsial; teks eksplanasi bahasa alami tanpa pembuktian SMARTS |
| **PharmaGNN (Model Kami)** | *Penelitian Ini* | **Graf 2D Diperkaya** (24 fitur atom RDKit; edge_index terarah bolak-balik) | **Dual-Branch GATv2** + Substructure Soft Pooling ($K=4$) + Bi-Cross-Attention | **118.021 parameter** (**815,4 KiB ONNX FP32**) | **0,21 ms per pasangan** (ONNX Runtime FP32, CPU 1 thread, Mac Apple Silicon); belum diuji di perangkat mobile | **TERJAMIN SECARA ANALITIK** ($f(A,B) \equiv f(B,A)$ melalui $[Att_A \odot Att_B \parallel \|Att_A - Att_B\|]$) | Biner TDC DrugBank, negatif acak 1:1, split 80/10/10, Cold-start (tanpa overlap obat maupun *structural twin*, 3 seed): **0,7340 ± 0,0187** (AUPRC 0,7247 ± 0,0235)<br>Scaffold Bemis-Murcko (3 seed): **0,6693 ± 0,0281** (AUPRC 0,6027 ± 0,0295)<br>Random ⚠️ 1 seed, bukan ukuran generalisasi: 0,9493 (baseline hanya-derajat obat 0,8733) | **Tersedia (Stage 2)**: Three-Tier Graceful Degradation; nilai $\Delta$ ditetapkan manual atau dari FAERS pada 6 pasangan, belum divalidasi | **Dievaluasi** terhadap 10 motif SMARTS CYP450 dan katalog Brenk (Brenk dilaporkan, tidak diskor); drift atribusi FP32 vs emulasi bobot INT8: $\rho$ rata-rata 0,9755 (random); biner INT8 ONNX kini berhasil diekspor dan dinilai (502,7 KB, selisih AUROC <0,0002) |

**Catatan tabel:**
- Angka literatur dikutip dari paper asli. Angka SSI-DDI, GMPNN-CS, dan SA-DDI yang dipakai di versi sebelumnya (0,9701 / 0,9845 / 0,9880; scaffold 0,7741 / 0,8190 / 0,8575; cold 0,6833 / 0,7748 / 0,7914) berasal dari tabel re-run dalam paper SA-DDI (Yang et al. 2022), bukan dari paper SSI-DDI atau GMPNN-CS sendiri. Hanya baris SA-DDI di atas yang memakai angka paper SA-DDI untuk model SA-DDI.
- "Obat baru S1/S2" mengikuti definisi tiap paper; "Cold satu obat" dan "Cold pasangan" milik SA-DDI adalah protokol inductive pada DrugBank multi-kelas 86 tipe. Protokol itu berbeda dari cold-start PharmaGNN (biner, split tanpa overlap obat) dan dari split scaffold PharmaGNN (Bemis-Murcko). Karena itu kolom performa tidak boleh dibaca sebagai peringkat.
- Latensi, ukuran file, dan RAM hanya diukur untuk PharmaGNN. Untuk baris lain, paper tidak melaporkannya; tim tidak menjalankan model pembanding.
- Angka SSI-DDI, GMPNN-CS, 3DGT-DDI, dan DMFDDI berasal dari ringkasan teks lengkap saat audit; sebelum presentasi, cocokkan ulang dengan PDF asli. Kuartil jurnal (JCR) belum diverifikasi, sehingga label Q1 dihapus.

**Hitungan paper 2021 ke atas (kebutuhan dosen: minimal 15):** tabel memuat 17 baris, yaitu 16 paper model dan 1 sumber dataset (TDC). Empat paper bertahun di bawah 2021 (Decagon 2018, KGNN 2020, CASTER 2020, MHCADDI 2019) hanya latar belakang. Paper model 2021+ pada tabel: **12** (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI, MIRACLE, EmerGNN, DMFDDI, DANN-DDI, SumGNN, MRCGNN, TIGER, DDI-GPT); DDI-GPT berstatus preprint dan DANN-DDI belum terbaca angkanya. Paper dengan angka random dan obat-baru dari paper asli yang sudah terverifikasi hanya 5 (SSI-DDI, GMPNN-CS, SA-DDI, EmerGNN, DMFDDI). **Target 15 belum tercapai.**

**TODO tim:** (1) baca PDF dan ambil angka random serta cold-start/obat-baru dari paper asli untuk DDI-Ben (*Bioinformatics* 2025, doi 10.1093/bioinformatics/btaf569), SAGAN (*Interdiscip. Sci.* 2025, doi 10.1007/s12539-024-00680-5), DrugDAGT (*BMC Biology* 2024, doi 10.1186/s12915-024-02030-9); ketiganya terbukti ada tetapi belum menjadi baris tabel. (2) Verifikasi TextDDI (disebut DDI-Ben, rujukan belum diperiksa). (3) Buka teks lengkap DANN-DDI. (4) Cari paper 2021+ tambahan hingga total minimal 15 dengan DOI yang dicek sendiri.

---

## 8. Verifikasi Kesiapan Kode & Rencana Langkah Selanjutnya

### 8.1. Status Verifikasi Repositori
- **Unit Testing Suite:** 687 unit test otomatis di [`tests/`](file:///Users/kennyvws/projects/molecular-gnn-ddi/tests) lulus (`pytest tests/ -q`: 515 passed).
- **Model Checkpoint:** File model terverifikasi di [`best_lead_attn_model.pt`](file:///Users/kennyvws/projects/molecular-gnn-ddi/best_lead_attn_model.pt) dan binary ONNX di [`runs_kaggle/cold_start/molecular_gnn_ddi.onnx`](file:///Users/kennyvws/projects/molecular-gnn-ddi/runs_kaggle/cold_start/molecular_gnn_ddi.onnx).
- **REST API Microservice:** Endpoint inferensi klinis telah diimplementasikan di [`api/app.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/api/app.py).

### 8.2. Rencana Milestone Berikutnya
1. **Validasi Longitudinal Rekam Medis ICU (MIMIC-IV v3.1):** Mengakses data 70.000 pasien PhysioNet untuk kalibrasi fluktuasi lab serial saat pasien menerima kombinasi obat polifarmasi.
2. **Penyusunan Naskah Publikasi Ilmiah:** Melengkapi draf manuskrip paper di [`paper/draft_manuscript.md`](file:///Users/kennyvws/projects/molecular-gnn-ddi/paper/draft_manuscript.md) untuk submisi ke jurnal internasional terindeks Scopus Q1.
3. **Integrasi Frontend Web/Mobile (IF570):** Menghubungkan model ke aplikasi klien; deployment offline di perangkat belum diuji.
