# Bagian 6: Riset & Engineering Pipeline End-to-End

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

## 1. Ikhtisar Alur Kerja Riset & Engineering Pipeline

Pipeline riset dan rekayasa PharmaGNN mengintegrasikan 5 fase sistematis dari penanganan data kimia mentah hingga deployment model tepi (*edge deployment*) dan layanan inferensi REST API:

```
[Fase 0: Data Ingestion & Sanitasi RDKit]
  • 382.804 pasangan TDC DrugBank (1.706 obat unik; 259 baris dibuang, 382.545 dipakai)
  • Canonical SMILES, validasi valensi (tanpa salt stripping)
  • Ekstraksi graf 2D: Node 24D, Edge 2D kovalen
                         │
                         ▼
[Fase 1: Partisi Data Tanpa Kebocoran]
  • Protokol 3 Split Hashed MD5:
    - Random Transductive (80/10/10; 305.766 train / 38.488 test)
    - Bemis-Murcko Scaffold Disjoint (200.383 train / 10.979 test)
    - Inductive Cold-Start Unseen Drugs (258.988 train / 3.493 test)
  • Proteksi held-out panel klinis (Warfarin + Aspirin)
                         │
                         ▼
[Fase 2: Pelatihan GNN Kimiawi Stage 1]
  • Siamese GATv2 Backbone (3 Layer, D=64, 4 heads)
  • Soft Substructure Pooling (K=4 token farmakofor)
  • Bi-Directional Cross-Attention antartoken
  • Symmetric Commutative Fusion Head (512D)
  • Output: Probabilitas molekuler murni S_mol ∈ [0, 1]
                         │
                         ▼
[Fase 3: Integrasi Lapisan Klinis Stage 2]
  • Three-Tier Graceful Degradation dalam logit space:
    - Tier 1: S_mol murni (fallback profil kosong)
    - Tier 2: Penalti FAERS usia ≥65 (+0.4339), hamil (+0.10, manual), hepar (+0.12, manual)
    - Tier 3: eGFR CKD-EPI 2021 (+0.0 s.d. +0.25), CPIC CYP450 PGx (+0.45, bobot manual), QTc, herbal
  • Output: Skor risiko terpersonalisasi pasien
                         │
                         ▼
[Fase 4: Validasi XAI & Kompilasi Model Edge]
  • Atribusi gradien dan 10 pola SMARTS CYP450 (kecocokan saliensi-motif belum diukur)
  • Ekspor ONNX Opset 18 FP32 (815.4 KB, 118.021 parameter)
  • Microservice REST API (api/app.py); model ONNX ~0.21 ms/pasang (CPU single-thread, Apple Silicon arm64)
```

```mermaid
flowchart TD
    subgraph Fase0["Fase 0: Data Ingestion & Sanitasi RDKit"]
        A1["TDC DrugBank DDI v5.1.8\n191.402 Pasang Positif"] --> A2["Sampling Negatif Non-Edge Acak\nSeed 42 (191.402 Pasang Negatif)"]
        A2 --> A3["Total 382.804 Pasang Terseimbang\n(1.706 Obat Unik; 382.545 dipakai)"]
        A3 --> A4["RDKit Sanitizer\nCanonical SMILES (tanpa Salt Stripping)"]
        A4 --> A5["Konversi Graf Molekuler 2D\nNode Vektor 24D & Edge List 2D"]
    end

    subgraph Fase1["Fase 1: Partisi Data Tanpa Kebocoran"]
        A5 --> B1{"Protokol Partisi 3 Rezim\n(MD5 Hashing Deterministik)"}
        B1 --> B2["Rezim A: Random Split\n(305.766 Train / 38.488 Test)"]
        B1 --> B3["Rezim B: Bemis-Murcko Scaffold\n(200.383 Train / 10.979 Test)"]
        B1 --> B4["Rezim C: Inductive Cold-Start\n(258.988 Train / 3.493 Test)"]
        B1 -.-> B5["Held-Out Clinical Pair Exclusion\n(Warfarin + Aspirin Dilindungi)"]
    end

    subgraph Fase2["Fase 2: Pelatihan GNN Kimiawi Stage 1"]
        B2 & B3 & B4 --> C1["Siamese GATv2 Backbone\n3 Layer, Hidden Dim 64, Heads 4"]
        C1 --> C2["Soft Substructure Pooling\nK=4 Farmakofor Tokens [4, 64]"]
        C2 --> C3["Bi-Directional Cross-Attention\nInter-Molecular Token Communication"]
        C3 --> C4["Symmetric Commutative Fusion\n[Att_A ⊙ Att_B || |Att_A - Att_B|]"]
        C4 --> C5["MLP Classifier Head\nProbabilitas Kimiawi S_mol ∈ [0, 1]"]
    end

    subgraph Fase3["Fase 3: Integrasi Lapisan Klinis Stage 2"]
        C5 --> D1["Transformasi Logit Space\nlogit(S_mol) = ln(S_mol / (1 - S_mol))"]
        D1 --> D2{"Three-Tier Graceful Degradation"}
        D2 --> D3["Tier 1: Fallback Nol-Profil\nΔ_total = 0 ➔ Risk = S_mol"]
        D2 --> D4["Tier 2: Demografi Populasi FAERS\nΔ_age (+0.4339), Δ_preg (+0.10), Δ_hep (+0.12)"]
        D2 --> D5["Tier 3: Biomarker Ginjal & DNA CPIC\nΔ_renal (CKD-EPI) & Δ_pgx (CYP450 PM +0.45)"]
        D3 & D4 & D5 --> D6["Skor Risiko Pasien\nRisk = σ(logit(S_mol) + Σ Δ)"]
    end

    subgraph Fase4["Fase 4: Validasi XAI & Kompilasi Model Edge"]
        D6 --> E1["Atribusi XAI\nVanilla Gradient Saliency + 10 SMARTS CYP450"]
        E1 --> E2["Hit rate saliensi-motif\ndi bawah peluang"]
        D6 --> E3["Kompilasi Biner ONNX Opset 18\nUkuran File 815.4 KB (118.021 Parameter)"]
        E3 --> E4["Microservice REST API (api/app.py)\nLatensi Single-Thread CPU ~0.21 ms"]
    end
```

---

## 2. Fase 0: Data Ingestion & Sanitasi RDKit

Fase 0 memproses data kimia mentah menjadi struktur graf terstandarisasi yang siap dibaca oleh PyTorch Geometric.

### 2.1. Sumber Data Primer & Sampling Negatif
1. **Dataset Induk:** Mengambil benchmark DrugBank v5.1.8 dari *Therapeutics Data Commons* (`tdc.multi_pred`, kelas `DDI`). Terdiri dari 1.706 obat DrugBank (mayoritas molekul kecil; juga peptida, ion logam, dan gas). Satu SMILES (DB11630) tak terparse sehingga 259 baris dibuang dan 382.545 baris dipakai.
2. **Pasangan Positif ($y=1$):** 191.402 pasangan interaksi unik setelah deduplikasi kanonikal.
3. **Sampling Negatif Non-Edge Seragam Acak ($y=0$):** Pasangan obat tanpa catatan interaksi pada basis data DrugBank disampling secara seragam dari satu himpunan obat menggunakan seed 42 (reproduktif) sebanyak 191.402 pasangan. Ini menghasilkan dataset seimbang dengan total **382.804 pasangan obat**.

### 2.2. Sanitasi Molekuler via RDKit
String SMILES mentah diproses melalui modul [`src/dataset.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/dataset.py):
1. **Parsing & Sanitasi Kanonikal:** Struktur diparsing dengan `Chem.MolFromSmiles(smiles, sanitize=True)`. Modul memverifikasi kekulisasi cincin, aromatisitas, dan kestabilan valensi atom heteroaromatik (seperti nitrogen kuaterner). Molekul yang gagal diparsing atau kosong langsung dihentikan (*hard fail*) guna mencegah masuknya representasi tiruan.
2. **Salt Stripping (tidak diimplementasikan):** Kode saat ini tidak membuang fragmen garam atau pelarut; garam dan counter-ion tetap menjadi simpul pada graf. Memilih komponen terhubung terbesar adalah perbaikan yang direncanakan, belum dikerjakan.
3. **Memoization Canonical SMILES:** Untuk mengefisienkan komputasi pemrosesan 382.804 baris pasangan yang berulang dari 1.706 obat unik, string SMILES dikanonisasi dan disimpan dalam cache memori (`_canon_memo`).

### 2.3. Ekstraksi Vektor Fitur Graf Molekuler 2D $\mathcal{G} = (\mathcal{V}, \mathcal{E})$
Setiap obat direpresentasikan sebagai graf topologi 2D tanpa menghitung konformasi medan gaya 3D (seperti MMFF94 atau DFT yang membutuhkan ratusan milidetik per molekul):

#### A. Node Feature Matrix ($x_v \in \mathbb{R}^{24}$)
Setiap atom berat $v \in \mathcal{V}$ dipetakan ke dalam vektor 24 dimensi:
* **Simbol Unsur (One-Hot 14 Dimensi):**
  $$\text{Atom} \in \{\text{C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown}\}$$
* **Hibridisasi Orbital (One-Hot 6 Dimensi):**
  $$\text{Hibridisasi} \in \{\text{SP, SP2, SP3, SP3D, SP3D2, Unknown}\}$$
* **Derajat Valensi Atom (1 Dimensi):** $\text{TotalDegree} / 6.0 \in [0.0, 1.0]$.
* **Muatan Formal Atom (1 Dimensi):** Nilai muatan ionik bilangan bulat asli tanpa normalisasi (pada 1.706 obat berkisar $-2$ sampai $+4$).
* **Status Aromatisitas (1 Dimensi):** Biner $1.0$ jika berada dalam sistem cincin aromatik, $0.0$ jika alifatik.
* **Jumlah Atom Hidrogen Implisit (1 Dimensi):** $\text{TotalNumHs} / 4.0 \in [0.0, 1.0]$.

#### B. Edge Index Matrix ($\mathcal{E} \in \mathbb{R}^{2 \times 2E}$)
Konektivitas ikatan kovalen antaratom disimpan sebagai pasangan indeks dua arah: untuk setiap ikatan kovalen antara atom $u$ dan atom $v$, dibentuk directed edge $(u \rightarrow v)$ dan $(v \rightarrow u)$. Fitur ikatan eksplisit (`edge_attr`) sengaja tidak dihitung karena modul `GATv2Layer` menggunakan topologi konektivitas murni untuk agregasi pesan, mempertahankan efisiensi runtime CPU.

---

## 3. Fase 1: Partisi Data Tanpa Kebocoran (Leakage-Free Partitioning)

Fase 1 menetapkan protokol pembagian dataset untuk mengukur performa generalisasi model tanpa bias kebocoran data.

### 3.1. Masalah Scaffold Leakage pada Literatur DDI
Pada *Random Transductive Split*, pasangan obat dibagi secara acak sehingga obat yang sama dan obat berkerangka cincin identik muncul di data latih dan uji. Pada data ini baseline tanpa struktur kimia (frekuensi positif per obat) sudah mencapai AUROC sekitar 0.88, sehingga AUROC random split 0.9493 sebagian merupakan pintasan identitas obat dan angka cold-start/scaffold lebih jujur.

### 3.2. Protokol Tiga Rezim Split Berbasis Hash
Pembagian data diimplementasikan dalam fungsi `split_dataset()` di [`src/dataset.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/dataset.py). Pembagian menggunakan *hash bucket* MD5 berbasis modulo 10 sehingga bebas dari variasi *seed* lingkungan:

| Parameter Partisi | Rezim 1: Random Transductive | Rezim 2: Bemis-Murcko Scaffold Disjoint | Rezim 3: Inductive Cold-Start |
| :--- | :--- | :--- | :--- |
| **Kunci Hashing** | Hash pasangan string obat `name_a\|name_b` | Hash kerangka cincin Murcko molekul | Hash nama obat entitas tunggal |
| **Pemisahan Entitas** | Pasangan acak (transduktif) | Kerangka cincin disjoint antar-split; seluruh obat acyclic masuk ke uji | Obat uji 100% tidak pernah ada di data latih |
| **Jumlah Data Latih** | 305.766 baris | 200.383 baris | 258.988 baris |
| **Jumlah Data Validasi** | 38.291 baris | 4.560 baris | 2.607 baris |
| **Jumlah Data Uji** | 38.488 baris | 10.979 baris | 3.493 baris |
| **Fungsi Pengujian** | Tolok ukur komparasi literatur standar | Pengukuran degradasi akibat hilangnya analog cincin | Pengujian kemampuan skrining senyawa entitas baru |

### 3.3. Proteksi Held-Out Clinical Panel
Pasangan obat dengan validasi klinis tinggi (seperti Warfarin + Aspirin) diproteksi secara khusus:
- Pada split *Random*, pasangan ini dipaksa masuk ke set uji (*test set*).
- Pada split *Scaffold* dan *Cold-Start*, pasangan ini dieksklusi sepenuhnya dari seluruh split pelatihan untuk menjaga integritas prinsip nol-tumpang-tindih (*zero-overlap guarantee*).
- Identifikasi pasangan hold-out dilakukan melalui tiga lapis verifikasi: normalisasi nama obat, *accession number* DrugBank (misal `DB00682`), dan canonical SMILES.

---

## 4. Fase 2: Pelatihan GNN Kimiawi Stage 1 (Molecular Backbone)

Fase 2 memodelkan struktur molekul obat dan memprediksi probabilitas interaksi kimia murni ($S_{\text{mol}}$).

### 4.1. Arsitektur Komputasi Stage 1
Model didefinisikan dalam kelas `MolecularGNN_DDI` di [`src/model.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/model.py):

1. **Proyeksi Fitur Atom Linear:**
   $$h_i^{(0)} = \text{LeakyReLU}(W_{\text{proj}} x_i) \in \mathbb{R}^{64}$$
2. **Backbone GATv2 Siamese (3 Layer, Shared Weights, $D=64$, 4 Heads):**
   Pesan antaratom dihitung menggunakan formulasi dynamic attention:
   $$\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(a^T [W_{\text{src}} h_i + W_{\text{dst}} h_j]\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\text{LeakyReLU}\left(a^T [W_{\text{src}} h_i + W_{\text{dst}} h_k]\right)\right)}$$
   Pembaruan representasi atom menggunakan LayerNorm dan residual connection:
   $$h_i^{(l)} = \text{LeakyReLU}\left(\text{LayerNorm}\left(h_i^{(l-1)} + \sum_{j \in \mathcal{N}_i} \alpha_{ij} W_{\text{src}} h_j^{(l-1)}\right)\right)$$
   Agregasi pesan menggunakan operasi `scatter_reduce` out-of-place yang kompatibel dengan ekspor ONNX Runtime.

3. **Soft Substructure Pooling ($K=4$ Farmakofor Tokens):**
   Atom-atom dipetakan ke $K=4$ gugus fungsi tanpa memutus struktur molekul:
   $$w_{i, k} = \text{softmax}(W_{\text{assign}} h_i) \in \mathbb{R}^K$$
   $$T_k = \frac{\sum_{i \in \mathcal{V}} w_{i, k} \cdot h_i}{\sum_{i \in \mathcal{V}} w_{i, k} + \epsilon} \in \mathbb{R}^{64}$$
   Implementasi menggunakan operasi perkalian matriks tensor (`mask_t @ weighted`) untuk menjaga stabilitas ekspor model dan menghindari ketergantungan pada operator `ScatterND`.

4. **Bi-Directional Cross-Attention:**
   Interaksi kimia dimodelkan melalui cross-attention antartoken substruktur Obat A dan Obat B:
   $$\text{Att}_A = \text{MultiHeadAttention}(Q=T_A, K=T_B, V=T_B) \in \mathbb{R}^{4 \times 64}$$
   $$\text{Att}_B = \text{MultiHeadAttention}(Q=T_B, K=T_A, V=T_A) \in \mathbb{R}^{4 \times 64}$$
   Modul atensi menggunakan bobot bersama (*weight sharing*) untuk kedua arah guna mencegah bias posisi input.

5. **Symmetric Commutative Fusion Head:**
   Penggabungan representasi menggunakan perkalian Hadamard dan selisih absolut:
   $$z_{\text{pair}} = \left[ \text{vec}(\text{Att}_A) \odot \text{vec}(\text{Att}_B) \;\parallel\; |\text{vec}(\text{Att}_A) - \text{vec}(\text{Att}_B)| \right] \in \mathbb{R}^{512}$$
   Formulasi ini menjamin sifat komutatif secara matematis:
   $$z_{\text{pair}}(A, B) \equiv z_{\text{pair}}(B, A) \implies f(A, B) \equiv f(B, A)$$

6. **Klasifikasi Probabilitas Molekuler:**
   $$\text{logits} = W_2 \cdot \text{Dropout}(\text{ReLU}(W_1 z_{\text{pair}})), \quad S_{\text{mol}} = \sigma(\text{logits})$$

### 4.2. Konfigurasi Pelatihan & Optimasi
- **Lingkungan Komputasi:** Kaggle GPU 2× Tesla T4 16GB (satu GPU per run), PyTorch 2.10.0+cu128.
- **Epoch dan Seed:** Random 30 epoch (mencapai batas epoch, val AUROC masih naik), Scaffold 7 epoch (terbaik epoch 3), Cold-Start 24 epoch (terbaik epoch 20); satu seed per rezim.
- **Ukuran Batch:** 256 pasangan per langkah iterasi.
- **Optimizer:** AdamW dengan kecepatan belajar awal $10^{-3}$ dan bobot peluruhan (*weight decay*) $10^{-4}$.
- **Scheduler:** `ReduceLROnPlateau` (mode max pada val AUROC) dengan faktor reduksi 0.5 dan *patience* 1 epoch; early stopping *patience* 4; dropout 0.15 (`kaggle_train.py`).
- **Fungsi Kerugian:** Binary Cross Entropy with Logits (`BCEWithLogitsLoss`).
- **Ukuran Parameter:** 118.021 parameter terpelajari.

---

## 5. Fase 3: Integrasi Lapisan Klinis Stage 2 (Patient Personalization)

Fase 3 menyesuaikan prediksi kimia dasar $S_{\text{mol}}$ dengan kondisi fisiologis pasien individu tanpa perlu melatih ulang arsitektur GNN.

### 5.1. Formulasi Pergeseran Logit Bertingkat
Penyesuaian risiko dihitung di ruang logit menggunakan kelas `PatientRiskAdjustment` di [`src/personalization.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/personalization.py):
$$\text{logit}(S_{\text{mol}}) = \ln\left(\frac{S_{\text{mol}}}{1 - S_{\text{mol}}}\right)$$
$$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}\right)$$

### 5.2. Tiga Tingkat Degradasi Fungsional (Three-Tier Graceful Degradation)

```
                    ┌──────────────────────────────────────────────┐
                    │  Input Profil Klinis Pasien (EHR / FHIR)    │
                    └──────────────────────┬───────────────────────┘
                                           │
                ┌──────────────────────────┴──────────────────────────┐
                │                                                     │
       Profil Lengkap (Tier 3)                               Profil Parsial (Tier 2)
  [Genotipe CPIC & Lab eGFR]                           [Hanya Usia, Hamil, Hepar]
                │                                                     │
                ▼                                                     ▼
    ┌───────────────────────┐                             ┌───────────────────────┐
    │ Δ_renal (CKD-EPI)     │                             │ Δ_age (FAERS ROR)     │
    │ Δ_pgx (CYP450 PM/IM)  │                             │ Δ_preg (+0.10)        │
    │ Δ_cardiac (QTc)       │                             │ Δ_hep (+0.12)         │
    │ + Semua Faktor Tier 2 │                             └───────────┬───────────┘
    └───────────┬───────────┘                                         │
                │                                                     │
                └──────────────────────────┬──────────────────────────┘
                                           │
                                           ▼
                                 Profil Kosong (Tier 1)
                                   [Zero Knowledge]
                                           │
                                           ▼
                              ┌─────────────────────────┐
                              │ Δ_total = 0.0           │
                              │ Risk_final = S_mol      │
                              │ (Graceful Fallback)     │
                              └─────────────────────────┘
```

1. **Tier 1 (Fallback Zero-Knowledge):**
   Jika data klinis pasien tidak tersedia dalam rekam medis, seluruh nilai penalti bernilai nol ($\Delta = 0$). Skor risiko akhir sama dengan probabilitas kimia murni ($S_{\text{mol}}$). Sistem tidak memunculkan kesalahan runtime (*no blocking exception*).
2. **Tier 2 (Demografi & Laporan Efek Samping FDA FAERS):**
   * **Usia Geriatri ($\ge 65$ tahun):** Diturunkan dari 29.096 laporan FDA FAERS berumur untuk 6 pasangan obat, 4.238 di antaranya fatal (Reporting Odds Ratio $\text{ROR} = 1.5433$), menghasilkan $\Delta_{\text{age}} = \ln(1.5433) = +0.4339$ (nilai bawaan $+0.15$ hanya bila berkas kalibrasi tidak ada). Luaran fatal dipilih; luaran serius memberi arah berlawanan. Penalti ini berlaku untuk semua pasangan obat.
   * **Kehamilan:** $\Delta_{\text{preg}} = +0.10$ (bobot manual, belum divalidasi).
   * **Kerusakan Hepar / Komorbiditas:** $\Delta_{\text{hep}} = +0.12$ (bobot manual, belum divalidasi).
3. **Tier 3 (Biomarker Organ & Farmakogenomik CPIC/PharmGKB):**
   * **Klirens Ginjal CKD-EPI 2021:** Menggunakan estimasi laju filtrasi glomerulus:
     $$\Delta_{\text{renal}} = \min\left(0.25, \; \max\left(0.0, \; \left(1.0 - \frac{\text{eGFR}}{90}\right) \times 0.25\right)\right)$$
   * **Genotipe Sitokrom P450 (CPIC Level 1A):** Pasien dengan fenotipe *Poor Metabolizer* (PM) pada enzim yang memetabolisme pasangan obat (seperti alel $*2/*3$ pada CYP2C9) memperoleh penalti $\Delta_{\text{pgx}} = +0.45$. Fenotipe *Intermediate Metabolizer* (IM) memperoleh $\Delta_{\text{pgx}} = +0.225$. Tabel fungsi alel berasal dari CPIC/ClinPGx, tetapi bobot 0.45/0.225 ditetapkan manual dan berlaku untuk semua pasangan obat.
   * **Risiko Pemanjangan Interval QTc (CredibleMeds):** $\Delta_{\text{cardiac}} = +0.35$ untuk QTc awal $\ge 470$ ms, atau $+0.20$ untuk rentang 450–469 ms.
   * **Interaksi Herbal-Obat Tradisional (KNApSAcK / Supp.AI):** $\Delta_{\text{herbal}} \le +0.40$ untuk suplemen atau jamu yang menghambat enzim CYP.

---

## 6. Fase 4: Validasi XAI Ground-Truth & Edge Model Compilation

Fase 4 mengaudit keterjelasan prediksi model dan mengekspor model ke format biner tepi untuk inferensi berlatensi rendah.

### 6.1. Keterjelasan Model dan Ground-Truth SMARTS (XAI)
Alih-alih mengandalkan visualisasi bobot atensi tanpa tolok ukur objektif, PharmaGNN menggunakan atribusi gradien (*vanilla gradient saliency*) di [`src/explain.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/explain.py):
1. **Atribusi Atom:** Gradien kerugian terhadap fitur atom awal dihitung melalui satu lintasan balik (*backward pass*):
   $$\text{Saliency}(v) = \|\nabla_{x_v} \mathcal{L}\|_2$$
2. **Katalog SMARTS Ground-Truth:** 10 pola biokimiawi inhibitor CYP450 di `src/explain.py` (katalog *Brenk* RDKit hanya dilaporkan, tidak dinilai), contoh:
   * `CYP2C9_coumarin`: `O=c1ccc2ccccc2o1` (inti Warfarin)
   * `CYP2C9_benzoic_acid`: `c1ccccc1C(=O)O` (gugus Aspirin)
   * `CYP3A4_imidazole` & `CYP3A4_triazole`: `c1cncn1` dan `n1cncn1` (turunan azol)
   * `CYP3A4_benzofuran`: `o1ccc2ccccc12` (inti Amiodarone)
   * `CYP2D6_basic_amine`: Amina basa berjarak 5–7 $\text{Å}$ dari cincin aromatik.
3. **Status Validasi (diukur pada audit 2026-11-16, hasil terbelah):** *deletion fidelity* **lulus** — menopengi 3 atom ber-saliensi tertinggi menggeser probabilitas 0,2114 vs 0,1344 untuk 3 atom acak (random), 0,2168 vs 0,1602 (cold-start), 0,1544 vs 0,1136 (scaffold) (`data/attribution_deletion_fidelity.py`). *Alert hit rate* terhadap motif CYP **gagal** — 0,3778 vs laju peluang 0,3856 (random), 0,3529 vs 0,4147 (cold-start), 0,3815 vs 0,4406 (scaffold) (`data/attribution_alert_hit_rate.py`). Panel SMARTS itu sendiri lemah (skor motif-saja AUROC 0,574; `CYP2D6_basic_amine_5_7A` cocok pada 46,5% dari 1.706 obat; `CYP1A2_flavone` tidak pernah cocok) dan hanya memuat motif inhibitor, sehingga tidak lagi disebut *ground truth*. Pencocokan `CYP2C9_coumarin` pada Warfarin dan `CYP2C9_benzoic_acid` pada Aspirin tetap benar tetapi tidak representatif. Kesimpulan: atribusi **setia pada model**, **bukan** tervalidasi biokimia.

### 6.2. Ekspor Model ke ONNX Opset 18 & Benchmarking Latensi
Model PyTorch diekspor ke format biner terbuka menggunakan skrip [`src/export_onnx.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/export_onnx.py):
- **Spesifikasi Biner:** ONNX Opset 18, tipe data FP32, dynamic batch axis.
- **Ukuran File Disk:** Tepat **815.4 KB** (834.971 byte), di bawah 1 MB; belum diuji pada perangkat klinik atau mobile.
- **Pengujian Latensi CPU Single-Thread:** Diuji dengan ONNX Runtime FP32 menggunakan [`bench_onnx_latency.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/bench_onnx_latency.py) pada 1.000 iterasi (masukan Aspirin + Warfarin), CPU Apple Silicon (arm64) Mac pengembangan; hasil di `runs_kaggle/onnx_latency.json`:
  * Model Random: **0.2053 ms** per pasang (4.871,3 pasangan/detik).
  * Model Scaffold: **0.2092 ms** per pasang (4.779,4 pasangan/detik).
  * Model Cold-Start: **0.2061 ms** per pasang (4.852,2 pasangan/detik).
  * Rata-rata keseluruhan: **~0.21 ms per pasang obat** (latensi model saja; API end-to-end PyTorch warm sekitar 6-8 ms).
- **INT8:** Ekspor INT8 ONNX pernah gagal pada ketiga run dan kini berhasil dari checkpoint yang dilayani: 523,0 KB, dimuat ONNX Runtime, drift keluaran maksimum 0,0152 terhadap FP32 (`runs_kaggle/served_onnx_reexport.json`). Yang disebarkan tetap FP32. Emulasi bobot INT8 di PyTorch adalah studi stabilitas atribusi (Bagian 5), bukan pengukuran biner itu.
- **Stabilitas Numerik:** Deviasi absolut maksimum antara output PyTorch FP32 dan ONNX Runtime adalah $5.81 \times 10^{-7}$.
- **Kemandirian Sumber Daya:** Model hanya memerlukan string SMILES dan biner ONNX, tanpa basis data relasional atau graf pengetahuan eksternal. Deployment offline di perangkat klinik/mobile belum diuji.

### 6.3. Microservice REST API (`api/app.py`)
Model diintegrasikan ke dalam antarmuka pemrograman aplikasi berbasis HTTP mikroservice:
- **Endpoint Utama:** `POST /api/predict` menerima payload JSON berisi nama obat atau string SMILES beserta parameter profil pasien opsional (`age`, `egfr`, `cyp_genotype`, `is_pregnant`, `baseline_qtc`).
- **Batas Keamanan Masukan (*Trust Boundary*):** Setiap string SMILES diverifikasi melalui RDKit; input non-molekuler ditolak sebelum graf dibentuk.
- **Respon Terstruktur:** Mengembalikan probabilitas molekuler Stage 1, perincian penalti Stage 2, tingkat keparahan klinis (*severity*), narasi mekanisme biologis, serta indeks atom toksikofor teratribusi. Untuk pasangan yang ada pada tabel aturan `KNOWN_RULES` (hand-curated di `api/app.py`), probabilitas keluaran diganti nilai tabel (mis. Paracetamol + Ibuprofen mentah 0.734 menjadi 0.08); itu aturan manual yang dilaporkan sebagai `clinical_curation_applied`, bukan hasil pembelajaran model. Pemeriksaan 3-5 obat pada klien web hanya berupa pemeriksaan berpasangan.

---

## 7. Matriks Spesifikasi Teknis Setiap Fase Pipeline

Tabel berikut merangkum karakteristik teknis, masukan, komponen pemrosesan, keluaran, tolok ukur, dan lokasi kode untuk seluruh fase pipeline PharmaGNN:

| Fase | Masukan | Komponen Pemrosesan | Keluaran | Tolok Ukur / Metrik Terverifikasi | Berkas Implementasi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fase 0: Ingestion & Sanitasi** | 191.402 pasang positif DrugBank; string SMILES | RDKit sanitasi (tanpa salt stripping), ekstraksi fitur 24D atom & 2D kovalen | Graf molekuler $\mathcal{G} = (\mathcal{V}, \mathcal{E})$; 382.804 pasang seimbang | 259 baris dibuang (1 SMILES tak terparse); 382.545 dipakai; salt stripping tidak ada | [`src/dataset.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/dataset.py)<br>[`data/build_tdc_dataset.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/data/build_tdc_dataset.py) |
| **Fase 1: Partisi Bebas Leakage** | 382.804 pasang graf molekuler | Hashing MD5 deterministik (Random, Scaffold Disjoint, Cold-Start) | Tiga set data latih, validasi, dan uji terisolasi | Cold-start: nol obat bersama antar-split; scaffold: kerangka cincin disjoint | [`src/dataset.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/dataset.py) |
| **Fase 2: Pemodelan GNN Stage 1** | Pasang graf molekuler batch 256 | Siamese GATv2 (3 layer), Soft Pooling $K=4$, Bi-Cross-Attn, Commutative Fusion | Probabilitas kimiawi $S_{\text{mol}} \in [0, 1]$ | AUROC Cold-Start: 0.7340 ± 0.0187<br>Scaffold: 0.6693 ± 0.0281<br>Random ⚠️ 0.9493 (bukan ukuran generalisasi) | [`src/model.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/model.py)<br>[`kaggle_train.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/kaggle_train.py) |
| **Fase 3: Lapisan Klinis Stage 2** | Skor $S_{\text{mol}}$ & profil pasien | Three-Tier Graceful Degradation dalam logit space (FAERS, eGFR, CPIC) | Skor risiko pasien $\text{Risk}_{\text{final}}$ (bobot sebagian besar manual, belum divalidasi) | Ilustrasi: Warfarin + Aspirin 0.8851 menjadi 0.9560 pada pasien CKD & CYP2C9 PM | [`src/personalization.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/personalization.py) |
| **Fase 4: XAI & Edge Deployment** | Model PyTorch & pasangan obat uji | Gradient saliency vs SMARTS CYP450; ekspor ONNX Opset 18; HTTP server | Biner ONNX 815.4 KB; API responsif | Hit rate XAI di bawah peluang, deletion fidelity lulus (AUDIT_REPORT.md §6.1); Latensi CPU ~0.21 ms; 728 unit test lulus | [`src/explain.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/explain.py)<br>[`src/export_onnx.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/src/export_onnx.py)<br>[`api/app.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/api/app.py) |

---

## 8. Analisis Perbandingan Arsitektur Pipeline

Pendekatan rekayasa pipeline PharmaGNN menyelesaikan sejumlah keterbatasan yang dijumpai pada sistem literatur sebelumnya:

1. **Efisiensi Representasi Dibanding Model 3D:** Model seperti 3DGT-DDI mengandalkan konformasi 3D. Graf 2D pada PharmaGNN tidak memerlukan kalkulasi konformer; inferensi model ~0.21 ms pada CPU single-thread. Ukuran dan latensi model 3D tidak dibandingkan di sini karena tidak dilaporkan pada sumbernya.
2. **Kemandirian Sistem Dibanding Model Knowledge Graph:** Arsitektur seperti Decagon dan EmerGNN memerlukan graf relasi biomedis. PharmaGNN beroperasi dari representasi kimia SMILES langsung dengan ukuran model 815.4 KB.
3. **Pemisahan Kimia dan Klinis Dibanding Model Monolitik:** Arsitektur bertingkat dua (*Two-Stage Separation*) PharmaGNN menjaga keterpisahan antara invarian ikatan molekuler dan variabel klinis fisiologis pasien, memungkinkan penyesuaian dinamis di titik layanan kesehatan.
