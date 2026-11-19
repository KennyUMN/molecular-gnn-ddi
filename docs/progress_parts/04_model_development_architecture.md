# Pengembangan Model dan Arsitektur Jaringan Saraf Tiruan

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

Dokumen ini memuat spesifikasi teknis arsitektur jaringan saraf tiruan (neural network) pada sistem PharmaGNN. Model ini dirancang untuk mendeteksi interaksi obat-ke-obat (drug-drug interaction, DDI) dengan memadukan representasi topologi molekuler murni dan faktor fisiologis pasien secara terpisah melalui pemisahan hierarkis dua tahap (*two-stage hierarchical separation*).

---

## 1. Paradigma Hierarkis Dua Tahap (*Two-Stage Hierarchical Separation*)

PharmaGNN memisahkan proses prediksi interaksi obat ke dalam dua tahap komputasi yang independen secara arsitektural:

```
[ Molekul Obat A ] ───┐
                      ├──► [ Stage 1: Pure Chemical Invariant GNN ] ──► S_mol ∈ [0, 1]
[ Molekul Obat B ] ───┘         (118.021 Parameter, ONNX 815.4 KB)            │
                                                                               ▼
[ Profil Klinis Pasien ] ──► [ Stage 2: Three-Tier Graceful Degradation ] ──► Risk_final ∈ [0, 1]
  (eGFR, CYP450, Usia)          (Penyesuaian Logit Aditif Tanpa Bobot Latih)
```

1. **Stage 1: Pure Chemical Invariant Graph Neural Network**
   Tahap ini memproses representasi graf kimiawi murni dari dua molekul obat tanpa melibatkan fitur klinis pasien. Seluruh bobot jaringan saraf (118.021 parameter) terlatih pada tahap ini. Output tahap pertama adalah probabilitas interaksi kimia intrinsik, dinotasikan sebagai $S_{\text{mol}} \in [0, 1]$. Arsitektur ini menjamin invarian komutatif secara analitis, yaitu $f(A, B) = f(B, A)$.

2. **Stage 2: Three-Tier Graceful Degradation Clinical Layer**
   Tahap ini melakukan kalibrasi probabilitas $S_{\text{mol}}$ ke dalam ruang logit menggunakan penalti aditif berbasis data demografi populasi, biomarker klirens ginjal, profil farmakogenomik enzim sitokrom P450, interval elektrokardiogram QTc, serta konsumsi suplemen herbal. Tahap kedua tidak menambah parameter latih. Hanya penalti usia (FDA FAERS) dan tabel fungsi alel farmakogenomik (CPIC/ClinPGx) yang diturunkan dari data; penalti kehamilan, hepar, ginjal, kardiak, herbal, dan bobot PM/IM ditetapkan manual dan belum divalidasi terhadap luaran klinis.

Pemisahan ini mencegah terjadinya pencemaran data (*data leakage*) dan bias distribusi pasien terhadap representasi kimiawi dasar, sekaligus memungkinkan inferensi tetap berjalan saat data rekam medis pasien tidak lengkap.

---

## 2. Arsitektur Stage 1: Pure Chemical Invariant GNN

Model Stage 1 diimplementasikan pada kelas `MolecularGNN_DDI` (`src/model.py`). Arsitektur ini terdiri atas enam komponen berurutan.

### 2.1. Representasi Graf Molekuler dan Proyeksi Linear Atom

Setiap molekul obat dimodelkan sebagai graf tidak berarah $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, di mana $\mathcal{V}$ merepresentasikan himpunan atom dan $\mathcal{E}$ merepresentasikan himpunan ikatan kimia kovalen.

Setiap simpul atom $i \in \mathcal{V}$ memiliki vektor fitur awal $x_i \in \mathbb{R}^{24}$, yang disusun dari enam deskriptor kimiawi:
- Simbol unsur (one-hot 14 dimensi): C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, dan kategori tidak dikenal.
- Tipe hibridisasi orbital (one-hot 6 dimensi): SP, SP2, SP3, SP3D, SP3D2, dan kategori tidak dikenal.
- Derajat ikatan valensi (1 dimensi): $\text{TotalDegree} / 6.0$.
- Muatan formal ionik (1 dimensi): nilai muatan asli (misalnya $-1.0, 0.0, +1.0$).
- Status aromatisitas cincin (1 dimensi): $1.0$ jika aromatik, $0.0$ jika alifatik.
- Jumlah atom hidrogen terikat (1 dimensi): $\text{TotalNumHs} / 4.0$.

Himpunan sisi ikatan $\mathcal{E}$ dinyatakan dalam matriks indeks `edge_index` $\in \mathbb{N}^{2 \times 2E}$. Setiap ikatan kimia kovalen diduplikasi dalam dua arah, $(u \rightarrow v)$ dan $(v \rightarrow u)$.

Vektor atom awal $x_i$ diproyeksikan ke dalam ruang laten berdimensi $D = 64$ melalui lapisan linear teraktivasi:

$$h_i^{(0)} = \text{Dropout}\left(\text{LeakyReLU}\left(W_{\text{proj}} x_i + b_{\text{proj}}, \alpha=0.2\right), p=0.15\right)$$

dengan matriks bobot $W_{\text{proj}} \in \mathbb{R}^{64 \times 24}$ dan bias $b_{\text{proj}} \in \mathbb{R}^{64}$ (total 1.600 parameter).

### 2.2. Siamese 3-Layer GATv2 Backbone

Representasi lokal atom diperbarui melalui tiga lapisan Dynamic Graph Attention Network v2 (`GATv2Layer`). Struktur ini bersifat *Siamese*, di mana seluruh bobot digunakan bersama (*shared weights*) saat memproses molekul obat A maupun obat B.

Formula perhatian dinamis GATv2 menghitung koefisien perhatian $\alpha_{ij}$ antara simpul target $i$ dan simpul tetangga $j \in \mathcal{N}_i$:

$$\alpha_{ij} = \frac{\exp\left(\text{clamp}\left(a^T \text{LeakyReLU}\left(W_{\text{src}} h_j^{(l-1)} + W_{\text{dst}} h_i^{(l-1)}\right), -10, 10\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\text{clamp}\left(a^T \text{LeakyReLU}\left(W_{\text{src}} h_k^{(l-1)} + W_{\text{dst}} h_i^{(l-1)}\right), -10, 10\right)\right)}$$

Pembaruan representasi simpul atom pada lapisan $l \in \{1, 2, 3\}$ dirumuskan sebagai berikut:

$$m_i^{(l)} = \sum_{j \in \mathcal{N}_i} \alpha_{ij} W_{\text{src}} h_j^{(l-1)}$$

$$h_i^{(l)} = \text{LeakyReLU}\left(\text{LayerNorm}\left(h_i^{(l-1)} + m_i^{(l)}\right), \alpha=0.2\right)$$

Implementasi teknis GATv2 memiliki spesifikasi khusus:
1. **Multi-Head Attention:** Menggunakan 4 kepala perhatian (*heads*), dengan dimensi per kepala sebesar $16$ ($4 \times 16 = 64$).
2. **Kompatibilitas ONNX dan Autograd:** Normalisasi penyebut dan agregasi pesan menggunakan operasi `scatter_reduce` *out-of-place* dengan parameter `include_self=True` pada tensor nol. Pendekatan ini menjaga grafik komputasi tetap bersih untuk ekspor ONNX Opset 18 tanpa memicu galat mutasi tensor in-place.
3. **Penanganan Simpul Terisolasi (*Isolated Nodes*):** Untuk molekul ionik atom tunggal (seperti $\text{Na}^+$ atau $\text{Cl}^-$) yang tidak memiliki sisi ikatan, agregasi pesan menghasilkan nilai nol. Lapisan mendeteksi simpul dengan derajat masuk nol ($\text{in\_degree} = 0$) melalui akumulasi indeks sisi dan mengalirkan proyeksi fitur asal secara langsung:

   $$h_i^{(l)} = m_i^{(l)} + W_{\text{src}} h_i^{(l-1)} \cdot \mathbb{I}(\text{in\_degree}_i = 0)$$

Jumlah parameter pada tulang punggung GATv2:
- Tiga lapisan GATv2: $3 \times [ (64 \times 64) + (64 \times 64) + (1 \times 4 \times 16) ] = 3 \times 8.256 = 24.768$ parameter.
- Tiga lapisan LayerNorm: $3 \times [64 + 64] = 384$ parameter.
- Total backbone: 25.152 parameter.

### 2.3. Soft Substructure Pharmacophore Pooling

Untuk menangkap struktur fungsional molekul, representasi atom dikelompokkan ke dalam $K = 4$ gugus farmakofor fungsional melalui kelas `SubstructurePooler`.

Matriks penugasan lunak (*soft cluster assignment*) dihitung melalui proyeksi linear atom ke $K$ cluster:

$$w_{i, k} = \text{softmax}\left(W_{\text{assign}} h_i^{(3)} + b_{\text{assign}}\right)_{k} \in [0, 1]$$

dengan $W_{\text{assign}} \in \mathbb{R}^{4 \times 64}$ dan $b_{\text{assign}} \in \mathbb{R}^{4}$ (260 parameter).

Token farmakofor ke-$k$ untuk molekul $g$, dinotasikan sebagai $T_{g, k} \in \mathbb{R}^{64}$, dihitung menggunakan rata-rata terbobot terhadap atom-atom dalam molekul tersebut:

$$T_{g, k} = \frac{\sum_{i \in \mathcal{V}_g} w_{i, k} \cdot h_i^{(3)}}{\left(\sum_{i \in \mathcal{V}_g} w_{i, k}\right) + \epsilon}$$

Lapisan ini dirancang menggunakan perkalian matriks terhadap mask keanggotaan graf grafis berdimensi $[B, N]$, bukan operasi `ScatterND`. Desain ini menjaga skala token tetap invarian terhadap variasi jumlah atom dalam molekul serta memastikan grafik komputasi kompatibel penuh dengan ONNX Runtime. Output lapisan ini adalah matriks token farmakofor $T_A, T_B \in \mathbb{R}^{B \times 4 \times 64}$.

### 2.4. Bi-Directional Substructure Cross-Attention

Interaksi kimiawi antara kedua obat dimodelkan melalui komunikasi dua arah antar-token farmakofor menggunakan kelas `BiDirectionalCrossAttention`.

Komponen ini menggunakan satu modul `nn.MultiheadAttention` tunggal yang digunakan bersama untuk kedua arah:

$$\text{Att}_A = \text{MultiHeadAttention}\left(Q=T_A, K=T_B, V=T_B\right) \in \mathbb{R}^{B \times 4 \times 64}$$

$$\text{Att}_B = \text{MultiHeadAttention}\left(Q=T_B, K=T_A, V=T_A\right) \in \mathbb{R}^{B \times 4 \times 64}$$

Setiap output atensi digabungkan dengan koneksi residual dan dinormalisasi menggunakan LayerNorm bersama:

$$\tilde{T}_A = \text{LayerNorm}\left(T_A + \text{Att}_A\right) \in \mathbb{R}^{B \times 4 \times 64}$$

$$\tilde{T}_B = \text{LayerNorm}\left(T_B + \text{Att}_B\right) \in \mathbb{R}^{B \times 4 \times 64}$$

Penggunaan bobot atensi dan LayerNorm yang identik untuk kedua arah merupakan syarat wajib matematis. Jika arah $A \rightarrow B$ dan $B \rightarrow A$ menggunakan parameter yang berbeda, urutan masukan obat akan menghasilkan nilai laten yang tidak simetris, sehingga merusak sifat komutatif model.

Jumlah parameter pada lapisan ini:
- MultiheadAttention ($D=64$, 4 heads): $12.288 \text{ (in\_proj weight)} + 192 \text{ (in\_proj bias)} + 4.096 \text{ (out\_proj weight)} + 64 \text{ (out\_proj bias)} = 16.640$ parameter.
- LayerNorm ($D=64$): $64 + 64 = 128$ parameter.
- Total: 16.768 parameter.

### 2.5. Symmetric Commutative Fusion Head

Kedua matriks token yang telah berinteraksi diratakan menjadi vektor:

$$u_A = \text{vec}\left(\tilde{T}_A\right) \in \mathbb{R}^{256}, \quad u_B = \text{vec}\left(\tilde{T}_B\right) \in \mathbb{R}^{256}$$

di mana dimensi $256$ diperoleh dari perkalian $K \times D = 4 \times 64$.

Vektor representasi pasangan obat $z_{\text{pair}}$ dibentuk melalui fusi simetris:

$$z_{\text{pair}} = \left[ (u_A \odot u_B) \;\parallel\; |u_A - u_B| \right] \in \mathbb{R}^{512}$$

Operator $\odot$ melambangkan perkalian elemen-demi-elemen (Hadamard product), operator $|\cdot|$ menyatakan nilai absolut selisih, dan $\parallel$ menyatakan penggabungan vektor (konkatenasi).

**Bukti Analitis Sifat Komutatif:**
Untuk setiap pasangan masukan $(A, B)$ dan pasangan terbalik $(B, A)$:
1. Pada perkalian Hadamard: $(u_A \odot u_B)_k = u_{A, k} \cdot u_{B, k} = u_{B, k} \cdot u_{A, k} = (u_B \odot u_A)_k$.
2. Pada selisih absolut: $|u_A - u_B|_k = |u_{A, k} - u_{B, k}| = |u_{B, k} - u_{A, k}| = |u_B - u_A|_k$.
3. Karena kedua blok penyusun $z_{\text{pair}}$ bersifat simetris terhadap pertukaran indeks, maka:

$$z_{\text{pair}}(A, B) \equiv z_{\text{pair}}(B, A)$$

Dengan demikian, fungsi prediksi jaringan saraf tiruan terbukti memenuhi invarian komutatif secara eksak pada tingkat representasi fitur:

$$f(A, B) = f(B, A), \quad \forall (A, B)$$

Lapisan ini tidak memerlukan parameter latih tambahan (0 parameter).

### 2.6. Classification Head MLP

Vektor gabungan $z_{\text{pair}} \in \mathbb{R}^{512}$ dipetakan ke skor interaksi melalui Multi-Layer Perceptron (MLP):

1. Linear: $512 \rightarrow 128$ ($65.536$ bobot, $128$ bias = $65.664$ parameter).
2. LayerNorm(128): $128$ bobot, $128$ bias = $256$ parameter.
3. LeakyReLU($\alpha=0.2$) dan Dropout($p=0.15$).
4. Linear: $128 \rightarrow 64$ ($8.192$ bobot, $64$ bias = $8.256$ parameter).
5. LeakyReLU($\alpha=0.2$).
6. Linear: $64 \rightarrow 1$ ($64$ bobot, $1$ bias = $65$ parameter).

Logit skalar yang dihasilkan dinotasikan sebagai $\text{logits} \in \mathbb{R}$. Probabilitas interaksi kimiawi murni dihitung menggunakan fungsi sigmoid:

$$S_{\text{mol}} = \sigma(\text{logits}) = \frac{1}{1 + \exp(-\text{logits})} \in [0, 1]$$

Total parameter pada classification head: $65.664 + 256 + 8.256 + 65 = 74.241$ parameter.

---

## 3. Arsitektur Stage 2: Lapisan Personalisasi Klinis Pasien

Implementasi Stage 2 terdapat pada kelas `PatientRiskAdjustment` (`src/personalization.py`). Lapisan ini menerapkan mekanisme penyesuaian risiko tiga tingkat (*Three-Tier Graceful Degradation*).

### 3.1. Formulasi Ruang Logit

Skor probabilitas molekuler $S_{\text{mol}}$ terlebih dahulu ditransformasikan ke ruang logit:

$$\text{logit}(S_{\text{mol}}) = \ln\left(\frac{\max(S_{\text{mol}}, \epsilon)}{\max(1 - S_{\text{mol}}, \epsilon)}\right), \quad \epsilon = 10^{-6}$$

Penyesuaian risiko klinis dihitung melalui penjumlahan nilai penalti populasi dan biomarker:

$$\text{TotalDelta} = \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}$$

Skor risiko akhir diperoleh dengan mengembalikan nilai terakumulasi ke ruang probabilitas melalui fungsi sigmoid:

$$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \text{TotalDelta}\right) = \frac{1}{1 + \exp\left(-\left(\text{logit}(S_{\text{mol}}) + \text{TotalDelta}\right)\right)}$$

### 3.2. Struktur Tingkat Degradasi Klinis

Sistem mengevaluasi kelengkapan data pasien secara dinamis dan memilih tingkat komputasi tertinggi yang didukung oleh data masukan:

```
                  ┌──────────────────────────────────────────────┐
                  │           Input Data Rekam Medis             │
                  └──────────────────────┬───────────────────────┘
                                         │
                   Apakah data biomarker / lab tersedia?
                                         │
                      ┌──────────────────┴──────────────────┐
                     Ya                                    Tidak
                      │                                      │
              ┌───────▼────────┐             Apakah data demografi tersedia?
              │     Tier 3     │                             │
              │ Biomarker, Lab │                      ┌──────┴──────┐
              │  eGFR & PGx    │                     Ya            Tidak
              └────────────────┘                      │              │
                                              ┌───────▼──────┐ ┌─────▼──────┐
                                              │    Tier 2    │ │   Tier 1   │
                                              │  Demografi   │ │  Fallback  │
                                              │ FAERS Pop.   │ │ S_mol Murni│
                                              └──────────────┘ └────────────┘
```

#### Tingkat 1: Fallback Kimia Murni (Tier 1)
Jika profil pasien tidak disediakan atau parameter klinis kosong:

$$\Delta_{\text{demo}} = \Delta_{\text{renal}} = \Delta_{\text{pgx}} = \Delta_{\text{cardiac}} = \Delta_{\text{herbal}} = 0$$

$$\text{Risk}_{\text{final}} = S_{\text{mol}}$$

Implementasi kode mengembalikan nilai $S_{\text{mol}}$ secara langsung tanpa melewati kalkulasi logit-sigmoid untuk menghindari galat pembulatan floating-point numerik.

#### Tingkat 2: Penyesuaian Demografis Populasi (Tier 2)
Mengintegrasikan faktor risiko demografi (usia dari FDA FAERS; kehamilan dan hepar ditetapkan manual):

$$\Delta_{\text{demo}} = \Delta_{\text{age}} + \Delta_{\text{preg}} + \Delta_{\text{hep}}$$

- **Usia Geriatri ($\text{usia} \ge 65$ tahun):** $\Delta_{\text{age}} = +0.4339$. Nilai ini adalah log natural reporting odds ratio ($\ln \text{ROR}$, ROR = 1.5433) kejadian fatal usia $\ge 65$ tahun terhadap 0-64 tahun dari 29.096 laporan FAERS berumur untuk 6 pasangan obat (4.238 fatal). Nilai bawaan $+0.15$ hanya dipakai bila berkas kalibrasi tidak ada. Luaran fatal dipilih; luaran "serius" memberi $\ln \text{ROR} = -0.2367$.
- **Kehamilan (`is_pregnant`):** $\Delta_{\text{preg}} = +0.10$. Mengakomodasi perubahan fisiologis distribusi obat dan risiko teratogenik.
- **Gangguan Fungsi Hepar / Komorbiditas Ulkus:** $\Delta_{\text{hep}} = +0.12$. Mengakomodasi penurunan sintesis albumin dan perlambatan metabolisme lintas pertama.

Keterbatasan: penalti usia, kehamilan, hepar, ginjal, dan farmakogenomik berlaku untuk semua pasangan obat (tidak bergantung pada pasangan yang dinilai); hanya penalti kardiak/QTc yang dapat dibatasi pada obat berisiko QT menurut CredibleMeds bila nama obat diberikan.

#### Tingkat 3: Biomarker Ginjal, Farmakogenomik, QTc, dan Jamu (Tier 3)
Mengintegrasikan data laboratorium klinis presisi:

- **Fungsi Klirens Ginjal (eGFR CKD-EPI):**
  Laju filtrasi glomerulus yang menurun di bawah nilai rujukan normal $90 \text{ mL/min}/1.73\text{m}^2$ memperlambat eliminasi obat hidrofilik:

  $$\Delta_{\text{renal}} = \max\left(0, \left(1.0 - \frac{\text{eGFR}}{90.0}\right) \times 0.25\right)$$

  Nilai penalti dibatasi maksimum sebesar $0.25$.
- **Farmakogenomik Sitokrom P450 (CPIC & ClinPGx):**
  Sistem memetakan kombinasi alel genetik pasien untuk enzim metabolisme utama (CYP2C9, CYP2C19, CYP2D6, CYP3A4, dan transporter SLCO1B1):
  - *Poor Metabolizer* (PM, misalnya CYP2C9 \*2/\*3, CYP2C19 \*2/\*2, CYP2D6 \*4/\*4): $\Delta_{\text{pgx}} = +0.45$.
  - *Intermediate Metabolizer* (IM, misalnya CYP2C19 \*1/\*2): $\Delta_{\text{pgx}} = +0.225$.
  - *Normal, Rapid, Ultrarapid Metabolizer*: $\Delta_{\text{pgx}} = 0.0$.
- **Risiko Kardiovaskular Interval QTc (CredibleMeds):**
  - Perpanjangan interval QTc elektrokardiogram berat ($\text{QTc} \ge 470\text{ ms}$): $\Delta_{\text{cardiac}} = +0.35$.
  - Perpanjangan interval QTc borderline ($450 \le \text{QTc} < 470\text{ ms}$): $\Delta_{\text{cardiac}} = +0.20$.
- **Interaksi Obat dengan Herbal dan Jamu Indonesia (KNApSAcK / Supp.AI):**
  Penggunaan suplemen herbal (seperti temulawak / *Curcuma xanthorrhiza*, jahe / *Zingiber officinale*, atau ginkgo biloba) memberikan penalti interaksi farmakokinetik:

  $$\Delta_{\text{herbal}} = \min\left(0.40, \sum_{h \in \text{herbals}} w_h\right)$$

  dengan bobot standar $w_h = 0.15$.

---

## 4. Rekapitulasi Parameter Model dan Format Biner

### 4.1. Tabel Pembagian Parameter Latih

Tabel berikut menyajikan rincian lengkap alokasi parameter pada model Stage 1 (`MolecularGNN_DDI`):

| No | Modul Arsitektur | Komponen / Lapisan | Dimensi Tensor | Jumlah Parameter |
| :---: | :--- | :--- | :--- | :---: |
| 1 | **Linear Atom Projection** | `atom_proj.0.weight`<br>`atom_proj.0.bias` | $[64, 24]$<br>$[64]$ | 1.536<br>64 |
| 2 | **GATv2 Backbone (Layer 0)** | `gnn_layers.0.lin_src.weight`<br>`gnn_layers.0.lin_dst.weight`<br>`gnn_layers.0.att`<br>`layer_norms.0.weight`<br>`layer_norms.0.bias` | $[64, 64]$<br>$[64, 64]$<br>$[1, 4, 16]$<br>$[64]$<br>$[64]$ | 4.096<br>4.096<br>64<br>64<br>64 |
| 3 | **GATv2 Backbone (Layer 1)** | `gnn_layers.1.lin_src.weight`<br>`gnn_layers.1.lin_dst.weight`<br>`gnn_layers.1.att`<br>`layer_norms.1.weight`<br>`layer_norms.1.bias` | $[64, 64]$<br>$[64, 64]$<br>$[1, 4, 16]$<br>$[64]$<br>$[64]$ | 4.096<br>4.096<br>64<br>64<br>64 |
| 4 | **GATv2 Backbone (Layer 2)** | `gnn_layers.2.lin_src.weight`<br>`gnn_layers.2.lin_dst.weight`<br>`gnn_layers.2.att`<br>`layer_norms.2.weight`<br>`layer_norms.2.bias` | $[64, 64]$<br>$[64, 64]$<br>$[1, 4, 16]$<br>$[64]$<br>$[64]$ | 4.096<br>4.096<br>64<br>64<br>64 |
| 5 | **Substructure Pooling** | `substructure_pooler.assign_lin.weight`<br>`substructure_pooler.assign_lin.bias` | $[4, 64]$<br>$[4]$ | 256<br>4 |
| 6 | **Cross-Attention** | `cross_attention.attn.in_proj_weight`<br>`cross_attention.attn.in_proj_bias`<br>`cross_attention.attn.out_proj.weight`<br>`cross_attention.attn.out_proj.bias`<br>`cross_attention.norm.weight`<br>`cross_attention.norm.bias` | $[192, 64]$<br>$[192]$<br>$[64, 64]$<br>$[64]$<br>$[64]$<br>$[64]$ | 12.288<br>192<br>4.096<br>64<br>64<br>64 |
| 7 | **Commutative Fusion Head** | Operasi fusi analitis simetris | - | 0 |
| 8 | **Classification Head MLP** | `classifier.0.weight`<br>`classifier.0.bias`<br>`classifier.1.weight`<br>`classifier.1.bias`<br>`classifier.4.weight`<br>`classifier.4.bias`<br>`classifier.6.weight`<br>`classifier.6.bias` | $[128, 512]$<br>$[128]$<br>$[128]$<br>$[128]$<br>$[64, 128]$<br>$[64]$<br>$[1, 64]$<br>$[1]$ | 65.536<br>128<br>128<br>128<br>8.192<br>64<br>64<br>1 |
| **Total** | **Seluruh Arsitektur** | **100% Parameter Trainable** | - | **118.021** |

### 4.2. Profil Biner dan Karakteristik Komputasi

Format biner hasil ekspor model menunjukkan efisiensi tinggi:
- **Format Ekspor:** Open Neural Network Exchange (ONNX) Opset 18 FP32.
- **Ukuran Berkas Biner:** 815.4 KB (artefak pelatihan Kaggle) / 834.0 KB (checkpoint penyimpanan lokal).
- **Anggaran Memori Edge:** Berada di bawah batas toleransi aplikasi klinis bergerak (anggaran < 1 MB / 1.000 KB).
- **Latensi Inferensi CPU:** 0.21 ms per pasangan obat (ONNX Runtime FP32, CPU single-thread, Mac pengembangan Apple Silicon arm64; `runs_kaggle/onnx_latency.json`). Ini latensi model saja; panggilan API end-to-end (PyTorch, warm) sekitar 6-8 ms. Perangkat mobile atau klinik belum diuji.

---

## 5. Ringkasan Implementasi Kode Sumber

Arsitektur yang diuraikan terwujud dalam dua modul utama pada repositori proyek:
1. `src/model.py`: Mengimplementasikan `GATv2Layer`, `SubstructurePooler`, `BiDirectionalCrossAttention`, dan `MolecularGNN_DDI`. Modul ini mendefinisikan forward pass lengkap dari pasangan graf molekul hingga probabilitas $S_{\text{mol}}$.
2. `src/personalization.py`: Mengimplementasikan parsing alel CPIC, pemetaan genotipe, dan fungsi `PatientRiskAdjustment.adjust` yang mentransformasikan $S_{\text{mol}}$ ke $Risk_{\text{final}}$ sesuai tingkat ketersediaan data pasien.

Seluruh formulasi telah diverifikasi melalui pengujian unit otomatis dan validasi numerik terhadap pasangan obat hold-out klinis.
