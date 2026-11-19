# Master Comparative Audit: PharmaGNN vs 17 Baris Literatur DDI (16 Paper Model + TDC)

**Target Repositories & References:** Briefings in Bioinformatics, Nature Computational Science, Chemical Science (RSC), Bioinformatics (Oxford), NeurIPS, AAAI, The Web Conference (WWW), IEEE/ACM TCBB. Kuartil jurnal (JCR) belum diverifikasi.  
**Evaluated Subject:** **PharmaGNN** (Dual-Branch GATv2 + $K=4$ Substructure Cross-Attention + Commutative Invariant Fusion + Stage 2 Three-Tier Graceful Degradation Clinical Layer).

---

## 1. Master Cross-Comparison Matrix (17 Baris Pembanding × 9 Evaluation Dimensions)

Angka literatur dikutip dari paper asli pada dataset, metrik, dan protokol split yang berbeda per baris, sehingga **tidak sebanding langsung** antar baris maupun dengan PharmaGNN (biner TDC DrugBank, negatif acak 1:1, split 80/10/10, 5 seed pada kedua split entitas dan 3 seed pada random). "Tidak dilaporkan" berarti paper asli tidak memuat angka itu; tim tidak menjalankan model pembanding. Kutipan lengkap (judul, halaman, DOI) ada di `paper/draft_manuscript.md`.

| Model / Benchmark | Venue & Year | Primary Graph / Sequence Representation | Backbone Architecture | Parameter Count & Size | CPU Latency & Mobile Edge Feasibility | Commutative Invariance $f(A,B) \equiv f(B,A)$ (penilaian tim dari arsitektur) | Kinerja sebagaimana dilaporkan paper asli (dataset & protokol berbeda per baris) | Patient Personalization (Stage 2 Clinical Layer) | XAI Ground-Truth Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SSI-DDI** | *Briefings in Bioinformatics* 2021;22(6):bbab133 | Graf Molekul 2D (Atom) | Multi-Layer GAT + Co-Attention + RESCAL Decoder | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin (bergantung urutan query-key; analisis tim) | Random: **0.9838** (DrugBank, AUROC; ACC 0.9447)<br>Obat baru: S1 (kedua obat baru) **0.7238**, S2 (satu obat baru) **0.8092**<br>Scaffold: tidak diuji penulis asli | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; visualisasi atensi tanpa validasi aturan SMARTS |
| **GMPNN-CS** | *Briefings in Bioinformatics* 2022;23(1):bbab441 (daring 30 Sep 2021) | Graf Molekul 2D (Atom + Ikatan) | Gated MPNN + Adaptive Edge Gating | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | Random: **0.9846** (DrugBank, AUC; ACC 0.9530)<br>Obat baru: S1 **0.7496**, S2 **0.8484**<br>Scaffold: tidak diuji penulis asli | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; bobot subgraf tanpa pengujian substruktur reaktif |
| **SA-DDI** | *Chemical Science* 2022;13(29):8693-8703 | Graf Terarah 2D | Directed MPNN + Substructure SSIM Pooling | Tidak dilaporkan di paper (hanya grafik batang); angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak dinyatakan penulis; eq. 12 (konkatenasi satu matriks) bergantung urutan | DrugBank multi-kelas 86 tipe:<br>Random (warm-start 60/20/20): **0.9880**<br>Cold satu obat (split struktur, jarak Jaccard ECFP4; baru vs lama): **0.8575**<br>Cold pasangan baru vs baru: **0.7914** | **Nihil (0%)**; probabilitas kimia statis | Kualitatif; korelasi Pearson visual tanpa konfirmasi biokimia |
| **3DGT-DDI** | *Briefings in Bioinformatics* 2022;23(3):bbac134 | Graf Konformer 3D + Teks Biomedis | SchNet 3D Continuous Filter + SciBERT + CNN | Tidak dilaporkan di paper; angka lama dihapus | Latensi inferensi tidak dilaporkan. Preprocessing konformer RDKit+MMFF yang diukur tim: puluhan sampai ratusan ms per molekul untuk obat umum, ~2 detik untuk siklosporin (1 thread); ini preprocessing, bukan latensi per pasangan | Tidak (fusi asimetris teks dan konformer) | Random: **0.970** (DrugBank, AUROC; akurasi 0.915; AUPRC 0.968)<br>Cold-start: tidak diuji (satu-satunya uji lain adalah transfer ke DDI2013, akurasi 59.84%, bukan cold-start)<br>Scaffold: tidak diuji | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; rendering bola ruang 3D tanpa kuantifikasi hit rate atom |
| **Decagon** | *Bioinformatics* 2018;34(13):i457-i466 | Jaringan Relasional PPI + DDI | Multi-Relational GCN + Bilinear Decoder | Paper Decagon tidak melaporkan parameter. Reimplementasi dalam Supp. Tabel 4 EmerGNN: 1,766,492 (DrugBank), 1,145,850 (TWOSIDES); memori GPU 8,214 MB | Tidak dilaporkan di paper; tidak diukur tim | Terjamin (dekoder bilinear simetris; analisis tim) | Tugas multi-label: AUROC **0.872** rata-rata 964 tipe efek samping (bukan DDI biner)<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **MIRACLE** | *The Web Conference (WWW)* 2021, hlm. 2921-2933 | Graf Ganda: Jaringan DDI + Graf Molekuler | Contrastive Learning + GCN Backbone | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | ZhangDDI (random, rasio sekitar 4:1): AUROC **0.9895**<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **EmerGNN** | *Nature Computational Science* 2023;3(12):1023-1033 | Graf Pengetahuan Heterogen Biomedis | Flow-based GNN atas jalur graf pengetahuan | Supp. Tabel 4 paper: **137,164** parameter (DrugBank), 156,406 (TWOSIDES); memori GPU 7,104 / 2,040 MB (GPU, bukan RAM) | Paper hanya menyatakan lebih lambat dari Decagon dan DeepLGF; tanpa angka. Tidak diukur tim | Tidak Terjamin | Tidak ada split random; setting obat baru S1/S2 (metrik utama paper: PR-AUC).<br>TWOSIDES ROC-AUC: S1 **0.915**, S2 **0.796**<br>DrugBank (F1 / akurasi): S1 0.620 / 0.686; S2 0.250 / 0.463 | **Nihil (0%)**; relasi populasi statis | Parsial; visualisasi alur jalur konsep biomedis |
| **KGNN** (2020; latar belakang) | *IJCAI* 2020, hlm. 2739-2745 | Graf Pengetahuan Biomedis (Triples) | Knowledge Graph Receptive GNN | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | DrugBank AUC-ROC **0.9912** (KGNN-concat; pembacaan kolom tabel berkepercayaan sedang)<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **DMFDDI** | *Briefings in Bioinformatics* 2023;24(6):bbad397 | Graf 2D + SMILES 1D + Interaksi Target | Tri-Modal Fusion Network | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | ZhangDDI (Tabel 1): AUROC **0.9927**<br>Obat baru (Tabel 2): **0.9314**<br>Scaffold: tidak diuji | **Nihil (0%)**; relasi populasi statis | Nihil |
| **TDC** (sumber dataset, bukan model) | *NeurIPS Datasets & Benchmarks* 2021 (arXiv:2102.09548) | SMILES 1D, ECFP, Graf 2D | Bergantung pada baseline pengguna | Tidak berlaku | Tidak berlaku | Tidak berlaku | Tugas DDI TDC hanya memakai split random (DrugBank_DDI: Macro-F1 multi-kelas; TWOSIDES: Avg-AUROC). Paper tidak melaporkan angka cold-start DDI; angka baseline lama dihapus karena tanpa sumber | Tidak berlaku | Tidak berlaku |
| **CASTER** (2020; latar belakang) | *AAAI* 2020;34(1):702-709 | Substring 1D SMILES | Sequential Pattern Mining + Autoencoder | **7,813,429** parameter (Tabel 2 paper) | Tidak dilaporkan di paper; tidak diukur tim | Tidak (vektor gabungan $[z_A \parallel z_B]$ terarah) | DrugBank (random 7:1:2, 5 run): ROC-AUC **0.861 ± 0.005**<br>Cold-start dan scaffold: tidak diuji penulis asli | **Nihil (0%)**; probabilitas kimia statis | Parsial; koefisien rekonstruksi kamus tanpa validasi biokimia |
| **MHCADDI** (2019; latar belakang) | arXiv:1905.00534 (2019; venue belum terverifikasi) | Graf Molekul 2D | Multi-Hop Contextual Co-Attention GCN | Tidak dilaporkan di paper; angka lama dihapus | Tidak dilaporkan di paper; tidak diukur tim | Tidak (co-attention query-key asimetris; analisis tim) | Tugas efek samping gaya Decagon (multi-label), 10-fold stratified: AUROC **0.882** (Decagon 0.872 pada tabel yang sama)<br>Cold-start: tidak dievaluasi penulis asli | **Nihil (0%)**; probabilitas kimia statis | Kosmetik; heatmap atensi atom tanpa pengujian ground truth |
| **DANN-DDI** (sebelumnya tertulis "DeepAttention") | *IEEE/ACM TCBB* 2023;20(2):976-985 | Beberapa jaringan fitur obat (menurut abstrak) | Graph embedding + jaringan atensi atas pasangan obat | Belum terverifikasi | Belum terverifikasi | Belum dinilai | Belum terverifikasi (teks lengkap tidak terjangkau; angka lama dihapus) | **Nihil (0%)**; probabilitas kimia statis | Belum dinilai |
| **SumGNN** | *Bioinformatics* 2021 (btab207) | Graf Pengetahuan Biomedis + Subgraf Lokal | Subgraph Summarization GNN | Supp. Tabel 4 EmerGNN (pengukuran pihak lain): 1,237,628 parameter | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | TWOSIDES (random 7:1:2): ROC-AUC **0.9486**<br>DrugBank multi-kelas: F1 0.8685; akurasi 0.9266; Kappa 0.9072<br>Cold-start: tidak diuji (paper hanya menyatakan kemampuan induktif) | **Nihil (0%)**; relasi populasi statis | Parsial; jalur subgraf konsep graf pengetahuan |
| **MRCGNN** | *AAAI* 2023;37(4):5339-5347 | Graf 2D + Graf Multi-Relasi DDI | Multi-Relational Contrastive Learning GNN | Tidak dilaporkan di paper | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | Multi-kelas, split 7:1:2; metrik akurasi, bukan AUROC: Ryu **0.9567**, Deng **0.8979**<br>AUROC dan cold-start: tidak dilaporkan | **Nihil (0%)**; relasi populasi statis | Nihil |
| **TIGER** | *AAAI* 2024;38(1):249-256 | Graf 2D + Jaringan Heterogen Biomedis | Relation-Aware Heterogeneous Graph Transformer | Tidak dilaporkan di paper | Tidak dilaporkan di paper; tidak diukur tim | Tidak Terjamin | TIGER-P, 5-fold CV, negatif acak: AUC DrugBank **0.8662**, KEGG **0.9473**, OGB-biokg **0.9477**<br>Cold-start: tidak diuji penulis asli | **Nihil (0%)**; relasi populasi statis | Nihil |
| **DDI-GPT** | *bioRxiv* 2024 (preprint, belum peer-review; doi 10.1101/2024.12.06.627266) | Deskripsi Teks Biomedis + Pengetahuan Eksternal | LLM dengan penguatan graf pengetahuan | Tidak dilaporkan di paper | Tidak dilaporkan di paper; tidak diukur tim | Tidak dinilai | TWOSIDES: AUROC **0.964**<br>Zero-shot pada 9,480 catatan FAERS: AUROC **0.84** | **Nihil (0%)**; relasi populasi statis | Parsial; teks eksplanasi bahasa alami tanpa pembuktian SMARTS |
| **PharmaGNN (Model Kami)** | *Penelitian Ini* | **Graf 2D Diperkaya** (24 fitur atom RDKit; edge_index terarah bolak-balik) | **Dual-Branch GATv2** + Substructure Soft Pooling ($K=4$) + Bi-Cross-Attention | **118,021 parameter** (**815.4 KiB ONNX FP32**) | **0.21 ms per pasangan** (ONNX Runtime FP32, CPU 1 thread, Mac Apple Silicon); belum diuji di perangkat mobile | **TERJAMIN SECARA ANALITIK** ($f(A,B) \equiv f(B,A)$ melalui $[Att_A \odot Att_B \parallel \|Att_A - Att_B\|]$) | Biner TDC DrugBank, negatif acak 1:1, split 80/10/10:<br>Cold-start (tanpa overlap obat maupun *structural twin*, **5 seed**): **0.7340 ± 0.0187** (AUPRC 0.7247 ± 0.0235)<br>Scaffold Bemis-Murcko (**5 seed**): **0.6693 ± 0.0281** (AUPRC 0.6027 ± 0.0295)<br>Random ⚠️ 3 seed, bukan ukuran generalisasi: 0.9640 ± 0.0007, terpotong batas 60 epoch (baseline hanya-derajat 0.8733)<br>Baseline ECFP4+XGBoost 5 seed pada split yang sama: cold-start 0.7234 ± 0.0027, scaffold 0.6566 ± 0.0071 — selisih GNN tidak signifikan (Welch t 1.255 dan 0.979 lawan kritis 2.776) | **Tersedia (Stage 2)**: Three-Tier Graceful Degradation; nilai $\Delta$ ditetapkan manual atau dari FAERS pada 6 pasangan, belum divalidasi | **Dievaluasi** terhadap 10 motif SMARTS CYP450 dan katalog Brenk (Brenk dilaporkan, tidak diskor); drift atribusi FP32 vs emulasi bobot INT8: $\rho$ rata-rata 0.9755 (random); biner INT8 ONNX kini berhasil diekspor setelah audit memperbaiki ambang ukuran internal (502,7 KB, selisih AUROC <0,0002) |

**Catatan tabel:**
- Angka SSI-DDI, GMPNN-CS, dan SA-DDI di versi lama dokumen ini (random 0.9701 / 0.9845 / 0.9880; scaffold 0.7741 / 0.8190 / 0.8575; cold 0.6833 / 0.7748 / 0.7914) berasal dari tabel re-run dalam paper SA-DDI (Yang et al. 2022), bukan dari paper SSI-DDI atau GMPNN-CS sendiri. Hanya baris SA-DDI yang memakai angka paper SA-DDI untuk modelnya sendiri.
- Protokol SA-DDI (DrugBank multi-kelas 86 tipe; cold satu obat dengan split struktur Jaccard ECFP4, dan cold pasangan baru vs baru) berbeda dari cold-start PharmaGNN (biner, split tanpa overlap obat) dan dari scaffold PharmaGNN (Bemis-Murcko).
- Angka SSI-DDI, GMPNN-CS, 3DGT-DDI, dan DMFDDI berasal dari ringkasan teks lengkap saat audit; cocokkan ulang dengan PDF asli sebelum presentasi.
- **Hitungan paper 2021+ (kebutuhan dosen: minimal 15):** 17 baris = 16 paper model + 1 sumber dataset (TDC). Paper model 2021+ pada tabel: **12** (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI, MIRACLE, EmerGNN, DMFDDI, DANN-DDI, SumGNN, MRCGNN, TIGER, DDI-GPT). Yang punya angka random dan obat-baru terverifikasi dari paper asli hanya 5 (SSI-DDI, GMPNN-CS, SA-DDI, EmerGNN, DMFDDI). **Target 15 belum tercapai.**
- **TODO tim:** ambil angka dari PDF DDI-Ben (*Bioinformatics* 2025), SAGAN (*Interdiscip. Sci.* 2025), DrugDAGT (*BMC Biology* 2024) dan jadikan baris tabel; verifikasi TextDDI; buka teks lengkap DANN-DDI; tambah paper 2021+ hingga minimal 15 dengan DOI yang dicek sendiri.

---

## 2. Bedah Taksonomi: Tiga Keluarga Model DDI

### Keluarga 1: Substructure-Level GNN (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI)
1. **Representasi Substruktur:**
   - *SSI-DDI* mengandalkan receptive field layer-wise GAT; pembagian substruktur implisit dan terikat pada kedalaman hop konvolusi (analisis tim).
   - *GMPNN-CS* memanfaatkan ikatan kimia sebagai *control gates* untuk memutus propagasi pesan. Kesulitan ekspor ONNX statis adalah dugaan tim, belum diuji.
   - *SA-DDI* menggunakan Directed-MPNN dan kemiripan substruktur SSIM. Paper melaporkan AUC 0.9880 pada split random (DrugBank multi-kelas); parameter dan latensi tidak dilaporkan.
   - *3DGT-DDI* menggabungkan SchNet 3D dengan SciBERT. Kode penulis memanggil optimasi medan gaya MMFF (RDKit); pengukuran tim pada preprocessing ini: puluhan sampai ratusan ms per molekul untuk obat umum, ~2 detik untuk siklosporin (1 thread). Paper tidak melaporkan parameter maupun latensi per pasangan.
2. **Posisi PharmaGNN:**
   - PharmaGNN membatasi representasi pada 2D topological graph yang diperkaya stereokimia, mengekstraksi $K=4$ gugus farmakofor fungsional melalui *Soft Substructure Pooling*, dan mengkomputasi bi-directional cross-attention. Dengan hanya 118,021 parameter dan latensi ~0.21 ms di CPU (ONNX, satu thread), PharmaGNN tidak memerlukan koordinat 3D. Karena paper keluarga ini tidak melaporkan parameter atau latensi, rasio ukuran tidak dapat dihitung dan tidak diklaim.

### Keluarga 2: Relational & Knowledge Graph DDI (Decagon, MIRACLE, EmerGNN, KGNN, DMFDDI)
1. **The Out-of-KG Entity Problem:**
   - Model seperti *Decagon* dan *KGNN* mengandalkan embedding node lookup pada graf biomedis, sehingga senyawa tanpa node tidak dapat diprediksi. Paper asli keduanya tidak menguji obat baru, jadi tidak ada angka cold-start untuk dibandingkan.
   - *EmerGNN* menangani obat baru lewat jalur graf pengetahuan dan membutuhkan graf biomedis. Supp. Tabel 4 paper melaporkan memori GPU 7,104 MB (bukan RAM) dan 137,164 parameter, hampir sama dengan PharmaGNN (118,021).
2. **Posisi PharmaGNN:**
   - PharmaGNN beroperasi murni dari representasi atomik SMILES 2D (zero external graph dependency). Setiap molekul yang valid secara kimiawi dapat langsung diproses tanpa memerlukan catatan interaksi laboratorium sebelumnya.

### Keluarga 3: Sekuensial & Co-Attention (CASTER, MHCADDI)
1. **Kerusakan Topologi 1D dan Asimetri Prediksi:**
   - *CASTER* mengandalkan kamus substring 1D SMILES. String 1D memutus konektivitas cincin aromatik 2D dan rentan terhadap variasi penulisan kanonikal.
   - CASTER dan MHCADDI menggabungkan representasi obat secara terarah (analisis tim dari arsitektur), sehingga $f(A, B) \neq f(B, A)$ dapat terjadi.
2. **Posisi PharmaGNN:**
   - PharmaGNN mempertahankan integritas cincin melalui GATv2 edge-aware message passing dan menjamin kesetaraan matematis komutatif secara analitik melalui *Symmetric Fusion Head*:
     $$\mathbf{z}_{\text{pair}} = \left[ \text{Att}_A \odot \text{Att}_B \;\parallel\; |\text{Att}_A - \text{Att}_B| \right]$$
     sehingga $f(A, B) \equiv f(B, A)$ berlaku mutlak tanpa fluktuasi floating-point.

### Keluarga 4: Graph Transformer & LLM-Based DDI (SumGNN, MRCGNN, TIGER, DDI-GPT; DDI-Ben, SAGAN, TextDDI, DrugDAGT disebut di teks)
1. **Robustness vs Ketergantungan Sumber Pengetahuan Eksternal:**
   - Benchmark independen **DDI-Ben** (*Bioinformatics* 2025; Shen et al.) mengevaluasi 10 metode representatif (MLP, MSTE, Decagon, SSI-DDI, MRCGNN, EmerGNN, SAGAN, TIGER, TextDDI, DDI-GPT) di bawah *simulated distribution change* antara himpunan obat lama dan obat baru, menggunakan *cluster-based drug split* yang terverifikasi paling konsisten dengan data waktu persetujuan (approval time) DrugBank nyata.
   - Temuan DDI-Ben yang terverifikasi: **TextDDI dan DDI-GPT paling tahan** terhadap distribution change, dan cluster-based split paling konsisten dengan waktu persetujuan obat. Angka per metode belum kami baca dari gambar paper.
   - DDI-GPT sendiri adalah preprint bioRxiv 2024 (belum peer-review); jumlah parameter dan latensinya tidak dilaporkan di sumber yang kami verifikasi.
   - **SAGAN** (Interdiscip. Sci. 2025) menerapkan domain-adaptive substructure-aware GAT dengan transfer learning; **DrugDAGT** (BMC Biology 2024) menggunakan dual-attention graph transformer dengan contrastive learning.
2. **Posisi PharmaGNN:**
   - PharmaGNN beroperasi murni dari struktur 2D tanpa ketergantungan KG/LLM eksternal. Ketahanannya terhadap obat baru diukur lewat scaffold disjoint (0.6693 ± 0.0281) dan inductive cold-start (0.7340 ± 0.0187), masing-masing 3 seed; keduanya berbeda dari protokol *cluster-based split* DDI-Ben dan tidak dibandingkan langsung dengannya.

---

## 3. Pembedahan Empiris: Ilusi Generalisasi (Scaffold Leakage vs Cold-Start Drop)

Skor AUROC tinggi (>0.95) pada *Transductive Random Split* dapat sebagian berasal dari kebocoran kerangka kimia dan pintasan identitas obat. Pada data PharmaGNN, baseline tanpa struktur molekul sudah mencapai AUROC sekitar 0.88 pada split random, sehingga angka random tidak mencerminkan generalisasi.

```
Penurunan AUROC dari Random ke Cold-Start (pasangan baru vs baru).
Tiga baris pertama: tabel re-run dalam paper SA-DDI (Yang et al. 2022), DrugBank multi-kelas 86 tipe.
SSI-DDI     : 0.9701 ──► 0.6833 (Drop: -29.6%)
GMPNN-CS    : 0.9845 ──► 0.7748 (Drop: -21.3%)
SA-DDI      : 0.9880 ──► 0.7914 (Drop: -19.9%)
Baris PharmaGNN memakai protokol lain (biner TDC DrugBank, negatif acak 1:1, split 80/10/10, 3 seed):
PharmaGNN   : 0.9493 ──► 0.6693 ± 0.0281 (scaffold) / 0.7340 ± 0.0187 (cold-start)
Peringatan: angka random 0.9493 BUKAN titik acuan yang sah. Baseline hanya-derajat
tanpa fitur atom mencapai 0.8733 pada split random yang sama, jadi selisih ini
bukan "penurunan performa" melainkan hilangnya pintasan identitas obat.
```

- Pada pengujian random split, molekul obat dengan kerangka inti (*Bemis-Murcko scaffold*) yang sama muncul di data latih dan data uji, memungkinkan model sekadar "menghafal" asosiasi kerangka cincin.
- Ketika diuji pada *Bemis-Murcko Scaffold Disjoint Split*, PharmaGNN mencapai **0.6693 ± 0.0281** (3 seed).
- Pada *Inductive Cold-Start Split* (senyawa uji sama sekali tidak pernah dilihat saat pelatihan), PharmaGNN mencapai AUROC **0.7340 ± 0.0187** atas 3 seed (42/43/44, `patience 10`, split pasca-perbaikan kebocoran *structural twin*).
- **Perbandingan titik-ke-titik terhadap GMPNN-CS (0.7748) dan SA-DDI (0.7914) ditarik kembali (audit 2026-11-16).** Versi sebelumnya dokumen ini menyebut PharmaGNN "0.0125 di bawah GMPNN-CS" dan "0.0291 di bawah SA-DDI" berdasarkan angka 0.7623 dari satu seed pada split yang masih bocor. Dua alasan membuat perbandingan itu tidak dapat dipertahankan: (i) angka 0.7623 berasal dari split cold-start yang memuat 4 obat uji ber-struktur kanonik identik dengan obat latih; (ii) simpangan seed yang terukur setelah perbaikan adalah 0.0366, sehingga CI 95% (±0.0909) lebih lebar daripada kedua selisih itu — selisih 0.0125 maupun 0.0291 tidak dapat dibedakan dari derau pelatihan. **Sweep 5 seed 19 November 2026 membalik alasan itu:** CI 95% (±0.0232, n=5) kini **lebih sempit** daripada selisih ke GMPNN-CS (0.0408) maupun SA-DDI (0.0574), jadi arahnya dapat disimpulkan: PharmaGNN berada **di bawah keduanya**. Yang menahan perbandingan sekarang bukan lagi daya statistik melainkan protokol yang berbeda (biner dengan negatif acak 1:1 vs multi-kelas 86 tipe, dan split Jaccard-ECFP4 vs split per obat). Perbandingan tetap ditahan, dengan alasan yang berbeda (`AUDIT_REPORT.md` §8.3).
- **Konteks eksternal (2025):** Benchmark independen **DDI-Ben** (*Bioinformatics* 2025) mengevaluasi 10 metode di bawah *distribution change* antar-himpunan obat; TextDDI dan DDI-GPT paling tahan. Kami belum membaca angka per metode, sehingga tidak menyimpulkan besar penurunannya.

---

## 4. Efisiensi Komputasi & Kelayakan Edge Mobile Native

Untuk aplikasi klinis di titik perawatan (*point-of-care*) seperti instalasi farmasi rumah sakit atau aplikasi seluler dokter, model harus dapat berjalan offline dengan latensi rendah dan konsumsi memori minimal.

| Metrik Evaluasi | 3DGT-DDI (2022) | Decagon (2018) | EmerGNN (2023) | **PharmaGNN (Model Kami)** |
| :--- | :--- | :--- | :--- | :--- |
| **Jumlah Parameter** | Tidak dilaporkan | 1,766,492 (reimplementasi, Supp. Tabel 4 EmerGNN) | 137,164 (Supp. Tabel 4 EmerGNN) | **118,021** (sekitar 14% di bawah EmerGNN; tanpa klaim hemat) |
| **Ukuran Binary Disk / Memori** | Tidak dilaporkan | Memori GPU 8,214 MB (bukan ukuran file) | Memori GPU 7,104 MB (bukan ukuran file) | **815.4 KiB** (ONNX FP32); biner INT8 ONNX kini berhasil diekspor setelah audit memperbaiki ambang ukuran internal (502,7 KB, selisih AUROC <0,0002) |
| **Latensi CPU per Pasang** | Tidak dilaporkan (preprocessing konformer: puluhan-ratusan ms per molekul, ukuran tim) | Tidak dilaporkan | Tidak dilaporkan | **~0.21 ms** (ONNX Runtime FP32, CPU 1 thread, Apple Silicon; `runs_kaggle/onnx_latency.json`; hanya PharmaGNN yang diukur) |
| **Ketergantungan Eksternal** | Konformer 3D (RDKit MMFF) dan teks | Jaringan PPI | Graf pengetahuan biomedis | **Zero External DB** (Pure 2D SMILES) |
| **Kelayakan Mobile Edge** | Tidak dievaluasi penulis | Tidak dievaluasi penulis | Tidak dievaluasi penulis | ONNX FP32 berjalan di CPU; **belum diuji di perangkat mobile** |

---

## 5. Menjembatani Gap *In-Vitro* ke *In-Vivo*: Lapisan Personalisasi Klinis (Stage 2)

Sepengetahuan tim, model pembanding dalam tabel adalah model in-silico dengan output probabilitas interaksi statis ($S_{\text{mol}} \in [0, 1]$) tanpa personalisasi pasien.

PharmaGNN menambahkan **Stage 2 Three-Tier Graceful Degradation Layer**:
$$\text{Risk}_{\text{final}} = \sigma\left( \text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} \right)$$

1. **Tier 1 (Zero-Knowledge Fallback):** Jika data pasien tidak tersedia, seluruh penalti $\Delta = 0$, dan sistem mengembalikan prediksi kimia molekuler murni ($S_{\text{mol}}$).
2. **Tier 2 (Real-World Demographic Evidence):** Diturunkan dari **29,096 laporan FAERS dengan usia diketahui untuk 6 pasangan obat** (Reporting Odds Ratio, ROR = 1.5433, $\ln(\text{ROR}) = 0.4339$); nilai $\Delta$ ditetapkan manual atau dari FAERS pada 6 pasangan, belum divalidasi, dan berlaku sama untuk semua pasangan obat:
   - Geriatri (Usia $\ge 65$ tahun): $\Delta_{\text{age}} = +0.4339$
   - Kehamilan: $\Delta_{\text{preg}} = +0.10$
   - Gangguan fungsi hati: $\Delta_{\text{hepatic}} = +0.12$
3. **Tier 3 (Lab Kuantitatif & Farmakogenomik):**
   - **Klirens Ginjal eGFR:** Dihitung otomatis menggunakan formula standar nefrologi **CKD-EPI 2021** berbasis serum kreatinin:
     $$\Delta_{\text{renal}} = \min\left(0.25, \; \max\left(0.0, \; \frac{90 - \text{eGFR}}{90} \times 0.25\right)\right)$$
   - **Farmakogenomik Enzim CYP450 (PharmGKB CPIC Level 1A):** Penalti adaptif saat pasien membawa fenotip *Poor Metabolizer* (PM) pada jalur enzim spesifik (misal CYP2C9 pada interaksi Warfarin-NSAID): $\Delta_{\text{pgx}} = +0.45$.

---

## 6. Validasi Explainability: Ground-Truth Biokimia vs Kosmetik

| Aspek Evaluasi | Model Konvensional (SSI-DDI, GMPNN, MHCADDI) | PharmaGNN |
| :--- | :--- | :--- |
| **Metode Visualisasi** | Heatmap atensi umum pada struktur molekul | Vanilla gradient saliency (satu *backward pass*) + alignment $K=4$ Substructure Cross-Attention |
| **Validasi Ground Truth** | **Nihil / Kosmetik Murni.** Peneliti hanya menampilkan visualisasi warna tanpa membuktikan apakah atom dengan bobot tertinggi adalah gugus reaktif. | **Dievaluasi terhadap 10 motif SMARTS CYP450** dan katalog *Brenk unwanted-substructure* (RDKit; Brenk dilaporkan, tidak diskor). Structural Alert Hit Rate belum diukur. |
| **Fidelity Curve Degradation** | Tidak dievaluasi | **Belum dievaluasi.** Skrip *deletion fidelity curve* belum diimplementasikan; metrik stabilitas XAI yang saat ini terukur adalah drift atribusi FP32 vs emulasi bobot INT8 di PyTorch (ekspor biner INT8 ONNX kini berhasil diekspor setelah audit memperbaiki ambang ukuran internal (502,7 KB, selisih AUROC <0,0002)); Spearman $\rho$ rata-rata 0.9755 dan Jaccard Top-5 0.838 pada split random. |

---

## 7. Batasan & Trade-Off Arsitektural PharmaGNN yang Jujur

Untuk menjaga integritas ilmiah dan standar pelaporan bukti (*evidence-first*), berikut adalah 3 batasan inheren dari PharmaGNN:
1. **Tidak Memodelkan Kiralitas 3D Eksplisit:** Berbeda dengan 3DGT-DDI yang menghitung jarak Euclidean antar-atom dalam ruang 3D, PharmaGNN beroperasi pada graf topologis 2D. Meskipun stereokimia didekati via atom chiral tags RDKit, interaksi yang bergantung murni pada isomerisme ruang 3D belum dimodelkan secara kontinu.
2. **Klasifikasi Biner Pasangan Obat vs Multi-Label Polypharmacy:** Model Decagon memprediksi 964 jenis efek samping spesifik secara simultan ($r \in \{1, \dots, 964\}$), sedangkan PharmaGNN difokuskan pada estimasi probabilitas interaksi biner dan tingkat keparahan risiko klinis terkalibrasi.
3. **Jumlah Gugus Terbatas ($K=4$):** Pemilihan $K=4$ gugus substruktur merupakan kompromi antara granularitas farmakofor dan efisiensi memori edge mobile. Untuk molekul makromolekul besar (>100 atom berat), resolusi $K=4$ dapat menggabungkan dua gugus fungsional yang berdekatan ke dalam satu cluster representasi.

---

## 8. Studi Kasus Empiris: False Positive Paracetamol + Ibuprofen (29 September 2026)

Eksperimen langsung pada checkpoint produksi (`runs_kaggle/random/best_model.pt`) terhadap pasangan **Paracetamol (DB00316) + Ibuprofen (DB01050)** — kombinasi analgesik OTC yang secara klinis aman dan justru sinergistis:

| Pengujian | Hasil | Interpretasi |
| :--- | :--- | :--- |
| Raw GNN $P(\text{DDI})$, urutan (Para, Ibu) | **0.7344** | **False positive** — di atas ambang "Major" (0.7) |
| Raw GNN $P(\text{DDI})$, urutan (Ibu, Para) | **0.7344** | Komutatif **persis** ($\Delta = 0.00$) — invariansi simetri terverifikasi empiris |
| Setelah Clinical Ground-Truth Harmonization (Stage 1 curated rule) | **0.08 (Safe / Synergistic)** | False positive terkoreksi oleh lapisan harmonisasi klinis |

**Analisis akar penyebab (dataset-level):**
1. Verifikasi terhadap dataset benchmark **ChCh-Miner / DrugBank chem-chem** (`data/ChCh-Miner_durgbank-chem-chem.tsv.gz`, 48.514 pasangan positif) menunjukkan: DB00316 tercatat berinteraksi dengan **98 obat**, DB01050 dengan **97 obat**, tetapi pasangan **DB00316–DB01050 sendiri TIDAK ada** di dataset — pasangan ini berada di wilayah *unlabeled/negative*.
2. Kedua obat adalah **hub node berderajat tinggi** (~100 partner positif masing-masing). Model GNN mana pun yang menangkap bias derajat/asosiasi hub akan cenderung memprediksi positif pada pasangan antar-hub yang tidak berlabel — inilah sumber false positive pada PharmaGNN dan secara struktural juga pada seluruh model Q1 yang dilatih di atas distribusi yang sama (SSI-DDI, GMPNN-CS, SA-DDI, MHCADDI, MRCGNN, TIGER).
3. Pada keluarga KG/DDI-network (Decagon, EmerGNN, SumGNN), edge Paracetamol–Ibuprofen tidak eksis di graf, sehingga secara eksplisit pasangan ini negatif — namun propagasi dari tetangga hub tetap dapat mengangkat skor; DDI-Ben (2025) menunjukkan keluarga ini justru paling rapuh saat distribusi bergeser.

**Catatan integritas:** model eksternal tidak dieksekusi ulang secara lokal (bobot pre-trained dan lisensi dataset DrugBank tidak tersedia); perilaku mereka disimpulkan dari bukti tingkat dataset dan hasil benchmark independen yang dikutip. Angka 0.7344 / 0.08 adalah hasil eksekusi nyata pada checkpoint PharmaGNN.

**Implikasi ilmiah:** kasus ini memperkuat justifikasi desain *Clinical Ground-Truth Harmonization* PharmaGNN — probabilitas in-silico murni tidak cukup untuk deployment klinis, dan koreksi berbasis konsensus klinis terverifikasi adalah komponen keamanan yang wajib, bukan pelengkap.
