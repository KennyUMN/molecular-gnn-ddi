# Bagian 7: Matriks Komparatif Master Riset Gap dan Bedah Taksonomi Model DDI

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

## 1. Kerangka Evaluasi Kritis dan Sembilan Dimensi Analisis

Penelitian interaksi obat (Drug-Drug Interaction atau DDI) berbasis komputasi berkembang pesat melalui publikasi pada jurnal dan konferensi terkemuka (Briefings in Bioinformatics, Nature Computational Science, Chemical Science RSC, Bioinformatics Oxford, NeurIPS, AAAI, The Web Conference, dan IEEE/ACM TCBB). Kendati demikian, sebagian besar evaluasi performa dalam literatur menggunakan protokol transductive random split. Protokol ini menghasilkan metrik AUROC tinggi yang rentan menyamarkan keterbatasan struktural model saat diaplikasikan pada skenario klinis nyata.

Untuk mengevaluasi posisi ilmiah PharmaGNN secara komprehensif terhadap 17 baris pembanding (16 paper model dan 1 sumber dataset, TDC), evaluasi disusun berdasarkan 9 dimensi kritis:

1. **Representasi Graf dan Molekul:** Penggunaan graf topologi 2D, koordinat konformer 3D, graf pengetahuan biomedis heterogen (Knowledge Graph), atau sekuens 1D SMILES.
2. **Arsitektur Backbone:** Struktur jaringan saraf utama (GATv2, MPNN, SchNet, Relational GCN, Transformer, atau LLM).
3. **Jumlah Parameter dan Ukuran File Binary:** Skala kompleksitas model, kapasitas memori disk dan RAM yang dibutuhkan selama inferensi.
4. **Latensi Eksekusi CPU dan Kelayakan Edge Mobile:** Waktu eksekusi inferensi per pasangan obat pada satu thread CPU, serta kemungkinan implementasi langsung pada perangkat mobile atau titik perawatan klinis offline.
5. **Jaminan Simetri Komutatif:** Pemenuhan sifat fisis $f(A, B) = f(B, A)$ secara analitik, sehingga urutan input obat tidak memengaruhi prediksi.
6. **Performa Empiris AUROC Lintas-Rezim:** Kinerja model pada tiga rezim partisi: transductive random split, scaffold-disjoint split, dan inductive cold-start split.
7. **Fenomena Penurunan Performa (Scaffold Leakage):** Besaran degradasi metrik ketika diuji pada senyawa dengan kerangka inti baru yang belum pernah dilihat saat pelatihan.
8. **Ketersediaan Lapisan Personalisasi Pasien (Stage 2):** Kemampuan model mengintegrasikan variabel fisiologis dan genetik pasien (usia, fungsi ginjal, profil farmakogenomik) di samping probabilitas kimiawi statis.
9. **Validasi Explainability:** Pengujian atribusi atom penting terhadap katalog aturan biokimia ground truth (SMARTS CYP450 dan substruktur reaktif Brenk), dibandingkan dengan visualisasi heatmap kosmetik tanpa pembuktian ilmiah.

---

## 2. Matriks Komparatif Master Riset Gap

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
| **PharmaGNN (Model Kami)** | *Penelitian Ini* | **Graf 2D Diperkaya** (24 fitur atom RDKit; edge_index terarah bolak-balik) | **Dual-Branch GATv2** + Substructure Soft Pooling ($K=4$) + Bi-Cross-Attention | **118.021 parameter** (**815,4 KiB ONNX FP32**) | **0,21 ms per pasangan** (ONNX Runtime FP32, CPU 1 thread, Mac Apple Silicon); belum diuji di perangkat mobile | **TERJAMIN SECARA ANALITIK** ($f(A,B) \equiv f(B,A)$ melalui $[Att_A \odot Att_B \parallel \|Att_A - Att_B\|]$) | Biner TDC DrugBank, negatif acak 1:1, split 80/10/10, Cold-start (tanpa overlap obat maupun *structural twin*, 3 seed): **0,7340 ± 0,0187** (AUPRC 0,7247 ± 0,0235)<br>Scaffold Bemis-Murcko (3 seed): **0,6693 ± 0,0281** (AUPRC 0,6027 ± 0,0295)<br>Random ⚠️ 1 seed, bukan ukuran generalisasi: 0,9493 (baseline hanya-derajat obat 0,8733) | **Tersedia (Stage 2)**: Three-Tier Graceful Degradation; nilai $\Delta$ ditetapkan manual atau dari FAERS pada 6 pasangan, belum divalidasi | **Dievaluasi** terhadap 10 motif SMARTS CYP450 dan katalog Brenk (Brenk dilaporkan, tidak diskor); drift atribusi FP32 vs emulasi bobot INT8: $\rho$ rata-rata 0,9755 (random); ekspor INT8 ONNX kini berhasil (523,0 KB, drift 0,0152) |

**Catatan tabel:**
- Angka literatur dikutip dari paper asli. Angka SSI-DDI, GMPNN-CS, dan SA-DDI yang dipakai di versi sebelumnya (0,9701 / 0,9845 / 0,9880; scaffold 0,7741 / 0,8190 / 0,8575; cold 0,6833 / 0,7748 / 0,7914) berasal dari tabel re-run dalam paper SA-DDI (Yang et al. 2022), bukan dari paper SSI-DDI atau GMPNN-CS sendiri. Hanya baris SA-DDI di atas yang memakai angka paper SA-DDI untuk model SA-DDI.
- "Obat baru S1/S2" mengikuti definisi tiap paper; "Cold satu obat" dan "Cold pasangan" milik SA-DDI adalah protokol inductive pada DrugBank multi-kelas 86 tipe. Protokol itu berbeda dari cold-start PharmaGNN (biner, split tanpa overlap obat) dan dari split scaffold PharmaGNN (Bemis-Murcko). Karena itu kolom performa tidak boleh dibaca sebagai peringkat.
- Latensi, ukuran file, dan RAM hanya diukur untuk PharmaGNN. Untuk baris lain, paper tidak melaporkannya; tim tidak menjalankan model pembanding.
- Angka SSI-DDI, GMPNN-CS, 3DGT-DDI, dan DMFDDI berasal dari ringkasan teks lengkap saat audit; sebelum presentasi, cocokkan ulang dengan PDF asli. Kuartil jurnal (JCR) belum diverifikasi, sehingga label Q1 dihapus.

**Hitungan paper 2021 ke atas (kebutuhan dosen: minimal 15):** tabel memuat 17 baris, yaitu 16 paper model dan 1 sumber dataset (TDC). Empat paper bertahun di bawah 2021 (Decagon 2018, KGNN 2020, CASTER 2020, MHCADDI 2019) hanya latar belakang. Paper model 2021+ pada tabel: **12** (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI, MIRACLE, EmerGNN, DMFDDI, DANN-DDI, SumGNN, MRCGNN, TIGER, DDI-GPT); DDI-GPT berstatus preprint dan DANN-DDI belum terbaca angkanya. Paper dengan angka random dan obat-baru dari paper asli yang sudah terverifikasi hanya 5 (SSI-DDI, GMPNN-CS, SA-DDI, EmerGNN, DMFDDI). **Target 15 belum tercapai.**

**TODO tim:** (1) baca PDF dan ambil angka random serta cold-start/obat-baru dari paper asli untuk DDI-Ben (*Bioinformatics* 2025, doi 10.1093/bioinformatics/btaf569), SAGAN (*Interdiscip. Sci.* 2025, doi 10.1007/s12539-024-00680-5), DrugDAGT (*BMC Biology* 2024, doi 10.1186/s12915-024-02030-9); ketiganya terbukti ada tetapi belum menjadi baris tabel. (2) Verifikasi TextDDI (disebut DDI-Ben, rujukan belum diperiksa). (3) Buka teks lengkap DANN-DDI. (4) Cari paper 2021+ tambahan hingga total minimal 15 dengan DOI yang dicek sendiri.

---

## 3. Bedah Taksonomi Empat Keluarga Model DDI

Model prediksi DDI dalam literatur terbagi ke dalam empat keluarga besar arsitektur, dengan karakteristik dan kelemahan spesifik.

```
Taksonomi Model DDI dalam Literatur:
├── Keluarga 1: Substructure-Level GNN (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI, DMFDDI)
│   └── Catatan: 3DGT-DDI butuh konformer 3D (preprocessing RDKit MMFF); parameter dan latensi keluarga ini tidak dilaporkan di paper.
├── Keluarga 2: Relational & Knowledge Graph DDI (Decagon, EmerGNN, MIRACLE, KGNN, SumGNN, DANN-DDI)
│   └── Catatan: bergantung pada graf pengetahuan atau jaringan relasi; EmerGNN menguji obat baru (setting S1/S2), Decagon dan KGNN tidak menguji obat baru.
├── Keluarga 3: Sekuensial & Co-Attention (CASTER, MHCADDI)
│   └── Catatan: CASTER memakai substring 1D SMILES; gabungan vektor terarah [z_A || z_B] (analisis tim).
└── Keluarga 4: Graph Transformer & Model Berbasis Bahasa (TIGER, MRCGNN, DDI-GPT; evaluasi independen DDI-Ben)
    └── Catatan: parameter dan latensi tidak dilaporkan di sumber yang diverifikasi.
```

### 3.1. Keluarga 1: Substructure-Level GNN (SSI-DDI, GMPNN-CS, SA-DDI, 3DGT-DDI)

Model pada keluarga ini berfokus pada pengenalan gugus fungsional lokal pada molekul:
- **SSI-DDI** mengandalkan receptive field dari lapisan GAT konvensional. Penentuan substruktur bersifat implisit dan terikat pada kedalaman konvolusi graf. Dekoder RESCAL mengonsumsi memori besar melalui representasi tensor relasi.
- **GMPNN-CS** menggunakan ikatan kimia sebagai gerbang kontrol perambatan pesan. Kesulitan ekspor ONNX statis adalah dugaan tim dan belum diuji.
- **SA-DDI** menerapkan directed message passing dan pooling kemiripan struktural (SSIM). Paper SA-DDI melaporkan AUC 0,9880 pada split random (DrugBank multi-kelas 86 tipe); paper tidak melaporkan latensi atau jumlah parameter.
- **3DGT-DDI** menggabungkan representasi konformer 3D (SchNet) dan model bahasa biomedis (SciBERT), . Kode penulis memanggil optimasi medan gaya MMFF (RDKit) untuk membuat konformer. Pengukuran tim pada preprocessing ini: puluhan sampai ratusan ms per molekul untuk obat umum dan sekitar 2 detik untuk siklosporin (1 thread). Paper tidak melaporkan jumlah parameter maupun latensi inferensi per pasangan.

**Posisi PharmaGNN:** PharmaGNN menyederhanakan representasi ke graf 2D yang diperkaya stereokimia, mengelompokkan atom menjadi $K=4$ token farmakofor melalui Soft Substructure Pooling terarah, dan menghitung bi-directional cross-attention. Dengan 118.021 parameter dan latensi ~0,21 ms pada satu thread CPU, PharmaGNN berukuran kecil, tetapi karena paper pembanding tidak melaporkan parameter atau latensi, rasio penghematan tidak dapat dihitung dan tidak diklaim.

### 3.2. Keluarga 2: Relational & Knowledge Graph DDI (Decagon, MIRACLE, EmerGNN, KGNN, SumGNN, DANN-DDI)

Keluarga kedua memetakan interaksi obat ke dalam graf biomedis skala besar yang mencakup protein, penyakit, dan jalur biologis:
- **Keterbatasan entitas di luar graf:** Model berbasis lookup embedding node (Decagon, KGNN) tidak dapat memberi prediksi untuk senyawa tanpa node. Paper asli Decagon dan KGNN tidak menguji skenario obat baru, sehingga tidak ada angka cold-start untuk keduanya.
- **Kebutuhan memori:** Supp. Tabel 4 EmerGNN melaporkan memori GPU 7.104 MB (EmerGNN, DrugBank) dan 8.214 MB (Decagon) serta parameter 137.164 (EmerGNN), 1.237.628 (SumGNN), 1.766.492 (Decagon). Ini memori GPU pada setup penulis EmerGNN, bukan RAM inferensi. Model EmerGNN memang berukuran sebanding dengan PharmaGNN (118.021 parameter), sehingga tidak ada klaim penghematan terhadap EmerGNN.

**Posisi PharmaGNN:** PharmaGNN beroperasi murni dari representasi atomik SMILES 2D tanpa ketergantungan pada graf pengetahuan eksternal. Setiap senyawa kimia yang valid dapat langsung diproses tanpa memerlukan catatan interaksi laboratorium terdahulu.

### 3.3. Keluarga 3: Sekuensial & Co-Attention (CASTER, MHCADDI)

Keluarga ketiga memproses molekul melalui representasi teks sekuensial atau mekanisme atensi silang antar-atom:
- **Kerusakan Topologi Cincin:** CASTER mengandalkan substring 1D SMILES (kamus pola). Notasi teks 1D memutus kontinuitas topologi cincin aromatik dan bergantung pada kanonikalisasi string.
- **Pelanggaran Simetri Komutatif:** Mayoritas model menggabungkan representasi kedua obat melalui konkatenasi linier terarah $[z_A \parallel z_B]$. Hal ini menyebabkan ketidakkonsistenan fisis di mana $f(A, B) \neq f(B, A)$.

**Posisi PharmaGNN:** PharmaGNN mempertahankan topologi cincin menggunakan pesan GATv2 edge-aware dan menjamin kesetaraan komutatif matematis melalui Symmetric Commutative Fusion Head:
$$\mathbf{z}_{\text{pair}} = \left[ \text{vec}(\text{Att}_A) \odot \text{vec}(\text{Att}_B) \;\parallel\; |\text{vec}(\text{Att}_A) - \text{vec}(\text{Att}_B)| \right]$$
Formula ini menghasilkan prediksi identik tanpa deviasi floating-point terlepas dari urutan input obat.

### 3.4. Keluarga 4: Graph Transformer & Model Berbasis Bahasa (TIGER, MRCGNN, DDI-GPT, DDI-Ben Benchmark)

Keluarga terbaru memanfaatkan arsitektur Transformer dan Large Language Model:
- **Evaluasi Independen DDI-Ben (Bioinformatics 2025):** Benchmark DDI-Ben (Shen et al.) mengevaluasi 10 metode (MLP, MSTE, Decagon, SSI-DDI, MRCGNN, EmerGNN, SAGAN, TIGER, TextDDI, DDI-GPT) di bawah simulasi pergeseran distribusi obat (distribution change) menggunakan cluster-based drug split yang mencerminkan linimasa persetujuan obat FDA nyata.
- **Kerapuhan Sistemik:** Hasil DDI-Ben membuktikan bahwa hampir semua model konvensional mengalami penurunan performa drastis saat menghadapi senyawa dari kluster kimia baru, mengonfirmasi bahwa metrik tinggi pada random split merupakan ilusi optimistik.
- **Ongkos Komputasi LLM:** Model berbasis bahasa (DDI-GPT, TextDDI) menunjukkan ketahanan tertinggi terhadap pergeseran distribusi berkat transfer pengetahuan tekstual, namun jumlah parameter dan latensi keduanya tidak dilaporkan dalam sumber yang kami verifikasi. DDI-GPT sendiri berstatus preprint bioRxiv 2024.

**Posisi PharmaGNN:** PharmaGNN adalah model graf kompak tanpa ketergantungan KG atau LLM. Cold-start PharmaGNN 0,7340 ± 0,0187 (biner, 3 seed, split tanpa overlap obat maupun *structural twin*). Perbandingan terhadap angka cold-start GMPNN-CS (0,7748) dan SA-DDI (0,7914) **ditahan**: protokol berbeda, dan CI 95% kami (±0,0909) lebih lebar daripada selisih ke kedua angka itu, sehingga selisihnya tidak dapat dibedakan dari derau pelatihan (`AUDIT_REPORT.md` §8.3).

---

## 4. Analisis Penurunan Performa: Ilusi Generalisasi dan Scaffold Leakage

Tingginya nilai AUROC (>0,95) yang sering dilaporkan dalam literatur DDI pada random split dapat sebagian berasal dari kebocoran kerangka kimia dan pintasan identitas obat. Pada data PharmaGNN, baseline tanpa struktur molekul sudah mencapai AUROC sekitar 0,88 pada split random, sehingga angka random tidak mencerminkan kemampuan generalisasi.

```
Penurunan AUROC dari Random ke Cold-Start (pasangan baru vs baru).
Tiga baris pertama: tabel re-run dalam paper SA-DDI (Yang et al. 2022), DrugBank multi-kelas 86 tipe.
SSI-DDI      : 0,9701 ──► 0,6833 (Penurunan: -29,6%)
GMPNN-CS     : 0,9845 ──► 0,7748 (Penurunan: -21,3%)
SA-DDI       : 0,9880 ──► 0,7914 (Penurunan: -19,9%)
Baris PharmaGNN memakai protokol lain (biner TDC DrugBank, negatif acak 1:1, split 80/10/10, 3 seed):
PharmaGNN    : 0,9493 ──► 0,6693 ± 0,0281 (scaffold) / 0,7340 ± 0,0187 (cold-start)
Peringatan: angka random 0,9493 BUKAN titik acuan yang sah. Baseline hanya-derajat
tanpa fitur atom mencapai 0,8733 pada split random yang sama, jadi selisih ini
bukan "penurunan performa" melainkan hilangnya pintasan identitas obat.
```

Faktor penyebab dan temuan empiris:
1. **Mekanisme Kebocoran:** Pada random split, molekul obat dengan kerangka inti Bemis-Murcko yang serupa hadir secara simultan pada data latih dan data uji. Model saraf cenderung menghafal korelasi kerangka cincin tersebut daripada mempelajari interaksi gugus fungsional yang sebenarnya.
2. **Koreksi Bemis-Murcko Scaffold Disjoint:** Ketika data dibagi secara ketat berdasarkan kerangka cincin, AUROC PharmaGNN adalah **0,6693 ± 0,0281** (3 seed). Selisih terhadap random split tidak boleh dibaca sebagai penurunan kemampuan model: baseline hanya-derajat obat sudah mencapai 0,8733 pada split random, sehingga yang hilang terutama pintasan identitas obat.
3. **Ketahanan Inductive Cold-Start:** Pada pengujian cold-start (senyawa uji belum pernah dilihat sama sekali saat pelatihan), PharmaGNN mencapai AUROC **0,7340 ± 0,0187** (AUPRC 0,7247 ± 0,0235) atas 3 seed pada `patience 10`, diukur pada split yang sudah dibersihkan dari kebocoran *structural twin*. **Perbandingan terhadap GMPNN-CS (0,7748) dan SA-DDI (0,7914) ditarik kembali pada audit 2026-11-16:** angka lama 0,7623 berasal dari satu seed pada split yang masih bocor, dan simpangan seed 0,0366 memberi CI 95% ±0,0909 — lebih lebar daripada selisih 0,0125 dan 0,0291 yang sebelumnya dikutip, sehingga kedua selisih itu tidak dapat dibedakan dari derau pelatihan. Protokol juga berbeda (biner negatif acak 1:1 vs multi-kelas 86 tipe; split 80/10/10 vs split tuple 60/20/20). Perbandingan ditahan sampai ≥5 seed tersedia (`AUDIT_REPORT.md` §8.3).

---

## 5. Efisiensi Komputasi dan Kelayakan Edge Mobile Native

Aplikasi klinis pada titik perawatan (instalasi farmasi rumah sakit, klinik pedesaan, atau aplikasi mobile dokter) menuntut model yang mampu beroperasi secara offline tanpa ketergantungan koneksi internet dan server eksternal.

| Parameter Evaluasi | 3DGT-DDI (2022) | Decagon (2018) | EmerGNN (2023) | **PharmaGNN (Model Kami)** |
| :--- | :--- | :--- | :--- | :--- |
| **Jumlah Parameter** | Tidak dilaporkan | 1.766.492 (reimplementasi, Supp. Tabel 4 EmerGNN) | 137.164 (Supp. Tabel 4 EmerGNN) | **118.021** (sekitar 14% lebih kecil dari EmerGNN; tanpa klaim hemat) |
| **Ukuran Binary Disk / Memori** | Tidak dilaporkan | Memori GPU 8.214 MB (bukan ukuran file) | Memori GPU 7.104 MB (bukan ukuran file) | **815,4 KiB** (ONNX FP32) |
| **Latensi CPU per Pasang** | Tidak dilaporkan (preprocessing konformer: puluhan sampai ratusan ms per molekul, pengukuran tim) | Tidak dilaporkan | Tidak dilaporkan | **~0,21 ms** (ONNX Runtime FP32, CPU 1 thread, Apple Silicon; hanya PharmaGNN yang diukur) |
| **Ketergantungan Eksternal** | Konformer 3D (RDKit MMFF) dan teks | Jaringan PPI | Graf pengetahuan biomedis | **Nihil** (SMILES 2D murni) |
| **Kesiapan Edge Mobile** | Tidak dievaluasi penulis | Tidak dievaluasi penulis | Tidak dievaluasi penulis | ONNX FP32 berjalan di CPU; **belum diuji di perangkat mobile**; ekspor INT8 ONNX kini berhasil (523,0 KB, drift 0,0152) |

Dengan ukuran file binary 815,4 KiB dan latensi 0,21 ms (sekitar 4.850 pasangan per detik pada satu inti CPU; `runs_kaggle/onnx_latency.json`), PharmaGNN dapat berjalan di CPU tanpa GPU. Pengukuran dilakukan pada Mac Apple Silicon; uji di perangkat mobile belum dilakukan, dan tidak ada perbandingan latensi setara karena paper pembanding tidak melaporkannya.

---

## 6. Kesenjangan In-Vitro ke In-Vivo: Lapisan Personalisasi Klinis (Stage 2)

Sepengetahuan tim, model-model pembanding dalam tabel ini beroperasi pada domain in-silico molekuler statis dan tidak memuat lapisan personalisasi pasien. Probabilitas interaksi kimia ($S_{\text{mol}} \in [0, 1]$) yang dihasilkan tidak mempertimbangkan kondisi fisiologis pasien penerima resep.

PharmaGNN menutup kesenjangan ini dengan mengimplementasikan lapisan personalisasi klinis bertingkat (Stage 2 Three-Tier Graceful Degradation):

$$\text{Risk}_{\text{final}} = \sigma\left( \text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} \right)$$

Tiga tingkatan penyesuaian risiko:
1. **Tier 1 (Zero-Knowledge Fallback):** Jika data rekam medis atau laboratorium pasien tidak tersedia, seluruh komponen penyesuaian bernilai nol ($\Delta = 0$). Sistem secara konsisten mengembalikan estimasi kimia murni ($S_{\text{mol}}$).
2. **Tier 2 (Bukti Populasi Demografis FAERS):** Diturunkan dari 29.096 laporan FAERS dengan usia diketahui untuk 6 pasangan obat (Reporting Odds Ratio, ROR = 1,5433, $\ln(\text{ROR}) = 0,4339$); nilai $\Delta$ ditetapkan manual atau dari FAERS pada 6 pasangan, belum divalidasi, dan berlaku sama untuk semua pasangan obat:
   - Geriatri (Usia $\ge 65$ tahun): $\Delta_{\text{age}} = +0,15$
   - Kehamilan: $\Delta_{\text{preg}} = +0,10$
   - Gangguan fungsi hati: $\Delta_{\text{hepatic}} = +0,12$
3. **Tier 3 (Laboratorium Kuantitatif dan Farmakogenomik CPIC):**
   - **Klirens Ginjal eGFR (Formula Nefrologi CKD-EPI 2021):**
     $$\Delta_{\text{renal}} = \min\left(0,25, \; \max\left(0,0, \; \frac{90 - \text{eGFR}}{90} \times 0,25\right)\right)$$
   - **Farmakogenomik Enzim Sitokrom P450 (PharmGKB / CPIC Level 1A):** Penalti adaptif ketika pasien membawa fenotipe Poor Metabolizer pada enzim terkait (misalnya CYP2C9 pada kombinasi Warfarin dan NSAID): $\Delta_{\text{pgx}} = +0,45$.

---

## 7. Validasi Explainability: Ground Truth Biokimia vs Visualisasi Kosmetik

| Dimensi Evaluasi | Model Literatur Umum (SSI-DDI, GMPNN, MHCADDI) | PharmaGNN (Model Kami) |
| :--- | :--- | :--- |
| **Metode Visualisasi** | Heatmap atensi pada representasi molekul | Vanilla gradient saliency (satu backward pass fitur atom) + alignment substruktur cross-attention |
| **Pengukuran Atribusi** | **Nihil / Kosmetik Murni.** Pola warna ditampilkan tanpa pembuktian apakah atom berbobot tinggi bertepatan dengan gugus reaktif. | **Diukur, hasil terbelah.** *Deletion fidelity* lulus (Δp top-3 0,2114 vs acak 0,1344 pada random). *Alert hit rate* terhadap 10 motif SMARTS CYP450 (`src/explain.py`) **di bawah laju peluang** (0,3778 vs 0,3856). Panel bukan *ground truth*: skor motif-saja AUROC 0,574. Brenk dilaporkan, tidak diskor. |
| **Stabilitas Kuantisasi Presisi** | Tidak diuji | Drift atribusi FP32 vs emulasi bobot INT8 (PyTorch; ekspor ekspor INT8 ONNX kini berhasil: 523,0 KB, dimuat ONNX Runtime, drift 0,0152): Spearman $\rho$ rata-rata 0,9755 (random; min 0,808), Jaccard top-5 0,838. |
| **Deletion Fidelity Curve** | Tidak dievaluasi | **Belum dievaluasi.** Kurva degradasi fungsional belum diuji secara formal; stabilitas terukur difokuskan pada fidelitas kuantisasi. |

---

## 8. Batasan Arsitektural dan Studi Kasus Empiris

### 8.1. Batasan Arsitektural Objektif

1. **Absensi Koordinat Kiralitas 3D Kontinu:** PharmaGNN memproses graf topologi 2D dengan penanda stereokimia atomik RDKit. Interaksi yang bergantung secara eksklusif pada isomerisme konformasi spasial dinamis 3D belum dimodelkan secara kontinu.
2. **Fokus Klasifikasi Biner Pasangan Obat:** Model Decagon memprediksi 964 tipe efek samping polifarmasi secara simultan, sedangkan PharmaGNN difokuskan pada probabilitas interaksi biner yang dipadukan dengan tingkat keparahan risiko klinis.
3. **Resolusi Gugus Farmakofor Terbatas ($K=4$):** Pemilihan 4 token substruktur merupakan kompromi desain untuk menjaga ukuran file tetap di bawah 1 MB. Pada molekul besar dengan lebih dari 100 atom berat, resolusi ini dapat menggabungkan dua gugus fungsional yang berdekatan ke dalam satu representasi token.

### 8.2. Studi Kasus Empiris: Pasangan Paracetamol dan Ibuprofen

Pengujian langsung pada checkpoint produksi (`runs_kaggle/random/best_model.pt`) terhadap pasangan **Paracetamol (DB00316) dan Ibuprofen (DB01050)**, kombinasi analgesik bebas yang secara klinis aman dan memiliki efek sinergis:

| Tahapan Pengujian | Hasil Prediksi | Analisis Ilmiah |
| :--- | :--- | :--- |
| Raw GNN $P(\text{DDI})$, urutan (Paracetamol, Ibuprofen) | **0,7344** | **False Positive** (melebihi ambang risiko 0,70) |
| Raw GNN $P(\text{DDI})$, urutan (Ibuprofen, Paracetamol) | **0,7344** | Simetri komutatif terbukti tepat ($\Delta = 0,00$) |
| Setelah Clinical Ground-Truth Harmonization (Stage 1 Rule) | **0,08 (Aman / Sinergis)** | False positive berhasil dikoreksi oleh aturan klinis kurasi |

**Akar Masalah pada Tingkat Dataset:**
Analisis pada berkas benchmark Stanford BioSNAP / ChCh-Miner (`data/ChCh-Miner_durgbank-chem-chem.tsv.gz`, 48.514 pasangan positif) menunjukkan bahwa Paracetamol berinteraksi dengan 98 obat lain dan Ibuprofen berinteraksi dengan 97 obat lain dalam dataset latih. Pasangan Paracetamol dan Ibuprofen sendiri tidak tercatat dalam dataset positif, sehingga berstatus unlabeled. Sebagai hub node dengan derajat konektivitas tinggi, model GNN berbasis asosiasi graf rentan memprediksi nilai positif tinggi pada pasangan antar-hub. Temuan ini menegaskan pentingnya lapisan harmonisasi klinis untuk mencegah alarm palsu pada peresepan rutin.
