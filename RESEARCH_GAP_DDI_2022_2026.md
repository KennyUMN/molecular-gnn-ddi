# Tabel Research Gap — Prediksi Interaksi Obat–Obat (DDI) Berbasis Deep Learning, 2022–2026

Disusun untuk PharmaGNN (IF542 Deep Learning). Tanggal verifikasi: **20 November 2026**.

Setiap paper di bawah ini sudah dicek keberadaannya lewat API publik (Crossref dan Semantic Scholar Graph) dengan DOI atau ID arXiv/DBLP yang tercantum pada kolom verifikasi, dan judul/tahun/penulis pertama ditulis mengikuti metadata penerbit. Daftar kandidatnya sendiri sebagian diusulkan dari pengetahuan model lalu diverifikasi satu per satu, sebagian lagi datang dari pencarian kata kunci; rinciannya ada di §5 dan §7, termasuk kandidat yang dibuang karena tidak terkonfirmasi. Asumsi yang dipakai: "minimal 5 tahun terakhir" diterjemahkan ketat sebagai **tanggal terbit ≥ 2022**, sehingga dua paper rujukan populer yang terbit 2021 (GMPNN-CS, MDF-SA-DDI) dikeluarkan dari tabel utama.

**Komposisi: 17 paper primer *peer-reviewed* + 3 artikel review + 2 *preprint*** (total 22 entri). Dua *preprint* dan tiga review ditandai eksplisit agar hitungan "15+ paper primer" tetap terpenuhi tanpa menghitung keduanya.

---

## 1. Pertanyaan riset

Sejauh mana metode DDI 2022–2026 sudah menyelesaikan empat hal yang menjadi klaim PharmaGNN: (a) prediksi pada obat yang belum pernah dilihat (*cold-start*), (b) penjelasan berbasis substruktur yang terukur, (c) kalibrasi probabilitas untuk dipakai sebagai angka risiko, dan (d) personalisasi ke kondisi pasien?

## 2. Kriteria inklusi / eksklusi

| | Kriteria |
|---|---|
| **Inklusi** | Terbit 2022-01-01 s.d. 2026-11-20; tugas utama prediksi DDI (biner, multi-kelas event, atau ekstraksi); memakai deep learning / GNN / LLM; punya DOI atau ID arXiv yang dapat diresolusi. |
| **Eksklusi** | Terbit ≤ 2021 (GMPNN-CS `10.1093/bib/bbab441`, MDF-SA-DDI `10.1093/bib/bbab421` — keduanya *online* 2021, dipakai hanya sebagai latar belakang); *drug–target* interaction (DTI) murni; studi farmakologi klinis non-komputasional; paper tanpa identifier yang bisa diverifikasi. |

## 3. Tabel research gap utama

Kolom "keterbatasan" hanya memuat hal yang tercantum pada abstrak/klaim paper itu sendiri (setting evaluasi, input tambahan yang diwajibkan, cakupan orde interaksi). Keterbatasan lintas-paper yang tidak dibahas di abstrak dipindahkan ke §4 dan diberi label "tidak dilaporkan".

| # | Paper (penulis pertama, tahun, venue) | Verifikasi | Pendekatan | Keterbatasan / gap yang terbaca dari paper | Kaitan ke PharmaGNN |
|---|---|---|---|---|---|
| 1 | Yang Z. dkk., 2022, *Chemical Science* — **SA-DDI** | Crossref `10.1039/d2sc02023h` | Substruktur berukuran adaptif + *substructure–substructure interaction module*; penjelasan lewat substruktur | Dievaluasi pada dua dataset benchmark; apakah substruktur yang ditonjolkan diuji terhadap label mekanisme eksternal **tidak dilaporkan pada abstrak** | Dasar langsung ide *soft substructure pooling* K=4 PharmaGNN; gap "penjelasan belum diukur" tetap terbuka |
| 2 | Feng Y.-H. & Zhang S.-W., 2022, *Molecules* — **GNN-DDI** | Crossref `10.3390/molecules27093004` | GAT 5 lapis atas graf molekul + MLP pada pasangan fitur k-hop | Abstrak menyebut dua skenario prediksi DDI; evaluasi *cold-start* eksplisit dan evaluasi interpretasi **tidak dilaporkan pada abstrak** | Arsitektur paling dekat dengan Stage 1 PharmaGNN (GATv2 dua cabang) |
| 3 | He H. dkk., 2022, *Briefings in Bioinformatics* — **3DGT-DDI** | Crossref `10.1093/bib/bbac134` | Graf 3D + SciBERT atas teks posisi obat; F1 84,48% pada DDIExtraction2013 | Wajib konformasi 3D dan korpus teks; tugasnya ekstraksi relasi dari literatur, bukan prediksi pasangan baru | PharmaGNN hanya 2D tanpa fitur ikatan → gap informasi geometri belum disentuh |
| 4 | Zhang X. dkk., 2022, *Briefings in Bioinformatics* — **Molormer** | Crossref `10.1093/bib/bbac296` | *Lightweight attention* dengan *encoding* struktur spasial 2D, ringan secara komputasi | Klaim utamanya ringan secara komputasi; hasil pada obat yang belum pernah dilihat **tidak dilaporkan pada abstrak** | Pembanding untuk klaim efisiensi PharmaGNN (118.021 parameter, 815,4 KiB ONNX) |
| 5 | Li Z. dkk., 2023, *Briefings in Bioinformatics* — **DSN-DDI** | Crossref `10.1093/bib/bbac597` | Representasi dua tampilan (*intra-view* dan *inter-view*) secara iteratif | Peningkatan terbesar pada *setting* transduktif (>99% akurasi); pada obat yang belum dilihat kenaikan relatif hanya 7,07% | Menunjukkan jurang warm-vs-cold yang sama yang terlihat di PharmaGNN (0,9640 → 0,7340) |
| 6 | Lv Q. dkk., 2023, *Neural Networks* — **Meta3D-DDI** | Crossref `10.1016/j.neunet.2023.05.039` | GNN 3D invarian rotasi + *few-shot meta-learning* (bilevel) untuk *cold start* berbasis *scaffold* | Butuh konformasi 3D; abstrak menyatakan *setting cold start* yang ada dapat menimbulkan masalah *scaffold* | Paper yang paling dekat menyasar masalah *scaffold-disjoint* PharmaGNN (0,6693 ± 0,0281) |
| 7 | Xiong Z. dkk., 2023, *AAAI* — **MRCGNN** | Crossref `10.1609/aaai.v37i4.25665` | *Multi-relational contrastive learning* untuk event DDI yang jarang | Terbatas pada klasifikasi event yang sudah terdefinisi dalam dataset | PharmaGNN masih biner; klasifikasi tipe event belum diimplementasikan |
| 8 | Lee N. dkk., 2023, *ICML (PMLR)* — **CGIB** | arXiv `2305.01520`, DBLP `conf/icml/LeeHNK0P23` (Crossref tidak memuat DOI) | *Conditional graph information bottleneck*: mencari *core subgraph* yang kondisional pada molekul mitra | Dirumuskan untuk *molecular relational learning* umum, bukan khusus DDI; perbandingan subgraf inti terhadap anotasi farmakologis **tidak dilaporkan pada abstrak** | Alternatif berprinsip untuk *cross-attention* PharmaGNN; menegaskan bahwa validasi penjelasan masih lemah di bidang ini |
| 9 | Zhu F. dkk., 2023, *EMNLP* — **TextDDI** | Crossref `10.18653/v1/2023.emnlp-main.918`, arXiv `2403.08377` | LLM + pemilih teks berbasis RL untuk prediksi *zero-shot* pada obat baru | Wajib deskripsi teks obat; tidak berjalan dari struktur saja | PharmaGNN hanya memakai SMILES → menjelaskan mengapa *cold-start* struktur-saja mentok |
| 10 | Gan Y. dkk., 2023, *Briefings in Bioinformatics* — **DMFDDI** | Crossref `10.1093/bib/bbad397` | Fusi multimodal: graf molekul + jaringan DDI + kemiripan biokimia, dengan *attention-gated* GNN | Memerlukan jaringan DDI yang sudah ada → sinyal topologi tidak tersedia untuk obat baru | Karena ikut memakai topologi jaringan DDI, metode ini terbuka pada *shortcut* derajat obat yang terukur di PharmaGNN (baseline derajat-saja 0,8733 pada random split) |
| 11 | Zhang Y. & Yao Q. dkk., 2023, *Nature Computational Science* — **EmerGNN** | Crossref `10.1038/s43588-023-00558-4` | GNN berbasis aliran (*flow-based*) yang merambat pada jaringan biomedis untuk obat yang baru muncul | Wajib knowledge graph biomedis berskala besar; tidak bisa dipakai bila obat baru belum punya tetangga di KG | PharmaGNN tanpa KG → gap "obat benar-benar baru tanpa relasi apa pun" belum tertutup |
| 12 | Su X. dkk., 2024, *AAAI* — kerangka *dual-channel* dengan *relation-aware heterogeneous graph transformer* | Crossref `10.1609/aaai.v38i1.27777` | *Transformer* atas graf heterogen biomedis digabung representasi graf molekul | Wajib KG heterogen; kualitas prediksi bergantung kelengkapan KG | Sama seperti EmerGNN: ketergantungan KG adalah pembeda utama dari PharmaGNN |
| 13 | Chen Y. dkk., 2024, *BMC Biology* — **DrugDAGT** | Crossref `10.1186/s12915-024-02030-9` | *Dual-attention graph transformer* (atom dan ikatan) + *contrastive learning*; diuji pada *warm* dan *cold start* | Memakai atensi pada atom dan ikatan; abstrak mengklaim interpretasi, namun ukuran kuantitatif penjelasannya **tidak dilaporkan pada abstrak** | PharmaGNN **tidak** memakai fitur ikatan sama sekali (24 fitur atom) → gap fitur eksplisit |
| 14 | Wang Z. dkk., 2024, *IJCAI* — **ZeroDDI** | Crossref `10.24963/ijcai.2024/671` | Prediksi *zero-shot* untuk kelas event DDI yang belum pernah muncul | Sasarannya kelas event baru, bukan pasangan obat baru | Dimensi *zero-shot* yang berbeda; PharmaGNN tidak menangani kelas event |
| 15 | Wang Y. dkk., 2024, *Communications Medicine* — **KnowDDI** | Crossref `10.1038/s43856-024-00486-y` | Subgraf pengetahuan per pasangan obat, dengan bobot koneksi sebagai penjelasan | Wajib KG biomedis besar; penjelasan berupa subgraf KG, bukan substruktur kimia | Penjelasan PharmaGNN berbasis SMARTS; keduanya belum dinilai terhadap label mekanisme yang disepakati |
| 16 | Meng L. dkk., 2025, *Neural Networks* — **DFPDDI** | Crossref `10.1016/j.neunet.2024.106828` | *Contrastive learning* dengan augmentasi sadar-sisi + estimator *mutual information* untuk fitur obat "personalized" dan interaksi pasangan terdiferensiasi | "Personalized" di sini berarti fitur khas per **obat** pada graf *long-tail*, **bukan** konteks pasien | Penting: istilah personalisasi di literatur DDI masih tentang obat, bukan pasien → Stage 2 PharmaGNN menyasar ruang yang hampir kosong |
| 17 | Shen Z. dkk., 2025, *Bioinformatics* — *benchmarking* di bawah perubahan distribusi | Crossref `10.1093/bioinformatics/btaf569` | Benchmark sistematis 10 metode di bawah pergeseran distribusi | Temuan: *split* i.i.d. tidak realistis; sebagian besar metode turun tajam saat distribusi bergeser; metode berbasis teks/LLM relatif lebih tahan | Dukungan eksternal langsung untuk keputusan PharmaGNN memakai *cold-start* sebagai angka utama, bukan random split |
| **R1** | Lin X. dkk., 2023, *Briefings in Bioinformatics* — evaluasi komprehensif *deep* dan *graph learning* | Crossref `10.1093/bib/bbad235` | Evaluasi komparatif metode *deep learning* dan *graph learning* untuk DDI | Artikel review, bukan metode baru | Peta pembanding untuk tabel benchmark Q1 |
| **R2** | Zhao Y. dkk., 2023, *Briefings in Bioinformatics* — basis data, *web server*, dan model komputasi DDI | Crossref `10.1093/bib/bbad445` | Tinjauan basis data, *web server*, dan model komputasi untuk prediksi DDI | Artikel review | Rujukan untuk pemilihan dataset (TDC DrugBank, TwoSides) |
| **R3** | Ahmad M. M. dkk., 2025, *Computers in Biology and Medicine* — **systematic review** | Crossref `10.1016/j.compbiomed.2025.110122` | Tinjauan sistematis representasi molekul, KG, dan skenario *cold-start* | Artikel review | Menyatakan *cold-start* sebagai masalah generalisasi yang masih terbuka — argumen inti PharmaGNN |
| **P1** | Xu C. dkk., 2024, *bioRxiv* — **DDI-GPT** *(preprint, belum peer-review)* | Crossref `10.1101/2024.12.06.627266` | LLM pra-latih + KG, dengan atribusi fitur sebagai penjelasan | *Preprint*; AUROC 0,964 dilaporkan pada benchmark TwoSides dan 0,84 pada *zero-shot* FAERS | Perbandingan hati-hati: validasi eksternal TwoSides PharmaGNN **gagal di tahap *yardstick*** (lihat §4) |
| **P2** | Wang Z.-Y. dkk., 2025, *arXiv* — **HODDI** *(preprint, belum peer-review)* | arXiv `2502.06274` (Semantic Scholar `3d38c9f1…`) | Dataset interaksi orde-tinggi pertama, dibangun dari laporan FAERS | *Preprint*; dataset, bukan model; TWOSIDES dan sejenisnya hanya berpasangan | Target modul Hyper-Cross-Attention PharmaGNN yang **belum diimplementasikan** |

## 4. Sintesis gap lintas-paper dan posisi PharmaGNN

Status PharmaGNN di kolom terakhir memakai angka terverifikasi dari `README.md` dan `AUDIT_REPORT.md`, termasuk yang tidak menguntungkan.

| Gap | Bukti dari literatur 2022–2026 | Status di PharmaGNN (apa adanya) |
|---|---|---|
| **G1. Generalisasi ke obat/kerangka baru masih jauh di bawah *setting* transduktif** | DSN-DDI mencapai >99% akurasi transduktif tapi hanya +7,07% relatif pada obat tak terlihat; benchmark Shen dkk. menunjukkan penurunan tajam di bawah perubahan distribusi; Meta3D-DDI dan review R3 menamainya masalah terbuka | Pada tabel TDC asli (twin-clean), cold-start AUROC **0,7340 ± 0,0187** vs ECFP4+XGBoost **0,7234 ± 0,0027** tidak signifikan (Welch `t=1,255`). **Pembaruan 26–30 Nov 2026 (tabel *structure-keyed* bebas cacat & *degree-matched*, 371.758 pasang):** pintasan derajat anjlok 0,8852 → 0,6709, margin kimia PharmaGNN melebar **3,64×**, dan keunggulan GNN atas ECFP4+XGBoost menjadi **signifikan** pada obat baru (**0,6967 vs 0,6601**, `t=4,881, p=0,0056`) dan scaffold (**0,6260 vs 0,5920**, `t=8,234, p=0,00046`). Head-to-head di split bersih yang sama, PharmaGNN juga mengungguli GMPNN-CS di scaffold (`+0,0255, p=0,0328`) dan tipis di atas SSI-DDI (`+0,0207, p=0,0567`). |
| **G2. Metode terkuat pada obat baru membayar dengan input tambahan** | EmerGNN, TIGER, KnowDDI wajib KG biomedis; TextDDI dan DDI-GPT wajib teks/LLM; 3DGT-DDI dan Meta3D-DDI wajib geometri 3D | PharmaGNN berjalan **dari SMILES saja**, 118.021 parameter, 815,4 KiB ONNX FP32 / **502,7 KiB INT8** (drift AUROC <0,0002), latensi median **0,2184 ms** / p95 **0,3153 ms** per pasang di 1 thread CPU. Komplementaritas 50/50 dengan ECFP4+XGBoost mengangkat AUROC cold-start ke **0,7711** dan scaffold ke **0,7069** (signifikan lewat 1.000-bootstrap CI). |
| **G3. Penjelasan substruktur jarang diuji terhadap label mekanisme eksternal** | SA-DDI, CGIB, DrugDAGT, KnowDDI menyajikan substruktur/subgraf sebagai penjelasan; evaluasi kuantitatif terhadap anotasi farmakologis **tidak dilaporkan pada abstrak** masing-masing | **Audit XAI dua sumbu (terukur penuh):** (1) **Deletion fidelity lulus** di semua split (masking top-3 atom menggeser $|\Delta\hat{p}|$ sebesar 0,1544–0,2168 vs 3 atom acak 0,1136–0,1602, mengungguli acak pada **59,0%–67,7%** molekul); (2) **Enrichment SMARTS CYP450 gagal** — top-5 atom jatuh di bawah peluang acak di semua split (lift `-0,0078` s.d. `-0,0617`). Membuktikan *faithfulness* internal ≠ validitas farmakologis; sekaligus audit EHR membongkar *lab-ordering confounding* yang membalik gradien LOFO (AST `r=-0,4245`, bilirubin `r=-0,5200`). |
| **G4. Kalibrasi probabilitas hampir tidak dibahas** | Dari 22 entri, tidak satu pun yang menjadikan kalibrasi probabilitas (ECE/Brier/*reliability diagram*) sebagai klaim utama pada abstraknya. Dua query Crossref khusus ("calibration of predicted probabilities DDI deep learning" dan "uncertainty quantification DDI prediction neural network", 2026-11-20, `type:journal-article`, ≥2022) berhasil dijalankan dan hanya mengembalikan artikel survei serta metode GNN DDI umum — tidak ada paper yang berfokus pada kalibrasi. Status: **tidak ditemukan dalam cakupan pencarian ini**, bukan terbukti tidak ada. | PharmaGNN mengaudit Brier/ECE secara eksplisit: single-seed cold-start miskalibrasi parah (ECE 0,1410), tetapi 3-seed deep ensemble + blend XGBoost memangkas ECE lebih dari 2× dan menurunkan Brier score, sambil tetap mencatat keterbatasan *base rate* sintetis 50/50. |
| **G5. Personalisasi ke konteks pasien belum menjadi tugas di literatur DDI** | DFPDDI memakai kata "personalized" untuk fitur **obat**, bukan pasien; tidak ada entri lain yang memodelkan usia, fungsi renal, PGx, atau QTc | Stage 2 PharmaGNN mengimplementasikan *Three-Tier Graceful Degradation* (FAERS, CKD-EPI, CPIC, QTc, herbal Indonesia) namun **belum tervalidasi klinis**: keempat *external clinical feasibility gates* (TwoSides, FAERS ×2, MIMIC-IV INR) **gagal di ambang batas label DrugBank itu sendiri** (AUROC ≤ 0,5357), dan audit multimodal MIMIC-IV mengidentifikasi 4 jebakan metodologis (sirkularitas ICD *discharge*, kebocoran *cross-stage cold-pair*, bias *lab-ordering*, dan asimetri tipe 86-kelas). |
| **G6. Interaksi orde-tinggi (>2 obat) masih kekurangan data dan model** | HODDI (preprint) menyatakan dirinya dataset orde-tinggi pertama dan menyebut TWOSIDES hanya berpasangan | Modul Hyper-Cross-Attention **belum diimplementasikan**; fitur *Regimen Screen* (2–5 obat) pada website `api/mock_mobile_client.html` menjalankan skrining matriks berpasangan (*pairwise*). |

**Kontribusi utama PharmaGNN (posisi riset yang jujur dan terukur):** (1) **Audit & rekonstruksi benchmark *structure-keyed* bebas cacat** yang membongkar bias *degree shortcut* dan membuka keunggulan signifikan GNN atas fingerprint di obat/scaffold baru; (2) **Benchmarking *head-to-head* multi-seed** (PharmaGNN vs SSI-DDI vs GMPNN-CS vs ECFP4+XGBoost) + bukti komplementaritas ensemble; (3) **Audit XAI dua sumbu** yang memisahkan *deletion fidelity* dari validitas motif SMARTS CYP450; (4) **Deployment edge INT8 sub-milidetik** (502,7 KiB ONNX) + prototipe web interaktif; dan (5) **4 *external clinical feasibility gates* + audit jebakan multimodal EHR MIMIC-IV** dengan 728 tes regresi otomatis.

## 5. Log pencarian

Perlu dinyatakan apa adanya: daftar kandidat awal (18 judul) **diusulkan dari pengetahuan model**, lalu setiap judul diverifikasi satu per satu ke metadata penerbit; judul yang tidak terkonfirmasi dibuang. Empat entri tambahan justru datang dari pencarian kata kunci, bukan dari ingatan.

| Basis data | Tanggal | Query | Filter | Hasil |
|---|---|---|---|---|
| Crossref (`query.bibliographic`) | 2026-11-20 | judul lengkap setiap kandidat, satu per satu | — | 18 kandidat dicek; 16 judul cocok persis; HODDI gagal (yang muncul artikel *Clinical Therapeutics* tak terkait); CGIB tidak punya DOI penerbit |
| Semantic Scholar (`/paper/search/match`) | 2026-11-20 | judul lengkap untuk kandidat yang gagal/tanpa DOI di Crossref | — | CGIB terkonfirmasi (arXiv 2305.01520 + DBLP); HODDI terkonfirmasi sebagai *preprint* arXiv 2502.06274 |
| Crossref (`query.bibliographic`) | 2026-11-20 | "inductive unseen drugs substructure graph neural network"; "cold-start scaffold split molecular graph"; "personalized patient-specific DDI risk prediction deep learning" | `type:journal-article`, `from-pub-date:2022-01-01` | Menambah 4 entri baru: Meta3D-DDI, GNN-DDI, DFPDDI, review Ahmad dkk. |
| Crossref (`query.bibliographic`) | 2026-11-20 | "calibration of predicted probabilities DDI deep learning"; "uncertainty quantification DDI prediction neural network" | `type:journal-article`, `from-pub-date:2022-01-01` | Berhasil dijalankan; tidak ada paper berfokus kalibrasi → dasar G4 |
| Crossref (`/works/{doi}`) | 2026-11-20 | resolusi DOI final untuk seluruh 22 entri + 2 paper 2021 yang dikecualikan | — | 20 DOI resolve; judul, tahun, venue, penulis pertama diambil dari sini dan dipakai menimpa teks draf |
| Semantic Scholar (`/paper/batch`) | 2026-11-20 | pengambilan abstrak berdasarkan DOI | — | Abstrak KnowDDI, DFPDDI, Meta3D-DDI, GNN-DDI, review Ahmad dkk. |

Kegagalan alat yang perlu dicatat (agar hasil ini bisa direproduksi):

- **Semantic Scholar `/paper/search` (kata kunci)**: dijalankan sebagai *background job* untuk lima query gap (HODDI, kalibrasi, personalisasi pasien, *cold-start*, penjelasan substruktur); keluarannya **kosong dan keluar dengan kode 1** → tidak ada satu pun entri tabel yang berasal dari sapuan ini.
- **arXiv API**: menolak dengan `Rate exceeded` → tidak dipakai; ID arXiv diverifikasi lewat `externalIds` Semantic Scholar.
- **Europe PMC REST**: `ReadTimeout` pada pencarian DOI → diganti Crossref.
- **PubMed esearch**: mengembalikan non-JSON dan `Supplied id parameter is empty` → tidak dipakai.
- **Crossref pada percobaan pertama untuk query kalibrasi dan *cold-start***: `JSONDecodeError` (indikasi *throttling*); dijalankan ulang dengan *retry/backoff* dan berhasil.
- **Abstrak**: DSN-DDI, DMFDDI, DDI-GPT tidak tersedia di Semantic Scholar sehingga diambil dari field `abstract` Crossref.

## 6. Daftar referensi

1. Yang, Z. dkk. (2022). Learning size-adaptive molecular substructures for explainable drug–drug interaction prediction by substructure-aware graph neural network. *Chemical Science*. https://doi.org/10.1039/d2sc02023h
2. Feng, Y.-H. & Zhang, S.-W. (2022). Prediction of drug-drug interaction using an attention-based graph neural network on drug molecular graphs. *Molecules*. https://doi.org/10.3390/molecules27093004
3. He, H. dkk. (2022). 3DGT-DDI: 3D graph and text based neural network for drug–drug interaction prediction. *Briefings in Bioinformatics*. https://doi.org/10.1093/bib/bbac134
4. Zhang, X. dkk. (2022). Molormer: a lightweight self-attention-based method focused on spatial structure of molecular graph for drug–drug interactions prediction. *Briefings in Bioinformatics*. https://doi.org/10.1093/bib/bbac296
5. Li, Z. dkk. (2023). DSN-DDI: an accurate and generalized framework for drug–drug interaction prediction by dual-view representation learning. *Briefings in Bioinformatics*. https://doi.org/10.1093/bib/bbac597
6. Lv, Q. dkk. (2023). 3D graph neural network with few-shot learning for predicting drug–drug interactions in scaffold-based cold start scenario (Meta3D-DDI). *Neural Networks*. https://doi.org/10.1016/j.neunet.2023.05.039
7. Xiong, Z. dkk. (2023). Multi-relational contrastive learning graph neural network for drug–drug interaction event prediction. *AAAI*. https://doi.org/10.1609/aaai.v37i4.25665
8. Lee, N. dkk. (2023). Conditional graph information bottleneck for molecular relational learning. *ICML (PMLR)*. arXiv:2305.01520
9. Zhu, F. dkk. (2023). Learning to describe for predicting zero-shot drug–drug interactions. *EMNLP*. https://doi.org/10.18653/v1/2023.emnlp-main.918
10. Gan, Y. dkk. (2023). DMFDDI: deep multimodal fusion for drug–drug interaction prediction. *Briefings in Bioinformatics*. https://doi.org/10.1093/bib/bbad397
11. Zhang, Y., Yao, Q. dkk. (2023). Emerging drug interaction prediction enabled by a flow-based graph neural network with biomedical network. *Nature Computational Science*. https://doi.org/10.1038/s43588-023-00558-4
12. Su, X. dkk. (2024). Dual-channel learning framework for drug-drug interaction prediction via relation-aware heterogeneous graph transformer. *AAAI*. https://doi.org/10.1609/aaai.v38i1.27777
13. Chen, Y. dkk. (2024). DrugDAGT: a dual-attention graph transformer with contrastive learning improves drug–drug interaction prediction. *BMC Biology*. https://doi.org/10.1186/s12915-024-02030-9
14. Wang, Z. dkk. (2024). ZeroDDI: a zero-shot drug–drug interaction event prediction method with semantic enhanced learning and dual-modal uniform alignment. *IJCAI*. https://doi.org/10.24963/ijcai.2024/671
15. Wang, Y. dkk. (2024). Accurate and interpretable drug–drug interaction prediction enabled by knowledge subgraph learning. *Communications Medicine*. https://doi.org/10.1038/s43856-024-00486-y
16. Meng, L. dkk. (2025). Learning personalized drug features and differentiated drug-pair interaction information for drug–drug interaction prediction (DFPDDI). *Neural Networks*. https://doi.org/10.1016/j.neunet.2024.106828
17. Shen, Z. dkk. (2025). Benchmarking drug–drug interaction prediction methods: a perspective of distribution changes. *Bioinformatics*. https://doi.org/10.1093/bioinformatics/btaf569
18. Lin, X. dkk. (2023). Comprehensive evaluation of deep and graph learning on drug–drug interactions prediction. *Briefings in Bioinformatics* (review). https://doi.org/10.1093/bib/bbad235
19. Zhao, Y. dkk. (2023). Drug–drug interaction prediction: databases, web servers and computational models. *Briefings in Bioinformatics* (review). https://doi.org/10.1093/bib/bbad445
20. Ahmad, M. M. dkk. (2025). A systematic review of molecular structures, knowledge graphs, and cold-start scenario in drug-drug interaction prediction. *Computers in Biology and Medicine* (review). https://doi.org/10.1016/j.compbiomed.2025.110122
21. Xu, C. dkk. (2024). DDI-GPT: explainable prediction of drug–drug interactions using large language models enhanced with knowledge graphs. *bioRxiv* (**preprint**). https://doi.org/10.1101/2024.12.06.627266
22. Wang, Z.-Y. dkk. (2025). HODDI: a dataset of high-order drug–drug interactions for computational pharmacovigilance. *arXiv* (**preprint**). arXiv:2502.06274

### Dikeluarkan karena terbit 2021 (latar belakang saja)

- Nyamabo, A. K. dkk. (2021). Drug–drug interaction prediction with learnable size-adaptive molecular substructures (GMPNN-CS). *Briefings in Bioinformatics*. https://doi.org/10.1093/bib/bbab441
- Lin, S. dkk. (2021). MDF-SA-DDI: predicting drug–drug interaction events based on multi-source drug fusion, multi-source feature fusion and transformer self-attention mechanism. *Briefings in Bioinformatics*. https://doi.org/10.1093/bib/bbab421

## 7. Catatan verifikasi

Metodenya berbeda per kelompok entri, jadi disebut terpisah:

- **16 entri dari daftar kandidat awal**: query Crossref `query.bibliographic` berisi judul lengkap, lalu judul hasil dibandingkan dengan judul kandidat; hanya diterima bila cocok hampir sempurna **dan** tahun terbit penerbit ≥ 2022.
- **4 entri hasil pencarian kata kunci** (Meta3D-DDI, GNN-DDI, DFPDDI, review Ahmad dkk.): DOI diambil langsung dari hasil pencarian Crossref, lalu diresolusi ulang lewat `/works/{doi}` untuk mengambil judul, tahun, venue, dan penulis pertama.
- **CGIB**: tidak ada DOI penerbit di Crossref; diverifikasi lewat Semantic Scholar (`arXiv:2305.01520`) dan DBLP (`conf/icml/LeeHNK0P23`).
- **HODDI**: gagal di Crossref, terkonfirmasi di Semantic Scholar sebagai *preprint* arXiv 2502.06274, karena itu ditandai *preprint* dan tidak dihitung sebagai paper primer.
- **Seluruh 22 entri + 2 paper 2021 yang dikecualikan**: pada langkah terakhir DOI diresolusi sekali lagi, dan judul/tahun/penulis pertama pada dokumen ini ditulis ulang mengikuti metadata penerbit, bukan mengikuti draf awal.

Dua hal yang belum dilakukan dan sebaiknya tidak diklaim: tidak ada PDF yang dibaca penuh (keterbatasan per paper diambil dari abstrak dan klaim penerbit), dan status retraksi tiap paper tidak diperiksa.
