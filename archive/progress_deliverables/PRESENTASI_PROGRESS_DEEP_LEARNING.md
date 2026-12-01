# Panduan Presentasi Progres Riset IF542 Deep Learning
## Proyek: PharmaGNN — Substructure Cross-Attention GNN untuk Drug-Drug Interaction
**Mahasiswa (4 anggota):** Amanda Aliyah (00000135964), Aisha Reissani Sopyan (00000136172), Kenny Valent Winalda Sembiring (00000136177), Vaurolla Az Zahra (00000139045)  
**Dosen Pembimbing / Koordinator:** Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.  
**Mata Kuliah:** IF542 Deep Learning (3 SKS) — Universitas Multimedia Nusantara (UMN)  
**Tanggal Presentasi:** September 2026  

---

## Ringkasan Eksekutif (Bahan Pembuka 60 Detik)
> "Selamat pagi/siang Pak David. Hari ini kami mempresentasikan progres implementasi dan evaluasi empiris model **PharmaGNN**. Kami menangani dua masalah yang dihadapi model-model DDI di jurnal Q1: **pertama**, menguji ilusi generalisasi akibat *scaffold leakage* dan shortcut identitas obat dengan tiga split (Random, Bemis-Murcko Scaffold, dan Inductive Cold-Start); dan **kedua**, menjembatani jurang *in-vitro* ke *in-vivo* melalui prototipe personalisasi dua tahap (*Two-Stage Hierarchical Architecture*) berbasis FDA FAERS (6 pasangan obat), klirens ginjal CKD-EPI, farmakogenomik CPIC, risiko aritmia CredibleMeds, serta interaksi herbal/jamu lokal. Delta klinis bersifat heuristik atau dari FAERS dan belum divalidasi."

---

## Struktur Presentasi Slide-by-Slide & Talking Points

### Slide 1: Masalah Fundamental pada Literatur DDI Top-Tier (Q1)
* **Poin Kunci:**
  1. *The Generalization Mirage (Scaffold Leakage):* Model Q1 seperti SSI-DDI, GMPNN-CS, dan SA-DDI melaporkan AUROC sekitar 0.98 pada split transduktif (DrugBank multi-kelas). Pada data kami, AUROC random 0.9493 dibandingkan dengan 0.7340 ± 0.0187 (cold-start, 5 seed) dan 0.6693 ± 0.0281 (scaffold, 5 seed); AUROC random sebagian besar berasal dari shortcut identitas obat, karena baseline hanya-derajat obat tanpa satu pun fitur atom sudah mencapai 0.8733. Dugaan kami, random split juga membocorkan kerangka analog cincin kimia (*Bemis-Murcko scaffold*); penyebab pastinya belum dibuktikan.
  2. *Translational Disconnect:* Model literatur yang kami telaah beroperasi sebagai model in-silico statis ($S_{\text{mol}} \in [0, 1]$) yang buta terhadap fisiologi pasien (fungsi organ, genetik, komorbiditas).
* **Naskah Bicara ke Dosen:**
  > "Dari telaah literatur Q1, kami menduga bahwa klaim akurasi tinggi pada split transduktif sebagian ditopang oleh kebocoran kerangka analog kimia dan identitas obat. Selain itu, model-model tersebut hanya memprediksi interaksi molekul di tabung reaksi virtual, tanpa bisa menjawab apakah interaksi tersebut fatal bagi pasien geriatri dengan gagal ginjal atau pasien pembawa alel genetik tertentu."

---

### Slide 2: Arsitektur Teknis PharmaGNN (Dua Tahap / Two-Stage)
* **Poin Kunci:**
  1. **Stage 1 (Pure Chemical GNN):**
     * Graf 2D: 24 fitur per atom (simbol unsur, hibridisasi, derajat, formal charge, aromatisitas, jumlah H) via RDKit; tidak ada fitur ikatan.
     * Dual-Branch GATv2 Backbone (parameter-shared, 3 layer, dimensi hidden 64).
     * *Soft Substructure Pooling ($K=4$):* Mengelompokkan atom menjadi 4 token farmakofor fungsional.
     * *Bi-Directional Cross-Attention:* Memodelkan interaksi gugus aktif obat A dan obat B.
     * *Symmetric Commutative Fusion Head:* Menjamin kesetaraan fisis analitik:
       $$\mathbf{z}_{\text{pair}} = \left[ \mathbf{u}_A * \mathbf{u}_B \;\parallel\; |\mathbf{u}_A - \mathbf{u}_B| \right] \implies f(A, B) \equiv f(B, A)$$
  2. **Stage 2 (Three-Tier Graceful Degradation Clinical Layer):**
     * Formula pergeseran logit: $\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}\right)$ (5 suku; penalti berlaku independen dari pasangan obat, dan belum divalidasi hasil klinis).
* **Naskah Bicara ke Dosen:**
  > "Kami merancang PharmaGNN dengan pemisahan tegas dua tahap. Stage 1 mengekstrak interaksi gugus aktif menggunakan GATv2 dan cross-attention, di mana simetri fisika interaksi dijamin secara analitik melalui perkalian elemen-demi-elemen Hadamard dan selisih absolut. Stage 2 mengimplementasikan graceful degradation tiga tingkat: jika data pasien kosong, model kembali ke probabilitas kimiawi murni tanpa memicu error sistem."

---

### Slide 3: Hasil Evaluasi Empiris & Konteks Angka Model Lain
* **Poin Kunci:**
  1. **Hasil Evaluasi Riil PharmaGNN (TDC DrugBank, 382.804 pasangan; 382.545 baris terpakai):**
     * *Inductive Cold-Start Split* (angka utama): AUROC **0.7340 ± 0.0187**, AUPRC 0.7247 ± 0.0235 atas 5 seed (42-46, `patience 10`), pada split yang sudah dibersihkan dari kebocoran *structural twin*. Obat di test set belum pernah dilihat model.
     * *Bemis-Murcko Scaffold Disjoint Split:* AUROC **0.6693 ± 0.0281**, AUPRC 0.6027 ± 0.0295 (3 seed). Rezim tersulit: kerangka cincin uji tidak pernah muncul saat latih.
     * *Transductive Random Split:* AUROC 0.9493 — ⚠️ **bukan ukuran generalisasi.** Baseline hanya-derajat obat, tanpa satu pun fitur atom, mencapai **0.8733** pada split yang sama, jadi mayoritas angka itu adalah shortcut identitas obat, bukan kimia.
     * *Variansi seed:* pada 5 seed simpangan cold-start 0.0187 memberi CI 95% ±0.0232 — **lebih sempit** daripada selisih ke GMPNN-CS (0.0408) dan SA-DDI (0.0574), jadi arahnya jelas: PharmaGNN di bawah keduanya. Perbandingan tetap ditahan karena protokolnya berbeda, bukan karena daya statistik.
  2. **Konteks Angka Model Lain (protokol berbeda, tidak sebanding langsung):**
     * Angka dikutip dari makalah masing-masing pada DrugBank multi-kelas: SSI-DDI 0.9838 (transduktif) dan 0.7238 (obat baru S1); GMPNN-CS 0.9846 dan 0.7496 (S1); SA-DDI 0.9880 (warm) dan 0.7914 (new-new).
     * PharmaGNN memakai klasifikasi biner TDC dengan negatif acak 1:1. Kami tidak mengklaim setara SOTA, dan sejak audit 2026-11-16 **perbandingan angka cold-start terhadap GMPNN-CS/SA-DDI ditahan sepenuhnya**: CI 95% kami (±0.0909) lebih lebar daripada selisih ke kedua angka itu, sehingga perbandingan apa pun tidak dapat dipertanggungjawabkan sampai ≥5 seed tersedia.
* **Naskah Bicara ke Dosen:**
  > "Angka yang kami ajukan adalah cold-start: AUROC 0.7340 dengan simpangan 0.0187 atas lima seed, yaitu performa pada obat yang belum pernah dilihat model. Pada scaffold disjoint kami mendapat 0.6693. Kami juga punya angka 0.9493 pada random split, tetapi angka itu sengaja kami letakkan terakhir dan tidak kami jadikan klaim: baseline yang hanya memakai derajat obat, tanpa satu pun fitur atom, sudah mencapai 0.8733 pada split yang sama, jadi sebagian besar angka itu bukan kimia. Angka model lain memakai protokol berbeda, dan simpangan seed kami lebih lebar daripada selisih ke mereka, sehingga kami tidak membandingkannya."

---

### Slide 4: Profil Deployment Edge Mobile Native
* **Poin Kunci:**
  * Jumlah Parameter: **118.021 parameter** (sebagai konteks, EmerGNN melaporkan 137.164 parameter dan Decagon 1,77 juta).
  * Format Binary: **ONNX Opset 18 FP32** dengan ukuran hanya **815.4 KiB** (<1 MB). Ekspor INT8 pada run lama gagal; audit 2026-11-16 menunjukkan penyebabnya ambang ukuran internal (60 KB) yang mustahil dipenuhi, bukan kuantisasi. Setelah diperbaiki, INT8 berhasil pada ketiga split (502,7 KB).
  * Latensi Inferensi: **0.21 ms per pasangan obat** (ONNX Runtime FP32, CPU single-thread, Apple Silicon arm64; 0.2053 / 0.2092 / 0.2061 ms, ~4.871 pasangan per detik). API end-to-end (PyTorch) sekitar 6-8 ms.
  * Presisi Numerik: Selisih PyTorch vs ONNX Runtime hanya **$5.81 \times 10^{-7}$**.
  * Beban Memori: Tanpa memerlukan in-memory biomedical graph dan tanpa komputasi konformer 3D.
* **Naskah Bicara ke Dosen:**
  > "Untuk implementasi klinis nyata, model harus dapat berjalan lokal di perangkat mobile dokter atau instalasi farmasi rumah sakit tanpa jaringan internet. Dengan hanya 118 ribu parameter dan ukuran biner 815 KB, latensi inferensi ONNX di CPU satu thread pada Mac Apple Silicon adalah 0.21 milidetik per pasangan obat. Belum kami uji di perangkat mobile. Ekspor INT8 sempat dilaporkan gagal, tetapi audit menemukan penyebabnya ambang ukuran internal yang keliru; setelah diperbaiki INT8 berhasil di ketiga split."

---

### Slide 5: Explainability (XAI) Berbasis Motif SMARTS
* **Poin Kunci:**
  * Panel acuan: **10 pola SMARTS CYP450** (`src/explain.py`) dan katalog **Brenk** RDKit (dilaporkan, tidak diskor). Audit 2026-11-16 mengukur panel ini dan **tidak** lagi menyebutnya *ground truth*: skor berbasis motif saja hanya mencapai AUROC 0,574 (random), `CYP2D6_basic_amine_5_7A` cocok pada 46,5% dari 1.706 obat, dan `CYP1A2_flavone` tidak pernah cocok (`data/cyp_motif_prevalence.py`).
  * **Fidelitas penghapusan atom: LULUS.** Menopengi 3 atom ber-saliensi tertinggi menggeser probabilitas 0,2114 vs 0,1344 untuk 3 atom acak (random split); 0,2168 vs 0,1602 (cold-start); 0,1544 vs 0,1136 (scaffold) — atribusi setia pada apa yang dipakai model (`data/attribution_deletion_fidelity.py`).
  * **Hit rate terhadap motif CYP: GAGAL.** Bagian atom top-5 yang jatuh di dalam motif berada di atau di bawah laju peluang molekulnya sendiri: 0,3778 vs 0,3856 (random), 0,3529 vs 0,4147 (cold-start), 0,3815 vs 0,4406 (scaffold) (`data/attribution_alert_hit_rate.py`). Panel ini juga hanya memuat motif *inhibitor*, sehingga substrat seperti Simvastatin tidak cocok motif apa pun meski ia obat korban.
  * Motif terdeteksi pada panel Warfarin+Aspirin: CYP2C9_coumarin (Warfarin); CYP2C9_benzoic_acid dan CYP2C9_carboxylate (Aspirin). Dua contoh ini ternyata tidak representatif terhadap pengukuran di atas.
  * Drift atribusi FP32 vs emulasi bobot INT8 (PyTorch): Spearman rata-rata 0.975 (random). Angka ini berasal dari emulasi bobot INT8 di PyTorch, bukan dari biner INT8 ONNX. Biner INT8 kini berhasil diekspor (drift AUROC <0,0002 pada ketiga split).
* **Naskah Bicara ke Dosen:**
  > "Kami memakai 10 pola SMARTS CYP450 sebagai panel acuan, dan kedua metrik yang sebelumnya belum kami ukur sekarang sudah terukur. Hasilnya terbelah. Uji fidelitas penghapusan atom lulus: menopengi tiga atom ber-saliensi tertinggi menggeser prediksi sekitar satu setengah kali lebih besar daripada menopengi tiga atom acak, konsisten di ketiga split, jadi atribusi kami memang setia pada apa yang dipakai model. Tetapi hit rate terhadap motif CYP tidak lebih baik daripada peluang, bahkan lebih buruk pada cold-start. Jadi kami melaporkannya sebagai hasil negatif: atribusi setia pada model, tetapi kami tidak mengklaim ia tervalidasi secara biokimia. Sebagian sebabnya ada pada panelnya sendiri — panel kami hanya memuat motif inhibitor, sementara banyak interaksi melibatkan obat substrat."

---

### Slide 6: Perluasan Lapisan Personalisasi Pasien (Stage 2)
* **Poin Kunci:**
  1. *Bukti Demografis FDA FAERS:* 29.096 laporan FAERS dengan usia diketahui untuk 6 pasangan obat; 4.238 fatal (3.133 dari 19.228 usia $\ge$ 65; 1.105 dari 9.868 usia 0-64). ROR = 1.5433, $\Delta_{\text{age\_65}} = +0.4339$ (belum divalidasi).
  2. *Fungsi Ginjal Kuantitatif:* Formula CKD-EPI 2021 berbasis kreatinin serum ($\Delta_{\text{renal}} \le 0.25$).
  3. *Farmakogenomik CPIC:* Varian CYP450 (120+ alel), transporter statin *SLCO1B1* (alel *5 myopathy), dan varian etnis Asia Tenggara *HLA-B\*15:02* (Carbamazepine SJS alert).
  4. *Kardiotoksisitas (CredibleMeds QTDrugs):* Deteksi risiko perpanjangan interval QTc dan aritmia Torsades de Pointes ($\Delta_{\text{cardiac}} = +0.35$ jika EKG baseline $\ge 470$ ms).
  5. *Interaksi Jamu & Herbal (KNApSAcK & Supp.AI):* Interaksi obat resep dengan jamu lokal Indonesia (Kunyit, Sambiloto, Jahe) dan suplemen (Grapefruit) terhadap modulasi CYP3A4/P-gp ($\Delta_{\text{herbal}} \le 0.40$).
  6. *Verifikasi Codebase:* Seluruh **728/515 unit tests** lolos (`pytest tests/`). Delta lain (renal, pgx, cardiac, herbal) diatur manual berdasarkan pedoman dan penalti berlaku independen dari pasangan obat.
* **Naskah Bicara ke Dosen:**
  > "Pada Stage 2, kami telah memperluas knob risiko pasien berbasis data riil: delta usia geriatri diturunkan dari odds ratio 29 ribu laporan FDA FAERS (6 pasangan obat), klirens ginjal kuantitatif CKD-EPI, farmakogenomik CPIC termasuk alel etnis Asia HLA-B*15:02, kardiotoksisitas QTc CredibleMeds, serta interaksi jamu lokal Indonesia seperti kunyit dan sambiloto. Delta bersifat heuristik atau dari FAERS dan belum divalidasi hasil klinis. Seluruh modul diuji dengan 728 unit test otomatis yang lulus."

---

### Slide 7: Rencana Kerja Berikutnya (*Next Steps & Milestone*)
* **Poin Kunci yang Perlu Dilakukan Kedepannya:**
  1. **Validasi Longitudinal Rekam Medis Rumah Sakit (MIMIC-IV v3.1):**
     * Mengambil sertifikasi etik CITI Program (*Data or Specimens Only Research*) untuk membuka akses data 70.000 pasien ICU PhysioNet.
     * Memvalidasi kurva survival temporal dan fluktuasi lab serial saat pasien mengonsumsi kombinasi obat berisiko tinggi.
  2. **Penyempurnaan Naskah Publikasi Ilmiah:**
     * Melengkapi naskah draf paper [`paper/draft_manuscript.md`](file:///Users/kennyvws/projects/molecular-gnn-ddi/paper/draft_manuscript.md) dengan visualisasi embedding t-SNE gugus farmakofor untuk target submisi jurnal bereputasi / konferensi internasional.
  3. **Pengujian Integrasi Antarmuka Klinis (IF570 Mobile / Web):**
     * Melakukan uji coba microservice REST API ONNX runtime di [`api/app.py`](file:///Users/kennyvws/projects/molecular-gnn-ddi/api/app.py) dengan skenario resep 3 hingga 5 obat. Demo web saat ini memeriksa pasangan obat secara pairwise, bukan HODDI (Higher-Order DDI); HODDI masih rencana.
* **Naskah Bicara ke Dosen:**
  > "Untuk langkah selanjutnya, ada tiga prioritas utama: pertama, menyelesaikan pelatihan dan ujian CITI Program agar dapat membuka rekam medis ICU MIMIC-IV untuk validasi kurva lab serial pasien riil; kedua, menyelesaikan naskah publikasi ilmiah yang drafnya sudah kami susun; dan ketiga, menguji integrasi REST API ONNX ke antarmuka aplikasi mobile dokter; multi-obat di demo web masih berupa pemeriksaan berpasangan, bukan HODDI."

---

## Antisipasi Pertanyaan Dosen & Jawaban Tegas Berbasis Bukti

1. **Tanya:** *"Kenapa AUROC scaffold disjoint 0.6693 ± 0.0281 padahal random split 0.9493?"*
   * **Jawab:** "Skor random 0.9493 terinflasi shortcut identitas obat: baseline hanya-derajat obat tanpa satu pun fitur atom sudah mencapai 0.8733. Angka yang sah adalah cold-start **0.7340 ± 0.0187** dan scaffold **0.6693 ± 0.0281** (3 seed). Model lain memakai protokol berbeda, jadi kami tidak mengklaim setara. Angka berlaku atas 5 seed (42-46) dengan `patience 10`: cold-start **0.7340 ± 0.0187** (0.7614 / 0.6986 / 0.7625) dan scaffold **0.6693 ± 0.0281**. Run awal melaporkan 0.7559 ± 0.0065 pada `patience 4`, tetapi simpangan sempit itu artefak *early stopping* yang menghentikan setiap seed sama-sama belum konvergen; simpangan sebenarnya 5,6× lebih lebar, dan CI 95% ±0,0909 melampaui selisih ke angka literatur (`AUDIT_REPORT.md` §8.3)."

2. **Tanya:** *"Apakah penalti Stage 2 pasien itu cuma tebak-tebakan angka?"*
   * **Jawab:** "Sebagian, Pak. Penalti usia $\ge 65$ tahun ($\Delta = +0.4339$) adalah natural log Reporting Odds Ratio ($\text{ROR} = 1.5433$) dari 29.096 laporan FDA FAERS berusia diketahui pada 6 pasangan obat. Klirens ginjal memakai formula CKD-EPI 2021 dan alel dipetakan dari tabel CPIC, tetapi besaran penalti lain heuristik, belum divalidasi hasil klinis, dan berlaku independen dari pasangan obat."

3. **Tanya:** *"Apakah model ini bisa dijalankan tanpa GPU?"*
   * **Jawab:** "Ya untuk CPU, Pak. Model diekspor ke ONNX FP32 dengan ukuran biner 815.4 KB. Pengujian pada CPU single-thread Apple Silicon (arm64) mencatat 0.21 milidetik per pasangan obat dengan deviasi numerik terhadap PyTorch $5.81 \times 10^{-7}$. Belum diuji di smartphone. Ekspor INT8 kini berhasil setelah perbaikan ambang ukuran: 502,7 KB dengan selisih AUROC di bawah 0,0002."
