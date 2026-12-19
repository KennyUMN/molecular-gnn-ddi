# Skrip Ngobrol 1-on-1 Konsultasi ke Pak David

**Durasi:** ~5 menit (gaya konsultasi lanjutan pertemuan minggu lalu, bukan presentasi kaku dari nol).  
**File pendukung yang cukup dibuka di tab:** `presentation/progress_pak_david/index.html` (lompat ke Slide 3–5, 7, 13–14 sesuai alur ngobrol) + `paper/scientific_reports/main.pdf` + `paper/elsevier/main.pdf` + website live (`http://127.0.0.1:8080`).

---

## Validasi Cepat: Apakah "Freeze di Layer 64 Terakhir Sebelum Jadi 1" Benar?

**YA, 100% benar.** Di `src/model.py` (`MolecularGNN_DDI.classifier`), urutan prediction head Stage 1 adalah:
`512 → Linear(128) → LayerNorm → LeakyReLU → Dropout → Linear(64) → LeakyReLU` (`classifier[:6]`, menghasilkan vektor `h_mol` 64-dim) → baru terakhir `Linear(64, 1)` (`classifier[6]`) jadi 1 angka logit.  
Kita membekukan (`requires_grad = False`, mode `eval()`) seluruh GNN sampai output **64-dimensi (`h_mol`)** tersebut, persis sebelum jadi 1.

---

## Babak 1 — Follow-Up Saran Minggu Lalu: Freeze Layer 64 & Stage 2 Baru (~1,5 menit)
*(Sambil buka **Slide 3 → Slide 4 → Slide 5** di browser)*

> "Pagi/siang Pak David. Melanjutkan diskusi minggu lalu, saya mau update beberapa perubahan utama dari masukan Bapak.
>
> Kemarin kan Bapak sempat bilang kalau personalisasi pasien di Stage 2 kita yang lama itu belum valid, karena masih pakai penalti manual — misalnya kalau pasien punya gangguan ginjal atau hati langsung kita kasih tambahan angka penalti statis, padahal angkanya bukan hasil belajar dari data dan berlaku sama rata untuk semua obat.
>
> Jadi sesuai arahan Bapak, kemarin kita ubah arsitekturnya jadi **Hybrid Multimodal**. Di Stage 1 GNN-nya, seluruh bobot jaringan kita **freeze** tepat di lapisan bottleneck **64 dimensi terakhir** sebelum keluar jadi 1 angka prediksi (`classifier[:6]`). Kenapa kita freeze di situ? Supaya pengetahuan kimia dari 382 ribu pasangan DrugBank tidak rusak atau lupa saat kena data rumah sakit yang pasangan obatnya lebih sedikit, sekaligus menjaga supaya kalau user cuma input dua obat tanpa data pasien, output unimodal-nya tetap 100% murni seperti Stage 1.
>
> Nah, bedanya sekarang begitu **data pasien dimasukkan**, target prediksinya juga **berubah mengikuti kejadian nyata di MIMIC-IV**, Pak:
> - Kalau **tanpa data pasien (Unimodal)**, model keluar lewat jalur asli (`64 → 1`) untuk memprediksi *apakah obat A dan B berinteraksi secara kimiawi* menurut TDC DrugBank.
> - Begitu **data pasien dimasukkan (Multimodal)**, vektor 64 dimensi yang di-freeze itu masuk ke **Multimodal Fusion Head** baru yang dilatih langsung pada **406 ribu admisi pasien MIMIC-IV v3.1** yang terbukti minum pasangan obat berinteraksi secara bersamaan — dan target labelnya adalah **apakah pasien itu benar-benar mengalami kejadian efek samping obat (ADE) klinis yang tercatat dokter (kode ICD ADE)** selama rawat inap (47 ribu kasus ADE, prevalensi ~11,6%, split ketat *patient-disjoint*). Jadi yang diprediksi bukan lagi skor kimia ditambah penalti tebakan, melainkan **risiko kejadian ADE nyata di rumah sakit** untuk kombinasi obat dan kondisi pasien tersebut.
>
> Input pasiennya ada 10 fitur klinis — usia, jenis kelamin, eGFR, ALT, AST, bilirubin, kalium, INR, gangguan hati, dan kehamilan — plus 10 *observation mask* (penanda 0/1 apakah lab itu tersedia) dan *feature dropout* saat training, jadi tetap jalan walau data lab di klinik cuma diisi sebagian misalnya usia dan eGFR saja.
>
> Untuk penggabungannya kita pakai **FiLM gating** (*Feature-wise Linear Modulation*, hanya 12.609 parameter baru). Bedanya dengan penalti manual dulu: sekarang kondisi pasien menghasilkan pengali ($\gamma$) dan geseran ($\beta$) yang mengatur 64 kanal fitur molekul secara spesifik — bukan lagi menaikkan skor semua obat secara rata.
>
> Hasil ablation di 161 ribu sampel uji MIMIC-IV (*patient-disjoint*, 3 seed): kalau pakai molekul saja AUROC-nya **0,6252**, kalau pakai data pasien saja **0,6640**, dan saat digabung dengan Frozen GNN + FiLM naik ke **0,6903** rata-rata (terbaik **0,6909**) dengan kalibrasi yang sangat rapat, **ECE 0,0022**."

---

## Babak 2 — Temuan Audit Jujur & Update Singkat Papan Tulis 1 (~1,5 menit)
*(Sambil geser cepat ke **Slide 7, 9, 10, 11** jika Pak David mau lihat figur/tabelnya)*

> "Satu hal penting yang juga kami temukan saat mengaudit pipeline multimodal MIMIC-IV ini lebih dalam, Pak: ternyata di data EHR rumah sakit ada beberapa jebakan observasional yang kalau tidak kita audit bisa jadi bahan penolakan reviewer.
>
> Contohnya, pasien yang diperiksa lengkap 6 panel lab punya tingkat ADE lebih dari 3 kali lipat dibanding pasien tanpa lab — akibatnya di XAI LOFO sempat bikin arah gradien AST dan bilirubin terbalik. Itu sudah langsung kami perbaiki di kode dengan memisahkan efek **nilai lab-nya (`value_only`)** dari efek **apakah lab-nya diorder dokter (`mask_only`)**. Lalu 79 dari 86 tipe mekanisme DrugBank ternyata berarah (*Drug 1* memengaruhi *Drug 2*), jadi kami tambahkan opsi head asimetris untuk multi-kelas.
>
> Selain itu, semua poin dari **Papan Tulis 1** minggu lalu juga sudah kami lengkapi di repositori dan manuskrip:
> - **Dataset audit & head-to-head:** setelah kami bersihkan 580 konflik label dan 26 grup kembar struktural di TDC DrugBank lalu pakai *degree-matched negatives*, keunggulan PharmaGNN atas ECFP4+XGBoost yang tadinya tidak signifikan sekarang jadi **signifikan** di cold-start (`0,6967 vs 0,6601, p=0,0056`) dan scaffold (`0,6359 vs 0,5920, p=0,0001`), serta pada set uji scaffold identik 8.873 baris PharmaGNN unggul atas re-implementasi GMPNN-CS (`p=0,0128`) dan SSI-DDI (`p=0,0192`). Angka lama scaffold digantikan karena PharmaGNN dulu dilatih di Kaggle (8.871 baris uji) sedangkan semua baseline di lokal; setelah dilatih ulang lokal 5 seed, setiap margin justru melebar.
> - **Tabel Research Gap** sudah masuk sebagai `Table 1` di manuskrip, memposisikan 5 kontribusi utama kita melawan 15 studi 2018–2025.
> - **XAI** sudah terukur dua level: *deletion fidelity* atom lulus (59–68% di atas acak) tapi enrichment SMARTS CYP450 di bawah peluang, ditambah Permutation Importance & LOFO di multimodal pasien.
> - **Website demo** juga sudah jalan lokal — mendukung skrining pasangan obat, XAI atom + pasien multimodal, serta *Regimen Screen* 2 sampai 5 obat."

---

## Babak 3 — Diskusi Pemilihan Target Jurnal (~1,5 menit)
*(Sambil buka **Slide 13** + tunjukkan `paper/elsevier/main.pdf` & `paper/scientific_reports/main.pdf`)*

> "Berikutnya saya mau minta arahan Bapak soal **pemilihan target jurnal** untuk submit manuskrip ini, Pak. Sekarang kita sudah kompilasi 3 draf LaTeX lengkap tanpa error sitasi:
>
> 1. **Rekomendasi utama kami (paling realistis & $0 APC):** ***Computational Biology and Chemistry*** (Elsevier — Scopus Q2, SCIE, IF sekitar 3,0–3,4). Alasan utamanya ada tiga:
>    - Pertama, **gratis $0 APC** lewat jalur *hybrid subscription* Elsevier dan *rolling submission* jadi tidak perlu tunggu CFP.
>    - Kedua, scope jurnalnya sangat cocok dengan kontribusi paper kita yang fokus pada audit cheminformatics, perbandingan GNN vs fingerprint, verifikasi XAI, edge ONNX, dan pelaporan jujur kegagalan transfer klinis (*negative clinical gates*).
>    - Ketiga, draf template `elsarticle`-nya sudah jadi (15 halaman), dan kalau nanti kita mau *stretch* ke jurnal Q1 Elsevier seperti ***Computers in Biology and Medicine*** (Q1, $0 hybrid juga), tinggal ganti satu baris template yang sama setelah 4 poin audit EHR dibereskan penuh.
>
> 2. **Opsi stretch Q1 lain ($0 APC):** ***Journal of Chemical Information and Modeling (JCIM)*** dari ACS (Scopus Q1, $0 hybrid). Ini makin masuk akal sekarang karena kita sudah menjalankan benchmark *head-to-head* SSI-DDI dan GMPNN-CS di split bersih yang sama — hal yang biasanya diminta reviewer JCIM.
>
> 3. **Opsi Q1 Open Access:** ***Scientific Reports*** (Nature Portfolio, Scopus Q1) — draf 14 halaman terlengkap kita saat ini sudah dalam format *Scientific Reports*, hanya saja ada biaya APC Open Access kecuali ada skema pendanaan/waiver dari kampus.
>
> Menurut Bapak, untuk tahap pertama ini lebih baik kita kunci ke ***Computational Biology and Chemistry*** (Elsevier Q2, $0), langsung coba *stretch* ke ***JCIM*** (ACS Q1, $0), atau ke ***Scientific Reports***?"

---

## Babak 4 — Konfirmasi Acknowledgement, Referensi UMN & Demo Cepat (~30 detik)
*(Sambil buka **Slide 14**)*

> "Terakhir untuk kelengkapan Papan Tulis 1, Pak:
> - Di **Acknowledgement** ketiga manuskrip sudah kami cantumkan eksplisit: (1) transparansi penggunaan **ChatGPT / LLM** sesuai standar Nature & Elsevier — terbatas untuk *English language polishing*, pemformatan LaTeX, dan bantuan *refactoring*/unit test, sementara semua eksperimen dan statistik dijalankan serta diverifikasi tim; dan (2) ucapan terima kasih ke **Universitas Multimedia Nusantara (UMN)** serta PhysioNet.
> - Di **References** sudah kami hubungkan dan sitasi langsung di teks **2 publikasi 2026 dosen UMN** yang terverifikasi DOI Crossref: bab buku Springer Bapak (*Protein and Peptide Design with Generative AI*, 2026) di Introduction, dan paper JMIR Bapak bersama Bu Marlinda & Pak Moeljono (*Race-Based Prostate Cancer Stage Classification With MLP*, 2026) di Discussion. Kalau Bapak ada preferensi paper UMN lain yang lebih cocok untuk disitasi, nanti langsung saya ganti di `references.bib`.
>
> Kalau Bapak ada waktu 1–2 menit, saya bisa tunjukkan demo website-nya langsung sekarang."
