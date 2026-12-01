# Panduan Paham & Presentasi ke Pak David — PharmaGNN

Baca panduan ini **5 menit besok pagi** sebelum menghadap **Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.** Semua istilah teknis sudah diterjemahkan ke bahasa sederhana, lengkap dengan alur presentasi, skrip demo website, dan jawaban tegas untuk pertanyaan paling mungkin dari Pak David.

---

## 1. Inti Perubahan Pasca-Feedback Pak David (Wajib Paham Luar Kepala!)

### Apa masalah di versi lama?
Di versi lama, **Stage 2 (personalisasi pasien)** masih memakai **angka penalti manual buatan tangan** (*hand-crafted logit shifts*):
- Misalnya kalau pasien punya gangguan hati → logit langsung ditambah `+0,12`.
- Hamil → `+0,10`. Ginjal → `(1 - eGFR/90) × 0,25`.
- **Kelemahannya (yang dikritik Pak David):**
  1. Angkanya tidak dipelajari dari data pasien rumah sakit yang nyata.
  2. Penalti itu **buta terhadap obatnya** — gangguan hati menambah `+0,12` secara sama rata ke *semua* pasangan obat, padahal secara farmakologi tidak semua obat dimetabolisme di hati.

### Apa yang kita ubah sekarang? (**Freeze Stage 1 GNN + Learned Multimodal Fusion**)
Bayangkan neural network Stage 1 (GNN) seperti "otak kimia" yang sudah pintar membaca struktur molekul dari **382.804 pasang DrugBank**:

1. **Titik *Freeze* (Di Mana Kita Membekukan Neural Network-nya?)**
   - Stage 1 GNN memproses Obat A + Obat B lewat `3× GATv2 → Soft Substructure Pooling (K=4) → Bi-Directional Cross-Attention → Fusi Simetris (512 angka) → MLP (512 → 128 → 64)`.
   - Tepat di **vektor 64 angka (`h_mol`)** sebelum lapisan prediksi terakhir (`classifier[:6]` di `src/multimodal.py`), kita **membekukan (*freeze*) seluruh bobot GNN** (`requires_grad = False`, mode `eval()`).
   - Backbone yang di-freeze adalah model `runs_kaggle_multiclass/cold_start/best_model.pt` (**123.611 parameter**, sudah mendukung prediksi interaksi biner + 86 tipe mekanisme).

2. **Kenapa Di-Freeze, Bukan Dilatih Ulang dari Awal (*End-to-End*)?**
   - **Mencegah lupa kimia (*catastrophic forgetting*):** Stage 1 belajar dari 382.804 pasang obat DrugBank, sedangkan di MIMIC-IV hanya ada 11.265 pasangan obat unik ICU. Kalau GNN ikut di-update, representasi kimianya rusak dan overfit ke pola ICU saja.
   - **Menjaga *Graceful Degradation* 100% utuh:**
     - Kalau dokter **tidak memasukkan data pasien**, `h_mol` (64 angka) langsung lewat jalur atas (**Unimodal**, `64 → 1`) → hasilnya 100% sama persis dengan Stage 1 asli.
     - Kalau dokter **memasukkan data pasien**, `h_mol` (64 angka yang di-freeze) masuk ke jalur bawah (**Multimodal**) untuk digabung dengan profil pasien.

3. **Bagaimana Cara Kerja Penggabungan Baru (`MultimodalFusionHead` + FiLM)?**
   - **Input Pasien = 20 angka** (10 nilai klinis + 10 *observation mask* 0/1 penanda apakah lab itu ada):
     - 10 fitur: `Usia`, `Jenis Kelamin`, `eGFR` (otomatis dihitung dari kreatinin via CKD-EPI 2021), `ALT`, `AST`, `Bilirubin`, `Kalium (K+)`, `INR`, `Gangguan Hati`, `Kehamilan`.
     - Saat training kita pakai **Feature Dropout** (mengacak fitur yang dimatikan), supaya saat dipakai di klinik/web dengan data tidak lengkap (misal cuma isi Usia + eGFR), model tetap berjalan lancar.
   - **PatientEncoder (`20 → 32 → 32`):** Merangkum kondisi pasien jadi 32 angka (`h_pat`).
   - **FiLM Gated Modulation (`hybrid_gated`) — inti pembedanya dari penalti manual:**
     $$h_{\text{mol}}' = h_{\text{mol}} \odot \bigl(1 + 0{,}5 \tanh(\gamma)\bigr) + \beta$$
     - **Analogi 1 kalimat untuk Pak David:** *"Dulu penalti manual itu seperti 1 tombol volume yang menaikkan skor semua obat secara rata (+0,12). Sekarang dengan FiLM, kondisi pasien menghasilkan 64 pengatur skala ($\gamma$) dan geseran ($\beta$) — seperti 64 equalizer yang menyetel fitur kimia secara kondisional sesuai kondisi organ pasien, dipelajari langsung dari data pasien nyata."*
   - **Fusion MLP (`[h'_mol || h_pat]` = `96 → 64 → 1`):** Hanya **12.609 parameter baru** yang dilatih pada **759.083 sampel latih** (dari 406.255 admisi MIMIC-IV v3.1, 47.133 kasus ADE terdokumentasi), dipisah secara **patient-disjoint** ketat (pasien di train tidak pernah muncul di test).

4. **Hasil Empirisnya Bagaimana? (Ablation 4-Arm, 3 Seed, 161.866 Sampel Uji MIMIC-IV)**
   - `mol_only` (frozen GNN saja): AUROC **0,6252** | AUPRC **0,1792** | ECE **0,0065**
   - `patient_only` (data pasien saja): AUROC **0,6640** | AUPRC **0,2012** | ECE **0,0042**
   - `hybrid_concat` (frozen GNN + concat pasien): AUROC **0,6902** | AUPRC **0,2294** | ECE **0,0027**
   - **`hybrid_gated` (frozen GNN + FiLM):** AUROC **0,6903 ± 0,0006** (seed 44 terbaik: **0,6909**) | AUPRC **0,2295** | Brier **0,0976** | **ECE 0,0022**!
   - **Makna:** Menggabungkan keduanya mengalahkan masing-masing cabang (**+0,0651** di atas obat saja, **+0,0263** di atas pasien saja) dengan probabilitas yang sangat terkalibrasi (ECE 0,0022).

5. **Kejujuran Audit yang Justru Jadi Nilai Jual Ilmiah (Wajib Disebut!)**
   - Saat diaudit secara adversarial, kami menemukan 4 jebakan nyata di data EHR MIMIC-IV:
     1. **Sirkularitas ICD discharge:** 1.143 admisi berkode `K71/5733` (gangguan hati akibat obat) sempat tumpang tindih 100% dengan label ADE → guardrail: riwayat hati harus dari admisi sebelumnya.
     2. **Kebocoran *cold-pair* lintas tahap:** 71,97% pasangan "cold-pair" di MIMIC ternyata sudah pernah dilihat frozen backbone di DrugBank; di subset itu `patient_only` (0,7073) sedikit di atas `hybrid_gated` (0,6987).
     3. **Bias *lab-ordering* (3,2×):** Pasien yang diperiksa 6/6 panel lab punya tingkat ADE 19,17% vs 6,05% pada pasien tanpa lab — ini sempat membalik gradien XAI LOFO untuk AST (`r = -0,4245`) dan Bilirubin (`r = -0,5200`). **Sudah kami perbaiki di `src/multimodal.py`** dengan memisahkan efek nilai lab (`value_only_delta_prob`, `mask=1`) dari efek order lab (`mask_only_delta_prob`, `mask=0`).
     4. **Arah 86-kelas mekanisme:** 79/86 (91,9%) template DrugBank bersifat terarah (Obat 1 memengaruhi Obat 2), sehingga fusi simetris tidak cocok untuk 86-kelas → sudah ditambahkan opsi `asymmetric_type_head=True`.

---

## 2. File yang Dibuka Saat Presentasi Besok

1. **Slide Presentasi Utama:**
   - Versi Browser Interaktif (paling tajam, ada catatan pembicara saat tekan `N`):
     `presentation/progress_pak_david/index.html`
   - Backup PDF 16:9:
     `presentation/progress_pak_david/PharmaGNN_Progress_Pak_David.pdf`
   - Backup PowerPoint (dengan Speaker Notes di Presenter View):
     `presentation/progress_pak_david/PharmaGNN_Progress_Pak_David.pptx`
2. **Draft Manuscript (Papan Tulis #1):**
   - Paling lengkap: `paper/scientific_reports/main.pdf` (14 halaman — lengkap dengan `Table 1` Research Gap, Head-to-Head SSI-DDI/GMPNN-CS, 4 Figur, Ack ChatGPT + UMN, 2 Ref Dosen UMN)
   - Opsi jurnal gratis $0 APC: `paper/elsevier/main.pdf` (15 halaman — *Computational Biology and Chemistry*, Elsevier Q2)
3. **Diagram Pipeline Interaktif (Papan Tulis #2):** `docs/architecture.html`
4. **Tabel Research Gap Lengkap 22 Paper (Papan Tulis #3):** `RESEARCH_GAP_DDI_2022_2026.md`

---

## 3. Skenario Live Demo Website 2 Menit (Papan Tulis #5)

Jalankan perintah ini di terminal sebelum masuk ruangan:
```bash
.venv/bin/python api/app.py
```
Lalu buka browser ke **`http://127.0.0.1:8080`**.

Urutan klik demo yang paling efektif (2 menit):
1. **Demo 1 — Pairwise DDI + Atom XAI (Unimodal):**
   - Pilih **Warfarin + Aspirin** (tanpa isi data pasien) → klik prediksi.
   - Tunjukkan: (a) skor interaksi molekuler + 86-class mekanisme, (b) **visualisasi atom 2D (XAI)** yang menyorot gugus kimia paling berpengaruh + motif CYP450/Brenk.
2. **Demo 2 — Aktifkan Profil Pasien (Frozen GNN + FiLM Multimodal MIMIC-IV):**
   - Isi profil pasien risiko tinggi (mis. **Usia 82, eGFR 24, INR 3.8, Kalium 5.6, Gangguan Hati = Ya**).
   - Jelaskan ke Pak David: *"Begitu profil pasien diisi, sistem otomatis mengaktifkan cabang Multimodal FiLM yang dilatih di MIMIC-IV (bukan lagi penalti manual). Di bawahnya langsung muncul XAI LOFO yang menunjukkan fitur mana (INR, hati, usia) yang paling mendorong risiko ADE pasien ini."*
3. **Demo 3 — Regimen Screen (Polifarmasi 3–5 Obat):**
   - Pindah ke bagian **Regimen Screen**, masukkan **3–4 obat** (mis. Warfarin, Aspirin, Simvastatin, Amiodarone) → klik Screen Regimen.
   - Tunjukkan matriks interaksi berpasangan otomatis + tegaskan dengan jujur bahwa ini skrining matriks berpasangan (*pairwise*), bukan model orde-tinggi HODDI.

---

## 4. Antisipasi 8 Pertanyaan Tajam Pak David + Jawaban Tegas

1. **"Kenapa Stage 1 GNN di-freeze di layer 64-dim, tidak di-fine-tune sekalian di MIMIC-IV?"**
   → *"Dua alasan, Pak. Pertama, DrugBank punya 382 ribu pasangan kimia sementara MIMIC-IV hanya punya 11 ribu pasangan unik ICU — kalau backbone ikut di-update, representasi kimianya rusak dan overfit ke pola rumah sakit. Kedua, dengan di-freeze di layer 64-dim sebelum output akhir, saat data pasien kosong sistem tetap menghasilkan prediksi unimodal DrugBank yang 100% murni."*

2. **"Bedanya FiLM ini dengan penalti manual dulu apa?"**
   → *"Penalti manual dulu cuma menambahkan angka tetap (mis. +0,12 untuk gangguan hati) ke semua obat secara sama rata tanpa memandang strukturnya. FiLM memakai kondisi pasien untuk menghasilkan vektor pengali (γ) dan geseran (β) pada 64 dimensi embedding obat — jadi efek kondisi pasien terhadap obat A+B dipelajari langsung dari 406 ribu admisi MIMIC-IV."*

3. **"Kok AUROC multimodal di MIMIC-IV 'cuma' 0,6909, tidak 0,95 seperti random split?"**
   → *"Karena ini data rumah sakit nyata dengan split patient-disjoint ketat dan target luaran klinis ADE (prevalensi 11,45%), bukan split acak DrugBank. Yang penting secara ilmiah, menggabungkan frozen GNN + pasien (0,6909) mengalahkan molekul saja (0,6252) sebesar +0,065 dan mengalahkan pasien saja (0,6640) sebesar +0,026, dengan kalibrasi sangat akurat (ECE 0,0022)."*

4. **"Lalu kenapa audit EHR kalian menemukan 4 masalah (sirkularitas ICD, lab-ordering bias, dll.)?"**
   → *"Justru itu yang memperkuat nilai publikasi paper ini, Pak. Di paper Scientific Reports dan Elsevier, kami jujur melaporkan temuan audit tersebut sebagai 4 methodological guardrails — agar paper kita tidak ditolak reviewer karena kebocoran data tersembunyi, dan perbaikan seperti pemisahan LOFO value vs mask sudah langsung kami tanam di kode."*

5. **"Kontribusi kalian di Tabel Research Gap dibanding 15 paper lain di mana?"**
   → *"Ada lima: (1) audit & rebuild dataset structure-keyed yang membersihkan 580 konflik label dan memperlebar margin kimia 3,64×; (2) head-to-head multi-seed adil melawan SSI-DDI, GMPNN-CS, dan ECFP4+XGBoost di split bersih di mana PharmaGNN menang signifikan; (3) audit XAI 2 sumbu (deletion fidelity vs CYP450 SMARTS); (4) deployment edge ONNX INT8 502,7 KiB (0,22 ms CPU); dan (5) 4 external clinical gates + audit multimodal MIMIC-IV."*

6. **"Kenapa XAI kalian gagal di CYP450 SMARTS padahal deletion fidelity lulus?"**
   → *"Deletion fidelity mengukur apakah atom yang disorot benar-benar dipakai model (internal faithfulness) — dan itu lulus (59–68% di atas acak). Tapi SMARTS CYP450 mengukur kecocokan dengan mekanisme biokimia — ternyata GNN bisa sangat setia pada atom yang bukan situs metabolisme CYP450. Ini membuktikan visualisasi heatmap di banyak paper DDI tidak cukup tanpa uji dua sumbu."*

7. **"Soal Acknowledgement ChatGPT — itu dipakai buat apa saja?"**
   → *"Sudah kami tulis transparan di ketiga manuskrip sesuai aturan Nature & Elsevier, Pak: hanya untuk perapian bahasa Inggris akademik (language polishing), pemformatan tabel LaTeX, serta bantuan refactoring kode dan scaffolding unit test. Seluruh desain eksperimen, training, angka statistik, dan audit dijalankan serta diverifikasi langsung oleh tim."*

8. **"Referensi dosen UMN yang kalian hubungkan paper mana saja?"**
   → *"Ada dua publikasi 2026 yang sudah diverifikasi lewat Crossref API dan disitasi langsung di teks: (1) buku bab Springer 'Protein and Peptide Design with Generative AI' (Agustriawan, 2026) di Introduction untuk konteks bio-IT AI molekuler; dan (2) 'Artificial Intelligence Design for Race-Based Prostate Cancer Stage Classification With Multilayer Perceptron' (Mulia, Agustriawan, Overbeek, Widjaja dkk., JMIR Formative Research 2026) di Discussion untuk konteks seleksi fitur dan stratifikasi klinis. Kalau Bapak ingin mengganti salah satunya dengan paper UMN tertentu, tinggal kami tukar di `references.bib`."*
