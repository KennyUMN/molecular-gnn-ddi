# Contekan Jelasin 1-on-1 — PharmaGNN

Panduan singkat buat buka di HP atau baca 10 menit sebelum ngobrol sama Pak David.
Buka `index.html` di browser laptop (cukup klik 2×, offline). Kalau mau baca naskah lengkap + Q&A per slide langsung di browser, buka `index.html?script`.

---

## 1. Inti Arsitektur dalam 30 Detik (hafal alur ini saja)

1. **Input**: 2 string teks kimia **SMILES** (Obat A dan Obat B). Nama obat tidak masuk ke model.
2. **Graf (RDKit)**: Teks diubah jadi peta titik (**atom**, tiap atom = **24 angka**) dan garis (**ikatan 2 arah**).
3. **Proyeksi (24 → 64)**: 24 angka kaku diubah jadi 64 angka yang bisa dipelajari.
4. **3× GATv2**: Tiap atom "ngobrol" dengan tetangganya dan memilih siapa yang paling penting. Diulang 3 lapis, jadi tiap atom paham lingkungan sampai **3 ikatan jauhnya**.
5. **Soft Pooling (N → 4)**: Karena jumlah atom tiap obat beda-beda (Warfarin 23, Aspirin 13), diringkas jadi **selalu 4 kelompok × 64 angka**.
   - *Ingat*: Langkah 3–5 memakai **encoder yang sama (Siamese)** untuk Obat A dan Obat B, dan keduanya belum saling kenal.
6. **Cross-Attention**: **Titik pertama 2 obat bertemu.** 4 kelompok Obat A saling cek dengan 4 kelompok Obat B (dua arah, bobot sama).
7. **Fusi Simetris**: Digabung jadi 512 angka lewat **kesamaan (`A × B`)** dan **perbedaan (`|A − B|`)**. Karena keduanya simetris, dibalik `A+B` atau `B+A` hasilnya 100% identik.
8. **MLP → Logit → Sigmoid**: 512 angka diperas jadi 1 angka (**logit**, contoh `+1,635`), lalu **Sigmoid** mengubahnya jadi peluang 0–1 (contoh **`0,837`**).
9. **Tahap 2 (Bukan DL)**: Peluang dari GNN ditambah bobot faktor pasien dari literatur (usia, ginjal, hati, CYP). Belum divalidasi klinis.

---

## 2. Kamus Istilah DL → Bahasa Manusia

| Istilah di slide | Cara jelasin simpel ke dosen |
| --- | --- |
| **SMILES** | Teks 1 baris yang menggambarkan struktur kimia molekul. |
| **Siamese / Shared Encoder** | Obat A dan Obat B lewat "otak" (bobot) yang sama persis, supaya adil dan hemat parameter. |
| **GATv2 (Graph Attention)** | Tiap atom mengumpulkan info dari tetangganya, tapi boleh pilih tetangga mana yang lebih didengarkan (bukan dirata-rata). |
| **4 Head** | 4 "sudut pandang" attention yang jalan bareng, masing-masing 16 dimensi (4 × 16 = 64). |
| **Residual + LayerNorm** | Info tetangga *ditambahkan* ke info asli atom (bukan menimpa), supaya identitas atom awal tidak hilang. |
| **Soft Pooling (K=4)** | Setiap atom ikut ke 4 kelompok dengan persentase tertentu, lalu dirata-rata berbobot → ukuran jadi seragam `[4 × 64]`. |
| **Cross-Attention** | Obat A "melirik" bagian mana di Obat B yang relevan, dan sebaliknya. |
| **Fusi Simetris `[A×B, \|A−B\|]`** | Cara menggabung 2 vektor yang tidak peduli urutan input (`f(A,B) = f(B,A)`). |
| **Logit & Sigmoid** | Logit = skor mentah bebas (`−∞` sampai `+∞`). Sigmoid = fungsi kurva S yang memeras logit jadi rentang `0` sampai `1`. |
| **BCE (Binary Cross-Entropy)** | Fungsi loss saat training. Hukuman rata-ratanya paling kecil saat model mengeluarkan *peluang*, bukan nebak 0/1 mentah. |
| **Cold-Start vs Split Acak** | Split acak: obat sama bisa muncul di latih & uji (rawan hafalan). Cold-start: obat uji 100% belum pernah dilihat. |
| **ECE (Calibration Error)** | Mengukur apakah prediksi "80%" benar-benar terjadi 80% di kenyataan. Makin kecil makin baik. |

---

## 3. Klik Interaktif yang Bikin Kelihatan Paham (Saat Duduk Sebelahan)

- **Slide 2 (`Peta Arsitektur`)**: Klik 2–3 kotak penting (`3× GATv2`, `Cross-Attn`, `Fusi`) lalu klik `"Lihat detail →"` kalau Bapaknya langsung nanya bagian tertentu.
- **Slide 4 (`Graf`)**: Klik 1 atom `O` dan 1 atom `C` di Warfarin biar kelihatan 24 angkanya berubah.
- **Slide 6 (`3× GATv2`)**: Klik tombol **`Lapis 1` → `Lapis 2` → `Lapis 3`** sambil bilang: *"Ini kelihatan area terangnya melebar, Pak — makin banyak lapis, atom makin jauh lihat lingkungannya."*
- **Slide 9 (`Fusi Simetris`)**: Klik tombol **`⇄ Tukar Urutan (A ↔ B)`** buat buktiin langsung hasilnya tetap `0,837`.
- **Slide 10 (`MLP → Sigmoid`)**: Geser slider logit sedikit ke kiri & kanan buat nunjukin cara kerja Sigmoid dan ambang 50%.
- **Slide 11 (`Tahap 2`)**: Klik 1–2 faktor pasien (misal `Usia ≥ 65` + `CYP lambat`) buat nunjukin skornya naik — sambil bilang jelas ini aturan literatur, bukan Deep Learning.

---

## 4. Pertanyaan Paling Mungkin dari Pak David & Jawaban Singkat

1. **"Kenapa labelnya 0 dan 1, tapi output modelnya angka desimal 0,837?"**
   → Karena dilatih pakai Binary Cross-Entropy (BCE), Pak. Kalau ada pasangan serupa yang 70% positif dan 30% negatif, hukuman rata-rata paling kecil justru saat model menjawab 0,7 — bukan 0 atau 1. Keputusan 0/1 baru muncul kalau kita pasang ambang (misal 0,5). *(Kalau Bapak mau lihat bukti rumusnya, buka `teknis.html` slide `t-bce`.)*

2. **"Kenapa angka utama cuma 0,7340, tidak pakai 0,9640?"**
   → Di split acak (0,9640), obat yang sama muncul di data latih dan uji. Baseline bodoh yang cuma menghitung popularitas obat tanpa melihat struktur kimia saja sudah dapat 0,8852. Jadi angka yang jujur untuk obat baru adalah cold-start 0,7340 (rata-rata 5 seed).

3. **"Kok modelnya belum menang signifikan lawan XGBoost (0,7234)?"**
   → Betul Pak, selisihnya +0,0106 belum signifikan secara statistik (Welch t = 1,26 < 2,78). Tapi korelasi kesalahannya cuma 0,58 — jadi waktu GNN dan XGBoost digabung 50:50, AUROC-nya naik ke 0,7711, mengalahkan keduanya. Artinya GNN menangkap informasi struktur yang berbeda dari fingerprint.

4. **"Kenapa validasi eksternal (TwoSides, FAERS, MIMIC) tidak lulus?"**
   → Karena model belajar catatan biner DrugBank dengan pasangan negatif sintetis — dan catatan DrugBank tidak otomatis sama dengan efek samping klinis di data pasien. Pipa validasinya sendiri sudah kami cek pakai kontrol positif flukonazol di MIMIC dan berjalan normal. Jadi langkah perbaikan berikutnya bukan memperbesar arsitektur, tapi memperbaiki kualitas label (mekanisme & keparahan).

5. **"Fitur ikatan (tunggal/ganda) dipakai tidak?"**
   → Jujur tidak, Pak. Di kode ekstraksi fitur ikatan memang dihitung, tapi model yang dilatih memakai `edge_dim=None`, jadi GATv2 hanya memakai topologi sambungan atom (siapa terhubung ke siapa). Stereokimia 3D juga belum masuk.
