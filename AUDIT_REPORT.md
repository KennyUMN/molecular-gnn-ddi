# AUDIT_REPORT — PharmaGNN DDI Pipeline

Tanggal audit: 2026-11-14 (read-only) sampai 2026-11-16 (perbaikan + verifikasi).
Perintah verifikasi: `.venv/bin/python -m pytest -q` → **169 passed**.

Cakupan: `src/dataset.py`, `src/model.py`, `src/utils.py`, `src/export_onnx.py`,
`src/personalization.py`, `src/explain.py`, `train.py`, `kaggle_train.py`,
`baseline_fingerprint.py`, `data/build_tdc_dataset.py`, `api/app.py`, serta
artefak `runs_kaggle/**` dan `models/**`.

Semua angka dalam laporan ini diukur ulang di mesin ini (torch 2.15.0,
onnxruntime 1.32.0, rdkit 2025.09.3, numpy 1.26.4) atau di Kaggle 2×T4
(torch 2.10.0+cu128, rdkit 2025.09.6), bukan disalin dari `summary.json`.

---

## 1. Temuan utama: skor split acak sebagian besar bukan kimia

Negatif pada `data/tdc_drugbank_ddi.csv` diambil **uniform** dari semesta obat,
sementara positif menumpuk pada obat yang paling banyak diteliti. Akibatnya
frekuensi obat saja sudah memprediksi label.

| Split | Baseline derajat saja | Baseline positive-rate train | GNN (FP32, diukur ulang) |
|---|---|---|---|
| random | **0,8733** | 0,8804 | 0,9492 |
| cold_start | **0,5000** | 0,5000 | 0,7590 |
| scaffold | **0,5000** | 0,5000 | 0,6605 |

Baseline derajat tidak memakai satu atom pun. Pada split acak ia mencapai 0,873
dari 0,949 yang dilaporkan model, jadi kontribusi kimia di sana hanya sekitar
0,07 AUROC. Pada cold-start dan scaffold baseline itu tepat 0,5000 karena tidak
ada obat uji yang pernah muncul saat latih — **dua split inilah angka yang layak
dipakai sebagai headline**, bukan 0,9493.

**Perbaikan:** `data/build_tdc_dataset.py` kini punya
`--negative-sampling {degree_matched,uniform}` (default `degree_matched`), yang
menarik endpoint negatif sebanding dengan derajat positif. Diukur pada dataset
nyata (1.706 obat, 191.402 positif, densitas graf 13,2%): AUROC baseline derajat
turun dari **0,8627 → 0,6709**. Sisanya struktural — pada densitas 13% hub sudah
jenuh oleh positif yang diketahui, sehingga pasangan "belum diketahui" pasti
berasal dari wilayah berderajat rendah. Shortcut tidak bisa dihapus total dengan
sampling 1:1; itu alasan tambahan untuk melaporkan cold-start/scaffold.

Tes: `tests/test_negative_sampling.py` (8 kasus).

---

## 2. Kebocoran data pada split cold-start (sudah diperbaiki)

`split_dataset` membagi obat lewat bucket md5 atas **nama** obat. Empat obat uji
ternyata punya struktur kanonik yang identik dengan obat latih (nama berbeda,
SMILES sama), sehingga 160 dari 3.493 pasangan uji sebenarnya sudah terlihat
saat latih.

AUROC pada subset terkontaminasi 0,8208 versus 0,7590 pada sisanya — persis arah
yang diharapkan dari kebocoran.

**Perbaikan:** `_merge_structural_twins()` di `src/dataset.py`, dipanggil hanya
untuk `cold_start`: satu grup struktur kembar mengambil split anggota yang paling
dekat ke train. Dipilih dibanding mengganti kunci bucket menjadi SMILES karena
penggantian kunci mengacak ulang semua bucket dan membatalkan checkpoint yang
sudah tersimpan.

Ukuran split setelah perbaikan: train 261.359 / val 2.534 / test 3.333, overlap
struktur 0 di semua pasangan split.

Tes: `tests/test_split_structure_leak.py`.

### Catatan: pasangan yang dibuang
Split entity-disjoint membuang pasangan yang melintasi grup: 115.317 baris pada
cold_start, 166.649 pada scaffold. Itu konsekuensi wajib dari "obat uji tidak
boleh muncul saat latih", bukan bug — tapi harus disebut di laporan akademik,
karena test set cold-start hanya 3.333 baris (1,1% dari data) dan interval
kepercayaannya lebar.

### 2.1 Panel studi kasus klinis bersifat transduktif (bukan bukti obat baru)

`HOLDOUT_PAIRS_RAW` (`src/dataset.py:121`) menahan dua pasangan klinis —
Warfarin+Aspirin dan Simvastatin+Amiodarone. Yang ditahan hanyalah **baris
pasangan itu**, bukan obatnya: tiap obat tetap muncul saat latih melalui
pasangan lainnya. Jumlah pasangan latih per obat (dihitung dengan pencocokan
SMILES kanonik non-isomerik):

| Obat | random | cold_start | scaffold |
|---|---:|---:|---:|
| Warfarin | 560 | **582** | 0 (93 di val) |
| Aspirin | 494 | **0** | 462 |
| Simvastatin | 463 | **500** | 429 |
| Amiodarone | 774 | **804** | 708 |

Konsekuensinya, pada rezim cold-start **Simvastatin+Amiodarone adalah prediksi
transduktif penuh** (kedua obat terlatih padat) dan Warfarin+Aspirin hanya
separuh-baru. Panel ini sah sebagai demonstrasi antarmuka Stage 1 → Stage 2,
tetapi **tidak boleh dibaca sebagai bukti generalisasi ke obat yang belum
pernah dilihat** — itulah yang diukur oleh angka cold-start, bukan oleh panel.

Agar batasan ini tidak hilang dari artefak, `kaggle_train.py` sekarang mencatat
`train_pairs_drug1`/`train_pairs_drug2` di setiap entri `clinical_panel` dan
menuliskan baris `NOTE: ... is a transductive prediction` ke log bila kedua obat
ada di set latih.

### 2.2 Perbaikan kunci SMILES panel kini terverifikasi

`MASTER_PROJECT_SPECIFICATION.md:159` menyatakan pasangan
Simvastatin+Amiodarone hilang dari panel karena panel memakai kunci SMILES
isomerik sedangkan hold-out memakai non-isomerik, dan bahwa perbaikannya
"belum dijalankan ulang di Kaggle". Pelatihan ulang pada sesi audit ini
menjalankannya: **kedua pasangan kini muncul di ketiga rezim.** Nilai panel
(run ulang, seed 42):

| Rezim | Warfarin+Aspirin $S_{\text{mol}}$ | Simvastatin+Amiodarone $S_{\text{mol}}$ |
|---|---:|---:|
| random | 0,9672 | 0,9940 |
| cold_start | 0,9610 | 0,8650 |
| scaffold | 0,8518 | 0,9223 |

Motif CYP stabil di seluruh run: `CYP2C9_coumarin` (warfarin);
`CYP2C9_benzoic_acid` + `CYP2C9_carboxylate` (aspirin);
`CYP2D6_basic_amine_5_7A` + `CYP3A4_benzofuran` + `CYP3A4_tertiary_amine`
(amiodaron); simvastatin tidak punya motif yang cocok.

### 2.3 Integritas baris dataset: identitas obat bukan molekul

Seluruh audit split sebelumnya bertanya apakah sebuah **obat** atau sebuah
**scaffold** menyeberangi batas split. Tidak ada yang bertanya apakah **kimia
yang sama** menyeberang. Pemeriksaan tingkat baris
(`scratchpad/dataset_integrity.py` dan `scratchpad/struct_pair_leak.py`, hasil
di `runs_kaggle/dataset_integrity.json`,
`runs_kaggle/dataset_integrity_stereo_insensitive.json`,
`runs_kaggle/struct_pair_leak.json`) atas 382.804 baris:

**Bersih:** 0 baris duplikat persis, 0 pasangan id duplikat, 0 pasangan diri
berdasarkan id, 0 label bertentangan pada kunci id, rasio positif tepat 0,5
(negatif disampel 1:1 sesuai konstruksi), 259 baris ber-SMILES tak terbaca yang
memang dibuang di titik sempit `split_dataset`.

**Temuan — kunci id bukan kunci kimia.** Dengan `canonical_smiles` milik proyek
sendiri (tak sensitif stereo, `src/dataset.py:82-95`), 1.706 id DrugBank hanya
memetakan ke **1.678 molekul berbeda**: ada **26 kelompok kembar struktur** yang
mencakup 53 id. Akibatnya:

| Besaran | Kunci id | Kunci struktur (stereo-insensitif) |
|---|---:|---:|
| Pasangan berbeda | 382.804 | 375.598 |
| Pasangan muncul > 1 kali | 0 | 6.814 (13.761 baris) |
| Pasangan berlabel bertentangan | 0 | **580** |
| Pasangan diri (molekul dengan dirinya sendiri) | 0 | **17** (6 di antaranya berlabel 0) |

Jadi 580 pasangan kimia yang identik muncul dengan label yang **berlawanan**,
dan 17 "interaksi" sebenarnya adalah satu molekul dipasangkan dengan dirinya
sendiri lewat dua accession — enam di antaranya diberi label *tidak*
berinteraksi, yang secara kimia tidak bermakna. Ini batas atas ketepatan yang
tidak dapat dilewati model mana pun pada baris-baris tersebut.

**Kebocoran lintas split, diukur:**

| Split | n uji | Baris uji yang pasangan strukturnya ada di train/val | AUROC terkontaminasi | AUROC bersih |
|---|---:|---:|---:|---:|
| random | 38.488 | 1.247 (3,24%) | 0,9111 | 0,9493 |
| cold_start | 3.333 | **0** | — | — |
| scaffold | 10.923 | **0** | — | — |

Kedua split entitas **bebas** dari kebocoran ini: `_merge_structural_twins`
(`src/dataset.py:139,308`) dan kunci scaffold sudah mencegahnya — konfirmasi
independen bahwa perbaikan §2 benar-benar bekerja. Pada split random 1.247
baris uji memang terkontaminasi, tetapi AUROC pada subset itu justru **lebih
rendah** (0,9111 vs 0,9493), jadi kebocoran ini bukan penjelasan angka random
yang tinggi — penjelasannya tetap pintasan derajat obat di §1.

**Tes:** `tests/test_dataset_integrity.py` (9 kasus) memaku 0 duplikat/0
pasangan diri pada kunci id, hitungan baris dan entitas, keseimbangan label,
jumlah kembar struktur (26) dan pasangan diri (17) agar tidak tumbuh tanpa
disadari, serta — invarian yang sebenarnya penting — **0 kebocoran pasangan
struktur** pada cold_start dan scaffold.

**Tidak diperbaiki, disengaja.** Membuang 17 pasangan diri dan menyatukan 580
pertentangan akan mengubah setiap split dan setiap angka yang sudah
dipublikasikan; keputusannya milik pemilik proyek. Rekomendasi: bangun ulang
dataset dengan kunci struktur, bukan kunci accession (sekaligus dengan negatif
`degree_matched` dari §1), lalu latih ulang ketiga rezim.

### 2.4 Pembangunan ulang itu kini ada, diukur, dan tidak menimpa apa pun

Rekomendasi di atas sudah dijalankan sebagai **tabel kedua**, bukan sebagai
penggantian: `data/rebuild_structure_keyed_dataset.py` menulis
`data/tdc_drugbank_ddi_structkeyed.csv` di samping tabel asli dan menolak
menimpa masukannya, sehingga setiap angka yang sudah diterbitkan tetap dapat
direproduksi dari berkas yang menghasilkannya. Pembangunan ulang dilakukan
*offline* dari tabel yang dikirim, bukan dengan mengambil ulang TDC: sisi
positifnya adalah asetnya, dan menurunkannya ulang dari jaringan akan mengubah
dataset karena alasan yang tidak ada hubungannya dengan kedua cacat ini.

Dua perubahan sekaligus, keduanya dari §1 dan §2.3: identitas obat memakai
`canonical_smiles` (tak sensitif stereo, kunci yang memang dilihat model) dengan
accession terkecil sebagai perwakilan, dan negatif ditarik ulang
`degree_matched` atas semesta struktur.

| Besaran | Tabel dikirim | Tabel dibangun ulang |
|---|---:|---:|
| Baris | 382.804 | 371.758 |
| Identitas obat | 1.706 accession | **1.678 struktur** (26 grup kembar) |
| Pasangan diri | **17** | **0** |
| Pasangan muncul > 1 kali | **6.814** | **0** |
| Pasangan berlabel bertentangan | **580** | **0** |
| Baris ber-SMILES tak terbaca | 259 | 0 |
| Rasio positif | 0,500 | 0,500 (185.879 : 185.879) |
| **AUROC baseline derajat-saja** | **0,8852** | **0,6709** |

Angka cacat di kolom pertama dihitung ulang oleh jalur kode kedua dan **cocok
persis** dengan §2.3 (17 / 6.814 / 580 / 259), jadi temuan itu kini punya dua
pengukuran independen. Kolom kedua dibaca kembali dari baris yang sudah ditulis,
bukan diklaim dari konstruksi: `audit_table()` memeriksa berkas keluarannya
sendiri, dan `tests/test_structure_keyed_rebuild.py` memaku keduanya.

Ukuran split pada tabel baru (rdkit 2025.09.6): random 297.340/37.127/37.291,
cold_start 255.893/2.050/3.469, scaffold 199.496/4.840/8.873. Kedua pasangan
klinis hold-out tetap ada di ketiga rezim.

Dua catatan yang membatasi pembacaan tabel di atas. Pertama, turunnya baseline
derajat dari 0,8852 ke 0,6709 **bukan** nol: pada densitas graf 13% hub sudah
jenuh oleh positif yang diketahui, jadi pasangan "belum diketahui" pasti berasal
dari wilayah berderajat lebih rendah, dan sampling 1:1 tidak bisa menghapus
sisanya (§1 sudah mengukur batas yang sama). Kedua, 5.500 baris positif yang
hilang bukan data yang dibuang sembarangan: itu pasangan kimia yang sama yang
tercatat dua kali lewat accession berbeda, ditambah 13 baris yang memasangkan
satu molekul dengan dirinya sendiri.

#### 2.4.1 Dilatih ulang pada tabel itu: pintasannya hilang, modelnya nyaris tidak

Tabel baru dilatih ulang 19 November 2026 pada 2× T4, `--epochs 40
--patience 10`, seed 42/43/44 per rezim
(`runs_kaggle/seeds_structkeyed/`, agregat
`runs_kaggle/seed_variance_structkeyed.json`).

| Rezim | n uji | Tabel asli | Tabel struktur-keyed | Δ |
|---|---:|---:|---:|---:|
| random | 37.291 | 0,9640 ± 0,0007 (3 seed, 60 ep) | **0,9330 ± 0,0033** (3 seed, 40 ep) | −0,0310 |
| cold_start | 3.469 | 0,7340 ± 0,0187 (5 seed) | **0,6967 ± 0,0162** (5 seed) | −0,0373 |
| scaffold | 8.871 | 0,6693 ± 0,0281 (5 seed) | **0,6260 ± 0,0087** (5 seed) | −0,0433 |

Per seed pada tabel baru: cold_start 0,6741 / 0,7036 / 0,7172 / 0,6996 / 0,6891;
scaffold 0,6250 / 0,6112 / 0,6321 / 0,6303 / 0,6314.

**Temuan utamanya ada di baris random, dan ia mengoreksi cara §1 dibaca.** Batas
epoch berbeda antara dua kolom itu (60 lawan 40, dan ketiganya terpotong batas
di kedua tabel), jadi perbandingan yang sah adalah AUROC validasi pada epoch
yang sama: **0,9570 ± 0,0005 pada tabel asli melawan 0,9326 ± 0,0044 pada tabel
struktur-keyed**, turun 0,0244. Pada periode yang sama, baseline derajat-saja
atas seluruh tabel turun **0,8852 → 0,6709**, yaitu 0,2143.

Jadi menghapus pintasan merugikan baseline-yang-hanya-melihat-derajat **8,8×**
lebih besar daripada merugikan modelnya. Marjin model di atas baseline itu
**tumbuh dari +0,0718 ke +0,2617**, yaitu 3,64×. Angka-angka itu dihitung oleh
`tools/measure_shortcut_margin.py` ke
`runs_kaggle/shortcut_margin.json`, bukan diturunkan dengan tangan dari tabel di
atas; marjinnya membandingkan skor validasi model terhadap skor pintasan atas
**seluruh** tabel (bukan atas split uji), dan itu dicatat di dalam artefaknya.

Itu membalik satu inferensi yang mudah ditarik dari §1 tetapi tidak pernah
dinyatakan di sana. §1 mengukur bahwa derajat obat **cukup** untuk mencapai
0,8733 dari 0,9492 yang dilaporkan model, dan menyimpulkan "kontribusi kimia di
sana hanya sekitar 0,07 AUROC". Angka itu benar sebagai pernyataan tentang
kecukupan pintasan. Ia **tidak** benar bila dibaca sebagai pernyataan bahwa
model bergantung pada pintasan itu: ketika pintasannya dibuang, model tetap
mencapai 0,933. Yang runtuh adalah kemampuan pintasan untuk menjelaskan skor,
bukan skornya.

Empat pembatas, dan semuanya material.

1. **Kedua kolom bukan tugas yang sama.** Test set berbeda (37.291 lawan
   38.488 baris) dan negatifnya ditarik dari distribusi yang berbeda, jadi Δ di
   tabel adalah perubahan rezim, bukan selisih berpasangan. Tidak ada satu pun
   baris yang sama diskor oleh keduanya.
2. **Kedua split entitas pada tabel baru sudah 5 seed**, memenuhi butir 8,
   dan itulah yang membuat Δ di tabel dapat dibaca: CI 95% cold-start ±0,0230
   dan scaffold ±0,0124, keduanya jauh lebih sempit daripada selisih ke tabel
   asli (−0,0373 dan −0,0433). Pada n=3 CI cold-start masih ±0,1615, lebih
   lebar daripada selisihnya sendiri, jadi dua seed tambahan itu memang yang
   mengubah indikasi menjadi pengukuran. Satu hal yang ikut terlihat: sebaran
   scaffold pada tabel baru **jauh lebih sempit** (sd 0,0087 lawan 0,0281 pada
   tabel asli), sehingga rezim tersulit proyek ini justru menjadi yang paling
   stabil begitu pasangan ganda dan pertentangan label dibuang. Baris random
   tetap 3 seed; sebarannya 0,0033 sudah satu orde di bawah selisih yang
   dibahas, jadi seed keempat tidak akan mengubah pembacaan.
3. **Split scaffold pada tabel ini sensitif terhadap versi rdkit, dan §4 keliru
   menggeneralisasi soal itu.** §4 menyimpulkan ukuran split identik pada rdkit
   2025.09.3 (lokal) dan 2025.09.6 (Kaggle). Itu berlaku untuk tabel yang
   dikirim, dan masih berlaku untuk cold_start pada tabel baru
   (255.893/2.050/3.469 di kedua mesin, persis). Tetapi scaffold pada tabel baru
   **berbeda**: lokal 199.496/4.840/8.873 lawan Kaggle 199.369/4.855/8.871.
   Kerangka Murcko setidaknya satu molekul berubah antar kedua versi itu, dan
   pemilihan perwakilan struktur memaparkannya karena string SMILES perwakilan
   bisa berbeda dari yang dipakai tabel asli. Konsekuensi praktisnya: **AUROC
   scaffold tidak dapat direproduksi persis lintas lingkungan**, dan versi rdkit
   harus ikut dilaporkan bersama angka scaffold mana pun.
4. **Ekspor ONNX gagal pada sembilan run ini juga**, sebab yang sama seperti
   §8.3.1 (`onnxscript` tidak ada di *image* Kaggle).

**Rekomendasi yang tidak berubah, dan satu yang berubah.** Rekomendasi §2.3
tetap: bangun ulang dengan kunci struktur, karena 580 pertentangan label dan 17
pasangan diri adalah batas atas ketepatan yang tidak bisa dilewati siapa pun.
Yang berubah adalah alasan untuk melakukannya. Sebelum pengukuran ini, alasannya
adalah kebersihan data dan kekhawatiran bahwa skor random split sebagian besar
bukan kimia. Setelahnya, alasan kedua itu terbukti berlebihan — dan sebagai
gantinya tabel baru memberi sesuatu yang lebih berguna: angka yang dapat
dipertahankan dengan pintasan yang jauh lebih kecil, sehingga klaim "model ini
mempelajari kimia" bersandar pada marjin +0,26 di atas baseline tanpa atom, bukan
pada +0,07. Tabel baru layak menjadi tabel utama proyek, dan prasyarat seed-nya sudah
dipenuhi. Yang menahan promosi itu sekarang bukan pengukuran melainkan
konsekuensinya: memindahkan tabel utama berarti mengganti setiap angka yang
sudah diterbitkan, melatih ulang jalur yang dilayani beserta koefisien
Platt-nya, dan menerbitkan ulang setiap PDF — keputusan pemilik proyek, bukan
keputusan audit. Angkanya sudah lengkap untuk membuat keputusan itu.

#### 2.4.2 Pembatas 3 ternyata mencemari setiap perbandingan scaffold, dan sekarang sudah diperbaiki

Pembatas 3 di atas mencatat bahwa split scaffold berbeda antara lokal
(199.496/4.840/**8.873**) dan Kaggle (199.369/4.855/**8.871**). Yang tidak ikut
tercatat saat itu: **setiap baseline dilatih lokal, sedangkan PharmaGNN dilatih
di Kaggle.** Jadi ketiga uji Welch scaffold yang diterbitkan
(+0,0340 atas ECFP4+XGBoost, +0,0255 atas GMPNN-CS, +0,0207 atas SSI-DDI)
membandingkan dua set uji sebanyak mereka membandingkan dua model. Cold-start
tidak terkena: 255.893/2.050/3.469 persis sama di kedua mesin.

PharmaGNN dilatih ulang lokal 19 Desember 2026 dengan `kaggle_train.py` yang
sama (`--split scaffold --epochs 60 --patience 10`, seed 42–46, MPS bukan T4)
ke `runs_local/seeds_structkeyed/`. Per seed: 0,6481 / 0,6266 / 0,6312 / 0,6336
/ 0,6401, rata-rata **0,6359 ± 0,0084**.

`tools/compare_scaffold_same_split.py` menolak membandingkan sebelum
membuktikan kesamaan set uji: ia membangun ulang split scaffold lokal lalu
mencocokkan `y_true`-nya baris per baris dengan prediksi tersimpan setiap seed
baseline, dan menolak bila ukuran split run PharmaGNN mana pun berbeda.
Hasilnya di `runs_local/scaffold_same_split_comparison.json`:

| Pembanding | Selisih | Welch t | dof | p |
|---|---:|---:|---:|---:|
| ECFP4+XGBoost (5 seed) | +0,0439 | 11,038 | 5,01 | 0,0001 |
| GMPNN-CS (5 seed) | +0,0420 | 7,605 | 7,95 | 0,0001 |
| SSI-DDI (5 seed) | +0,0230 | 3,251 | 6,72 | 0,0149 |

Ketiga marjin **melebar**, bukan hilang, dan keunggulan atas SSI-DDI yang
sebelumnya tidak signifikan (p=0,0567) kini signifikan. Angka lama sudah
didaftarkan sebagai klaim yang ditarik di `tools/scan_retracted_claims.py`,
sehingga setiap artefak yang masih memuatnya akan gagal di
`tests/test_shipped_artifacts_have_no_retracted_claims.py`.

Satu pembaruan dan dua pembatas menyertai tabel itu.

**Pembaruan 20 Desember 2026 — baseline dilatih ulang dengan anggaran yang
sama.** Baris GMPNN-CS dan SSI-DDI di atas berasal dari rerun paritas protokol
`scripts/run_head_to_head_gnns.py` di Kaggle pada 2× Tesla T4
(`runs_kaggle/h2h_2xt4_parity/`, 8.356 detik, torch 2.11.0+cu130). Run 26
November hanya memakai 3 seed dan **berhenti tepat di batas 30 epoch** pada
setiap run scaffold, sedangkan PharmaGNN mendapat 60 epoch dengan patience 10 —
jadi marjin lama ikut mengukur anggaran latih, bukan hanya arsitektur. Rerun ini
memakai protokol PharmaGNN persis (batch 256, lr 1e-3, AdamW weight decay 1e-4,
`ReduceLROnPlateau(mode=max, factor=0.5, patience=1)`, grad clip 2,0,
patience 10, maksimum 60 epoch, seed 42–46) dan **setiap run berhenti karena
early stopping di epoch 14–37**, bukan karena batas. Hasilnya: scaffold
GMPNN-CS 0,6005 → **0,5939** (marjin melebar ke +0,0420, p=0,0001) dan SSI-DDI
0,6053 → **0,6130** (marjin menyempit ke +0,0230, p=0,0149); cold-start naik di
keduanya (GMPNN-CS 0,6745 → 0,6838, SSI-DDI 0,6879 → 0,6957). Ke-20 berkas
prediksi `.npz` sudah dicocokkan baris per baris dengan split scaffold
lokal 8.873 baris dan setiap AUROC yang tercatat direproduksi dari berkasnya
sendiri. Marjin 3-seed yang lama (+0,0355 dan +0,0306) kini terdaftar sebagai
klaim yang ditarik di `tools/scan_retracted_claims.py`.

Dua pembatas menyertai tabel itu. Pertama, PharmaGNN dilatih di MPS sedangkan
baseline dilatih di 2× T4; yang disamakan adalah data uji dan protokol latih,
bukan perangkat kerasnya — pembatas ini sudah ditutup oleh arm T4 bersama di
bawah. Kedua, baris scaffold di tabel §2.4.1 **tetap** memakai
0,6260 karena kolom itu membandingkan tabel asli lawan tabel struktur-keyed
yang keduanya dilatih di Kaggle; menukarnya dengan angka lokal justru akan
memasukkan selisih lingkungan ke dalam Δ tersebut.

**Pembaruan 20 Desember 2026 — perangkat keras ikut disamakan.** PharmaGNN
dilatih ulang untuk kelima seed pada Tesla T4 Kaggle
(`kennyvws/pharmagnn-accel-parity-t4`; kernel dirakit oleh
`scripts/build_accel_parity_kernel.py`, yang menyisipkan `src/model.py` apa
adanya dan memakai bundel graf serta array indeks split yang sama persis dengan
rerun baseline, internet mati). Di satu perangkat yang sama: PharmaGNN
**0,6363 ± 0,0124** lawan SSI-DDI 0,6130 ± 0,0134 (**+0,0233**, Welch t=2,853,
dof=7,95, p=0,0215) dan GMPNN-CS 0,5939 ± 0,0091 (**+0,0423**, t=6,162,
dof=7,33, p=0,0004) — hanya 0,0003–0,0004 dari marjin lintas perangkat di tabel
atas, dan rata-rata PharmaGNN sendiri cuma bergeser **+0,0004** dari MPS ke T4
(sekitar 1/20 simpangan antar-seednya). Kelima berkas prediksi `.npz` sudah
dicocokkan baris per baris dengan `y_true` prediksi baseline pada split
scaffold 8.873 baris dan setiap AUROC direproduksi dari berkasnya sendiri.

Arm kedua, CPU satu seed, justru menunjukkan kebalikannya dan tetap dilaporkan
apa adanya: pada seed 42 PharmaGNN turun −0,0242 (2,88× simpangan seednya) dan
SSI-DDI naik +0,0153 (1,14×), sehingga urutan seed 42 **terbalik** (−0,0112 di
CPU lawan +0,0283 di perangkat asal); GMPNN-CS tidak dijalankan di CPU (~250
detik/epoch, dan arm T4 sudah menutup arsitektur itu). Kesimpulannya:
perbandingan satu seed pada satu perangkat tidak dapat diandalkan, sedangkan
arm lima seed pada T4 bersama mereproduksi marjin yang diterbitkan. Audit
tersimpan di `runs_local/accelerator_parity.json`
(`scripts/audit_accelerator_parity.py`) dan dijaga
`tests/test_accelerator_parity_is_live.py` plus
`tests/test_accel_parity_kernel_matches_repo_model.py`.

Cacat ini lolos karena tidak ada satu pun berkas yang mencatat build RDKit mana
yang memotong split mana, sehingga ketidakcocokannya baru terlihat setelah
angkanya terbit. Dua pemeriksaan sekarang menutup celah itu. `kaggle_train.py`
menulis `rdkit_version` ke setiap `summary.json`, dan
`tools/aggregate_seed_runs.py` **menolak** merata-ratakan seed yang tidak
sepakat soal build atau jumlah baris split — ia keluar dengan galat dan tidak
menulis artefak apa pun, jadi tidak ada angka yang bisa dikutip dokumen
(`tests/test_aggregate_seed_runs.py`). Lalu
`tests/test_scaffold_same_split_comparison_is_live.py` menghitung ulang
`runs_local/scaffold_same_split_comparison.json` dari `summary.json` per seed
dan laporan tiap baseline, serta mencocokkan setiap makro `\ss...` di kedua
`numbers.tex` terhadap artefak itu; melatih ulang satu seed tanpa
meregenerasi artefak atau membangun ulang manuskrip membuat suite gagal.

Kesamaan test set untuk PharmaGNN juga dibuktikan, tidak sekadar diasumsikan
dari jumlah baris. Setiap *checkpoint* lokal diskor ulang pada split lokal
(`tools/score_seed_runs.py` → `test_predictions.npz`). Labelnya cocok baris
demi baris dengan `y_true` milik baseline, dan AUROC hasil skor ulang
mereproduksi AUROC yang dicatat saat training sampai empat desimal untuk kelima
seed (0,6481 / 0,6266 / 0,6312 / 0,6336 / 0,6401). Alat pembanding menolak
berjalan tanpa bukti itu.

---

## 3. Ekspor INT8 tidak pernah benar-benar gagal

Dokumen proyek mencatat `onnx_int8_ok = false` pada ketiga run dengan sebab
"error shape inference MatMulInteger". Dua hal terpisah tercampur di sini.

1. Artefak lama `models/molecular_gnn_ddi_int8.onnx` (518,3 KB) **memang** gagal
   dimuat: `Node (node_linear_7_MatMul_quant) Op (MatMulInteger)
   [ShapeInferenceError]`. Artefak itu berasal dari graf hasil jit-trace yang
   sudah diganti.
2. Pada graf hasil `dynamo=True` yang dipakai sekarang, kuantisasi berhasil.
   Yang menggagalkannya adalah `INT8_SIZE_BUDGET_KB = 60.0` di
   `src/export_onnx.py` — konstanta tanpa sumber yang berada di bawah ukuran
   bobot model itu sendiri. Anggaran yang tertulis di
   `MASTER_PROJECT_SPECIFICATION.md` bagian 7.1 adalah **1 MB**.

**Perbaikan:** anggaran diset ke 1024 KB sesuai spesifikasi, ditambah dua gerbang
baru: artefak INT8 wajib lebih kecil dari FP32 (`INT8_MIN_SHRINK_RATIO`), dan
wajib lolos pemeriksaan drift multi-sampel terhadap FP32
(`INT8_PARITY_TOLERANCE = 0,15`, `INT8_PARITY_SAMPLES = 16`).

Hasil setelah perbaikan, ketiga run berhasil pada 502,7 KB:

| Split | n uji | AUROC FP32 | AUROC INT8 | AUPRC FP32 | AUPRC INT8 | drift maks | label flip @0,5 |
|---|---|---|---|---|---|---|---|
| random | 38.488 | 0,94923 | 0,94923 | 0,94817 | 0,94816 | 0,0758 | 0,32% |
| scaffold | 10.923 | 0,66052 | 0,66062 | 0,59944 | 0,59970 | 0,0380 | 0,27% |
| cold_start | 3.333 | 0,75897 | 0,75892 | 0,75241 | 0,75212 | 0,0952 | 0,51% |

INT8 kehilangan paling banyak 0,0003 AUPRC. Klaim "INT8 gagal, hanya FP32 yang
dideploy" di README, MASTER_PROJECT_SPECIFICATION, dan materi presentasi sudah
tidak benar dan perlu direvisi.

Tes: `tests/test_onnx_int8_budget.py` (8 kasus).

### 3.1 Paritas FP32 PyTorch ↔ ONNX diukur pada molekul nyata

`src/export_onnx.py:215-229` sudah memeriksa paritas, tetapi pada **satu**
pasangan tiruan yang fitur atomnya `torch.randn(21, 24)`. Fitur sebenarnya
adalah blok *one-hot* yang jarang, satu sampel tidak dapat menunjukkan sebaran
simpangan, dan artefak ONNX inilah yang diklaim siap untuk penerapan di ponsel.
Pengukuran ulang pada 400 pasangan uji nyata per split
(`scratchpad/onnx_parity_real.py`, hasil di `runs_kaggle/onnx_parity_real.json`):

| Split | n | maks \|Δp\| | rata-rata \|Δp\| | p99 \|Δp\| | AUROC PyTorch | AUROC ONNX | Label berbalik @0,4/0,5/0,7 |
|---|---|---|---|---|---|---|---|
| cold_start | 400 | 1,01e-06 | 1,29e-07 | 6,56e-07 | 0,788443 | 0,788443 | 0 / 0 / 0 |
| scaffold | 400 | 5,96e-07 | 6,10e-08 | 2,98e-07 | 0,685770 | 0,685770 | 0 / 0 / 0 |
| random | 400 | 3,93e-06 | 1,64e-07 | 1,37e-06 | 0,968797 | 0,968797 | 0 / 0 / 0 |

Simpangan terbesar 3,9e-06 — di bawah presisi FP32 yang berarti — tanpa satu
pun label berbalik pada ketiga ambang keputusan, dan AUROC identik sampai digit
terakhir. Jadi langkah PyTorch → ONNX FP32 **bukan** sumber risiko penerapan;
celah penerapan yang tersisa adalah fakta bahwa API justru melayani PyTorch,
bukan ONNX (`api/app.py:279` menyebut `"PyTorch GNN"`), sehingga jalur ONNX
tidak pernah dijalankan oleh produk yang berjalan. (Artefak INT8 lama yang rusak
— HYG-02 — sudah diekspor ulang dan kini memuat normal; §8.9 menjelaskan bahwa
kerusakannya hanya gejala, sebab aslinya adalah *checkpoint* sumber yang tidak
pernah diukur.)

(AUROC di tabel ini lebih tinggi daripada angka split karena diambil dari 400
pasangan acak, bukan seluruh set uji; yang diukur di sini adalah selisih antar
mesin pada baris yang sama, bukan performa.)

### 3.2 Angka latensi "~0,21 ms" adalah kasus terbaik, bukan sebaran

`bench_onnx_latency.py:31` mengukur **satu** pasangan — aspirin (13 atom) +
warfarin (21 atom), 36 atom seluruhnya — seribu kali dari *cache* yang sudah
panas, dan hanya menghitung waktu sesi ONNX. Dua hal yang justru menentukan
latensi di ponsel karenanya tidak terukur: (i) **ukuran molekul**, karena biaya
GNN tumbuh dengan jumlah atom dan ikatan, dan (ii) **featurization**, karena
ponsel memulai dari string SMILES sehingga `smiles_to_graph_rdkit` berjalan
sebelum sesi. Pengukuran ulang atas 300 pasangan acak dari dataset
(`scratchpad/latency_distribution.py` → `runs_kaggle/latency_distribution.json`,
model `runs_kaggle/random/molecular_gnn_ddi.onnx`, CPU satu *thread*):

| Tahap | rata-rata | median | p95 | maks |
|---|---:|---:|---:|---:|
| Inferensi ONNX | 0,2305 ms | 0,2184 ms | 0,3153 ms | **0,8133 ms** |
| Featurization (keadaan tunak) | 0,4093 ms | — | 0,6826 ms | 1,8194 ms |
| Ujung-ke-ujung | 1,4778 ms | 0,6506 ms | 1,1070 ms | — |

Sebaran ukuran pasangan: minimum 19 atom, median **48**, p95 **86**, maksimum
**260** — pasangan yang dipakai benchmark terbit (36 atom) berada **di bawah
median**. Pasangan terbesar (260 atom) memerlukan 0,8133 ms, yaitu **3,9×**
angka yang dipublikasikan (0,1889 ms terukur ulang di mesin yang sama).

Dua catatan jujur: featurization sebenarnya **mendominasi** inferensi (0,41 ms
vs 0,23 ms rata-rata), dan panggilan `smiles_to_graph_rdkit` yang **pertama**
memakan 219 ms karena pemanasan RDKit (terburuk berikutnya 1,82 ms) — jadi
permintaan pertama sebuah proses selalu lambat, dan itu tidak pernah disebutkan.

**Verdikt: klaim tetap aman, lingkupnya yang kurang.** Anggaran spesifikasi
adalah < 15 ms (`MASTER_PROJECT_SPECIFICATION.md:24`); bahkan p95
ujung-ke-ujung (1,11 ms) masih 13× di bawahnya. Yang perlu diperbaiki adalah
penyajiannya: "~0,21 ms per pasangan" berlaku untuk inferensi ONNX saja pada
pasangan berukuran di bawah median, sedangkan angka yang relevan untuk
penerapan adalah **p95 ujung-ke-ujung ~1,1 ms** ditambah pemanasan sekali
~0,22 s. Dokumen sudah diperbarui dengan rumusan itu.

---

## 4. Reproduksi metrik

Checkpoint tersimpan diskor ulang lewat ONNX pada split yang dihasilkan kode
saat ini. Angka yang dilaporkan reproduksi persis: random 0,9492 (dilaporkan
0,9493), scaffold 0,6605 (0,6605), cold_start 0,7590 (dilaporkan 0,7623).

Selisih cold-start sepenuhnya berasal dari perbaikan kebocoran di bagian 2:
`runs_kaggle/cold_start/summary.json` mencatat test_rows 3.493, kode sekarang
menghasilkan 3.333. Begitu pula scaffold (10.979 → 10.923). **Konsekuensinya:
checkpoint di `runs_kaggle/**` dilatih pada split yang sedikit berbeda dari yang
dihasilkan kode sekarang.** Untuk laporan akademik, ketiga run perlu dilatih
ulang dengan kode pasca-audit; sampai itu dilakukan, pakai 0,7590 (hasil skor
ulang pada split bersih), bukan 0,7623.

Ukuran split identik di rdkit 2025.09.3 (lokal) dan 2025.09.6 (Kaggle), jadi
perbedaan 10.979 → 10.923 berasal dari perbaikan kode audit, **bukan** dari
pergeseran versi rdkit.

### 4.1 Baseline non-DL juga kedaluwarsa

`runs_kaggle/baseline_ecfp4_xgb.json` (ECFP4 1024-bit + XGBoost) adalah kontrol
non-DL yang dilaporkan di `README.md:94`, `README.md:224` dan
`LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md:181` — termasuk klaim
"keunggulan atas ECFP4 + XGBoost pada scaffold kecil (+0,020)". Baseline itu
dihitung pada split **sebelum** perbaikan, sehingga perbandingannya sekarang
melintasi test set yang berbeda:

| Rezim | Baseline dilaporkan | n test saat baseline | n test sekarang | Masih sebanding? |
|---|---:|---:|---:|---|
| random | 0,8864 | 38.488 | 38.488 | ya |
| cold_start | 0,7320 | 3.493 | 3.333 | **tidak** |
| scaffold | 0,6590 | 10.979 | 10.923 | **tidak** |

Selisih scaffold yang diklaim (+0,020) lebih kecil daripada sebaran antar-seed
yang terukur di bagian 8.2, jadi klaim itu tidak boleh dipertahankan tanpa
baseline yang dihitung ulang pada split bersih dan dengan beberapa seed.
Perhitungan ulang sudah dijalankan di sesi ini (`--n_jobs 4` di Kaggle, karena
`train.py:35-36` mencatat XGBoost dengan `n_jobs>1` *deadlock* OpenMP pada venv
macOS), dan hasilnya ada di bagian 4.1.1 di bawah.

#### 4.1.1 Hasil baseline pada split bersih: keunggulan GNN pada cold-start tidak signifikan

Baseline ECFP4 1024-bit + XGBoost dihitung ulang pada split yang sudah
diperbaiki (`runs2/baseline_ecfp4_xgb.json`, Kaggle CPU):

| Rezim | n test | Baseline ECFP4+XGB | GNN (3 seed, patience 10) | Selisih | Uji *t* satu sampel |
|---|---:|---:|---:|---:|---|
| random | 38.488 | 0,8864 | 0,9488 (1 seed) | +0,0624 | — (1 seed) |
| cold_start | 3.333 | **0,7243** | **0,7408 ± 0,0366** | **+0,0165** (0,45 sd) | `t(2)=0,783` — **tidak signifikan** |
| scaffold | 10.923 | **0,6590** | **0,6660 ± 0,0167** | **+0,0070** (0,42 sd) | `t(2)=0,721` — **tidak signifikan** |

Nilai kritis `t` dua arah pada α=0,05 dengan dk=2 adalah 4,303; kedua statistik
di atas satu orde di bawahnya. Lebih tajam lagi: pada cold-start seed 43
sendirian (0,6986) **di bawah** baseline fingerprint, dan pada scaffold seed 42
(0,6483) juga di bawahnya.

Perhatikan bahwa baseline scaffold pada split bersih (0,6590) sama persis dengan
angka lama, jadi perubahan kesimpulan tidak datang dari baseline yang bergerak
tetapi dari sebaran GNN yang akhirnya terukur dengan jadwal latihan yang layak.

Artinya untuk **kedua** rezim yang memisahkan entitas — obat yang belum pernah
dilihat dan kerangka molekul yang belum pernah dilihat — **GNN
substruktur-cross-attention belum terbukti mengalahkan Morgan fingerprint
1024-bit dengan XGBoost**. Keunggulan +0,0624 hanya muncul pada split random,
yaitu split yang bagian 1 sudah tunjukkan sebagian besar dapat dijelaskan oleh
derajat simpul. Ini membatalkan nada klaim "keunggulan
atas ECFP4 + XGBoost" di `README.md:224` dan
`LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md:181` bila dibaca sebagai
klaim umum; yang benar adalah keunggulan itu spesifik pada split termudah.

Catatan: baseline dijalankan satu kali per rezim (XGBoost dengan seed tetap,
jadi deterministik), sedangkan GNN tiga seed. Pembandingan yang sepenuhnya
simetris memerlukan beberapa seed di kedua sisi; namun karena variasi XGBoost
pada data ini jauh lebih kecil daripada 0,0366, kesimpulan "tidak signifikan"
tidak berubah.

#### 4.1.2 Perbandingan simetris, 5 seed di kedua sisi: kesimpulannya bertahan

Catatan di atas menyebut pembandingan yang sepenuhnya simetris sebagai pekerjaan
yang belum dilakukan. Sudah dilakukan sekarang (19 November 2026). `random_state`
XGBoost kini dapat dilewatkan (`train.run_classical_baseline(seed=...)`) dan
`baseline_fingerprint.py --seeds 42 43 44 45 46` memasang lima model per rezim,
masing-masing tersimpan; sisi GNN memakai sweep 5 seed §8.3.1. Statistik yang
dipakai Welch, bukan uji satu sampel, karena kedua sisi kini punya ragamnya
sendiri dan tidak ada alasan menganggapnya sama.

| Rezim | GNN (5 seed) | ECFP4+XGB (5 seed) | selisih | Welch *t* | *t* kritis α=0,05 | Signifikan? |
|---|---:|---:|---:|---:|---:|---|
| cold_start | 0,7340 ± 0,0187 | **0,7234 ± 0,0027** | +0,0106 | 1,255 | 2,776 | **tidak** |
| scaffold | 0,6693 ± 0,0281 | **0,6566 ± 0,0071** | +0,0127 | 0,979 | 2,776 | **tidak** |

Per seed, baseline cold-start 0,7242 / 0,7217 / 0,7240 / 0,7201 / 0,7271 dan
scaffold 0,6669 / 0,6516 / 0,6604 / 0,6491 / 0,6550
(`runs_kaggle/baseline_ecfp4_xgb_seeds.json`).

Tiga hal yang pengukuran ini selesaikan.

1. **Dugaan di catatan §4.1.1 benar, dan sekarang terukur.** Ragam XGBoost
   memang jauh lebih kecil daripada ragam GNN: sd 0,0027 versus 0,0187 pada
   cold-start (6,9×) dan 0,0071 versus 0,0281 pada scaffold (4,0×). Jadi
   seluruh ketidakpastian perbandingan ini datang dari sisi GNN.
2. **Kesimpulan "tidak signifikan" bertahan pada n=5 di kedua sisi**, dan
   bertahan dengan margin yang lebar: *t* tertinggi 1,255 melawan nilai kritis
   2,776. Ini bukan kasus "hampir signifikan yang kurang daya"; selisih +0,011
   dan +0,013 hanya 0,57 dan 0,45 sd GNN.
3. **Satu klaim lama justru harus dicabut lebih keras.** §4.1.1 mencatat
   baseline scaffold 0,6590 "sama persis dengan angka lama". Dengan 5 seed,
   mean-nya 0,6566 dan 0,6590 ternyata berada di dalam sebaran seed-nya
   (0,6491–0,6669), jadi kecocokan itu kebetulan satu seed, bukan konfirmasi.
   Klaim keunggulan "+0,020 pada scaffold" di dokumen lama karenanya lebih kecil
   daripada sebaran **kedua** sisi, bukan hanya sebaran GNN.

Yang tidak dijalankan ulang dengan seed: baseline random split. Angka 0,8864
sudah diterbitkan dan reproducible, dan satu *fit* 306k baris per seed tidak
membeli apa pun untuk pertanyaan yang terbuka — pertanyaan itu hidup di kedua
split entitas. Keputusan itu ditulis sebagai bawaan `--splits` di
`baseline_fingerprint.py`, bukan dibiarkan sebagai kebetulan perintah.

---

## 4.2 Empat validasi eksternal sudah dijalankan — tidak satu pun dilaporkan

Temuan ini yang paling penting di bagian ini: `data/` memuat **empat validasi
eksternal yang sudah selesai dijalankan**, lengkap dengan aturan yang
dipraspesifikasi, dan **tidak ada satu pun angkanya yang muncul di dokumen mana
pun**. `grep` atas seluruh `*.md` repositori tidak menemukan string
"yardstick", "0.5319", "0.5018", "0.5023", "0.4898", maupun "validasi
eksternal". Sebaliknya, `README.md:59` masih menyebut TwoSides
"❌ belum diimplementasikan" dan `MASTER_PROJECT_SPECIFICATION.md:139` menyebutnya
"*Rencana*, belum diimplementasikan", sementara
`data/twosides_validation.json` berisi hasil jadi atas 43.363 pasangan.

| Artefak | Hasil (unseen-drug) | *Yardstick* lolos? |
|---|---:|---|
| `data/twosides_validation.json` | AUROC model 0,5018 | tidak (0,5357 < 0,55) |
| `data/faers_ddi_reports_validation.json` | AUROC 0,489; RR high-vs-safe 0,793 [0,604; 1,04] | tidak (0,4814) |
| `data/faers_validation.json` (kematian) | AUROC 0,4714 | tidak (0,4922) |
| `data/mimic_inr_validation.json` | tidak dihitung — berhenti sesuai aturan | tidak (0,5058; MWU p 0,455) |

**Pembacaan yang jujur: keempat *yardstick* gagal, jadi hasil ini BUKAN bukti
model tidak berguna — hasil ini bukti bahwa keempat *outcome* itu tidak dapat
dipakai menilai apa pun.** Setiap skrip memakai desain yang sama dan benar:
sebelum menyentuh skor model, skrip menanyakan apakah label "DDI yang sudah
diketahui DrugBank" saja dapat memprediksi *outcome*-nya. Bila tidak, *outcome*
itu tidak mengandung sinyal DDI, sehingga performa model di atasnya tidak
bermakna. Keempatnya gagal pada ambang yang dipraspesifikasi
(`YARDSTICK_MIN = 0.55`), dan `data/validate_mimic_inr.py` bahkan **berhenti
sebelum menghitung metrik model** — perilaku pra-registrasi yang benar, dicatat
apa adanya sebagai `"model_all": "not computed: yardstick failed
(pre-specified stop)"`.

Dua rincian memperkuat pembacaan itu:

1. **Label TwoSides tersaturasi.** 42.901 dari 43.363 pasangan (98,9%) berlabel
   positif. AUROC pada prevalensi setinggi itu hampir tidak bisa menyimpang
   dari 0,5 — bukan ujian yang adil bagi model mana pun.
2. **Volume laporan mengalahkan segalanya.** Pada TwoSides, `log(n_ab)` —
   semata-mata banyaknya laporan FAERS yang memuat kedua obat — memberi AUROC
   **0,8915**, sementara model 0,5319 dan DrugBank-known 0,5396. *Outcome* itu
   mengukur seberapa sering sepasang obat dilaporkan bersama, bukan apakah
   keduanya berinteraksi. Pola yang sama muncul di FAERS kematian
   (`auroc_volume_pair` 0,5764 vs model 0,4898).

Kontrol positif di MIMIC-IV justru berperilaku benar secara farmakologis —
fluconazole excess ln INR 0,0913 [0,0215; 0,161] (n=131), amiodarone 0,054
[0,0076; 0,1004] (n=250), metronidazole 0,0618 [0,016; 0,1077] (n=284),
sedangkan trimethoprim 0,0125 [−0,0358; 0,0608] tidak signifikan. Jadi
*pipeline*-nya bekerja; yang gagal adalah *yardstick* tingkat-populasinya
(hanya 50 partner warfarin ber-label DrugBank-known dari 143).

**Yang harus dilakukan.** Dokumen perlu melaporkan keempat validasi ini sebagai
hasil negatif yang dibingkai benar, bukan membiarkannya tak disebut sementara
dokumen yang sama mengklaim dataset-dataset itu "belum diimplementasikan".
Membiarkan hasil yang gagal tak dilaporkan sementara hanya metrik internal yang
dipamerkan adalah bentuk *selective reporting*, meski dalam kasus ini hasilnya
memang tidak dapat ditafsirkan. Perumusan yang tepat: "empat validasi eksternal
dicoba; tidak satu pun *outcome* melewati pemeriksaan kelayakan yang
dipraspesifikasi, sehingga kemampuan klinis Stage 1 masih belum tervalidasi
secara eksternal." Lihat butir 10 di bagian 12.

---

## 5. Stage 2 — penyesuaian risiko pasien

### 5.1 Input non-finite menjadi penalti (diperbaiki)
`egfr=NaN` melewati `max(0.0, nan)` → 0 → penalti ginjal penuh dikenakan diam-diam.
Ditambahkan `_finite_number()` yang menolak NaN/inf untuk `s_mol` (plus rentang
[0,1]), `age`, `egfr`, dan `baseline_qtc`.

### 5.2 Alias `cardiac_risk` diabaikan (diperbaiki)
`_available_tier` tidak mengenali kunci `cardiac_risk` meski `adjust()` membacanya,
sehingga delta 0,35 hilang. Kini keduanya konsisten.

### 5.3 Genotipe multi-gen membatalkan penaltinya sendiri (diperbaiki)
Genotipe dict dengan dua gen digabung semua alelnya di bawah gen pertama:
`{"CYP2C9": "*2/*3", "CYP2D6": "*4/*4"}` menjadi daftar 4 alel yang tidak cocok
dengan pasangan fungsi mana pun → bucket `unknown` → `delta_pgx = 0,0`. Memberi
**lebih banyak** data genetik justru menghapus risiko.

Diperbaiki dengan `_genotype_groups()` yang menjaga tiap gen terpisah, dan
`classify_genotype` kini mengembalikan gen dengan bucket paling berisiko.
Tes: `tests/test_genotype_multigene.py` (11 kasus).

### 5.4 Override konstruktor gagal diam-diam (diperbaiki)
`PatientRiskAdjustment(**overrides)` memakai `hasattr` sebagai filter, jadi salah
ketik (`DELTA_CARDIAC` alih-alih `DELTA_CARDIAC_QTC`) dibuang tanpa pesan dan
pemanggil tetap berjalan dengan bobot default sambil mengira sudah menggantinya.
Kini kunci tak dikenal menimbulkan `ValueError` yang menyebut kunci mana saja
yang salah.

### 5.5 Provenance penalti herbal (diperbaiki)
Herbal apa pun sepanjang ≥ `MIN_HERBAL_NAME_LEN` yang tidak ada di basis data
(isinya hanya 5 entri: kunyit, sambiloto, grapefruit, st_johns_wort, jahe) tetap
menerima `DELTA_HERBAL_DEFAULT = 0,15`. Itu kebijakan, bukan bukti. Hasil kini
memuat `detail["herbal_unmatched"]` sehingga pemanggil bisa mendiskon penalti
tersebut.

### 5.6 Angka ajaib dinamai
`470.0`/`450.0` → `QTC_SEVERE_MS`/`QTC_BORDERLINE_MS`; batas herbal `0.40` →
`DELTA_HERBAL_MAX`. Ketiganya kini bisa di-override lewat konstruktor.

Tes: `tests/test_personalization_contract.py`, `tests/test_personalization_input_validation.py`.

### 5.7 Penyesuaian bertanda positif dapat menurunkan skor (diperbaiki)

`adjust` memindahkan `s_mol` ke ruang logit, menambahkan total delta, lalu
kembali ke probabilitas:

```python
logit = math.log(max(s_mol, self.EPS) / max(1.0 - s_mol, self.EPS))   # EPS = 1e-6
risk  = 1.0 / (1.0 + math.exp(-(logit + total_delta)))
```

Klamp `EPS` itu bukan invers sejati di dekat p=0 dan p=1, sehingga galat
pembulatannya dapat melampaui delta yang kecil dan **membalik arah** penyesuaian.
Terukur pada tier 2 / usia 80 (semua delta ≥ 0):

| `s_mol` | `risk_score` | selisih |
|---|---|---|
| 1,0 | 0,99999935 | **−6,5e-7** |
| 0,9999999 | 0,99999935 | **−5,5e-7** |
| 0,5 | 0,60680457 | +0,107 |

Besarannya 1e-6 sehingga tidak berdampak klinis, tetapi arahnya melanggar
kontrak: penyesuaian yang menaikkan risiko tidak boleh pernah menurunkan skor.
Kini tandanya dipertahankan (`risk = max(risk, s_mol)` untuk delta positif,
`min` untuk delta negatif).

Tes: `tests/test_personalization_monotonic.py` (23 kasus, termasuk monotonisitas
terhadap `s_mol` dan identitas eksak pada tier 1).

**Seberapa jauh jangkauan penjaga itu (diukur kemudian).** Komentar pembenarnya
menyatakan klamp itu "dapat" membalik arah, tanpa menyebut kapan — sebuah
penjaga yang tidak pernah menyala sebaiknya dihapus, bukan dibiarkan sebagai
hiasan. Penyapuan 244.560 pasangan `(s_mol, total_delta)` yang terjangkau
(probabilitas pada grid 0,001 ditambah 1e-1 … 1e-12 dari kedua rel, delta −1,20
sampai +1,20) memberi tiga angka:

* 840 pasangan membalik arah untuk delta yang menaikkan dan 840 untuk delta
  yang melindungi — jadi penjaga itu **bukan** kode mati;
* setiap `s_mol` yang memicunya berada dalam jarak `EPS` = 1e-6 dari sebuah rel
  (0,0 dan 1e-12 … 1e-07, beserta pasangan cerminnya di dekat 1,0);
* pelanggaran terbesar yang diserapnya 9,9004885e-07, yaitu terbatas oleh `EPS`.

Bentuk temuannya justru itu: penjaga ini nyata tetapi jangkauannya hanya
lingkungan selebar `EPS` di sekitar rel, sehingga ia tidak mungkin menutupi
salah-penyesuaian yang berarti di tengah rentang. Arah pelanggarannya juga
terbalik dari dugaan pertama saya — delta yang menaikkan hanya kehilangan tanah
di rel **atas** (logit terklamp tertahan di bawah nilai sejatinya), dan delta
yang melindungi hanya di rel bawah.

`tests/test_sign_hold_guard_is_reachable.py` (71 kasus) memaku kedua sisi: bahwa
penjaga itu terjangkau (sehingga tidak boleh dihapus sebagai kode mati) dan
bahwa jangkauannya terbatas `EPS` serta tengah rentang tidak pernah
memerlukannya (sehingga tidak boleh dijual sebagai mekanisme kebenaran yang
luas).

### 5.8 Belum diperbaiki (keputusan produk)
`risk_level` dan `severity` bisa tidak sepakat pada pasangan yang sama. Itu
pilihan desain, bukan bug, tapi perlu dinyatakan di dokumen klinis.

---

## 6. Penjelasan (`src/explain.py`) — panel CYP tidak spesifik

Komentar modul menyebut panel SMARTS CYP450 sebagai *"ground truth* untuk aksis
metabolik". Pengukuran pada dataset yang dikirim (1.706 obat unik,
`data/cyp_motif_prevalence.py` → `data/cyp_motif_stats.json`) tidak mendukung
sebutan itu.

| Motif | Obat yang cocok | Prevalensi |
|---|---:|---:|
| `CYP2D6_basic_amine_5_7A` | 793 | **46,5%** |
| `CYP3A4_tertiary_amine` | 508 | **29,8%** |
| `CYP2C9_carboxylate` | 292 | **17,1%** |
| `CYP3A4_imidazole` | 117 | 6,9% |
| `CYP2C9_benzoic_acid` | 63 | 3,7% |
| `CYP3A4_triazole` | 29 | 1,7% |
| `CYP1A2_polyaromatic` | 28 | 1,6% |
| `CYP2C9_coumarin` | 7 | 0,4% |
| `CYP3A4_benzofuran` | 5 | 0,3% |
| `CYP1A2_flavone` | **0** | **0,0%** |

Tiga temuan:

1. **Motif terluas hampir tidak membedakan apa pun.** Amina basa cocok pada
   46,5% pustaka obat. Menyebut "obat ini punya motif CYP2D6" karenanya hampir
   tidak mengurangi ketidakpastian tentang pasangan tertentu.
2. **`CYP1A2_flavone` tidak pernah cocok sama sekali** pada dataset ini, jadi
   kontribusinya terhadap penjelasan nol. `CYP1A2_flavone` dan
   `CYP3A4_benzofuran` (5 obat) praktis hanya relevan untuk amiodaron.
3. **Batas atas asosiasi dengan label rendah.** Skor berbasis motif saja
   mencapai AUROC 0,5744 (random, n=38.488) dan 0,5944 (cold-start, n=3.333) —
   nyaris setara dengan tebakan. 33,4% obat tidak punya motif apa pun.

Ada juga asimetri konseptual: panel ini hanya memuat motif **inhibitor**.
Simvastatin, yang merupakan **substrat** CYP3A4 dan justru menjadi obat korban
pada pasangan Simvastatin+Amiodarone, tidak cocok dengan motif apa pun. Jadi
panel hanya dapat menjelaskan satu sisi dari interaksi substrat–inhibitor.

Rekomendasi: label ulang panel ini sebagai **anotasi plausibilitas** atas
prediksi, bukan *ground truth* dan bukan bukti bahwa satu pasangan tertentu
berinteraksi. Komentar `src/explain.py` sudah diperbarui dengan angka di atas.
Menambahkan motif substrat (mis. panel substrat CYP3A4/2C9/2D6) adalah
peningkatan yang jelas bila aksis ini mau dipakai secara klinis.

### 6.1 Klaim "explainability tervalidasi" tidak didukung data — atribusi di bawah peluang

Ini temuan paling serius dalam audit ini.

`paper/draft_manuscript.md` menyebut salah satu kontribusi utama proyek adalah
mengatasi *"**Unverified explainability**, saliency maps treated post-hoc
cosmetic visualizations without validation established biochemical structural
alerts"*, lalu menyatakan atribusi **"validated against a SMARTS panel of
CYP450 inhibitor motifs"**. Bukti yang disajikan hanya anekdotal: dua pasangan
klinis di mana atom ber-skor tertinggi "coincide" dengan motif. Manuskrip itu
sendiri mengakui *"a per-atom 'alert hit rate' and deletion-fidelity curve not
yet computed and left future work"* — artinya klaim validasi dibuat tanpa
metrik yang mendukungnya.

Audit ini menghitung metrik tersebut (`data/attribution_alert_hit_rate.py` →
`data/attribution_alert_stats.json`). Yang diukur: berapa bagian dari 5 atom
ber-atribusi tertinggi yang jatuh di dalam motif CYP, **dibandingkan dengan laju
peluang molekul itu sendiri** (atom motif ÷ atom berat). Baseline peluang itu
wajib: motif yang menutupi 40% atom akan "kena" 40% kali oleh pemeringkatan
acak.

| Rezim | Molekul | *Alert hit rate* | Laju peluang | *Lift* | Di atas peluang | Di bawah peluang |
|---|---:|---:|---:|---:|---:|---:|
| random | 586 | 0,3778 | 0,3856 | **−0,0078** | 280 | 298 |
| cold_start | 578 | 0,3529 | 0,4147 | **−0,0617** | 214 | **354** |
| scaffold | 401 | 0,3815 | 0,4406 | **−0,0590** | 139 | **254** |

(checkpoint `runs_kaggle/<rezim>/best_model.pt`, 400 pasangan test positif per
rezim, top-k = 5, seed 42.)

**Atribusi tidak lebih baik daripada peluang di ketiga rezim, dan pada
cold-start serta scaffold justru nyata lebih buruk.** Pada cold-start, 354 dari
578 molekul mendapat skor di bawah laju peluangnya sendiri. Jadi saliensi
gradien model ini secara sistematis menunjuk **ke luar** motif CYP.

Yang menjadikan ini kritis bagi laporan akademik: proyek mendaftarkan
"explainability tervalidasi" sebagai salah satu dari tiga kontribusi utama, dan
pengukuran pertama atas klaim itu **membantahnya**. Dua pasangan klinis yang
dipakai sebagai bukti ternyata tidak representatif.

Hasil di atas punya dua pembacaan yang mungkin: **atribusinya** tidak
informatif, atau **panel acuannya** bukan acuan yang sahih (bagian 6 sudah
menunjukkan panelnya lemah, AUROC 0,574). Untuk memutuskannya, audit ini
menjalankan uji *deletion fidelity* yang tidak menyentuh panel SMARTS sama
sekali (`data/attribution_deletion_fidelity.py` →
`data/attribution_deletion_stats.json`): topeng 3 atom ber-atribusi tertinggi
(fitur dinolkan, sisi yang menyentuhnya dibuang), lalu ukur pergeseran
probabilitas, dibandingkan dengan menopengi 3 atom acak dan 3 atom
ber-atribusi *terendah* pada molekul yang sama.

| Rezim | Molekul | Δp top-3 | Δp acak-3 | Δp terendah-3 | top > acak | top > terendah |
|---|---:|---:|---:|---:|---:|---:|
| random | 199 | **0,2114** | 0,1344 | 0,1218 | 65,3% | 69,9% |
| cold_start | 200 | **0,2168** | 0,1602 | 0,1503 | 59,0% | 57,5% |
| scaffold | 186 | **0,1544** | 0,1136 | 0,1108 | 67,7% | 67,2% |

**Uji ini lulus.** Menopengi atom ber-atribusi tertinggi menggeser prediksi
~1,4–1,6× lebih besar daripada atom acak, dan konsisten di ketiga rezim. Jadi
atribusi memang informatif **tentang apa yang dipakai model** — yang gagal
adalah kesesuaiannya dengan panel CYP.

Kesimpulan gabungan: atribusi setia pada model (deletion fidelity lulus),
tetapi **tidak** tervalidasi secara biokimia (hit rate di bawah peluang).
Itu dua klaim berbeda, dan manuskrip menyatakan yang kedua.

Tindakan: klaim "validated"/"tervalidasi" terhadap *alert* biokimia pada
manuskrip, README, dan slide harus dicabut dan diganti dengan dua pernyataan
terukur — (a) atribusi lulus *deletion fidelity*, (b) kesesuaian dengan panel
CYP tidak lebih baik daripada peluang. Hasil negatif yang diukur dan dijelaskan
justru lebih kuat secara akademik daripada klaim validasi tanpa metrik.

---

## 7. API (`api/app.py`)

- Tidak ada batas ukuran body: `Content-Length` besar membuat server menunggu
  atau kehabisan memori. Ditambahkan `MAX_REQUEST_BODY_BYTES = 64 KiB`, dengan
  413 untuk body terlalu besar dan 400 untuk `Content-Length` negatif/rusak.
- Teks exception dikirim mentah ke klien. Kini 500 generik, detail hanya di log
  server.
- `GET /api/predict` hanya menangkap `ValueError`; jalur GET dan POST kini
  berbagi `_send_prediction()` (422 input tidak valid, 503 model belum dimuat,
  500 sisanya).
- `payload` diverifikasi bertipe dict sebelum `.get`.
- `except Exception: pass` di `find_clinical_rule` (`api/app.py:111`) menelan
  kegagalan apa pun pada pencocokan SMILES kanonik, sehingga **seluruh** aturan
  klinis kurasi bisa mati tanpa jejak sementara endpoint tetap menjawab dari
  model saja. Kini pengecualian dicatat ke `stderr` dengan tipe dan pesannya;
  perilaku fallback tidak diubah (satu pasangan tak cocok memang harus jatuh ke
  model). Catatan: draf laporan sebelumnya sudah mengklaim perbaikan ini padahal
  kodenya masih `pass` — klaim itu baru benar setelah perubahan ini.

Tes: `tests/test_api_request_hardening.py`.

### 7.1 Label `"Safe"` untuk prediksi model (temuan pelaporan, tidak diubah)

`likelihood_band()` (`api/app.py:41-47`) memetakan probabilitas di bawah 0,4 ke
`risk_level = "Safe"`. Untuk pasangan kurasi yang punya dasar pedoman klinis
(mis. Simvastatin + Metformin) label itu dapat dipertanggungjawabkan. Untuk
keluaran **model**, tidak: pada rezim cold-start AUROC model adalah 0,7408 dan
belum ada satu pun validasi luaran pasien yang lulus *yardstick* (bagian 4.2).
Memberi kata "Safe" pada probabilitas 0,39 dari model seperti itu menyatakan
keyakinan yang tidak dimiliki model. `src/explain.py:249` memakai kosakata
berbeda untuk rentang yang sama (`"Low"`), jadi dua modul menamai hal yang sama
dengan dua cara.

Audit **tidak** mengubah ini: kata `"Safe"` dipakai di 4 aturan kurasi, di
`api/mock_mobile_client.html`, dan dipatok oleh
`tests/test_personalization_extended.py:100-122`, sehingga penggantian kosakata
adalah keputusan produk, bukan perbaikan *bug*.

Separuh rekomendasinya **sudah dikerjakan**: `likelihood_band()` kini tinggal di
`src/utils.py` dan diimpor oleh `api/app.py` maupun `src/explain.py`, bersama
`HIGH_LIKELIHOOD_CUT`/`MODERATE_LIKELIHOOD_CUT`, sehingga satu probabilitas
memetakan ke satu nama pita di seluruh basis kode dan ambangnya tidak bisa
dikalibrasi di satu berkas saja. `src/explain.py:249` yang dulu menulis tangga
`"High" if prob > 0.7 else ("Medium" if prob > 0.4 else "Low")` sekarang
memanggil fungsi bersama itu, jadi ketidaksepakatan `"Safe"` versus `"Low"`
hilang. Yang masih keputusan produk adalah pilihan kata itu sendiri: apakah
`"Safe"` sebaiknya menjadi `"Low"` untuk jalur prediksi model dan tetap
`"Safe"` hanya untuk aturan kurasi berbasis pedoman.

### 7.2 Ambang pita "Safe/Medium/High" tidak pernah dikalibrasi

`likelihood_band()` memetakan `p > 0.7` → High, `p > 0.4` → Medium, sisanya →
Safe. Ambang itu hanya bermakna jika keluaran model adalah probabilitas yang
terkalibrasi: di antara pasangan yang diberi skor 0,75, sekitar 75% seharusnya
benar-benar berinteraksi.

**Koreksi atas draf audit ini:** Brier dan ECE **sudah** diukur sebelum audit —
`runs_kaggle/eval_metrics.json` menyimpannya dan README.md:86 serta
MASTER_PROJECT_SPECIFICATION.md:164 sudah menampilkannya. Pengukuran ulang saya
mereproduksi angka itu persis (Brier 0,0912 / 0,2235 / 0,2526; ECE 0,0316 /
0,1410 / 0,1537), jadi klaim "kalibrasi belum pernah diukur" salah dan dicabut.
Yang **belum** pernah dilakukan adalah menghubungkan angka itu ke ambang pita
yang dilihat pengguna, dan itulah isi sisa bagian ini: laju positif empiris di
dalam setiap pita API, kesalahan kalibrasi terburuk per bin, perbandingan Brier
terhadap konstanta laju dasar, dan berapa banyak yang bisa diperbaiki pasca-hoc.

Pengukuran (`runs_kaggle/calibration_audit.json`, 10 bin lebar sama atas
`runs_kaggle/<split>/test_predictions.npz`):

| Split | n | AUROC | Brier | ECE | Max CE | Brier isotonik |
|---|---|---|---|---|---|---|
| random | 38.488 | 0,9493 | 0,0912 | **0,0316** | 0,1024 | 0,0889 |
| cold_start | 3.493 | 0,7623 | 0,2235 | **0,1410** | 0,3027 | 0,1954 |
| scaffold | 10.979 | 0,6605 | 0,2526 | **0,1537** | 0,2381 | 0,2189 |

Tiga hal menonjol. Pertama, kalibrasi runtuh persis di regime yang penting:
ECE naik 4,5× dari random (0,0316) ke split entitas (0,141–0,154), dan kesalahan
kalibrasi terburuk mencapai **0,3027** pada cold-start — ada satu bin di mana
rata-rata prediksi dan kenyataan berselisih 30 poin probabilitas. Kedua, Brier
pada scaffold (0,2526) **lebih buruk daripada menebak laju dasar saja**
(0,2427): sebagai estimator probabilitas, pada split scaffold model kalah dari
konstanta. AUROC 0,6605 tetap di atas kebetulan, jadi peringkatnya masih punya
isi — yang tidak punya isi adalah nilai absolut probabilitasnya. (Ini setara
dengan R² = −0,0408 yang sudah tercatat di README.md:91; audit hanya
menyatakannya dalam bentuk yang langsung bisa ditindaklanjuti.) Ketiga,
kesalahan kalibrasi terdistribusi tidak merata antar bin, sehingga satu angka
ECE menyembunyikan bin terburuk sebesar 0,3027.

Konsekuensi langsung pada pita yang dilihat pengguna:

| Pita | random | cold_start | scaffold |
|---|---|---|---|
| Safe (p ≤ 0,4) — laju positif sebenarnya | 7,1% (42,4% test) | **31,8%** (50,5% test) | **33,1%** (71,9% test) |
| Medium (0,4 < p ≤ 0,7) | 46,9% | 54,7% | 56,5% |
| High (p > 0,7) | 89,9% | 77,6% | 74,1% |

Pada split entitas, label **"Safe" berisi hampir sepertiga pasangan yang
benar-benar berinteraksi** — dan pada scaffold pita itu menelan 71,9% dari
seluruh test set. Untuk obat yang belum pernah dilihat model, "Safe" berarti
"kira-kira satu dari tiga tetap berinteraksi", bukan "aman". Ini memperkuat §7.1
dari sisi angka, bukan sekadar kosakata.

Kabar yang bisa diperbaiki: ECE setelah regresi isotonik turun ke 0,0 pada
ketiga split (dievaluasi in-sample, jadi itu batas atas optimistis), dan Brier
cold-start membaik 0,2235 → 0,1954. Artinya sebagian besar miskalibrasi bersifat
monoton dan dapat diperbaiki pasca-hoc tanpa menyentuh arsitektur — tetapi harus
dipasang dari *validation set* split yang sesuai, bukan dari test set.

Rekomendasi (perubahan produk, tidak dikerjakan audit ini): pasang kalibrator
isotonik atau Platt per split dari *validation set*, simpan bersama
*checkpoint*, dan jangan menampilkan nilai probabilitas mentah sebagai
"tingkat kemungkinan" sebelum itu ada. Jika kalibrator belum ada, tampilkan
peringkat atau pita relatif saja.

### 7.3 Uji mutasi: apakah 263 tes benar-benar menangkap regresi?

*Coverage* 83% hanya menyatakan baris mana yang dieksekusi, bukan apakah baris
yang salah akan diketahui. Untuk mengukurnya, enam mutasi ditanam pada invarian
nyata di `src/` dan `api/`, masing-masing dijalankan terhadap seluruh *suite*,
lalu dipulihkan (`scratchpad/mutation_probe.py`, hasil di `mutation_probe.json`):

| Mutasi | Invarian yang dirusak | Hasil |
|---|---|---|
| `src/model.py:230` `torch.abs(flat_1 - flat_2)` → `flat_1 - flat_2` | komutativitas f(A,B) = f(B,A) | **KILLED** |
| `src/personalization.py:233` `DELTA_HERBAL_MAX` 0,40 → 4,0 | batas penalti herbal hilang | **KILLED** |
| `api/app.py:61` `"Safe"` → `"Medium"` | semua pasangan risiko rendah dilabeli Medium | **KILLED** |
| `src/utils.py:48` `zero_division=0` → `1` | metrik melaporkan 1,0 saat tak ada prediksi positif | SURVIVED (*equivalent mutant*) |
| `api/app.py:57` `prob > HIGH_LIKELIHOOD_CUT` → `>=` | batas pita menjadi inklusif | **SURVIVED — celah nyata** |
| `src/dataset.py` `return "unparsable"` → `"acyclic"` | — | tidak berlaku (pola muncul dua kali) |

Satu dari dua yang lolos ternyata *equivalent mutant*: pada kasus uji yang ada,
`f1_score` mengembalikan 0,0 untuk `zero_division=0` maupun `=1` karena *recall*
terdefinisi (0,0) sehingga cabang pembagian-nol tidak pernah tersentuh —
diverifikasi langsung dengan sklearn. Mutasi itu memang tidak bisa dibunuh, dan
bukan cacat *suite*.

Yang kedua adalah celah nyata: **tidak ada satu tes pun yang memastikan apa
yang terjadi pada probabilitas tepat 0,7 atau tepat 0,4.** Untuk produk yang
keluarannya adalah label risiko klinis, batas pita adalah bagian dari kontrak,
dan mengubahnya dari eksklusif ke inklusif memindahkan pasien tepat di ambang
dari "Medium" ke "High" tanpa satu tes pun protes.

**Diperbaiki.** `tests/test_likelihood_band_boundaries.py` (16 kasus) memaku
nilai kedua konstanta, perilaku eksklusif di kedua batas (probabilitas yang
sama dengan ambang masuk pita **di bawahnya**), konsistensi ketiga medan
kembalian, dan monotonisitas label atas 201 titik probabilitas. Uji mutasi
dijalankan ulang untuk kedua batas: keduanya kini **KILLED**
(`scratchpad/mutation_recheck.py`). *Suite* 263 → 279.

### 7.4 `GET` dan `POST /api/predict` memakai molekul yang berbeda

Seluruh tes API yang ada memalsukan `build_prediction` (uji pengerasan
permintaan) atau memanggilnya di dalam proses (uji perilaku Stage 2). Jalur
sukses lewat HTTP belum pernah diuji, sehingga nama medan yang dibaca klien
yang dikapalkan tidak dipaku oleh apa pun: mengganti nama
`personalized_risk_score` akan meninggalkan 279 tes hijau dan layar kosong di
ponsel. Tes kontrak baru mem-boot *handler* nyata dan mengirim badan permintaan
yang sama dengan yang dibangun `api/mock_mobile_client.html:514`.

Tes itu langsung menemukan cacat: untuk pasangan dan parameter yang **identik**,
`GET` dan `POST` mengembalikan `drug1_smiles`/`drug2_smiles` yang berbeda.
Penyebabnya ada di `api/app.py:312-313` (sebelum perbaikan):

```python
smiles1 = DRUG_DB.get(d1, qs.get("drug1_smiles", [None])[0])
```

Urutan itu membuat basis data lokal **mengalahkan** struktur yang dikirim
pemanggil, sedangkan `do_POST` (`api/app.py:410-411`) justru mewajibkan dan
memakai struktur dari pemanggil. Jadi satu *endpoint* logis memiliki dua
kebijakan resolusi molekul. Pada contoh uji keduanya adalah molekul yang sama
dalam dua bentuk kekulisasi, sehingga probabilitas tidak berubah — tetapi
pemanggil yang mengoreksi bentuk garam atau stereokimia sebuah obat yang
namanya ada di basis data akan diprediksi diam-diam pada molekul yang **bukan**
ia kirim, dan atribusi atom pada respons mengacu pada molekul basis data itu.

**Diperbaiki.** `api/app.py` kini memakai `explicit or DRUG_DB.get(name)` pada
jalur `GET`, selaras dengan `POST`, dengan komentar yang menjelaskan mengapa
urutannya penting. `tests/test_api_predict_contract.py` (26 kasus) memaku: 15
nama medan beserta tipenya persis seperti yang dibaca klien, keempat medan
probabilitas berada di [0, 1], `risk_level` salah satu dari tiga pita,
kesepakatan penuh `GET`/`POST` pada muatan yang sama (kecuali latensi),
komutativitas f(A,B) = f(B,A) yang bertahan melewati lapisan API, keutamaan
struktur eksplisit atas pencarian nama, dan bahwa profil pasien hanya boleh
*menaikkan* skor sementara probabilitas molekuler tetap. *Suite* 279 → 305 (dan 306 setelah uji paritas ONNX di §3.1).

### 7.5 Kalibrasi yang dipasang pada validasi, diukur pada test (butir 13 selesai)

Bagian 7.2 memasang *isotonic regression* **in-sample** — pada set test yang
sama yang dipakai untuk melaporkan hasilnya. Angka itu hanya membuktikan bahwa
miskalibrasinya *dapat* diperbaiki pada prinsipnya, bukan bahwa penyebaran
nyata bisa memperbaikinya. `data/fit_probability_calibration.py` kini memasang
kalibrator pada **split validasi** lalu menerapkannya ke test — satu-satunya
urutan yang bisa dilakukan sistem yang di-*deploy*. Hasil di
`runs_kaggle/calibration_from_validation.json`.

| Split | n val | n test | Varian | Brier | ECE (10 bin) | maxCE | AUROC |
|---|---|---|---|---|---|---|---|
| random | 38.291 | 38.488 | mentah | 0,0912 | 0,0316 | 0,1024 | 0,9493 |
| | | | isotonic | **0,0895** | **0,0059** | **0,0431** | 0,9491 |
| | | | Platt | 0,0916 | 0,0300 | 0,1145 | 0,9493 |
| cold_start | 2.534 | 3.333 | mentah | 0,2248 | 0,1408 | 0,2982 | 0,7590 |
| | | | isotonic | **0,2072** | **0,0730** | **0,1389** | 0,7556 |
| | | | Platt | 0,2089 | 0,0803 | 0,1427 | 0,7590 |
| scaffold | 4.560 | 10.979 | mentah | 0,2526 | 0,1537 | 0,2381 | 0,6605 |
| | | | isotonic | 0,2292 | 0,0634 | 0,2234 | 0,6585 |
| | | | **Platt** | **0,2218** | **0,0324** | **0,0643** | 0,6605 |

Tiga hal yang keluar dari tabel ini.

**Kalibrasi di luar sampel memang bekerja, dan besarannya nyata.** ECE turun
5,4× pada random (0,0316 → 0,0059), 1,9× pada cold_start (0,1408 → 0,0730) dan
4,7× pada scaffold (0,1537 → 0,0324). Ini bukan artefak *in-sample*: kalibrator
tidak pernah melihat satu baris test pun. Pada scaffold, Brier mentah 0,2526
kalah dari konstanta laju dasar (0,2427) — setelah Platt, 0,2218 akhirnya
mengalahkannya. Jadi perbaikan §7.2 bukan hanya mungkin secara prinsip, ia
tersedia dengan dua angka.

**Platt lebih disukai untuk dua split entitas, bukan isotonic.** Platt bersifat
monoton dengan dua parameter, jadi ia mempertahankan AUROC **persis** (0,7590
dan 0,6605 tidak bergerak), sementara isotonic membayar 0,0034 pada cold_start
dan 0,0020 pada scaffold karena ia melangkah dan mengikat. Dengan n validasi
hanya 2.534 (cold_start) dan 4.560 (scaffold), isotonic punya varians yang jauh
lebih besar untuk dipasang. Pada scaffold Platt juga menang di semua metrik
kalibrasi sekaligus. Rekomendasi: **Platt per split**, dan JSON-nya sudah
menyimpan `platt_coefficients` {a, b} sehingga penyebaran cukup menerapkan
`sigmoid(a·p + b)` tanpa mengirim *estimator* ter-*pickle* (`isotonic_knots`
juga disimpan bila nanti random dipilih berbeda).

**Tetapi kalibrasi tidak memperbaiki semantik pita, dan ini bagian
pentingnya.** Laju positif sebenarnya di dalam pita `"Safe"` nyaris tak
bergerak di bawah varian apa pun:

| Split | mentah | isotonic | Platt |
|---|---|---|---|
| random | 7,1% (16.326 baris) | 9,2% (17.535) | 9,3% (17.648) |
| cold_start | **31,9%** (1.689) | **33,7%** (1.900) | **32,5%** (1.748) |
| scaffold | **33,1%** (7.888) | **31,3%** (5.539) | **32,1%** (6.736) |

Kalibrasi mengatur agar probabilitas yang dilaporkan jujur secara *agregat*;
ia tidak membuat model lebih mampu memisahkan pasangan pada obat yang belum
pernah dilihat. Dengan AUROC 0,66–0,76, sepertiga pasangan di bawah ambang 0,4
tetap merupakan interaksi tercatat, dan kalibrator justru membuat hal itu
*lebih* terlihat karena probabilitas yang dikembalikan tidak lagi terlalu
yakin. Artinya pita `"Safe"` tidak bisa diselamatkan dengan kalibrasi: untuk
obat baru ia harus diberi nama lain, atau ambangnya dipilih dari kurva
*precision–recall* sesuai biaya klinis kehilangan interaksi, bukan dari angka
bulat 0,4 dan 0,7 (lihat §7.1 dan §7.2).

### 7.6 Kalibrator kini dilayani, dipilih oleh regime (diperbaiki)

Butir 13 semula ditutup dengan rekomendasi, bukan kode, karena satu alasan:
kalibrator bersifat per split, dan tidak ada apa pun di jalur *serving* yang
tahu sebuah permintaan termasuk split mana. §8.5 menambahkan detektor regime
dan §8.6 merutekan bobot berdasarkan detektor itu, sehingga hambatan itu
hilang — permintaan transduktif adalah permintaan split random, dan permintaan
yang memuat obat di luar himpunan latih adalah permintaan cold-start.

`api/app.py` kini memuat `REGIME_TO_CALIBRATION_SPLIT`
(`transductive → random`, `partially_inductive → cold_start`,
`inductive → cold_start`), `load_calibrators()` yang membaca
`platt_coefficients` dari `runs_kaggle/calibration_from_validation.json`, dan
`calibrate_probability(prob, regime)` yang menerapkan `sigmoid(a·p + b)`.
Koefisien yang dilayani: random a=6,5084 b=−3,6595; cold_start a=2,6185
b=−1,5120; scaffold a=2,9183 b=−1,1874. Setiap respons memperoleh blok
`calibration` berisi `method`, `fitted_on`, `calibrated_probability`, dan
catatan yang menjelaskan batasnya.

Dua keputusan desain dipaku tes. Pertama, `calibrate_probability` mengembalikan
`None` untuk regime `unknown` alih-alih memakai kalibrator random sebagai
cadangan — regime `unknown` berarti artefak lingkup latih hilang, dan menebak
split di situ berarti menyajikan angka mentah seolah-olah terkalibrasi. Kedua,
**pita risiko tetap mengikuti probabilitas mentah.** §7.5 mengukur bahwa pita
`"Safe"` memuat 31–34 % pasangan positif pada kedua split entitas di bawah raw,
isotonic, maupun Platt; kalibrasi membeli kejujuran agregat, bukan
keterpisahan. Memotong ulang setiap pita berarti menyatakan ulang semua angka
yang sudah diterbitkan tanpa perbaikan separabilitas yang terukur. Angka
terkalibrasi karena itu disajikan berdampingan, bukan menggantikan.

Platt dipilih, bukan isotonic, karena ia monoton dua parameter sehingga AUROC
dipertahankan **persis** (0,7590 dan 0,6605 tidak bergerak) sementara isotonic
memakan 0,0034 dan 0,0020 pada validation set yang hanya berisi 2.534 dan 4.560
pasangan. `tests/test_api_serves_calibrated_probability.py` (11 tes) memaku
pemetaan regime→split, bahwa `a > 0` pada setiap split (slope non-positif akan
membalik peringkat dan menghancurkan AUROC yang justru menjadi alasan memilih
Platt), kesetaraan dengan sigmoid Platt sampai 1e-12, monotonisitas ketat pada
201 titik, `None` untuk regime tak dikenal, dan bahwa pita masih dihitung dari
skor mentah.

---

### 7.7 Aturan kurasi menyembunyikan satu-satunya kegagalan model pada obat demo

16 aturan di `api/app.py:80` dikonsultasikan **sebelum** model oleh
`find_clinical_rule` (`api/app.py:187`). Provenansinya sudah jujur: konstanta
`CURATED_SOURCE` berbunyi "author-curated (no per-rule citation; not a model
output)" dan ikut terkirim dalam respons. Yang belum pernah diukur adalah
jaraknya — seberapa jauh model berada dari angka yang dipajang aturan itu.
`data/probe_curated_rule_coverage.py` mengukurnya dan hasilnya berlawanan arah
dengan dugaan awal saya.

Cakupannya kecil: `data/drugs_database.json` memuat 20 obat, jadi demo
merentang 190 pasangan, dan hanya 14 di antaranya dijawab aturan. 92,6% jawaban
demo memang datang dari model. Tetapi dari 14 pasangan beraturan, 6 berbeda
band dan **keenamnya searah**: model menaikkan pasangan yang penulis tandai
aman.

| Pasangan | Kurasi | Model | Band model |
|---|---|---|---|
| Omeprazole + Paracetamol | 0,06 (Safe) | **0,9426** | High |
| Aspirin + Paracetamol | 0,12 (Low/Safe) | **0,7723** | High |
| Aspirin + Metformin | 0,07 (Safe) | **0,7634** | High |
| Ibuprofen + Paracetamol | 0,08 (Safe) | **0,7344** | High |
| Metformin + Simvastatin | 0,08 (Safe) | **0,4730** | Medium |
| Paracetamol + Warfarin | 0,55 (Moderate) | **0,9710** | High |

Pada pasangan berbahaya model justru sepakat. Delapan entri dengan probabilitas
kurasi ≥ 0,8 semuanya jatuh di band yang sama, dengan selisih 0,028 (Simvastatin
+ Amiodarone) sampai 0,102 (Methotrexate + Aspirin); Sildenafil + Nitroglycerin
diberi 0,7760 terhadap 0,99 kurasi — lebih rendah, tetapi masih High. Rerata
selisih absolut seluruh 14 pasangan 0,3140, dan seluruh sumbangannya berasal
dari sisi "aman".

Jadi tabel kurasi bukan hanya lapisan sitasi. Pada obat demo ia berfungsi
sebagai penekan alarm palsu untuk tepat pasangan yang salah dijawab model: jika
tabel itu dicabut, kombinasi rutin seperti parasetamol + ibuprofen dan
parasetamol + aspirin akan tampil sebagai peringatan "High" di antarmuka.

Mekanismenya sudah diukur di §1 dan di sini terlihat akibatnya pada demo
sendiri. Semua pasangan "aman" di tabel adalah pasangan obat ber-degree tinggi
(Aspirin, Parasetamol, Omeprazole, Warfarin, Ibuprofen), dan karena negatif
dibangun dengan penarikan seragam (`data/build_tdc_dataset.py`), obat hub
hampir selalu berlabel positif di data latih. Baseline degree-saja 0,8733
(§1) adalah angka yang sama dilihat dari sisi agregat; enam baris di atas adalah
wujud klinisnya. Perbaikan akarnya bukan di aturan, melainkan `degree_matched`
negative sampling plus pelatihan ulang — butir 14.

Dua catatan kecil dari pengukuran yang sama. Pertama, dua aturan tidak terjangkau
dari daftar obat demo karena Atorvastatin, Amoxicillin dan Clavulanate tidak ada
di `data/drugs_database.json`; keduanya bukan kode mati (klien yang mengirim nama
beserta strukturnya sendiri tetap mengenainya) tetapi tidak bisa dicapai dari
dropdown yang dikirim. Kedua, probe sempat menghitung fallback kurasi
`stage1_predict` sebagai jawaban model, yang akan membuat selisihnya nol secara
konstruksi; `tests/test_curated_rules_hide_the_false_alarms.py` kini menuntut
setiap baris berasal dari backend `gnn*`.

## 8. Training & checkpoint

`train.py` memuat ulang `models/best_model.pt` yang sudah ada bila tidak ada
epoch yang menghasilkan checkpoint baru, lalu menguji dan mengekspornya seolah
hasil run tersebut. Kini gagal keras:

```
RuntimeError: No epoch produced a checkpoint; refusing to test and export a
pre-existing <output_dir>/best_model.pt.   (train.py:146)
```

Konflik jalur yang sudah ditutup: `train.py --output_dir models` menulis ke
`models/best_model.pt`, sementara `api/app.py:19-25` mendokumentasikan file yang
sama sebagai fallback basi di belakang `DDI_CHECKPOINT` dan
`runs_kaggle/random/best_model.pt`. Satu run latihan lokal karenanya diam-diam
mengubah model yang dilayani API. `train.py` kini menolak nilai itu
(`SERVED_MODEL_DIR`) dan default `--output_dir` menjadi `runs/<split>`.

### 8.1 Dua entry point latihan memakai protokol berbeda

`train.py` dan `kaggle_train.py` bukan varian dari protokol yang sama:

| | `train.py` | `kaggle_train.py` |
|---|---|---|
| LR scheduler | tidak ada | `ReduceLROnPlateau(mode=max, factor=0.5, patience=1)` |
| Early stopping | tidak ada | `--patience` (default 4) |
| Default epoch | 20 | 15 |

Angka yang dilaporkan di seluruh dokumen berasal dari `kaggle_train.py`, jadi
`train.py` tidak dapat mereproduksinya meskipun seed, split, dan arsitektur
identik. Kedua skrip harus berbagi satu fungsi loop, atau `train.py` ditandai
eksplisit sebagai skrip debug lokal, bukan jalur reproduksi.

### 8.2 Early stopping memicu pada derau, bukan pada konvergensi

Validation set tiap split berbeda ordo besarannya, sementara `--patience 4`
berlaku sama untuk semuanya. Standard error AUROC (Hanley–McNeil, asumsi
seimbang) pada tiap set validasi:

| Split | n val | SE AUROC | lebar 95% CI |
|---|---:|---:|---:|
| cold_start | 2.534 | 0,0103 | ±0,0202 |
| scaffold | 4.587 | 0,0076 | ±0,0149 |
| random | 38.291 | 0,0012 | ±0,0023 |

Pada cold-start, fluktuasi ±0,02 antar epoch sepenuhnya konsisten dengan derau,
tetapi `patience 4` memperlakukannya sebagai kegagalan perbaikan. Akibatnya
nyata dan terukur: pada pelatihan ulang (kode pasca-audit, seed 42) cold-start
berhenti di epoch 8, sementara run asli yang terdokumentasi mencapai epoch 24
dengan patience yang sama. Scaffold berhenti di epoch 10 versus 7 pada run asli.

Konsekuensi untuk pelaporan: **angka satu-seed pada split entitas tidak dapat
diperlakukan sebagai hasil arsitektur.** Sebelum klaim apa pun dibandingkan
antar arsitektur, selisihnya harus melampaui sebaran antar-seed pada arsitektur
yang sama.

### 8.3 Pelatihan ulang 3 seed: sebaran cold-start 5,6× lebih lebar dari yang dilaporkan

Setelah butir 8.2, seluruh matriks dilatih ulang pada 2× Tesla T4 dengan kode
pasca-audit, split yang sudah diperbaiki, `--epochs 40 --patience 10`, seed
42/43/44. Semua arm cold-start dan scaffold arsitektur dasar selesai (`rc=0`).

| Split | seed 42 | seed 43 | seed 44 | mean | sd | rentang | 95% CI (t, n=3) |
|---|---:|---:|---:|---:|---:|---:|---|
| cold_start | 0,7614 | 0,6986 | 0,7625 | **0,7408** | 0,0366 | 0,0639 | [0,6500; 0,8317] |
| scaffold | 0,6483 | 0,6816 | 0,6680 | **0,6660** | 0,0167 | 0,0333 | [0,6244; 0,7076] |

Pembanding langsung, run asli cold-start dengan `patience 4` pada seed yang
sama (0,7623 / 0,7561 / 0,7492): mean 0,7559, sd 0,0066, rentang 0,0131.
Jadi protokol yang sama persis kecuali patience menghasilkan sd **5,6× lebih
lebar**.

Epoch berhenti: cold-start 28 / 12 / 34, scaffold 13 / 12 / 25 — dengan patience
10 run terpanjang mencapai 34 epoch, jauh di atas epoch 8 pada patience 4, yang
mengonfirmasi temuan 8.2 secara langsung.

Yang material di sini bukan rata-ratanya, melainkan **sebarannya**. Dokumen
menyebut cold-start `0.7559 ± 0.0065`; sd terukur 0,0366 adalah **5,6× lebih
lebar**, dan seed 43 sendirian turun ke 0,6986. Konsekuensinya:

1. **Interval kepercayaan cold-start (±0,0909) lebih lebar daripada seluruh
   selisih ke literatur.** Jarak ke GMPNN-CS (0,7748) adalah 0,0340 dan ke
   SA-DDI (0,7914) adalah 0,0506 — keduanya tenggelam di dalam CI. Klaim
   perbandingan apa pun terhadap literatur pada split cold-start **tidak dapat
   dipertahankan secara statistik**, baik yang menyatakan setara maupun yang
   menyatakan lebih rendah.
2. **Angka `± 0,0065` yang terdokumentasi bukan fabrikasi — ketiga seed aslinya
   tercatat di `docs/progress_parts/05_model_evaluation_results.md:100` sebagai
   0,7623 / 0,7561 / 0,7492.** Penyebab sebarannya jauh lebih sempit justru
   `patience 4`: ketika early stopping memicu pada derau (bagian 8.2), semua run
   dihentikan pada keadaan yang sama-sama belum konvergen, sehingga ketiganya
   mendarat di titik yang berdekatan. Reproducibility yang tampak itu **artefak
   dari berhenti terlalu awal**, bukan bukti kestabilan. Dengan `patience 10`
   tiap seed dibiarkan konvergen ke minimum yang berbeda (epoch 28 / 12 / 34)
   dan sebaran sejatinya muncul. Ini membalik tafsir yang intuitif: menaikkan
   patience *memperburuk* angka reproducibility yang dilaporkan sekaligus
   *memperbaiki* kejujurannya.
3. Sebaran scaffold (sd 0,0167) **tereproduksi** terhadap `± 0,0163` yang
   terdokumentasi. Jadi masalahnya spesifik pada cold-start, yang konsisten
   dengan n validasi terkecil (2.534) pada tabel 8.2.

Rekomendasi pelaporan: untuk kedua split entitas, laporkan mean ± sd dari
minimal 3 seed **beserta** rentang min–maks, dan jangan pernah mengutip satu
seed sebagai angka utama. Untuk cold-start, naikkan jumlah seed ke ≥5 sebelum
angka itu dipakai dalam perbandingan apa pun.

#### 8.3.1 Lima seed: sebaran cold-start justru menyempit, scaffold melebar

Prasyarat ≥5 seed di atas sudah dipenuhi. Sweep baru dijalankan 19 November 2026
pada 2× Tesla T4 (torch 2.10.0+cu128, rdkit 2025.09.6), kode pasca-audit,
`--epochs 60 --patience 10 --workers 2`, seed 42–46, satu GPU per run. Ukuran
split diverifikasi identik dengan audit sebelum pelatihan dimulai (cold_start
261.359/2.534/3.333, scaffold 200.384/4.587/10.923).

| Split | 42 | 43 | 44 | 45 | 46 | mean | sd | 95% CI (t, n=5) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| cold_start | 0,7625 | 0,7103 | 0,7347 | 0,7296 | 0,7329 | **0,7340** | 0,0187 | ±0,0232 |
| scaffold | 0,6417 | 0,6837 | 0,6942 | 0,6361 | 0,6907 | **0,6693** | 0,0281 | ±0,0348 |

Epoch berhenti: cold-start 23/12/19/16/23, scaffold 17/12/14/16/15.

Dua perubahan terhadap angka 3 seed di tabel 8.3, dan keduanya penting dengan
cara yang berlawanan.

1. **Sebaran cold-start menyempit hampir separuh** (sd 0,0366 → 0,0187) dan
   meannya turun 0,0068 ke 0,7340. Penyebabnya terbaca langsung di per-seed:
   pada sweep 3 seed, seed 43 mendarat di 0,6986 sementara 42 dan 44 di atas
   0,761, jadi sd-nya didominasi satu *outlier* di salah satu ujung. Dengan 5
   seed, empat di antaranya berkumpul di 0,710–0,735 dan hanya seed 42 (0,7625)
   menonjol. Jadi sd 0,0366 bukan sebaran sejatinya; ia **estimasi sd dari n=3**,
   yang sendirinya berderau. Itu justru memperkuat butir 8 daripada
   melemahkannya: dengan n=3 bahkan *sebarannya* tidak terukur andal.
2. **Sebaran scaffold melebar 1,7×** (sd 0,0167 → 0,0281) dan rentangnya
   0,0581. Jadi kesimpulan 8.3 butir 3 — "masalahnya spesifik pada cold-start,
   scaffold tereproduksi" — **tidak bertahan pada n=5**. Kedua split entitas
   berderau, dan scaffold-lah yang sekarang punya CI terlebar (±0,0348).

Yang tidak berubah adalah akibatnya bagi perbandingan literatur. Jarak
cold-start ke GMPNN-CS (0,7748) adalah 0,0408 dan ke SA-DDI (0,7914) adalah
0,0574; CI ±0,0232 kini **lebih sempit** daripada keduanya, sehingga pada n=5
model ini dapat dinyatakan **di bawah** kedua angka itu — bukan setara. Catatan
pembatas §8.3 tetap berlaku: protokol SA-DDI/GMPNN-CS berbeda (multi-kelas,
split Jaccard ECFP4), jadi yang dapat disimpulkan adalah "tidak ada dasar untuk
mengklaim setara", bukan sebuah peringkat yang sah.

Satu pengukuran yang **tidak** ikut diperoleh dari sweep ini: ekspor ONNX gagal
pada ketiga belas run karena *image* Kaggle tidak memuat `onnxscript`
(`onnx_fp32_ok = false` di setiap `summary.json`). Itu celah lingkungan, bukan
cacat kode — jalur ekspor yang sama lolos secara lokal di §3 — dan sengaja tidak
ditambal di tengah sweep supaya ketiga belas run berjalan pada lingkungan yang
identik. Angka INT8/FP32 §3 karenanya tetap berasal dari artefak lama, dan
*checkpoint* sweep ini belum punya padanan ONNX-nya.

Sebaran F1 scaffold layak disebut terpisah: sd 0,0673 atas mean 0,4403 (recall
sd 0,0723 atas mean 0,3306), jadi F1 pada potongan 0,5 bawaan berderau **3,4×
lebih besar** daripada AUROC-nya. Itu penegasan empiris atas butir 19: pada
split entitas, F1 yang ambangnya tak pernah ditala bukan hanya pesimistis, ia
juga tidak stabil antar-seed.

#### 8.3.2 Random split, 3 seed: 0,9640 ± 0,0007 — dan masih terpotong batas epoch

Butir 2 menyisakan satu run yang belum dilatih ulang. Sekarang sudah, dengan
protokol yang sama (seed 42/43/44, `--epochs 60 --patience 10`):

| Split | 42 | 43 | 44 | mean | sd | epoch berhenti |
|---|---:|---:|---:|---:|---:|---|
| random | 0,9632 | 0,9644 | 0,9642 | **0,9640** | 0,0007 | 60 / 60 / 60 |

Dua hal yang harus dibaca bersamaan.

**Sebarannya praktis nol** (sd 0,0007; sd cold-start 27× lebih lebar). Itu
konsisten dengan §1: pada split random sebagian besar sinyalnya adalah pintasan
derajat obat, dan pintasan itu sama untuk setiap seed, jadi tidak ada ruang bagi
seed untuk mengubah jawabannya. Reproducibility yang nyaris sempurna di sini
bukan tanda model yang stabil, melainkan tanda tugas yang mudah.

**Ketiga run berhenti karena batas epoch, bukan karena *early stopping*.** 60
dari 60 pada ketiga seed, val AUROC masih naik di epoch terakhir. Jadi 0,9640
adalah **batas bawah pada 60 epoch**, bukan angka konvergen, dan tetap tidak
boleh dipakai sebagai angka utama — bukan karena besarnya, tetapi karena §1
sudah menunjukkan baseline derajat-saja mencapai 0,8733 pada split yang sama.
Melatih lebih lama hanya akan menaikkan angka yang sudah diketahui sebagian
besar bukan kimia.

Angka 0,9493 yang selama ini dikutip berasal dari run 30 epoch satu seed.
Selisih +0,0147 terhadap sweep ini sepenuhnya berasal dari jumlah epoch, bukan
dari perbaikan kode audit: ukuran split random tidak berubah sama sekali oleh
`_merge_structural_twins` (38.488 baris uji sebelum dan sesudah, §4).

### 8.4 Model yang DILAYANI bukan model yang diukur — dan tidak pernah diuji

Temuan ini muncul dari pertanyaan sederhana: *checkpoint* mana yang sebenarnya
menjawab permintaan pengguna? Jawabannya ada di `api/app.py:23-26`:

```python
_CKPT_CANDIDATES = [os.environ.get("DDI_CHECKPOINT"),
                    runs_kaggle/random/best_model.pt,
                    models/best_model.pt]
```

Dengan mengimpor `api.app` secara langsung, `MODEL_CHECKPOINT` ternyata
*resolve* ke **`runs_kaggle/random/best_model.pt`** — model split **random**.
Berkasnya memang berbeda dari yang memproduksi setiap angka generalisasi di
dokumen (md5: random `4b85619791058f123fabf10c84f2667a`, cold_start
`5a0d125b7d1244baf38a4f593f0fe908`, scaffold `df7d05cdab32024621edcf0ee5126578`,
`models/best_model.pt` `ec8f2c09e82fdbb64befa6782ad5551d` dari 16 September).

Artinya: **tidak ada seorang pun yang pernah mengukur model yang dilayani pada
split entitas.** Satu-satunya skor yang pernah dipublikasikan untuknya adalah
0,9493 — angka random-split yang §1 sudah tetapkan sebagai pintasan derajat obat.

Pengukuran pertama (`runs_kaggle/served_checkpoint_eval.json`):

| Test set | *Checkpoint* yang dilayani (random) | *Checkpoint* milik split itu |
|---|---|---|
| random (n=38.488) | AUROC 0,9492 | 0,9492 (sama) |
| cold_start (n=3.333) | **AUROC 0,9612** | 0,7590 |
| scaffold (n=10.923) | **AUROC 0,9636** | 0,6605 |

Angka itu terlihat seperti kabar baik yang spektakuler — model yang dilayani
seolah mengalahkan model khusus cold-start sebesar +0,20 AUROC. Ia bukan kabar
baik. Penyebabnya diukur di `runs_kaggle/served_overlap.json`: **89,83% pasangan
test cold_start (2.994/3.333) dan 89,57% pasangan test scaffold (9.784/10.923)
berada di dalam train/val model random itu sendiri.** Split entitas dibangun
dengan mem-partisi *obat*, bukan *pasangan*, sehingga mayoritas pasangannya
adalah baris yang pernah dilatih oleh model random. Yang diukur adalah hafalan.

Sisa yang bersih pun tidak menyelamatkannya
(`runs_kaggle/served_clean_eval.json`, hanya pasangan yang betul-betul belum
pernah dilihat, dibandingkan berpasangan pada baris yang sama):

| Sisa bersih | *Checkpoint* yang dilayani | *Checkpoint* milik split |
|---|---|---|
| cold_start (n=339) | AUROC 0,9513 | 0,7517 |
| scaffold (n=1.139) | AUROC 0,9549 | 0,6776 |

Mengapa model yang dilayani tetap 0,95 pada pasangan yang belum pernah dilihat?
`runs_kaggle/served_drug_overlap.json` menjawabnya dengan tegas: **339/339
pasangan cold_start dan 1.139/1.139 pasangan scaffold masih punya KEDUA obatnya
dikenal model random** (155/155 dan 306/306 obat berbeda, semuanya obat train).
Nol pasangan yang satu obatnya baru, nol yang dua obatnya baru. Model random
melatih 1.705 dari 1.706 obat di dataset, jadi pintasan identitas/derajat obat
dari §1 tetap utuh di seluruh sisa bersih. Pasangannya baru; obatnya tidak.
Inilah yang membuat perbandingan itu bukan perbandingan generalisasi: model
cold-start tidak pernah melihat obat-obat tersebut **sama sekali**, model yang
dilayani melihat semuanya.

**Satu obat yang ditawarkan API tidak pernah ada di data latih.**
`data/drugs_database.json` ternyata hanya memuat **20 obat** (bukan 1.706 —
angka itu milik dataset latih), dan audit integritasnya memberi: 0 SMILES tak
terparsing, 0 nama duplikat, 0 struktur duplikat. Namun pencocokan terhadap
dataset latih memberi dua lapis hasil. Secara nama, **20 dari 20 tidak cocok**
— dataset memakai ID DrugBank (`DB00899`, `DB00178`, …), bukan nama generik,
jadi pencocokan nama tidak bermakna di sini. Secara struktur kanonik tepat, 8
tidak cocok (Clopidogrel, Digoxin, Diltiazem, Lisinopril, Methotrexate,
Omeprazole, Simvastatin, Tramadol) — perbedaan garam/stereokimia. Pada level
kerangka InChIKey (14 karakter pertama), **19 dari 20 cocok dan hanya
Lisinopril tidak ada sama sekali** di antara 1.672 kerangka dataset. Jadi untuk
Lisinopril, model yang dilayani benar-benar bekerja induktif, dan satu-satunya
ekspektasi yang sah untuknya adalah 0,7408 ± 0,0366 — bukan 0,9493 yang
dipajang. Delapan obat dengan struktur tidak identik juga berarti graf yang
diumpankan ke model bukan graf yang dilatihkan, walau kerangkanya sama.

**Verdict.** Melayani *checkpoint* random bukan bug — untuk 19 dari 20 obat yang
ditawarkan, model bekerja secara transduktif dan itu memang regime demo yang
benar. Bug-nya adalah **tidak ada satu baris pun di
kode atau dokumen yang menyatakan batas ini**, sementara angka 0,9493 dipajang
sebagai performa produk. Pengguna yang memasukkan obat di luar daftar — atau
pembaca yang menyimpulkan "model ini 95% akurat" — akan tertipu oleh dua order
pintasan sekaligus.

Perbaikan yang dikirim: blok komentar normatif di `api/app.py` tepat di atas
`_CKPT_CANDIDATES`, yang menyatakan apa yang boleh dan tidak boleh diklaim dari
*checkpoint* ini, menyebut 89,8% tumpang tindih dan 339/339 pasangan
dua-obat-dikenal, serta menetapkan 0,7590 (3 seed: 0,7408 ± 0,0366) sebagai
ekspektasi jujur untuk obat yang belum pernah dilihat. Rekomendasi lanjutan yang
**tidak** dikerjakan audit ini (perubahan produk, bukan perbaikan cacat):
layani *ensemble* 3-seed cold-start untuk pasangan yang mengandung obat di luar
himpunan latih. Rekomendasi kedua — menampilkan regime pada respons — dikerjakan
dan dijelaskan di bawah.

### 8.5 Respons API kini menyatakan regime-nya sendiri (diperbaiki)

Temuan §8.4 punya konsekuensi yang bisa diperbaiki dalam kode. Klien yang
menerima `probability = 0,93` tidak punya cara tahu apakah angka itu datang dari
pasangan yang model memang pernah latih (AUROC ~0,9493, sebagian besar hafalan)
atau dari obat yang belum pernah dilihatnya (AUROC 0,7408 ± 0,0366). Angkanya
identik; ketidakpastiannya beda hampir dua kali lipat. Respons lama menyembunyikan
perbedaan itu sepenuhnya.

`data/build_served_training_scope.py` mencatat himpunan molekul yang
*checkpoint* terlayani benar-benar latih, dikunci pada 14 karakter pertama
InChIKey (blok kerangka — mengabaikan stereokimia dan bentuk garam, kunci yang
sama dipakai `tests/test_drug_database_integrity.py`). Hasilnya
`data/served_training_scope.json`: **1.671 kerangka** dari fold train+val split
random, dengan 15 SMILES yang RDKit tidak bisa kunci dilewati.

`prediction_regime(smiles1, smiles2)` di `api/app.py` membaca himpunan itu dan
mengembalikan salah satu dari tiga nilai: `transductive` (kedua obat dikenal),
`partially_inductive` (satu obat baru), `inductive` (dua obat baru), beserta
`unseen_drugs`, `expected_auroc`, `expected_auroc_sd`, dan catatan yang
menyebut angka yang berlaku. Blok ini masuk ke setiap respons prediksi sebagai
kunci `regime`.

Dua keputusan desain yang dipaku tes: SMILES yang tidak bisa diparsing dihitung
sebagai **belum pernah dilihat**, bukan dikenal — sebuah molekul yang
featuriser-nya sendiri tidak bisa baca tidak boleh dilaporkan sebagai obat yang
model kenal; dan fungsinya simetris, karena prediktornya komutatif
(`f(A,B) ≡ f(B,A)`, §5) sehingga regime pun harus begitu. Bila artefak
cakupannya hilang, regime dilaporkan `unknown` dengan perintah pembangunannya,
bukan diam-diam dianggap transduktif.
`tests/test_api_reports_prediction_regime.py` (10 tes) memaku ketiga regime,
simetri, penanganan SMILES rusak, dan bahwa AUROC transduktif memang lebih
tinggi dari yang induktif — kalau keduanya sama, tidak ada yang perlu
dilaporkan.

### 8.6 Pasangan dengan obat baru kini dilayani ansambel cold-start (diperbaiki)

Melaporkan regime saja masih menyajikan angka yang salah; ia hanya memberi
label jujur pada angka itu. Bagian §11.2 sudah mengukur model mana yang benar
untuk regime induktif: *bag* 3 seed cold-start mencapai AUROC **0,7686** di
test cold-start, melawan 0,7614 untuk seed 42 tunggal dan 0,7243 untuk
ECFP4+XGBoost (selisih *bag* vs XGBoost +0,0443 [0,0299; 0,0587], *bootstrap*
berpasangan B=2000). Itu kemenangan termurah yang audit ini temukan, dan
*checkpoint*-nya sudah ada di repositori.

`api/app.py` sekarang merutekan berdasarkan regime, bukan hanya melaporkannya.
`COLD_START_ENSEMBLE_PATHS` menamai tiga seed (`runs_kaggle/cold_start`,
`runs_kaggle/robustness/cold_start_s43`, `runs_kaggle/robustness/cold_start_s44`),
`load_cold_start_ensemble()` memuatnya sekali, dan
`cold_start_ensemble_probability()` mengembalikan rata-rata beserta probabilitas
tiap anggota. Bila `regime["unseen_drugs"]` bukan nol, `stage1_predict()`
memakai *bag* itu dan menandai `stage1_backend = "gnn_fp32_cold_start_bag3"`;
pasangan transduktif tetap dilayani *checkpoint* random seperti sebelumnya,
karena untuk dua obat yang dikenal itu memang pilihan yang benar.

Respons induktif juga memuat `regime["ensemble_member_probs"]`, yaitu
probabilitas ketiga seed. Alasannya ada di §8.3: sebaran antar-seed 5,6× lebih
lebar dari yang pernah didokumentasikan (sd 0,0366 pada *patience* 10 vs 0,0065
yang dilaporkan dengan *patience* 4). Menyembunyikan anggotanya berarti
menyembunyikan ketidakpastian itu dari klien; menampilkannya membuat seorang
dokter bisa melihat sendiri ketika ketiga seed tidak sepakat. Respons
transduktif tidak memuat kunci itu, karena di sana tidak ada ansambel.

Contoh nyata dari jalur yang sudah berjalan: aspirin dipasangkan dengan sebuah
molekul di luar himpunan latih menghasilkan `stage1_backend =
"gnn_fp32_cold_start_bag3"`, probabilitas *bag* 0,1238, dan anggota
**[0,0958; 0,0906; 0,1850]**. Seed ketiga hampir dua kali lipat dua yang lain
pada pasangan yang sama. Itulah sebaran §8.3 dalam satu permintaan tunggal, dan
itulah alasan ketiga angka ikut dikirim alih-alih hanya rata-ratanya.

Kegagalan ditangani konservatif: bila satu *checkpoint* hilang atau inferensi
ansambel gagal, fungsinya mengembalikan `(None, [])`, mencetak peringatan ke
stderr, dan jalur lama mengambil alih — lebih baik melayani angka transduktif
yang sudah dilabeli jujur daripada rata-rata setengah jadi. Atribusi atom
diambil dari anggota pertama (gradien tidak bisa dirata-ratakan lintas bobot
yang berbeda secara bermakna), tetapi probabilitas yang dilaporkan selalu
probabilitas *bag* — angka itulah yang diukur §11.2.

`tests/test_api_routes_unseen_drugs_to_ensemble.py` (10 tes) memaku bahwa
ketiga seed berbeda dan ada di disk, bahwa ansambel bukan *checkpoint* yang
dilayani (kalau sama, tidak ada perutean), bahwa pasangan transduktif memakai
`gnn_fp32` sementara pasangan dengan satu obat baru memakai
`gnn_fp32_cold_start_bag3`, bahwa perutean tetap komutatif, bahwa *bag* benar
rata-rata anggotanya sampai 1e-9, dan bahwa ketiga seed tidak menghasilkan
angka identik sampai 6 desimal — tiga seed yang sepakat sempurna berarti bobot
yang sama dimuat tiga kali.

Ini menutup butir 12 pada daftar prioritas sepenuhnya.

### 8.7 Mengkalibrasi ansambel justru merusaknya (koreksi atas §7.6)

§7.6 menyalakan kalibrator Platt §7.5 di `api/app.py`. Satu jam kemudian
pengukuran menunjukkan bahwa kalibrator itu adalah peta yang **salah** untuk
jalur yang dilayani §8.6: koefisien cold-start §7.5 dipasang pada *checkpoint*
seed 42 tunggal, sementara §8.6 menjawab pasangan obat-baru dengan rata-rata
tiga seed. Merata-ratakan tiga model yang berbeda pendapat menarik probabilitas
ke tengah, sehingga sebaran *bag* lebih rapat daripada sebaran seed mana pun —
dan peta yang dipasang pada sebaran yang lebih tajam tidak berlaku di situ.

`data/fit_bag_calibration.py` memasang kalibrator pada validasi cold-start
(n=2.534) dan mengukurnya pada test (n=3.333); hasilnya di
`runs_kaggle/calibration_bag3.json`:

| Varian | Brier | ECE | maxCE | AUROC |
|---|---|---|---|---|
| seed 42 mentah (yang diukur §7.5) | 0,2248 | 0,1408 | 0,2982 | 0,7590 |
| seed 42 + Platt (yang dikirim §7.6) | 0,2089 | 0,0803 | 0,1427 | 0,7590 |
| **ansambel 3 seed, mentah (yang dilayani §8.6)** | **0,1995** | **0,0623** | **0,1169** | **0,7722** |
| ansambel + Platt seed 42 | 0,2015 | 0,0756 | 0,1358 | 0,7722 |
| ansambel + Platt-nya sendiri | 0,2011 | 0,0715 | 0,1058 | 0,7722 |
| ansambel + isotonic-nya sendiri | 0,2029 | 0,0732 | 0,1602 | 0,7692 |

Dua hal terbaca sekaligus — **keduanya berlaku pada split cold-start, dan §8.8
menunjukkan yang kedua tidak berlaku pada scaffold**. Pertama,
**mem-*bagging* seed membeli kalibrasi
lebih banyak daripada mengkalibrasi**: ECE mentah ansambel (0,0623) lebih baik
daripada hasil terbaik Platt pada seed tunggal (0,0803), dan Brier-nya (0,1995)
lebih baik daripada semuanya — padahal AUROC-nya juga naik ke 0,7722. Kedua,
**menumpuk kalibrator apa pun di atas ansambel memperburuknya**, termasuk
kalibrator yang dipasang pada ansambel itu sendiri. Simpangan antar-seed
rata-rata 0,1076 per pasangan; penyusutan sebesar itu sudah merupakan
kalibrasi, dan Platt di atasnya hanya menggeser ulang distribusi yang sudah
benar.

Perbaikan: `BAGGED_BACKENDS` di `api/app.py`,
`calibrate_probability(prob, regime, backend=None)` mengembalikan `None` untuk
*backend* yang sudah di-*bagging*, dan blok `calibration` pada jalur itu
melaporkan `method = "seed_bagging"` dengan rata-rata ansambel sebagai angka
terkalibrasinya sendiri plus catatan yang menyebut 0,0623 dan §8.7. Jalur seed
tunggal (transduktif) tetap memakai Platt.

Satu bonus terukur: laju positif pita `"Safe"` pada cold-start turun dari
**31,9 %** (seed 42) ke **27,0 %** di bawah ansambel, dan pangsa test yang
masuk pita itu turun dari 50,7 % ke 42,4 %. Itu pengurangan pertama pada angka
tersebut yang dihasilkan audit ini — §7.5 sudah membuktikan tidak ada kalibrator
yang bisa menggesernya, karena memang bukan masalah kalibrasi melainkan masalah
daya pisah. Jadi perbaikannya datang dari model yang lebih baik, persis seperti
yang diramalkan §7.5. Masih 27 % terlalu tinggi untuk kata "Safe".

`tests/test_bag_path_is_not_recalibrated.py` (9 tes) memaku tiap arah: ansambel
mentah mengalahkan seed tunggal pada Brier dan ECE, setiap varian terkalibrasi
dari ansambel **lebih buruk** daripada ansambel mentah, ansambel mentah
mengalahkan ECE 0,0803 yang dicapai Platt pada seed tunggal, simpangan
antar-anggota > 0,01, jalur ansambel dilayani tanpa kalibrator, dan
`calibrate_probability` menolak *backend* yang sudah di-*bagging*.

Pelajaran metodologisnya pantas dicatat: §7.6 dikirim dengan tes yang semuanya
lulus, dan tetap salah. Tes itu memverifikasi bahwa kalibrator diterapkan
dengan benar, bukan bahwa kalibrator **yang benar** diterapkan. Yang
menangkapnya adalah pengukuran ulang pada jalur yang sebenarnya dilayani, bukan
tes.

### 8.8 Kesimpulan §8.7 berlaku per split, bukan sebagai aturan umum (koreksi atas §8.7)

§8.7 menyimpulkan bahwa penyusutan antar-seed "adalah" kalibrasinya, sehingga
kalibrator kedua hanya merusak. Kalimat itu terbaca seperti aturan umum tentang
ansambel. Menjalankan skrip yang sama pada split **scaffold**
(`data/fit_bag_calibration_scaffold.py` → `runs_kaggle/calibration_bag3_scaffold.json`,
dipasang pada validasi n=4.560, diukur pada test n=10.979) membalik separuh
kesimpulan itu:

| Varian | Brier | ECE | maxCE | AUROC |
|---|---|---|---|---|
| seed 42 mentah | 0,2526 | 0,1537 | 0,2381 | 0,6605 |
| ansambel 3 seed, mentah | 0,2272 | 0,1142 | 0,1993 | 0,6983 |
| ansambel + Platt seed 42 | 0,2116 | 0,0253 | 0,0548 | 0,6983 |
| **ansambel + Platt-nya sendiri** | **0,2112** | **0,0244** | 0,0746 | 0,6983 |
| ansambel + isotonic-nya sendiri | 0,2179 | 0,0586 | 0,1605 | 0,6954 |

Perbandingan langsung kedua split:

| | cold-start (n=3.333) | scaffold (n=10.979) |
|---|---|---|
| ECE seed 42 mentah | 0,1408 | 0,1537 |
| ECE ansambel mentah | 0,0623 | 0,1142 |
| ECE ansambel + Platt sendiri | 0,0715 (**lebih buruk**) | 0,0244 (**4,7× lebih baik**) |
| simpangan antar-seed | 0,1076 | 0,0871 |

Yang berlaku pada **kedua** split: mem-*bagging* menaikkan AUROC (0,7590 →
0,7722 dan 0,6605 → 0,6983) dan memperbaiki kalibrasi mentah. Yang **tidak**
berlaku di kedua-duanya: bahwa *bagging* menyelesaikan pekerjaan kalibrasi. Pada
scaffold ansambel masih menyimpan bias sistematis yang Platt hapus hampir
seluruhnya; simpangan antar-seed di situ lebih kecil (0,0871 vs 0,1076), jadi
penyusutannya memang lebih sedikit, dan sisanya masih perlu dipetakan.

Jadi keputusan di `api/app.py` tetap benar — jalur yang dilayani §8.6 adalah
ansambel **cold-start**, dan untuk split itu "mentah" memang pilihan terbaik
yang terukur. Yang dikoreksi di sini adalah *alasannya*: itu temuan
per-split, bukan sifat ansambel. Bila suatu hari ansambel scaffold ikut
dilayani, ia harus melewati Platt.

`tests/test_bag_calibration_is_split_dependent.py` (13 tes) memaku kedua
bagian: apa yang berlaku di kedua split (AUROC naik, kalibrasi mentah membaik,
Platt mempertahankan AUROC sampai 1e-12, anggota benar-benar berbeda) dan di
mana keduanya berlawanan — tanda selisih `ECE(Platt) − ECE(mentah)` wajib
positif pada cold-start dan negatif pada scaffold. Tes itu juga menuntut §8.8
ada di laporan dan menuntut komentar di atas `BAGGED_BACKENDS` menyebut split
tempat keputusan itu diukur, supaya pembaca kode berikutnya tidak membacanya
sebagai aturan umum.

### 8.9 Artefak ONNX yang dikirim berasal dari model yang tidak pernah diukur (diperbaiki)

Temuan ini dimulai dari HYG-02 — catatan kecil bahwa
`models/molecular_gnn_ddi_int8.onnx` rusak — dan berakhir pada sesuatu yang jauh
lebih besar: **kedua** artefak ONNX di `models/` ternyata bukan turunan dari
*checkpoint* mana pun yang diukur laporan ini.

Caranya langsung. Inisialisator graf ONNX (59 tensor pada graf FP32)
dicocokkan satu per satu terhadap setiap *checkpoint* di repositori dengan
`np.allclose(atol=1e-6)`:

| Checkpoint | Tensor cocok |
|---|---|
| `models/best_model.pt` | **33/33** |
| `runs_kaggle/random/best_model.pt` | 0/33 |
| `runs_kaggle/cold_start/best_model.pt` | 0/33 |
| `runs_kaggle/scaffold/best_model.pt` | 0/33 |
| 5 *checkpoint* `runs_kaggle/robustness/*` | 0/33 masing-masing |

Jadi `models/molecular_gnn_ddi.onnx` dan saudara INT8-nya berasal dari
`models/best_model.pt`, sebuah berkas yang **tidak** cocok dengan satu pun
*run* yang punya angka di dokumen mana pun. Berkas itu lalu diskor langsung
(`runs_kaggle/orphan_served_onnx_checkpoint.json`):

| Split uji | AUROC artefak terkirim | AUROC run terukur | Selisih |
|---|---|---|---|
| random (n=38.488) | **0,5728** | 0,9493 | −0,3765 |
| cold_start (n=3.333) | **0,5443** | 0,7590 | −0,2147 |
| scaffold (n=10.979) | **0,5854** | 0,6605 | −0,0751 |

Nilainya hampir sama dengan koin. *Recall*-nya 0,88 pada random dan cold_start,
artinya model itu menjawab "berinteraksi" untuk nyaris semua pasangan.

Yang membuatnya berbahaya bukan keberadaan berkas itu, melainkan posisinya di
`api/app.py`: berkas tadi adalah **pilihan terakhir yang diam** dalam
`_CKPT_CANDIDATES`, dan `.gitignore:18` (`runs_kaggle/*/best_model.pt`),
`:21` (`models/*.pt`) serta `:22` (`models/*.onnx`) membuat keduanya *untracked*.
Jadi *checkpoint* mana yang dipakai adalah sifat mesin, bukan sifat repositori.
Di mesin yang kebetulan tidak punya `runs_kaggle/random/best_model.pt` — mesin
penguji, kontainer bersih, komputer dosen yang baru *clone* — API tetap
menjawab, tanpa peringatan, dari model nilai koin, sementara setiap dokumen
menjanjikan 0,9493.

Perbaikannya asimetris dengan sengaja: `models/best_model.pt` dikeluarkan dari
rantai *fallback* otomatis, tetapi tetap bisa dipakai bila seorang operator
menyebutnya eksplisit lewat `DDI_CHECKPOINT`. Komentar di atas
`_CKPT_CANDIDATES` kini memuat 0,5728 dan nama artefak pengukurannya, supaya
pembaca kode berikutnya tahu alasannya tanpa membuka laporan ini.

Kedua artefak ONNX juga **diekspor ulang** dari `runs_kaggle/random/best_model.pt`
(jalur `dynamo=True`, `models/molecular_gnn_ddi.onnx` 847,1 KB dengan paritas
PyTorch maks |Δ| = 3,25e-06, `models/molecular_gnn_ddi_int8.onnx` 523,0 KB
dengan *drift* 0,0152 terhadap FP32). Hasilnya, dua hal berubah sekaligus:

1. **Provenans terbalik.** Pencocokan inisialisator yang sama sekarang berbunyi
   33/33 untuk `runs_kaggle/random/best_model.pt` dan **0/33** untuk
   `models/best_model.pt` — artefak yang dikirim akhirnya adalah model yang
   diukur.
2. **HYG-02 tertutup.** Berkas INT8 yang sebelumnya gagal dimuat
   (`Node (node_linear_7_MatMul_quant) Op (MatMulInteger) [ShapeInferenceError]`)
   kini membuka normal di onnxruntime 1.32.0. Kerusakannya memang sisa graf
   *jit-traced* yang lama, persis seperti dugaan §3.

Catatan: artefak lama disalin ke luar repo sebelum ditimpa, karena
`models/*.onnx` *untracked* sehingga `git` tidak bisa memulihkannya.

Karena berkas INT8 baru pertama kali bisa dimuat, nilainya pada pasangan
**nyata** juga baru pertama kali bisa diukur. Ini penting: paritas pada satu
pasangan dummy `torch.randn` tidak menjawab apa pun tentang kuantisasi, sebab
galat INT8 bergantung pada distribusi aktivasi yang sesungguhnya. Pengukuran
pada 400 pasangan uji per split (`runs_kaggle/shipped_onnx_real_scores.json`):

| Split (n=400) | AUROC PyTorch | AUROC ONNX FP32 | AUROC ONNX INT8 | maks \|Δ\| FP32 vs PyTorch | maks \|Δ\| INT8 vs FP32 | rerata \|Δ\| INT8 |
|---|---|---|---|---|---|---|
| random | 0,9668 | 0,9668 | 0,9672 | 2,32e-06 | 0,0303 | 0,0036 |
| cold_start | 0,9488 | 0,9488 | 0,9484 | 2,09e-06 | 0,0418 | 0,0046 |
| scaffold | 0,9460 | 0,9460 | 0,9462 | 1,73e-06 | 0,0393 | 0,0029 |

Dua kesimpulan terpisah. Pertama, graf FP32 **adalah** model yang dilayani:
selisih maksimumnya 1,7–2,3e-06, yaitu batas presisi float32, bukan perbedaan
model. Kedua, kuantisasi INT8 aman pada data nyata — laju *flip* label tertinggi
hanya 0,0075 (3 dari 400 pasangan) pada ambang 0,5 di cold_start, 0,005 di
random, dan **0,0** di seluruh ambang untuk scaffold.

Peringatan cakupan yang wajib dibaca bersama tabel di atas: angka itu adalah
*checkpoint* random yang dilayani, diskor pada cuplikan uji ketiga split, dan
§8.4 sudah mengukur bahwa 89,8% pasangan uji split entitas berada di
*train*/*val* model random itu sendiri. Jadi tabel ini mengukur **kesetiaan
kuantisasi**, bukan generalisasi ke obat baru. Nilai generalisasi yang sah tetap
0,7590 (cold_start) dan 0,6605 (scaffold) dari bagian 4.

Catatan cakupan: angka latensi §3.2 **tidak** tercemar. `bench_onnx_latency.py:16-18`
memakai `runs_kaggle/{random,scaffold,cold_start}/molecular_gnn_ddi.onnx`, dan
`runs_kaggle/latency_distribution.json` mencatat `model =
runs_kaggle/random/molecular_gnn_ddi.onnx` — bukan artefak yatim di `models/`.

Tes: `tests/test_served_checkpoint_is_a_measured_one.py` (18 kasus) memaku
pengukurannya (hampir-koin di ketiga split, selisih > 0,05 terhadap *run*
terukur), memaku bahwa berkas itu absen dari kandidat otomatis
(`app._CKPT_CANDIDATES[1:]`), bahwa *run* `runs_kaggle` tetap menjadi pilihan
otomatis, bahwa slot 0 tetap *override* `DDI_CHECKPOINT`, dan bahwa kode
menyebut angka pengukurannya. Empat kasus terakhir memaku **provenans**, bukan
sekadar kemampuan memuat: keduanya harus terbuka di ORT, graf FP32 harus memuat
33/33 tensor `runs_kaggle/random/best_model.pt`, dan **0** tensor
`models/best_model.pt`. Pembedaan ini penting karena ekspor ulang dari
*checkpoint* yang salah pun akan tetap memuat dan tetap lulus uji paritas
terhadap dirinya sendiri — hanya pencocokan bobot yang bisa menyatakan dari
*run* mana artefak itu berasal.

---

### 8.10 Ensemble yang disajikan diukur melalui jalur penyajiannya sendiri

Pelajaran §8.7 dicatat sebagai: §7.6 dikirim dengan seluruh tes hijau dan tetap
salah, karena tesnya membuktikan sebuah kalibrator diterapkan dengan *benar*,
bukan bahwa kalibrator yang *benar* yang diterapkan. Ensemble cold-start yang
disajikan punya bentuk paparan yang sama. `tests/test_api_routes_unseen_drugs_to_ensemble.py`
mengikat tiga jalur checkpoint, bahwa ketiganya berbeda, bahwa ketiganya ada,
dan bahwa satu panggilan mengembalikan rata-rata beserta anggotanya — tidak
satupun memberi skor. Bag yang dimuat dari berkas yang benar masih bisa
menyajikan probabilitas yang merosot jika jalur permintaan memfiturkan pasangan
secara berbeda dari pelatihan, dan tidak ada asersi struktural yang akan sadar.

`data/score_served_ensemble_path.py` memanggil `api.app.cold_start_ensemble_probability`
sendiri untuk **seluruh 3.333 pasangan uji cold-start, satu panggilan per
pasangan** persis seperti sebuah permintaan. Hasil (`runs_kaggle/served_ensemble_path_scores.json`):

| Besaran | Nilai |
| --- | --- |
| AUROC bag melalui jalur penyajian | **0,7722** |
| AUROC batched §8.7 | 0,7722 |
| Selisih | −3,9e-05 |
| Kegagalan penyajian | 0 dari 3.333 |
| AUROC anggota | 0,7590 / 0,7523 / 0,7463 |
| Simpangan antar-anggota rata-rata | 0,1076 |

Jadi jalur yang disajikan **adalah** jalur yang diukur, dan alasan bag itu
disajikan tetap berlaku di tempat ia disajikan: 0,7722 melampaui setiap
anggotanya, termasuk seed-42 0,7590 yang menjadi angka resmi cold-start.

**Jebakan subsampel yang harus dicatat.** Pengukuran pertama memakai 600
pasangan acak dan menghasilkan 0,7278 — selisih −0,0444 dari angka terbit, yang
terbaca seperti cacat penyajian serius. Menjalankan bag batched pada **600
pasangan yang sama** juga menghasilkan 0,7278. Jadi selisih itu murni
pengambilan sampel, bukan kode. AUROC pada split entitas bergerak sejauh itu
antar subsampel karena pasangan uji mengelompok menurut obat, sehingga
perbandingan di atas subset tidak bisa membedakan jalur penyajian yang rusak
dari undian yang buruk. Peringatan ini disimpan di dalam artefaknya dan diikat
oleh tes, supaya pembaca berikutnya tidak mengulangi kesimpulan yang salah itu.

`tests/test_served_ensemble_reproduces_its_measurement.py` (6 kasus) mengikat
kedua arahnya: seluruh 3.333 pasangan harus tercetak skor dengan nol kegagalan
(fungsi penyajian mengembalikan `(None, [])` secara senyap saat gagal, jadi
hitungan yang pendek berarti permintaan jatuh ke jalur lain tanpa berkata apa
pun), AUROC harus tetap 0,7722 dalam toleransi 0,002, bag harus tetap melampaui
setiap anggota, dan simpangan antar-anggota harus tetap di atas 0,05 — karena
§8.7 menyimpulkan simpangan itulah kalibrasi yang dibeli bag, dan bila ia
runtuh, keputusan untuk tidak menumpuk kalibrator di atasnya ikut kehilangan
dasarnya.

### 8.11 Setiap F1 dan akurasi yang diterbitkan adalah potongan 0,5 yang tidak pernah diukur

`src/utils.py:59` menetapkan `threshold=0.5`, dan **seluruh** pemanggil produksi
memakai nilai bawaan itu: `kaggle_train.py:72`, `train.py:49`, `train.py:79`,
`train.py:101`. Tidak ada satu pun tempat di repositori ini yang pernah memilih
ambang keputusan dari data.

Potongan 0,5 hanya benar bila sebuah probabilitas berarti apa yang ia katakan.
Bagian 7.5 sudah mengukur bahwa itu tidak berlaku pada *split* entitas —
scaffold ECE 0,1537 dengan skor Brier lebih buruk daripada penduga konstan.
Model yang tidak terkalibrasi lalu dipotong di 0,5 melaporkan artefak ambang,
bukan daya pisahnya sendiri. Itulah sebabnya F1 scaffold 0,4408 duduk begitu
jauh di bawah AUROC scaffold 0,6605.

`data/fit_decision_threshold.py` memasang ambang di tempat yang semestinya — di
*split* validasi — lalu menerapkannya ke uji, sehingga angkanya jujur dan bukan
oracle. Hasil (`runs_kaggle/decision_threshold.json`):

| Split | AUROC uji | F1 @0,5 | Ambang validasi | F1 @ambang | Δ F1 | Δ akurasi |
|---|---|---|---|---|---|---|
| random (n=38.488) | 0,9493 | 0,8769 | 0,55 | 0,8772 | **+0,0002** | +0,0025 |
| cold_start (n=3.333) | 0,7590 | 0,6658 | 0,16 | 0,7136 | **+0,0478** | −0,0207 |
| scaffold (n=10.979) | 0,6605 | 0,4691 | 0,18 | 0,5632 | **+0,0941** | −0,0587 |

Tiga hal yang dibaca dari tabel itu.

Pertama, 0,5 memang ambang yang tepat pada *split* random — menalanya hanya
membeli 0,0002 F1. Itu konsisten dengan 7.5: random terkalibrasi (ECE 0,0316),
jadi 0,5 tidak perlu diperbaiki. Konsistensi ini sekaligus menjadi kontrol:
metodenya tidak membeli apa pun ketika tidak ada yang bisa dibeli.

Kedua, pada *split* entitas ambang gunanya jatuh ke 0,16 dan 0,18 — jauh di
bawah 0,5. Arah itu berarti model secara sistematis **meremehkan** probabilitas
untuk obat yang belum pernah dilihatnya. F1 scaffold yang diterbitkan karena itu
mengecilkan modelnya sendiri sebesar 0,0941, kenaikan relatif 20%.

Ketiga, kenaikan F1 itu **dibayar dengan akurasi** (−0,0207 dan −0,0587), karena
ambang rendah menaikkan laju positif prediksi dari 0,2199 menjadi 0,4909 pada
scaffold. Audit tidak memutuskan mana yang harus dipilih sebuah alat penyaring
klinis; yang audit tuntut adalah pertukaran itu tercatat dengan angka, bukan
tersembunyi di balik nilai bawaan sebuah parameter.

Ambang yang dipasang di validasi juga **berpindah** dengan baik: oracle uji
berada di 0,09 untuk kedua *split* dan hanya menyisakan 0,0118 (cold_start) dan
0,0305 (scaffold) F1 di atas pilihan validasi. Pemindahan itu tidak dijamin,
karena *split* entitas memisah obat dan bukan pasangan, sehingga laju positif
validasi dan uji berbeda tajam: cold_start 0,3453 lawan 0,5020, scaffold 0,5675
lawan 0,4147. Perbedaan itulah mekanisme di balik F1 validasi yang terlihat
ganjil (0,5848 pada cold_start di ambangnya sendiri), dan perlu diingat bahwa
*early stopping* membaca himpunan validasi yang sama.

Konsekuensi pelaporan yang paling penting: **F1 dan akurasi pada ambang yang
tidak pernah dipilih tidak bisa dibandingkan dengan angka literatur**, karena
pekerjaan ini membandingkan satu titik operasi arbitrer dengan titik operasi
yang mungkin sudah ditala pihak lain. AUROC tidak tersentuh persoalan ini dan
karena itu tetap satu-satunya angka Stage 1 yang layak dibandingkan lintas
makalah.

`tests/test_decision_threshold_is_measured.py` (12 kasus) mengikat temuan ini
dari kedua arah: bahwa ambang bawaan `src/utils.py` masih 0,5 sehingga laporan
ini masih menggambarkan kode yang berjalan, bahwa menala tidak membeli apa pun
di random, bahwa ia membeli >0,04 F1 di kedua *split* entitas, bahwa kenaikan
itu selalu dibayar akurasi, bahwa ambang validasi masih berpindah ke oracle, dan
bahwa celah laju positif validasi–uji masih di atas 0,1.

### 8.12 Celah ambang itu bias model, bukan prior data

Potongan optimal 0,16 dan 0,18 dari §8.11 punya bacaan yang tidak bersalah:
kalau set uji entitas memang memuat lebih sedikit positif, ambang rendah hanya
mengoreksi prior yang jujur dan tidak ada yang rusak pada modelnya.
`data/probe_probability_shift.py` memisahkan dua bacaan itu. Kalau yang bergeser
adalah **label**, rata-rata probabilitas yang diprediksi akan mengikuti *base
rate* setiap set. Kalau yang bergeser adalah **skor**, prediksi rata-rata
merosot di test sementara *base rate*-nya tidak ikut.

Hasilnya (`runs_kaggle/probability_shift.json`) jelas ke satu arah:

| Split | Pergeseran skor train→test | Pergeseran label train→test | Putusan |
|---|---|---|---|
| random | +0,0013 | −0,0007 | label (yakni tidak ada yang bergeser) |
| cold_start | **−0,0966** | −0,0109 | skor, ~9× label |
| scaffold | **−0,2441** | −0,1022 | skor, ~2,4× label |

Pada split random tidak ada yang bergeser — itu kontrolnya, dan sekaligus alasan
ambang 0,5 praktis optimal di sana (§8.11). Pada kedua split entitas model
menekan molekul yang secara struktur tidak dikenalnya ke arah kelas negatif,
jauh melebihi apa yang dibenarkan oleh labelnya. Di test scaffold rata-rata
probabilitasnya 0,2757 sementara 41,5% pasangan benar-benar berinteraksi.

Bentuk paling tajamnya adalah angka pada pasangan yang **benar** berinteraksi:

| Split | Rata-rata probabilitas pada positif sejati (train) | Pada positif sejati (test) |
|---|---|---|
| cold_start | 0,8465 | 0,5970 |
| scaffold | 0,6947 | **0,3670** |

Pada scaffold, interaksi sejati rata-rata mendapat 0,3670 — di bawah batas 0,4,
sehingga logika band yang dikirim (`src/utils.py`) melabeli interaksi nyata
rata-rata sebagai "Safe". Ini melengkapi §7.5 dengan mekanismenya: tidak ada
kalibrator yang menyelamatkan band itu karena yang rusak bukan skala
probabilitasnya, melainkan posisi seluruh distribusi skor untuk obat yang tidak
dikenal. Urutannya tetap benar (positif masih melampaui negatif di setiap
split, konsisten dengan AUROC 0,7590 dan 0,6605), jadi ini pergeseran, bukan
hilangnya daya pisah.

Dua hal yang ikut terkonfirmasi di sepanjang pengukuran ini dan **bukan** cacat.
Pemilihan *checkpoint* di `kaggle_train.py:151` memakai `va["auroc"]`, yang
bebas-ambang, sehingga perbedaan *base rate* val-vs-test (0,3453 vs 0,5020 pada
cold-start; 0,5675 vs 0,4147 pada scaffold) tidak bisa merusak pemilihan model —
seandainya kriterianya F1 atau akurasi, perbedaan itu akan langsung
menyesatkannya. Fungsi kerugiannya `nn.BCEWithLogitsLoss()` tanpa `pos_weight`
(`kaggle_train.py:135`), yang benar untuk set latih 1:1; pergeseran skor di atas
muncul dari kebaruan struktur, bukan dari bobot kelas.

`tests/test_probability_shift_is_a_score_shift.py` (9 kasus) mengikat arah
pergeseran, dominasinya atas pergeseran label, kontrol random, dan batas "Safe"
pada positif sejati scaffold.

## 9. Ketergantungan & lingkungan

**Koreksi terhadap draf audit ini sendiri.** Draf sebelumnya menyebut rdkit
**2026.09.2** sebagai versi lokal dan mengklaim versi itu melempar
`RuntimeError: bad any cast` pada sebagian SMILES sehingga mematikan split
scaffold, lalu mengklaim perbaikan berupa penangkapan `RuntimeError` plus batas
`rdkit<2026.0` di `requirements.txt`. **Ketiga klaim itu salah dan sudah
dicabut.** Versi yang benar-benar terpasang adalah **rdkit 2025.09.3** (lokal)
dan **2025.09.6** (Kaggle); `git diff requirements.txt` menunjukkan tidak ada
batas atas rdkit yang pernah masuk; dan `murcko_scaffold`
(`src/dataset.py:237-246`) memang hanya menangkap `ImportError`. Pengujian
langsung pada aspirin, etanol, siklopropana, garam `[Na+].[Cl-]`, dan satu SMILES
rusak dari dataset tidak memunculkan `RuntimeError` sama sekali. Angka versi di
bagian awal laporan ini sudah diperbaiki.

Sisa masalah yang nyata tetap ada, tetapi dengan alasan yang lebih sederhana:
satu molekul tak terduga yang membuat RDKit melempar pengecualian apa pun selain
`ImportError` akan menghentikan seluruh pembangunan split 382.543 baris.
`murcko_scaffold` kini menangkap `Exception` dan mengembalikan `"unparsable"`
untuk baris itu saja, dipatok oleh `tests/test_murcko_robustness.py`. Ini
pertahanan berlapis, bukan perbaikan atas *bug* yang teramati.

### 9.1 Enam dependensi yang dipakai tetapi tidak pernah dideklarasikan (diperbaiki)

`requirements.txt` tidak pernah menyebut `reportlab`, `pymupdf`, `python-pptx`,
`nbformat`, `playwright`, maupun `scipy`. Padahal 16 berkas mengimpor
`reportlab`, tiga mengimpor `pptx`, dua mengimpor `fitz`/`pymupdf`, satu
mengimpor `playwright`, dan `data/validate_twosides.py` mengimpor `scipy`.
Akibatnya *clone* baru yang mengikuti instruksi pemasangan resmi bisa melatih
model dan menjalankan API, tetapi tidak bisa membangun satu pun *deliverable*:

```
$ python docs/progress_parts/generate_05_evaluation_pdf.py
ModuleNotFoundError: No module named 'reportlab'
```

Kegagalan itu muncul sebagai `ModuleNotFoundError` di tengah pembangunan
laporan, bukan sebagai pesan pemasangan yang jelas.

Perbaikan: `scipy>=1.11.0` masuk `requirements.txt` (validasi eksternal adalah
jalur runtime), lima sisanya masuk berkas baru `requirements-docs.txt` yang
mewarisi `-r requirements.txt` — pemisahan ini menjaga lingkungan pelatihan
tetap ringan. `tests/test_declared_dependencies.py` mem-parsing AST seluruh
repositori dan gagal bila ada modul pihak ketiga yang tidak terdaftar di
`requirements*.txt`, sehingga kelas kesalahan ini tidak bisa kembali tanpa
terdeteksi.

---

## 10. Higiene repositori

**HYG-01 (sebagian selesai).** `dispatch_telegram.py` dan
`dispatch_presentation_telegram.py` memuat token bot Telegram yang di-hardcode.
Token itu harus dicabut lewat @BotFather dan dipindah ke variabel lingkungan.

**Separuh yang bisa dikerjakan tanpa akun sudah dikerjakan (19 November 2026):**
literal token dihapus dari kedua berkas dan diganti
`os.environ.get("TELEGRAM_BOT_TOKEN")` dengan `SystemExit` yang menyebut nama
variabelnya, jadi **tidak ada lagi rahasia yang tersimpan di disk dalam
repositori ini**; `tests/test_no_hardcoded_secrets.py` menyapu seluruh pohon
(termasuk berkas tak terlacak) agar bentuk token itu tidak bisa kembali.
**Separuh yang tersisa tetap milik pemilik proyek:** token yang sudah terpapar
harus dicabut lewat @BotFather, karena menulis ulang berkas tidak membatalkan
token yang sudah ada. Sampai itu dilakukan, token lama masih sah.

Kabar baiknya, cakupan paparannya terbatas dan sudah diverifikasi: kedua berkas
*untracked* dan diabaikan oleh `.gitignore` baris 31–32
(`git check-ignore -v` mengonfirmasi keduanya), dan pemindaian **seluruh** blob
di riwayat git (`git rev-list --all --objects` lalu `git cat-file -p` per blob,
dicocokkan dengan pola `bot<digit>:<token>`, `sk-`, `ghp_`, `AKIA`, `xox[baprs]-`,
dan blok `PRIVATE KEY`) tidak menemukan satu pun kecocokan pada 11 *commit* yang
ada. Jadi token itu belum pernah ikut ter-*commit*: cukup cabut dan ganti dengan
variabel lingkungan, tanpa perlu menulis ulang riwayat git.

**HYG-02 (SELESAI, lihat §8.9).** `models/molecular_gnn_ddi_int8.onnx` dulu
gagal dimuat ORT: `Node (node_linear_7_MatMul_quant) Op (MatMulInteger)
[ShapeInferenceError]` (onnxruntime 1.32.0, onnx 1.23.2). Kerusakan itu ternyata
bukan masalah utamanya — §8.9 mengukur bahwa **kedua** berkas `models/*.onnx`
berasal dari `models/best_model.pt`, sebuah *checkpoint* dengan AUROC
0,5728 / 0,5443 / 0,5854 yang tidak pernah diukur laporan mana pun. Keduanya
sudah diekspor ulang dari `runs_kaggle/random/best_model.pt`: FP32 847,1 KB
(paritas maks |Δ| = 3,25e-06), INT8 523,0 KB (*drift* 0,0152), dan keduanya
membuka normal di ORT. Provenansnya kini 33/33 ke *checkpoint* terukur dan 0/33
ke berkas yatim.

**HYG-03.** Klaim jumlah tes di dokumen tidak akurat (README menyebut 54,
PROBLEM_LIST menyebut 71). Sudah diperbaiki menjadi angka terverifikasi beserta
perintah verifikasinya. Jumlah saat ini: 1037.

**HYG-04: cakupan tes tidak pernah diukur, dan tidak ada satu perintah
verifikasi.** Repositori tidak punya `Makefile` sama sekali, sehingga tidak ada
satu perintah kanonik untuk membuktikan repo sehat, dan tidak ada angka cakupan
di dokumen mana pun — "214 tes lulus" (klaim lama) terdengar meyakinkan tanpa pernah
menyatakan berapa banyak kode yang benar-benar dijalankan. Pengukuran pertama (`coverage run --source=src,api -m
pytest`) memberi **76%**, dengan dua lubang terbesar pada modul yang paling
sering disentuh orang luar: `src/utils.py` 29% (padahal `calculate_metrics`
memproduksi setiap angka di laporan dan `set_seed` adalah satu-satunya mekanisme
reproduktibilitas) dan `api/app.py` 62% (seluruh tabel rute `do_GET` tak teruji).

Perbaikan: `Makefile` baru menyediakan `make check` (gerbang verifikasi tunggal),
`make coverage`, `make docs-deps`, dan `make clean`; `.coverage`/`htmlcov/` masuk
`.gitignore`. `tests/test_utils_metrics.py` (17 tes) dan `tests/test_api_routing.py`
(22 tes) menaikkan cakupan ke **83%** — `src/utils.py` 76%, `api/app.py` 80%,
`src/explain.py` 75% → 83%. Yang terpenting, `test_api_routing.py` memaku
invarian keamanan yang sebelumnya hanya berupa komentar: `do_GET` berakhir dengan
404 eksplisit dan **tidak** mewarisi `SimpleHTTPRequestHandler`, karena
mewarisinya akan menyajikan seluruh repositori lewat jaringan (kode sumber,
*checkpoint*, berkas data 42 MB). Tes itu menembak 10 jalur — `/src/model.py`,
`/models/best_model.pt`, `/.git/config`, `/../../etc/passwd`,
`/%2e%2e/%2e%2e/etc/passwd`, dan seterusnya — dan semuanya harus 404.

Sisa yang sengaja dibiarkan: `src/export_onnx.py` 53%, karena bagian tak teruji
adalah jalur kuantisasi yang butuh ORT dan *checkpoint* nyata; itu diverifikasi
lewat run Kaggle (§3), bukan lewat tes unit. Juga tercatat sebagai temuan kecil:
API tidak punya *endpoint* `/health` untuk probe liveness.

### 10.1 Notebook — dua temuan material (diperbaiki)

**NB-01: `kaggle_notebook.ipynb` adalah demo 30 pasangan yang dinamai seperti
notebook pelatihan.** Judulnya "PharmaGNN: Interpretable Molecular Graph Neural
Network for DDI" dan ringkasannya mengklaim "Exports **the trained model** to
ONNX Runtime Mobile (815.4 KB FP32, ~0.21 ms per pair)". Kenyataannya:

| Klaim notebook | Isi sebenarnya |
|---|---|
| pipeline DDI end-to-end | 30 pasangan hand-curated dari `CURATED_DRUGS` (20 obat) |
| partisi data | `train_test_split(test_size=0.3)` lalu 50/50 → ±21 latih / 4 validasi / 5 uji |
| tiga rezim evaluasi | hanya random; tidak ada kode scaffold, cold-start, md5-bucket, maupun `_merge_structural_twins` |
| "Export Model to ONNX" (bagian 8) | hanya `torch.save(model.state_dict(), ...)` — **tidak ada ekspor ONNX** |
| 815,4 KB / 0,21 ms | angka dari run Kaggle nyata di `runs_kaggle/`, bukan dari notebook ini |

Validasi 4 baris tidak dapat menopang metrik apa pun. Lebih berisiko lagi,
notebook ini **mendeklarasikan ulang salinannya sendiri** atas
`smiles_to_graph`, `GATv2Layer`, `SubstructurePooler`,
`BiDirectionalCrossAttention`, dan `MolecularGNN_DDI`. Salinan itu beku: tidak
satu pun perbaikan audit (`_merge_structural_twins`, `BOND_TYPE_LIST`,
`INT8_SIZE_BUDGET_KB`, `_genotype_groups`, `sample_negatives`) masuk ke sana.
Tidak ada dokumen yang merujuknya kecuali `generate_notebook.py:454` yang
me-regenerasinya, jadi menambal `.ipynb` saja akan hilang pada regenerasi
berikutnya.

Perbaikan: `generate_notebook.py` yang diubah (bukan hanya `.ipynb`-nya), lalu
notebook diregenerasi. Sel judul kini memuat banner cakupan yang menyatakan ini
demo 30 pasangan, menunjuk `kaggle_train.py` untuk pipeline nyata dan
`PharmaGNN_DDI_Master_Pipeline.ipynb` untuk penelusuran yang dinilai; judul
bagian 8 diubah menjadi "Save Demo Weights" dengan catatan bahwa ekspor ONNX ada
di `src/export_onnx.py`.

**NB-02: `PharmaGNN_DDI_Master_Pipeline.ipynb` menampilkan angka yang sudah
ditarik.** Notebook inilah yang README bagian "1. Menjalankan Master Jupyter
Notebook" perintahkan untuk dijalankan penilai. Eksekusi penuh bersih (0 sel
gagal, diverifikasi dengan `nbclient`), tetapi tabelnya dibaca dari
`runs_kaggle/<split>/summary.json` yang mendahului perbaikan audit, sehingga
menayangkan: cold-start AUROC 0,7623 dengan n uji 3.493 (split bocor), scaffold
n uji 10.979, `ONNX INT8 OK = False`, prosa "Ekspor INT8 gagal", dan "hit rate
belum diukur".

Perbaikan: 11 penggantian string plus sel banner "⚠️ Status audit 2026-11-16"
di indeks 1 yang menabulasikan ditampilkan-vs-terkoreksi. **Keputusan: tabel
sengaja dibiarkan menampilkan nilai artefak lama**, karena retraining belum
dijalankan — mengganti angkanya secara manual akan memutus klaim notebook bahwa
semua angka dibaca dari artefak, jadi catatan ditempelkan dan angkanya tetap
dapat diaudit. Notebook diesekusi ulang setelah penambalan: 0 sel gagal.

### 10.2 Empat skrip membangun ke direktori mesin lain (diperbaiki)

Empat skrip build menyalin hasilnya ke
`/Users/kennyvws/.gemini/antigravity-cli/brain/740bf6fa-80d8-468f-8a53-59e62be610bb/`
— direktori *scratch* per-sesi milik CLI lain yang sudah tidak ada. Akibatnya
setiap skrip **menyelesaikan seluruh pekerjaan nyatanya lalu *crash* di baris
terakhir**:

```
FileNotFoundError: [Errno 2] No such file or directory:
'/Users/kennyvws/.gemini/antigravity-cli/brain/740bf6fa-.../PharmaGNN_Q1_Comparative_Benchmark_Report.pdf'
```

Lokasi: `generate_pdf_report.py:709`, `build_full_zip.py:7`+`:42`,
`update_submission_zip.py:6`+`:28`, `generate_table_only_pdf.py:22`+`:323-324`.
Di mesin mana pun selain milik penulis, direktori itu tidak pernah ada.

Perbaikan: setiap berkas kini memakai pembantu `_mirror(path, name=None)` yang
membaca variabel lingkungan `PHARMAGNN_MIRROR_DIR` dan mengembalikan `False`
tanpa bersuara bila variabel itu tidak diset atau tidak menunjuk direktori.
Pencerminan menjadi *opt-in*, bukan prasyarat. `generate_pdf_report.py` kini
berjalan tuntas sampai "Clean 4-page PDF successfully built".

`tests/test_no_foreign_absolute_paths.py` (6 tes) memindai setiap `.py` di
repositori untuk literal `/Users/<orang lain>/...` atau `/home/...` di luar
repositori, lalu memastikan `_mirror` benar-benar *opt-in*, tahan terhadap
target yang tidak ada, dan benar-benar menyalin (termasuk mengganti nama) ketika
`PHARMAGNN_MIRROR_DIR` menunjuk direktori nyata.

### 10.3 Artefak yang dikirim memuat klaim yang sudah ditarik (diperbaiki)

Semua koreksi dokumen pada bagian sebelumnya mendarat di berkas Markdown. Tetapi
yang dibuka seorang penilai adalah PDF, PPTX, dan HTML — artefak terpisah yang
dibangun sebelum audit. Pemindaian `.pdf` (pymupdf), `.pptx` (`<a:t>` di
`ppt/slides/slideN.xml`), dan `.html` terhadap sembilan pola klaim yang ditarik
(0,7623; 0,7559 ± 0,0065; INT8 gagal; 0,0125; 0,0291; "54 tes"; "71 tes";
0,6792) menemukan **29 dari 46 artefak** memuat klaim yang sudah ditarik.
Hasilnya ditulis ke `runs_kaggle/retracted_in_artifacts.json`.

Yang ditambal adalah **generator**, bukan keluarannya, karena membangun ulang
akan memulihkan angka lama. Dua belas situs klaim INT8 di lima generator PDF,
enam situs di `build_openslide_presentation.py`, dua di
`presentation/uts/build_uts_deck.py`, ditambah blok INT8 di kedua *deck* HTML
dan kedua berkas arsitektur HTML. Tiga belas situs jumlah tes (71, satu 54)
diperbarui ke **323** yang terukur, dan `tests/test_advertised_test_count.py`
kini memaku dua belas berkas itu terhadap `pytest --collect-only`, sehingga
orang berikutnya yang menambah tes diberi tahu berkas mana yang harus disegarkan
alih-alih menemukan selisihnya berbulan-bulan kemudian.

Sumber angka juga disatukan. `runs_kaggle/<split>/summary.json` mendahului
`_merge_structural_twins` (`src/dataset.py:139`) dan masih melaporkan cold-start
0,7623 pada 3.493 baris, sehingga setiap generator yang membacanya langsung ikut
menerbitkan ulang angka yang ditarik. Modul baru `reporting_metrics.py`
mengutamakan `runs_kaggle/audit_rescored_metrics.json` (cold-start 0,7590 pada
3.333 baris) dan hanya jatuh ke ringkasan lama bila berkas itu hilang.

Setelah penambalan dan pembangunan ulang, pemindaian turun **29 → 11 dari 46**.
Kesebelas sisanya diperiksa satu per satu dengan membaca konteks kalimatnya
(pemindai tidak sadar konteks: kalimat yang *menarik* 0,0065 tetap memuat
"0,0065"), dan semuanya adalah kalimat retraksi — kecuali satu:
`presentation/uts/PharmaGNN_Progres_UTS.pdf` benar-benar masih memuat "Export
INT8 gagal" dan "71 lulus". Berkas `.pptx`-nya sudah diperbaiki, tetapi PDF-nya
**tidak bisa dibangun ulang di mesin ini** — tidak ada LibreOffice/`soffice`
untuk mengonversi PPTX ke PDF. Keterbatasan itu dicatat di
`presentation/uts/STATUS_PDF.md` beserta perintah yang dibutuhkan.

**Pemindaian ulang setelah semua perbaikan.** Pemindai dipromosikan dari
*scratchpad* ke `tools/scan_retracted_claims.py` supaya bisa dijalankan lagi
kapan pun, dan satu hal diperbaiki di dalamnya: versi pertama menandai setiap
kemunculan angka lama, termasuk di dalam kalimat yang justru **menariknya**
("klaim lama bahwa INT8 gagal berasal dari anggaran ukuran yang keliru"). Itu
melaporkan 11 artefak dan melatih pembaca untuk mengabaikan keluarannya.
Pemindai sekarang membaca ±320 karakter di sekitar setiap temuan dan hanya
melaporkannya bila tidak ada penanda penarikan di sana.

Hasilnya: dari 46 artefak, **tinggal satu** yang memuat klaim tertarik tanpa
penanda — `presentation/uts/PharmaGNN_Progres_UTS.pdf`, yang memang tidak bisa
dibangun ulang di mesin ini. `.pptx`-nya sendiri sudah bersih setelah hitungan
tes usang ("71 lulus") diperbaiki di generatornya dan dek dibangun ulang.
`tests/test_shipped_artifacts_have_no_retracted_claims.py` memaku keadaan ini
dengan satu pengecualian bernama, sehingga artefak baru yang memuat klaim
tertarik langsung menggugurkan *suite*, dan pengecualian itu sendiri gugur
begitu PDF-nya dibangun ulang.

**Pengecualian itu sudah gugur (19 November 2026).** LibreOffice 26.8.2.2
dipasang (`brew install --cask libreoffice`) dan PDF-nya dikonversi ulang dari
`.pptx` dalam 9 detik. `KNOWN_UNREBUILDABLE` kini kosong dan tesnya berganti
nama menjadi `test_no_exception_is_listed_without_a_live_blocker`, sehingga
daftar pengecualian tidak bisa diam-diam melebar lagi.

**Pemindai itu kemudian dipakai untuk pertanyaan yang lebih keras, dan
jawabannya mahal.** Setelah sweep 5 seed (§8.3.1), angka 3 seed `0,7408` dan
`0,6660` berubah status dari "angka utama" menjadi "angka yang digantikan", jadi
keduanya ditambahkan sebagai pola ke pemindai. Hasilnya: **21 dari 46 artefak**
masih memuatnya, dan lima generator **menuliskannya secara hardcode** (35
kemunculan). Ini bukan artefak yang lupa dibangun ulang; ini angka yang
diduplikasi ke lima tempat, cacat yang sama yang §10.2 pecahkan untuk hitungan
tes dengan `tools/sync_advertised_test_count.py`.

Satu kalimat di antaranya **berbalik makna**, bukan hanya kedaluwarsa: lima
dokumen menyatakan "CI 95% kami (±0,0909) lebih lebar daripada selisih ke
GMPNN-CS/SA-DDI, jadi perbandingan ditahan". Dengan 5 seed CI-nya ±0,0232,
yaitu **lebih sempit**, sehingga kalimat itu menjadi salah dan alasan penahannya
berpindah dari daya statistik ke perbedaan protokol. Penggantian angka saja akan
meninggalkan klaim yang salah di lima berkas.

Setelah kelima generator, tiga berkas HTML, markdown `docs/progress_parts/`,
`paper/ieee/numbers.tex` beserta prosa `main.tex`, dan dua direktori cermin
diperbaiki lalu dibangun ulang — termasuk `paper/ieee/main.pdf` lewat Tectonic
(8 halaman, 0 rujukan tak terdefinisi) — pemindaian membaca **46 artefak dengan
0 klaim tertarik tanpa penanda** (`runs_kaggle/retracted_in_artifacts.json`).

Pelajaran strukturalnya dicatat di `paper/ieee/README.md`: makalah IEEE adalah
satu-satunya dokumen yang **tidak** perlu disapu per kalimat, karena setiap
angkanya hidup sebagai makro di `numbers.tex`. Mengubah satu sweep di sana
adalah satu suntingan berkas, bukan pembacaan ulang seluruh dokumen.
`tests/test_shipped_artifacts_have_no_retracted_claims.py` kini memaku bahwa
makro `...Long` memuat angka 5 seed dan bahwa angka 3 seed hanya boleh muncul
pada makro bersufiks `...Three`.

Pembangunan ulang itu memunculkan satu temuan tambahan yang tak ada hubungannya
dengan PDF. Kartu "Unit test" di `presentation/uts/build_uts_deck.py` masih
menyebut **536** sementara slide ringkasan di dek yang sama sudah menyebut 588,
dan `tests/test_advertised_test_count.py` tidak menangkapnya: label dan nilainya
adalah dua string terpisah (`"Unit test", "536 lulus"`), jadi angkanya tidak
pernah bersebelahan dengan kata "test" yang dicari `COUNT_CLAIM`. Pola untuk
bentuk itu sudah ditambahkan, diperlihatkan gagal pada nilai lama, lalu
diperbaiki oleh `tools/sync_advertised_test_count.py` — jalur yang sama yang
§10.2 bangun untuk menjaga agar daftar situs klaim tidak ditulis tangan.

### 10.4 Laporan audit ini sendiri dijaga terhadap pembusukan angka

Audit ini menemukan pola yang sama berulang kali di dokumentasi proyek: sebuah
angka diukur sekali, disalin ke prosa, lalu pengukurannya berubah sementara
prosanya tidak. Laporan ini terdiri dari ratusan angka yang disalin dari JSON di
`runs_kaggle/`, jadi ia rentan pada kegagalan yang persis sama.

`tests/test_audit_report_numbers_match_artifacts.py` mengikat sepuluh klaim
utama laporan ke jalur kunci di artefak yang menghasilkannya — AUROC tiga split
dari `audit_rescored_metrics.json`, lima angka kalibrasi dari
`calibration_from_validation.json`, dua angka latensi dari
`latency_distribution.json`. Setiap kasus diperiksa dua arah: nilai di artefak
harus masih sama dengan yang ditulis laporan, **dan** angka itu harus benar-benar
masih muncul di laporan (sehingga sebuah klaim tidak bisa dihapus tanpa
pakunya ikut gugur). Ditambah tiga penjaga struktural: semua `.json` di
`runs_kaggle/` harus tetap JSON yang sah (artefak terpotong terbaca seperti
temuan yang hilang, bukan seperti galat), setiap penyebutan AUROC cold-start
pra-perbaikan harus punya penanda penarikan di sekitarnya, dan bagian 7.5 harus
menyebut skrip yang menghasilkan angkanya.

Penjaga ini langsung menangkap dua kesalahan saya sendiri saat ditulis: dua
kasus latensi menunjuk kunci `p95`/`mean` padahal artefaknya memakai
`p95_ms`/`mean_ms`, jadi klaim itu sebenarnya tidak terpaku pada apa pun.

### 10.5 Daftar yang ditulis tangan adalah kegagalan yang ingin dicegahnya

`tests/test_advertised_test_count.py` semula memeriksa dua belas berkas yang
saya daftarkan sendiri. Daftar itu melewatkan
`presentation/uts/build_uts_deck.py`, yang menyatakan "71 lulus" berbulan-bulan
tanpa satu tes pun protes — persis bentuk kegagalan yang tes itu ada untuk
mencegahnya, hanya dipindahkan satu tingkat ke atas.

Penjaganya diganti supaya **mencari** tempatnya, bukan mempercayai daftar.
Sebuah penyisiran menelusuri setiap `.md`, `.py`, `.html` dan `.ipynb` di luar
`tests/` untuk frasa yang tidak mungkin berarti lain selain ukuran *suite*
(`N unit test`, `N tes lulus`, `Suite N tes`, `Tests-N%20Passed`), lalu menuntut
angkanya sama dengan jumlah tes yang benar-benar terkumpul — kecuali bila ada
penanda kutipan di sekitarnya, karena laporan ini memang menyebut angka lama
dengan sengaja.

Pola regexnya sempat terlalu longgar dan ikut menangkap "493 Test", "10 Test"
dan "333 test" yang bukan ukuran *suite* sama sekali; penjaga yang berteriak
palsu akan dibungkam, jadi polanya dipersempit ke frasa yang tak ambigu.

Penyisiran itu langsung menemukan **18 tempat** yang luput dari daftar tangan:
"54 unit test otomatis" di LAPORAN + dua salinannya, di kedua berkas PRESENTASI,
di kedua HTML presentasi dan di dua generator PDF; "71 unit test" di
`build_openslide_presentation.py` (yang bahkan berbunyi "Seluruh 54 dari 71 unit
test lulus") dan di `docs/progress_parts/generate_06_pipeline_pdf.py`; "208 unit
test lulus" di `06_riset_pipeline.md` beserta dua salinannya; dan "Jumlah saat
ini: 316" di laporan audit ini sendiri. Semuanya dikoreksi ke 383 dan setiap PDF
yang dibangun dari generator itu dibangun ulang.

### 10.6 Perbaikannya juga ditulis tangan (diperbaiki)

Bagian 10.5 menyingkirkan daftar tangan dari sisi **penjaga**, tetapi sisi
**perbaikan** masih memakainya. Setiap kali jumlah tes berubah, dua skrip
sekali-pakai di direktori *scratchpad* saya jalankan: satu mengganti frasa
berdasarkan daftar 22 lokasi, satu lagi memakai daftar pola regex tersendiri,
lalu empat berkas sisanya saya tambal dengan `perl` langsung di baris perintah
karena kedua skrip itu tidak menjangkaunya.

Dua akibatnya terukur. Pertama, daftar perbaikan dan daftar penjaga memang
berbeda: `presentation/uts/build_uts_deck.py`,
`generate_progress_report_submission_pdf.py`, `generate_slide_deck_pdf.py` dan
`presentation/uts/STATUS_PDF.md` tidak pernah tersentuh otomatis. Kedua, skrip
itu tinggal di *scratchpad* yang hilang begitu sesi dimulai ulang — dan memang
hilang, sehingga perintah berikutnya gagal dengan
`can't open file '.../bump_count.py': [Errno 2] No such file or directory` dan
daftar lokasinya harus diturunkan ulang dari pesan kegagalan penjaga.

Penggantinya `tools/sync_advertised_test_count.py`, di dalam repo, yang
**mengimpor penjaga itu sendiri** dan memakai `guard.ADVERTISED`,
`guard.COUNT_CLAIM`, `guard._swept_files()`, `guard.IGNORED_NUMBERS`,
`guard.QUOTATION_MARKERS` dan `guard.QUOTATION_WINDOW`. Himpunan tempat yang
diperbaiki jadi sama dengan himpunan tempat yang diperiksa secara konstruksi,
bukan secara kebetulan; menambah klaim di berkas baru tidak menuntut perubahan
apa pun di alat ini.

Alat itu menemukan satu kelas kesalahan yang daftar tangan lama justru
menyembunyikan: satu klaim dapat memuat angkanya **dua kali**
(`"538/538 Unit Tests"`), dan penulisan ulang hanya pada kelompok tangkapan
pertama meninggalkan separuhnya usang — `presentation_slides.html` sempat
berbunyi `538/515` setelah sinkronisasi pertama. Perbaikannya memeriksa setiap
kelompok tangkapan, lalu memindai ulang teks setelah tiap suntingan karena satu
substitusi menggeser seluruh *offset* berikutnya.

Tes: `tests/test_count_fixer_tracks_the_guard.py` (5 kasus) memaku bahwa
alatnya ada di repo (bukan di *scratchpad*), bahwa ia mengimpor modul penjaga,
bahwa keenam nama di atas diambil dari penjaga dan tidak dinyatakan ulang,
bahwa tidak ada satu pun nama berkas `.md`/`.html`/`.ipynb` tertulis di dalam
kodenya, dan — yang paling penting — bahwa ketika penjaga lulus, `--dry-run`
melaporkan **0 klaim** untuk diubah. Kasus terakhir itulah yang mengikat kedua
sisi: bila alatnya masih menemukan pekerjaan sementara penjaganya hijau, salah
satu dari keduanya membaca berkas yang tidak dibaca yang lain.

---

---

### 10.7 Daftar prioritas adalah bagian laporan yang paling cepat basi (diperbaiki)

Tiga butir pada daftar prioritas masih menyuruh pembaca memperbaiki hal yang
sudah diperbaiki. Butir 4 menyatakan `MASTER_PROJECT_SPECIFICATION.md` dan
`LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md` masih menaruh *random split*
lebih dulu, padahal kedua tabel sudah berurutan cold-start → scaffold → random
dengan tanda ⚠️ dan garis dasar derajat 0,8733 di sebelahnya. Butir 10
menyatakan `README.md` dan `MASTER_PROJECT_SPECIFICATION.md` masih menyebut
TwoSides "belum diimplementasikan", padahal keduanya sudah melaporkan
*yardstick* yang gagal (0,5357) beserta saturasi label 98,9 % dan `log(n_ab)`
0,8915. Butir 11(i) menyatakan rerata 3 *seed* belum dilayani, padahal
`api/app.py` sudah melayaninya lewat detektor rezim bagian 8.5 dan melaporkan
*backend* `gnn_fp32_cold_start_bag3`.

Ini lebih buruk daripada butir yang hilang. Butir yang hilang membuat pembaca
tidak tahu ada pekerjaan; butir yang basi mengirim pembaca mengerjakan ulang
pekerjaan yang sudah selesai, sekaligus membuat audit ini tampak mencapai lebih
sedikit daripada yang sebenarnya. Ketiganya sudah ditulis ulang dengan status
dan kutipan barisnya.

Penjagaannya ada di `tests/test_priority_items_are_not_stale.py` (6 kasus).
Yang dijaga adalah **kutipan baris**, bukan kutipan teks. Percobaan pertama
mencocokkan frasa: "apakah `README.md` masih memuat kata *belum
diimplementasikan*". Penjagaan itu lolos padahal klaimnya basi, karena
`README.md` memang masih memakai frasa yang sama untuk ChEMBL/BindingDB dan
HODDI — subjek yang berbeda. Mempersempitnya ke satu baris pun tetap lolos.
Pencocokan teks tidak bisa memisahkan dua makna frasa yang sama, jadi
pendekatan itu dibuang.

Yang dipakai sekarang: setiap rujukan `berkas:baris` di daftar prioritas harus
benar-benar menunjuk ke barisnya, dan setiap angka yang dikutip di kalimat yang
sama harus ada dalam jendela ±3 baris dari rujukan itu. Dokumen-dokumen ini
sering dibangun ulang, sehingga nomor baris bergeser tanpa suara: rujukannya
masih *resolve*, hanya sudah menunjuk kalimat lain. Mengikat angka ke rentangnya
membuat pergeseran itu gagal, bukan menyesatkan. Penjagaan ini sudah dibuktikan
gagal dengan mengubah satu rujukan `MASTER_PROJECT_SPECIFICATION.md:140` menjadi
`:14` — keluarannya `is quoted beside 0,8915, which is not within 3 lines`.
Kasus keenam menuntut setiap butir prioritas menyatakan hasil, sehingga butir
tanpa status tidak bisa lolos diam-diam.

### 10.8 Jendela pengecualian penjagaan angka terlalu lebar (diperbaiki)

Penjagaan jumlah tes membebaskan angka lama yang dikutip dengan sengaja —
kalimat yang menarik klaim atau mengutip artefak usang tidak boleh ditulis
ulang, karena menulis ulangnya justru menghapus retraksinya. Pengecualian itu
diukur dalam **karakter**: 240 karakter ke kiri dan ke kanan dari angkanya.

Jendela sebesar itu menyeberang ke kalimat tetangga. `presentation/uts/STATUS_PDF.md:11`
berbunyi "suite saat ini berisi 536 tes" — sebuah klaim hidup tentang ukuran
suite sekarang — dan lolos hanya karena dua klausa sebelumnya memuat kata
"klaim lama" untuk hal yang sama sekali lain, yaitu kegagalan INT8. Klaim itu
tertinggal di 536 sementara setiap situs lain sudah tersinkron.

Jendelanya kini diukur dalam **baris**: penanda retraksi harus berada pada baris
klaim itu sendiri atau satu baris di atas/bawahnya. Enam klaim yang sebelumnya
dibebaskan diuji ulang; empat tetap dibebaskan dengan penanda di barisnya
sendiri, dan dua yang sebenarnya hidup langsung gagal. Penanda "suite saat ini"
dihapus dari daftar karena frasa itu menandai klaim hidup, bukan kutipan.

`tools/sync_advertised_test_count.py` tidak lagi menyalin aturan itu. Fungsinya
memanggil `guard._quotation_window` langsung, dan
`tests/test_count_fixer_tracks_the_guard.py` menuntut nama itu dipinjam. Alasan
mengikatnya pada satu aturan, bukan dua konstanta: pemeriksa dan pemerbaiki yang
menghitung pengecualian sendiri-sendiri bisa berbeda pendapat, dan satu arah
perbedaan itu — pemerbaiki menulis ulang angka yang dikutip sengaja — merusak
retraksi yang justru ingin dijaga.

### 10.9 Klona baru gagal, bukan melewati, pada berkas yang sengaja tidak di-git (diperbaiki)

Seluruh pekerjaan audit ini bersandar pada `make check`, tetapi belum pernah ada
yang menjalankannya di pohon yang **tidak** punya biner. `.gitignore` menahan
`data/*.csv`, `*.pt` dan `*.onnx`, jadi seorang pembaca yang mengklona repo ini
mendapat seluruh kode dan seluruh JSON pengukuran, tetapi tidak dataset 68 MB
maupun checkpoint-nya.

Diukur pada pohon yang dibangun dari `git ls-files` ditambah berkas tak-terlacak
yang tidak di-ignore — yakni tepat isi sebuah klona setelah pohon ini
dikomit — hasilnya **547 lulus, 31 dilewati, 3 gagal, 2 error**. Setelah
perbaikan: **542 lulus, 41 dilewati, 0 gagal**.

Pengukuran pertama saya salah dan perlu dicatat: saya menyalin pohon dengan
`rsync --exclude 'data/*.csv'`, yang juga membuang `data/sample_ddi.csv`.
`.gitignore:13` justru menegasikan berkas itu (`!data/sample_ddi.csv`), jadi
klona nyata tetap memilikinya. Simulasi itu melaporkan 17 tes rusak; angka yang
benar adalah 5. Sebuah simulasi `.gitignore` yang tidak memakai git sebagai
sumbernya akan mengarang cacat.

Ketiga kegagalan berbagi satu sebab, dan sebab itulah yang layak dipaku. Tujuh
penjaga ditulis begini:

```python
if result is None or result["stage1_backend"] == "unavailable":
    pytest.skip(...)
```

`"unavailable"` hanya muncul kalau tabel kurasi **juga** tidak punya jawaban.
Ketika checkpoint hilang tetapi sebuah aturan kurasi cocok, `stage1_predict`
(`api/app.py:441`) menjawab dari aturan itu dan melaporkan `curated_fallback`
— sentinel yang berbeda. Penjaganya lewat begitu saja dan tesnya gagal pada
asersi tentang kalibrasi, keluaran yang terbaca seperti model rusak padahal
yang kurang hanyalah satu unduhan.

Perbaikannya: `tests/_artifacts.py` memegang satu definisi prasyarat
(`requires_dataset`, `requires_served_checkpoint`, `need_dataset`,
`need_checkpoints`, `skip_unless_model_backend`), dan alasan melewati menyebut
perintah yang menyelesaikannya (`python data/build_tdc_dataset.py`,
`python kaggle_train.py --split random ...`) alih-alih tiap modul mengarang
kalimatnya sendiri. Tiga keputusan di dalamnya:

1. `skip_unless_model_backend` memakai daftar-putih `gnn*`, bukan daftar-hitam
   dua fallback yang sekarang diketahui — fallback ketiga di masa depan akan
   membuka lubang yang sama.
2. Prasyaratnya `Path.exists()`, bukan flag lingkungan: mesin yang **punya**
   berkasnya tidak boleh bisa melewati tes yang membacanya.
3. `test_every_configured_checkpoint_exists` membedakan dua hal yang tampak
   sama. Ketiga checkpoint hilang adalah klona baru, jadi dilewati; sebagian
   hilang adalah salah konfigurasi — bag yang melayani dua dari tiga seed —
   dan tetap gagal.

`tests/test_fresh_clone_skips_instead_of_failing.py` memaku pelajarannya sebagai
pemeriksaan teks, bukan dengan menjalankan ulang seluruh suite di pohon bersih
(biayanya semenit tiap pemanggilan, sementara cacatnya adalah nama sebuah
sentinel, yang bisa dilihat teks). Penjaganya sudah dijalankan terhadap umpan
yang sengaja salah dan memang gagal sambil menyebut `file:baris`-nya.

## 11. Arsitektur & featurization — kandidat peningkatan

1. **Tidak ada fitur ikatan.** `smiles_to_graph_rdkit` semula hanya memakai 24
   fitur atom; tipe ikatan, aromatisitas ikatan, dan konjugasi dibuang. Audit
   ini **mengimplementasikan dan mengukurnya** — lihat bagian 11.1. Hasilnya
   tidak dapat dibedakan dari derau antar-seed.
2. **Tidak ada informasi cincin/kiralitas.** Untuk DDI berbasis CYP450, motif
   cincin dan stereokimia relevan.
3. **Fusi `cat([f1*f2, |f1-f2|])`** memang menjamin komutativitas
   `f(A,B) ≡ f(B,A)`, tetapi membuang informasi arah. DDI sebenarnya tidak
   selalu simetris (A menghambat metabolisme B ≠ sebaliknya). Jika label tipe
   interaksi dipakai nanti, simetri ini menjadi batas atas performa.
4. **Negatif 1:1 acak** sudah dibahas di bagian 1; sumber negatif yang lebih baik
   adalah pasangan yang secara eksplisit dicatat "tidak berinteraksi", bukan
   "belum tercatat".

### 11.1 Fitur ikatan diimplementasikan dan diukur — efeknya tenggelam dalam derau seed

Rekomendasi nomor 1 di atas adalah kandidat peningkatan termurah, jadi audit ini
mengimplementasikannya di balik *flag* (`--edge_features`; jalur bawaan tetap
byte-identik, dipatok oleh `tests/test_bond_features.py`) dan menjalankannya di
Kaggle 2×T4. Fitur per-ikatan: *one-hot* tipe ikatan (SINGLE/DOUBLE/TRIPLE/
AROMATIC/Unknown) + `is_conjugated` + `is_in_ring`, diproyeksikan ke logit
atensi GATv2 lewat `lin_edge` per lapis. Parameter naik 118.021 → 119.365
(+1.344 = 3 lapis × 7 × 64, tepat proyeksi ikatan).

**Keputusan metodologis:** dijalankan 3 seed (42/43/44) per lengan, bukan satu,
karena bagian 8.2 sudah menunjukkan SE AUROC validasi scaffold adalah 0,0076.
Satu seed per lengan tidak dapat memisahkan efek arsitektur dari derau latihan.
Protokol: `--epochs 40 --patience 10`, split scaffold, test n=10.923.

| Seed | base (24 fitur atom) | + fitur ikatan | selisih |
|---|---:|---:|---:|
| 42 | 0,6483 | 0,7032 | **+0,0549** |
| 43 | 0,6816 | 0,6495 | **−0,0320** |
| 44 | 0,6680 | 0,6855 | **+0,0176** |
| **rata-rata** | **0,6659** (sd 0,0167) | **0,6794** (sd 0,0273) | **+0,0135** |

AUPRC: 0,6087 (sd 0,0212) → 0,6160 (sd 0,0304), selisih +0,0073.

Matriks yang sama lalu dijalankan pada rezim cold-start (test n=3.333), karena
rezim itulah yang paling relevan secara klinis:

| Seed | base | + fitur ikatan | selisih |
|---|---:|---:|---:|
| 42 | 0,7614 | 0,7220 | **−0,0394** |
| 43 | 0,6986 | 0,7466 | **+0,0480** |
| 44 | 0,7625 | 0,7582 | **−0,0043** |
| **rata-rata** | **0,7408** (sd 0,0366) | **0,7423** (sd 0,0185) | **+0,0014** |

Selisih berpasangan cold-start: rata-rata **+0,0014** dengan sd 0,0440,
`t(2) = 0,056` terhadap nilai kritis 4,303. Ini praktis nol — dua kali lebih
kecil daripada selisih scaffold, dan dengan tanda yang berbalik pada dua dari
tiga seed. Satu-satunya pola yang konsisten di kedua rezim adalah bahwa lengan
ber-fitur-ikatan menyentuh sebaran yang **berbeda**, bukan lebih baik: pada
cold-start sd-nya justru menyusut (0,0185 vs 0,0366) karena seed 43 yang
anjlok pada lengan base (0,6986) tidak anjlok pada lengan edge (0,7466).

**Kesimpulan: fitur ikatan tidak terbukti membantu.** Selisih rata-rata +0,0135
lebih kecil daripada simpangan baku selisih berpasangan itu sendiri (0,0436),
dan tandanya berbalik pada seed 43. Dengan 3 seed, interval kepercayaan selisih
jelas melingkupi nol. Lengan ber-fitur-ikatan juga *lebih* bervariasi (sd 0,0273
vs 0,0167), yang konsisten dengan tambahan parameter pada data yang sama.

Nilai temuan ini justru metodologis: **angka scaffold satu-seed mana pun yang
pernah dilaporkan proyek ini tidak dapat dibaca sebagai hasil arsitektur.**
Rentang base saja sudah 0,6483–0,6816 (0,033), sedangkan klaim keunggulan
terhadap baseline ECFP4+XGBoost di README adalah +0,020 — lebih kecil daripada
rentang seed. Setiap perbandingan arsitektur pada split entitas harus
multi-seed dengan simpangan dilaporkan.

Catatan teknis: `onnx_fp32_ok = false` pada lengan `--edge_features` bukan
kegagalan ekspor melainkan ekspor yang **dilewati** dengan sengaja —
`export_model_to_onnx` membangun model arsitektur bawaan sehingga tidak dapat
memuat checkpoint ber-`edge_dim`. Artefak:
`runs2/{scaf,cold}_{base,edge}_s{42,43,44}` — 12 run, 2 rezim × 2 lengan ×
3 seed.

Satu catatan jujur tentang biaya: 12 run pada 2×T4 menghabiskan sekitar 2,5 jam
GPU untuk menghasilkan dua hasil nol. Itu bukan pemborosan — justru itu
hasilnya. Tanpa matriks multi-seed ini, lengan edge seed 42 pada scaffold
(0,7032, tertinggi dari 12 angka scaffold mana pun) akan tampak sebagai bukti
bahwa fitur ikatan menaikkan AUROC sebesar +0,055, dan angka itulah yang akan
masuk ke laporan.

### 11.2 Apakah arsitektur ini punya alasan untuk ada? Ya — tapi bukan sebagai model tunggal

Bagian 4.1.1 menunjukkan GNN **tidak** mengalahkan ECFP4+XGBoost secara
signifikan pada split entitas ketika ketidakpastiannya diambil dari variansi
seed. Pertanyaan yang belum terjawab: apakah GNN melakukan kesalahan yang
*berbeda* dari fingerprint? Kalau ya, nilainya ada sebagai anggota ensemble
meskipun sebagai model tunggal ia hanya setara.

Diukur pada baris uji yang sama persis (`err_corr.py`, 3 seed × 2 rezim):

| Rezim | Korelasi error (Pearson) | Hanya GNN salah | Hanya XGB salah | Keduanya salah |
|---|---|---|---|---|
| cold_start | 0,508 – 0,557 | 12,3 – 17,1 % | 14,6 – 15,7 % | 18,4 – 19,4 % |
| scaffold | 0,658 – 0,693 | 7,6 – 9,4 % | 9,8 – 10,6 % | 25,3 – 26,1 % |

Error keduanya hanya berkorelasi sedang, dan pada 27–32 % pasangan (cold_start)
tepat satu dari dua model benar. Jadi kedua representasi memang menangkap sinyal
yang tidak sepenuhnya tumpang tindih.

AUROC dan **bootstrap berpasangan** (B = 2000, resampling baris uji yang sama
untuk kedua model, `boot_ens.py` → `bootstrap_ensemble.json`):

| | cold_start (n = 3.333) | scaffold (n = 10.923) |
|---|---|---|
| ECFP4+XGBoost | 0,7243 | 0,6590 |
| GNN seed 42 tunggal | 0,7614 | 0,6483 |
| GNN rerata 3 seed (*bag*) | **0,7686** | **0,6825** |
| bag + XGBoost (rerata) | **0,7730** | **0,7015** |

| Perbandingan | cold_start Δ (CI 95 %) | scaffold Δ (CI 95 %) |
|---|---|---|
| bag vs XGB | +0,0443 [0,0299; 0,0587] | +0,0235 [0,0124; 0,0352] |
| bag+XGB vs XGB | +0,0487 [0,0399; 0,0575] | +0,0425 [0,0357; 0,0494] |
| bag+XGB vs bag | +0,0045 [−0,0021; 0,0110] | +0,0189 [0,0134; 0,0247] |
| GNN seed 42 vs XGB | +0,0372 [0,0212; 0,0531] | −0,0107 [−0,0228; 0,0009] |

Tiga kesimpulan, dan yang pertama perlu kehati-hatian statistik:

1. **Bootstrap berpasangan dan uji-t multi-seed menjawab dua pertanyaan
   berbeda, dan jawabannya berbeda.** Bootstrap bertanya "pada pasangan uji ini,
   apakah model terlatih *ini* lebih baik?" — jawabannya ya untuk cold_start
   seed 42 (+0,0372, CI tidak melewati nol). Uji-t 3 seed di bagian 4.1.1
   bertanya "apakah *pelatihan ulang* akan menghasilkan model yang lebih baik?"
   — jawabannya tidak dapat disimpulkan. Keduanya benar: model yang Anda dapat
   lebih baik dari XGBoost pada data uji, tetapi *model mana* yang Anda dapat
   bervariasi lebih besar daripada selisihnya. Bagian 4.1.1 tetap berlaku untuk
   klaim pada tingkat arsitektur; bagian ini berlaku untuk artefak yang
   di-*deploy*. Perhatikan juga seed 42 pada scaffold justru **lebih buruk**
   dari XGBoost (−0,0107, 95,9 % sampel bootstrap ≤ 0) — satu seed tunggal bukan
   dasar klaim apa pun.
2. **Yang paling murah dan paling besar hasilnya adalah merata-ratakan seed.**
   Dari 3 seed yang sudah dilatih, *bag* menaikkan cold_start dari rerata
   tunggal 0,7408 ke 0,7686 dan scaffold dari 0,6660 ke 0,6825 — nol arsitektur
   baru, nol fitur baru, hanya tidak membuang dua checkpoint yang sudah ada.
3. **Ensemble dengan fingerprint hanya membayar pada scaffold.** Di scaffold,
   bag+XGB menambah +0,0189 di atas bag (CI tidak melewati nol); di cold_start
   tambahannya +0,0045 dan CI melewati nol, jadi di sana GNN ber-*bag* sudah
   menyerap apa yang bisa disumbang fingerprint.

Implikasi untuk produk: yang pantas dilayani bukan satu checkpoint seed 42,
melainkan rerata 3 seed, dan untuk masukan ber-scaffold baru rerata itu
digabung dengan model fingerprint. Jadi jawaban atas butir 11 adalah arsitektur
ini **punya** alasan untuk ada, hanya saja alasannya bersifat komplementer
(representasi yang salah di tempat berbeda), bukan superioritas tunggal — dan
klaim pemasaran "GNN mengalahkan metode klasik" tetap tidak dapat dipakai.

### 11.3 Ansambel fingerprint diukur pada kombinasi yang benar-benar dilayani

§11.2 merekomendasikan menggabungkan rerata seed dengan model fingerprint, dan
mencatat bahwa itu belum bisa dilayani karena repositori hanya menyimpan
*metrik* baseline, bukan *booster* yang sudah dilatih. Penghalang itu hilang:
`baseline_fingerprint.py --model_dir` sekarang menyimpan satu booster per seed
(`runs_kaggle/baseline_xgb/`, 1,95 MB per berkas). Dengan itu ada, ansambelnya
bisa diukur alih-alih diasumsikan.

Pengukurannya dijalankan dua kali, dan **hanya satu dari keduanya menjawab
pertanyaan produk.** `tools/measure_fingerprint_ensemble.py` menilai kedua sisi
di satu proses dari satu *dataframe*, lalu menolak melaporkan apa pun bila
vektor labelnya tidak identik — `ecfp4_matrix` membuang baris pada
`MolFromSmiles` sementara `DDIDataset` membuang pada `smiles_to_graph`, dan dua
himpunan buang yang berbeda akan memasangkan pasangan obat yang berbeda tanpa
suara.

**(a) Bag 5 seed baru (tingkat arsitektur, `runs_kaggle/fingerprint_ensemble.json`).**

| Split | n | GNN bag | XGB bag | Blend 50/50 | Δ blend−GNN (bootstrap berpasangan) | korelasi galat |
|---|---:|---:|---:|---:|---|---:|
| scaffold | 10.923 | 0,6916 | 0,6597 | **0,7069** | **+0,0153 [0,0097; 0,0207]** | 0,7018 |
| cold_start | 3.333 | 0,7621 | 0,7272 | **0,7711** | **+0,0090 [0,0021; 0,0156]** | 0,5807 |

Pada bag 5 seed, blend mengalahkan **kedua** komponennya dengan CI yang tidak
melewati nol di kedua split. Perhatikan juga bahwa *bagging* itu sendiri sudah
membeli banyak: bag 5 seed scaffold 0,6916 melawan rerata seed tunggal 0,6693.

**(b) Bag 3 seed yang DILAYANI (`runs_kaggle/served_fingerprint_blend.json`).**
Ini kombinasi yang akan benar-benar dijalankan API: `runs_kaggle/cold_start` +
`runs_kaggle/robustness/cold_start_s4{3,4}` (§8.6), dipadukan dengan tiga
booster seed yang sama.

| Besaran | GNN bag (dilayani) | XGB bag | Blend 50/50 | Δ blend−GNN, bootstrap 2.000 |
|---|---:|---:|---:|---|
| AUROC | 0,7722 | 0,7263 | 0,7780 | +0,0058 **[−0,0006; 0,0122]** — melewati nol |
| Brier | 0,1995 | 0,2172 | **0,1940** | −0,0054 **[−0,0090; −0,0019]** — tidak melewati nol |
| ECE 10 bin | 0,0623 | 0,0747 | 0,0491 | −0,0146 [−0,0323; 0,0010] — melewati nol |

Jalur ini juga mereproduksi §11.2 dan §8.10 persis sebagai efek samping: bag
3 seed yang dilayani memberi 0,7722 dengan anggota 0,7590 / 0,7523 / 0,7463.

**Kesimpulan, dan ia berbeda untuk dua pertanyaan yang sering dicampur.**

1. **Untuk peringkat pada kombinasi yang dilayani, blend tidak terbukti
   membantu.** +0,0058 dengan CI yang melewati nol. Sebabnya terbaca: bag yang
   dilayani (0,7722) sudah lebih kuat daripada bag 5 seed baru (0,7621), jadi
   ruang yang bisa disumbang fingerprint lebih sempit. Angka +0,0090 di tabel
   (a) **tidak boleh** dipakai untuk membenarkan perubahan penyajian, karena ia
   diukur pada bag yang bukan yang dilayani.
2. **Untuk kualitas probabilitas, blend terbukti membantu sedikit.** Brier turun
   0,0054 (2,7% relatif) dengan CI yang tidak melewati nol, sementara AUROC dan
   ECE tidak bergerak secara signifikan. Brier yang turun tanpa peringkat yang
   membaik berarti perbaikannya ada pada **nilai** probabilitasnya, bukan pada
   urutannya — dan itu relevan karena pita risiko yang dilihat pengguna dibaca
   dari nilai, bukan dari urutan.
3. **Yang pantas dilayani untuk masukan ber-scaffold baru masih belum bisa
   dibangun**, dan sekarang alasannya spesifik, bukan "modelnya belum dilatih":
   API tidak punya detektor rezim tingkat-scaffold (`prediction_regime` hanya
   mengenali obat yang belum pernah dilihat), tidak punya bag scaffold yang
   dilayani sama sekali, dan §8.8 sudah mengukur bahwa ansambel scaffold
   memerlukan Platt sementara ansambel cold-start tidak. Keuntungan +0,0153
   pada scaffold adalah yang terbesar di seluruh tabel ini, jadi itu pekerjaan
   yang layak — tetapi empat bagian, bukan satu.

**Keputusan audit: jalur penyajian tidak diubah.** Menambahkan kerangka model
kedua dan ~6 MB artefak ke jalur permintaan demi Brier −0,0054 tanpa perbaikan
peringkat bukan pertukaran yang bisa dipertanggungjawabkan dari pengukuran ini
sendirian; itu keputusan produk, dan sekarang angkanya ada di atas meja untuk
membuatnya. Batas pengukuran yang sama berlaku seperti §11.2: bootstrap
berpasangan menyampel **baris uji**, bukan pelatihan ulang, jadi ia tidak
mengukur bagaimana perbandingan ini bergerak di bawah seed lain.

---

## 12. Prioritas tindak lanjut

1. Cabut token Telegram (HYG-01). — **sebagian:** literalnya sudah hilang dari
   disk (kedua skrip kini membaca `TELEGRAM_BOT_TOKEN` dari lingkungan dan
   `tests/test_no_hardcoded_secrets.py` menjaganya), tetapi **pencabutan lewat
   @BotFather belum dilakukan dan hanya pemilik akun yang bisa**. Token lama
   masih sah sampai dicabut.
2. Latih ulang ketiga run dengan kode pasca-audit, lalu perbarui semua angka
   cold-start dari 0,7623 ke hasil baru (bagian 4). — **SELESAI.** Ketiga rezim
   dilatih ulang 19 November 2026: cold-start dan scaffold **5 seed**
   (bagian 8.3.1) memberi **0,7340 ± 0,0187** dan **0,6693 ± 0,0281**, random
   **3 seed** (bagian 8.3.2) memberi **0,9640 ± 0,0007** tetapi ketiganya
   terpotong batas 60 epoch dan masih membaik. Artefak per seed ada di
   `runs_kaggle/seeds/<rezim>_s<seed>/summary.json`, agregatnya di
   `runs_kaggle/seed_variance.json`, dan `tests/test_audit_report_numbers_match_artifacts.py`
   mengikat delapan angka itu ke berkas tersebut. Angka 3 seed di tabel 8.3
   **tidak** dihapus: perbandingan 3 versus 5 seed itu sendiri temuannya.
3. Revisi klaim "ekspor INT8 gagal" di README, MASTER_PROJECT_SPECIFICATION,
   PRESENTASI, dan LAPORAN_PROGRES (bagian 3). — **selesai**, termasuk
   `paper/ieee/main.tex` dan kedua salinan cermin direktori laporan.
4. Ganti headline dari AUROC random 0,9493 ke cold-start/scaffold, dengan
   baseline derajat dilaporkan berdampingan (bagian 1). — **selesai di
   `README.md`**: tabel metrik kini berurutan cold-start → scaffold → random,
   dua baris pertama memakai rata-rata ± sd atas 3 seed hasil pelatihan ulang,
   dan baris random ditandai bukan ukuran generalisasi. **Dokumen lain kini
   juga sudah benar** dan klaim sebelumnya di item ini sudah usang:
   `MASTER_PROJECT_SPECIFICATION.md:158-162` dan
   `archive/progress_deliverables/LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md:160-162` memakai urutan
   cold-start → scaffold → random dengan baris random bertanda ⚠️ dan baseline
   derajat 0,8733 disebut berdampingan; `PRESENTASI_PROGRESS_DEEP_LEARNING.md`
   tidak punya tabel metrik sama sekali, tetapi butir 19/47/53/110-111 sudah
   menyebut cold-start 0,7408 ± 0,0366 dan scaffold 0,6660 ± 0,0167 lebih dulu
   dan meletakkan angka random terakhir sebagai bukan-klaim.
5. Bangun ulang dataset dengan `--negative-sampling degree_matched`. —
   **SELESAI dan diukur (bagian 2.4, 2.4.1), digabung dengan butir 14.**
   `data/rebuild_structure_keyed_dataset.py` menulis tabel kedua (menolak
   menimpa masukan) dengan negatif `degree_matched` atas semesta struktur:
   baseline derajat-saja turun **0,8852 → 0,6709**. Pelatihan ulang 3 seed per
   rezim pada tabel itu (5 seed untuk kedua split entitas) menunjukkan modelnya
   hampir tidak terganggu: AUROC validasi random pada epoch yang sama
   0,9570 → 0,9326, turun 0,0244 melawan 0,2143 untuk baseline, jadi marjin
   kimia di atas baseline tanpa atom **tumbuh 3,64×**. Yang menahan promosi
   tabel baru menjadi tabel utama bukan lagi pengukuran, melainkan biaya
   konsekuensinya — keputusan pemilik proyek.
6. Larang `train.py --output_dir models` (bagian 8). — **selesai**
7. ~~Tambahkan `edge_attr` ke featurizer~~ — **selesai dan diukur**: tidak
   terbukti membantu (bagian 11.1). Jangan dipakai sebagai klaim peningkatan.
8. Laporkan setiap angka split entitas sebagai rata-rata ± sd atas ≥3 seed
   (bagian 11.1), dan untuk cold-start naikkan ke ≥5 seed karena sd terukur
   0,0366 membuat CI 95% (±0,0909) lebih lebar daripada selisih ke literatur
   (bagian 8.3). Ini prasyarat bagi butir 2 dan 4 di atas, dan bagi klaim
   keunggulan apa pun terhadap baseline non-DL (bagian 4.1). **Konsekuensi
   langsung: hentikan semua perbandingan cold-start terhadap GMPNN-CS/SA-DDI
   sampai prasyarat ini dipenuhi.** — **SELESAI, dan hasilnya mengubah arah
   konsekuensi itu.** Dengan 5 seed, CI cold-start menyempit ke ±0,0232 (bagian
   8.3.1), yaitu **lebih sempit** daripada jarak ke GMPNN-CS (0,0408) dan
   SA-DDI (0,0574). Jadi perbandingan itu tidak lagi terhalang daya statistik;
   yang menghalanginya sekarang hanya perbedaan protokol (multi-kelas, split
   Jaccard ECFP4), dan arah hasilnya adalah model ini **di bawah** keduanya.
   Satu temuan ikut muncul: sd scaffold melebar 1,7× pada n=5, jadi
   `± 0,0163` yang terdokumentasi untuk scaffold juga tidak andal.
9. Setelah butir 2 (retraining) selesai, hapus banner audit di
   `PharmaGNN_DDI_Master_Pipeline.ipynb` dan biarkan tabelnya membaca artefak
   baru (bagian 10.1 NB-02). Banner itu tambalan sementara, bukan solusi. —
   **SELESAI.** Sel tabel hasil sekarang membaca
   `runs_kaggle/seed_variance.json` (mean ± sd per rezim, jumlah seed, epoch
   per seed, plus baris verdict Welch terhadap baseline fingerprint), banner di
   sel pertama dihapus, dan catatan peringatan di dalam bagian 6 diganti
   pernyataan sumber. Satu cacat ikut tertangkap saat verifikasi: kolom Train
   masih mengambil `summaries[s]['train_rows']`, yaitu **258.988** milik split
   bocor, di samping AUROC split bersih — persis cacat yang sama satu kolom ke
   samping. Ketiga hitungan baris kini ikut keluar dari agregat yang sama.

    **Dan satu lapis lebih dalam: notebook itu dibangkitkan.**
    `build_master_notebook.py` yang menulisnya memegang sel tabel dan sel grafik
    batang, jadi menyunting `.ipynb` saja akan terhapus oleh pembangunan ulang
    berikutnya — persis pola "tambal artefak, bukan sumbernya" yang butir ini
    keluhkan tentang banner. Sel tabel yang diperbaiki sudah dipindahkan ke
    dalam generatornya, dan grafik batang yang duduk satu sel di bawah tabel
    ikut diperbaiki: ia membaca `summaries[s]["test"]`, jadi ia akan menggambar
    batang cold-start 0,7623 di bawah tabel yang menyebut 0,7340. Kini keduanya
    membaca sweep yang sama dan grafiknya menampilkan sd antar-seed sebagai
    galat — sesuatu yang sumber satu-seed tidak bisa berikan.
    `tests/test_notebook_reads_retrained_artifacts.py` (7 kasus) memaku bahwa
    teks sel di generator dan di notebook **identik**, sehingga keduanya tidak
    bisa menyimpang.

    **Yang sengaja tidak dilakukan:** menjalankan generatornya. Notebook yang
    dikirim memuat keluaran hasil eksekusi, dan membangunnya ulang akan
    mengosongkannya sehingga `execute_master_notebook.py` harus dijalankan lagi
    dengan dataset dan checkpoint lengkap. Sumber dan artefak keduanya sudah
    benar dan diikat oleh tes; pembangunan ulang berikutnya tidak akan
    memundurkan apa pun.
10. Laporkan keempat validasi eksternal di `data/*_validation.json` sebagai
    hasil negatif yang dibingkai benar (bagian 4.2). — **selesai.**
    `README.md:59` dan `MASTER_PROJECT_SPECIFICATION.md:140` tidak lagi menyebut
    TwoSides "belum diimplementasikan": keduanya kini menyatakan TwoSides
    dijalankan sebagai validasi eksternal, menyebut *yardstick* yang gagal
    (0,5357 < 0,55), saturasi label 98,9%, dan `log(n_ab)` 0,8915, lalu
    membatasi kata "rencana" pada pemetaan jenis efek samping yang memang
    belum ada. Keempat hasil negatif juga sudah dibingkai di
    `README.md:234` dan `MASTER_PROJECT_SPECIFICATION.md:393`, lengkap dengan
    kontrol positif MIMIC-IV. Untuk validasi yang benar-benar
    informatif, dibutuhkan *outcome* yang tidak didominasi volume laporan —
    misalnya kohort EHR dengan penyesuaian kovariat, bukan rasio pelaporan
    spontan.
11. **Pertanyaan yang kini menjadi pertanyaan utama proyek:** setelah baseline
    ECFP4+XGBoost dihitung ulang pada split bersih, GNN tidak terbukti lebih
    baik pada kedua rezim split entitas (bagian 4.1.1: cold-start +0,0165 dengan
    `t(2)=0,783`; scaffold +0,0070 dengan `t(2)=0,721`). Fitur ikatan juga tidak
    membantu (bagian 11.1). Jadi pertanyaannya bukan lagi "bagaimana menaikkan
    AUROC sedikit lagi" melainkan **apakah arsitektur ini punya alasan untuk ada
    di atas fingerprint**. Tiga uji yang menjawabnya, dari yang termurah:
    (a) naikkan ke ≥5 seed di kedua sisi perbandingan — mungkin keunggulannya
    nyata tetapi kecil, dan 3 seed terlalu sedikit untuk melihatnya;
    (b) uji apakah GNN dan fingerprint salah pada pasangan yang *berbeda* —
    kalau korelasi galatnya rendah, ansambel keduanya bernilai meskipun
    masing-masing setara; (c) kalau keduanya gagal, nilai proyek ini terletak
    pada Stage 2 dan pada keterjelasan tingkat-atom, bukan pada akurasi
    Stage 1, dan dokumen harus dibingkai ulang seperti itu.

    **Uji (b) sudah dijalankan dan hasilnya positif (bagian 11.2).** Korelasi
    galat hanya 0,51–0,56 (cold_start) dan 0,66–0,69 (scaffold); rerata 3 seed
    menaikkan cold_start ke 0,7686 dan scaffold ke 0,6825 (keduanya CI 95 %
    tidak melewati nol terhadap XGBoost), dan di scaffold ansambel dengan
    fingerprint menambah +0,0189 lagi. Jadi jalur (c) **tidak** perlu diambil:
    arsitektur ini punya alasan untuk ada sebagai komponen komplementer.
    Tindakan yang mengikuti: (i) **selesai, lihat bagian 8.6** — `api/app.py`
    kini melayani rerata 3 seed untuk setiap pasangan beobat-baru, dipilih oleh
    detektor regime bagian 8.5, dan melaporkan *backend*
    `gnn_fp32_cold_start_bag3`; (ii) untuk masukan ber-scaffold baru, gabungkan
    dengan model fingerprint — **diukur, lihat bagian 11.3; jalur penyajian
    sengaja tidak diubah.** Penghalang lama hilang (booster per seed kini
    tersimpan di `runs_kaggle/baseline_xgb/`), dan pengukurannya memisahkan dua
    hal yang sering dicampur: pada bag 5 seed baru blend menang di kedua split
    entitas (+0,0153 scaffold, +0,0090 cold-start, CI tidak melewati nol),
    tetapi pada **bag 3 seed yang benar-benar dilayani** keuntungan AUROC-nya
    +0,0058 dengan CI [−0,0006; 0,0122] yang melewati nol. Yang terbukti pada
    kombinasi terlayani hanyalah Brier (−0,0054 [−0,0090; −0,0019]). Untuk
    scaffold, penghalangnya sekarang spesifik dan empat bagian: tidak ada
    detektor rezim tingkat-scaffold, tidak ada bag scaffold yang dilayani,
    §8.8 menuntut Platt untuk ansambel scaffold, dan artefaknya ~6 MB; (iii) uji (a)
    dengan ≥5 seed tetap diperlukan untuk klaim tingkat-arsitektur, karena
    bootstrap berpasangan tidak mengukur ketidakpastian pelatihan ulang.

    **Uji (a) sudah dijalankan — 5 seed di kedua sisi (bagian 4.1.2), dan
    jawabannya tetap tidak.** cold-start +0,0106 dengan Welch `t=1,255`,
    scaffold +0,0127 dengan `t=0,979`, keduanya melawan nilai kritis 2,776.
    Ragam baseline terukur 4–7× lebih kecil daripada ragam GNN, jadi seluruh
    ketidakpastiannya memang berasal dari pelatihan ulang GNN seperti dugaan
    §4.1.1. Artinya pertanyaan utama proyek **terjawab untuk akurasi Stage 1
    sendirian: arsitektur ini tidak terbukti mengalahkan Morgan fingerprint +
    XGBoost pada obat baru maupun kerangka baru.** Alasannya untuk ada tetap
    yang ditemukan §11.2 — korelasi galat yang rendah membuatnya bernilai
    sebagai komponen **komplementer** di dalam ansambel, bukan sebagai
    penggantinya. Dokumen harus dibingkai begitu.

12. **Nyatakan regime model yang dilayani (bagian 8.4).** `api/app.py` melayani
    *checkpoint* random, yang pernah melatih 1.705 dari 1.706 obat di dataset
    latih; dari 20 obat yang ditawarkan `data/drugs_database.json`, 19 cocok di
    level kerangka InChIKey dan hanya Lisinopril tidak ada sama sekali.
    Skornya pada split entitas (0,9612 cold_start /
    0,9636 scaffold) adalah hafalan: 89,8 % / 89,6 % pasangan test ada di
    train/val-nya sendiri, dan pada sisa bersih **339/339** serta
    **1.139/1.139** pasangan masih punya kedua obatnya dikenal. — **sebagian:
    batas ini kini dinyatakan sebagai blok normatif di `api/app.py` tepat di
    atas `_CKPT_CANDIDATES`.** — **SELESAI.** Regime kini dikirim pada setiap
    respons (bagian 8.5: blok `regime` berisi `transductive` /
    `partially_inductive` / `inductive`, jumlah obat yang belum pernah dilihat,
    dan AUROC yang berlaku), dan pasangan yang memuat obat di luar himpunan
    latih kini dilayani ansambel 3-seed cold-start yang diukur di §11.2
    (bagian 8.6, `stage1_backend = "gnn_fp32_cold_start_bag3"`, lengkap dengan
    probabilitas tiap seed agar sebaran §8.3 terlihat klien).

13. **Pasang kalibrator sebelum menampilkan "Safe" (bagian 7.2).** Pada split
    entitas, pita `p ≤ 0,4` yang diberi label `"Safe"` berisi 31,8 %
    (cold-start) dan 33,1 % (scaffold) pasangan yang benar-benar berinteraksi,
    dan di scaffold pita itu mencakup 71,9 % test set. Brier scaffold (0,2526)
    lebih buruk daripada konstanta laju dasar (0,2427), dan kesalahan kalibrasi
    terburuk per bin mencapai 0,3027. Regresi isotonik menurunkan ECE ke 0,0
    (in-sample) dan Brier cold-start ke 0,1954, jadi perbaikannya murah: fit
    kalibrator per split **dari validation set**, simpan bersama *checkpoint*,
    dan sampai itu ada jangan tampilkan probabilitas mentah sebagai "tingkat
    kemungkinan".

    **Sudah diukur (bagian 7.5).** `data/fit_probability_calibration.py`
    memasang isotonic dan Platt pada validasi dan mengukurnya pada test. ECE
    turun 1,9–5,4× di luar sampel, dan pada scaffold Platt (Brier 0,2218)
    akhirnya mengalahkan konstanta laju dasar. Rekomendasi: **Platt per split**
    — ia mempertahankan AUROC persis karena monoton berparameter dua, sementara
    isotonic membayar 0,002–0,003 AUROC dengan n validasi hanya 2.534/4.560.
    Koefisien {a, b} sudah tersimpan di
    `runs_kaggle/calibration_from_validation.json`. **Yang tidak diselesaikan
    kalibrasi:** laju positif di pita `"Safe"` tetap 31–34 % pada kedua split
    entitas di bawah semua varian — penamaan pita adalah masalah daya pisah
    model, bukan masalah kalibrasi.

    **SELESAI (bagian 7.6).** Kalibrator Platt kini dilayani `api/app.py`,
    dengan splitnya dipilih oleh detektor regime §8.5, dan setiap respons
    memuat blok `calibration`. Pita risiko sengaja tetap mengikuti probabilitas
    mentah, karena tidak ada perbaikan separabilitas yang terukur untuk
    membenarkan pemotongan ulang seluruh angka yang sudah diterbitkan.

    **Dikoreksi (bagian 8.7 dan 8.8).** Kalibrator yang dipasang §7.6 ternyata
    peta yang salah untuk jalur ansambel §8.6: koefisiennya dipasang pada seed
    42 tunggal, sementara yang dilayani adalah rata-rata tiga seed. Pada
    cold-start ansambel mentah (ECE 0,0623) lebih baik daripada varian
    terkalibrasi mana pun, jadi jalur itu kini melapor `method =
    "seed_bagging"`. Pada scaffold justru sebaliknya (0,1142 mentah vs 0,0244
    dengan Platt), sehingga keputusannya dicatat sebagai temuan per-split. Satu
    bonus: laju positif pita `"Safe"` cold-start turun 31,9 % → 27,0 %, penurunan
    pertama pada angka itu — dan datangnya memang dari model yang lebih baik,
    bukan dari kalibrasi, persis seperti yang diramalkan §7.5.

14. **Bangun ulang dataset dengan kunci struktur, bukan accession (bagian
    2.3) — SELESAI sebagai tabel kedua, lihat 2.4 dan 2.4.1.** Ketiga cacat
    nol pada keluarannya (0 pasangan diri, 0 pasangan ganda, 0 pertentangan
    label), diverifikasi dengan membaca kembali baris yang ditulis, dan hitungan
    cacat pada tabel asli direproduksi persis oleh jalur kode kedua
    (17 / 6.814 / 580 / 259). Tabel asli **tidak** ditimpa, jadi setiap angka
    yang sudah diterbitkan tetap reproducible. Satu temuan metodologis ikut
    muncul: split scaffold pada tabel baru berbeda antara rdkit 2025.09.3 dan
    2025.09.6 (199.496 lawan 199.369 baris latih), sehingga versi rdkit harus
    ikut dilaporkan bersama angka scaffold mana pun — generalisasi §4 bahwa
    ukuran split identik lintas kedua versi itu hanya berlaku untuk tabel yang
    dikirim. Deskripsi cacat aslinya tetap di bawah ini sebagai catatan.

    **Bangun ulang dataset dengan kunci struktur, bukan accession (bagian
    2.3).** 1.706 id DrugBank hanya memetakan ke 1.678 molekul: 26 kelompok
    kembar struktur membuat 6.814 pasangan kimia muncul lebih dari sekali
    (13.761 baris), 580 di antaranya dengan label yang **bertentangan**, dan 17
    "interaksi" sebenarnya satu molekul dengan dirinya sendiri (6 berlabel 0).
    Split entitas sudah bebas dari kebocoran ini (0 baris terkontaminasi, hasil
    verifikasi perbaikan §2), jadi ini bukan kedaruratan — tetapi ia adalah
    batas atas ketepatan yang tidak dapat dilewati model mana pun. Satukan
    dengan rekomendasi negatif `degree_matched` (§1) dalam satu pembangunan
    ulang, lalu latih ulang ketiga rezim.

15. **`GET` dan `POST /api/predict` memakai molekul yang berbeda (bagian 7.4) —
    sudah diperbaiki.** Basis data nama lokal mengalahkan struktur yang dikirim
    pemanggil pada jalur `GET`; kini `explicit or DRUG_DB.get(name)` di kedua
    jalur. **Tindak lanjutnya juga selesai:** `likelihood_band()` tadinya
    terduplikasi antara `api/app.py` dan `src/explain.py:249` dengan nama pita
    yang berbeda ("Safe" vs "Low") dan ambang 0,7/0,4 tertulis dua kali.
    Keduanya kini mengimpor `src.utils.likelihood_band`, sehingga satu
    probabilitas memetakan ke satu nama pita di seluruh basis kode.
    `tests/test_likelihood_band_single_source.py` memaku pemetaannya, sifat
    monoton atas 201 titik, batas yang eksklusif, dan — lewat pemeriksaan AST —
    bahwa kedua pemanggil tidak mendefinisikan ulang fungsi itu maupun menulis
    tangga `> 0.7 ... else "Low"` secara inline.
16. **Pasang LibreOffice lalu bangun ulang `presentation/uts/PharmaGNN_Progres_UTS.pdf`
    (bagian 10.3) — SELESAI.** LibreOffice 26.8.2.2 dipasang dan PDF-nya
    dikonversi ulang dari `.pptx`; `pdftotext` memastikan kedua klaim tertarik
    hilang ("Export INT8 graf dynamo berhasil (502,7 KB...)" dan "UNIT TEST 603
    lulus"). Pemindaian artefak kini **46 dipindai, 0 klaim tertarik tanpa
    penanda**, dan `KNOWN_UNREBUILDABLE` di
    `tests/test_shipped_artifacts_have_no_retracted_claims.py` kosong. Satu
    temuan ikut muncul: kartu "Unit test" di `build_uts_deck.py` masih menyebut
    536 dan luput dari penjaga hitungan tes karena label dan nilainya dua string
    terpisah; polanya sudah ditambahkan ke `COUNT_CLAIM`. Perintah
    pembangunannya ada di `presentation/uts/STATUS_PDF.md`.

    **Seluruh 46 artefak kini bersih**, termasuk `paper/ieee/main.pdf` yang
    dibangun ulang dengan Tectonic setelah sweep 5 seed. Itu menuntut perbaikan
    pada lima generator yang menuliskan angka 3 seed secara hardcode dan pada
    lima dokumen yang memuat satu kalimat yang berbalik makna ("CI lebih lebar
    daripada selisihnya" menjadi salah pada n=5). Rinciannya di bagian 10.3.

17. **Artefak ONNX yang dikirim berasal dari model yang tidak pernah diukur
    (bagian 8.9) — SELESAI.** Kedua berkas `models/*.onnx` ternyata turunan
    `models/best_model.pt` (33/33 tensor cocok, 0/33 ke setiap *checkpoint*
    `runs_kaggle`), dan *checkpoint* itu mencetak AUROC 0,5728 / 0,5443 / 0,5854
    — hampir koin — melawan 0,9493 / 0,7590 / 0,6605 untuk *run* yang diukur.
    Karena berkas itu juga merupakan *fallback* diam terakhir di
    `_CKPT_CANDIDATES` dan semua jalur tersebut *gitignored*, mesin yang
    kebetulan tidak punya `runs_kaggle/random/best_model.pt` akan menjawab dari
    model nilai koin tanpa peringatan. Sudah diperbaiki: berkas dikeluarkan dari
    rantai otomatis (tetap bisa dipanggil lewat `DDI_CHECKPOINT`), dan kedua
    artefak ONNX diekspor ulang dari *checkpoint* terukur sehingga provenansnya
    terbalik menjadi 33/33 dan HYG-02 ikut tertutup. Yang masih **belum**
    dikerjakan dan bukan bagian audit ini: menjadikan ONNX benar-benar jalur
    yang dilayani API (lihat bagian 3.1 — API memanggil PyTorch, sehingga
    artefak ONNX yang baru pun belum dipakai produk yang berjalan).

18. **Ensemble yang disajikan diukur melalui jalur penyajiannya sendiri
    (bagian 8.10) — SELESAI.** Tes yang ada hanya mengikat jalur *checkpoint*
    secara struktural, pola yang §8.7 buktikan tidak cukup. Seluruh 3.333
    pasangan uji cold-start kini dinilai lewat
    `api.app.cold_start_ensemble_probability` sendiri, satu panggilan per
    pasangan: AUROC 0,7722 dengan selisih −3,9e-05 dari angka batched §8.7, nol
    kegagalan penyajian, dan bag tetap melampaui setiap anggotanya
    (0,7590 / 0,7523 / 0,7463). Dicatat juga jebakannya: perbandingan di atas
    600 pasangan sampel memberi 0,7278 baik lewat API maupun batched, jadi
    selisih pada subsampel bukan bukti cacat penyajian.

19. **Pilih dan dokumentasikan ambang keputusan, atau berhenti melaporkan F1
    (bagian 8.11).** Setiap F1 dan akurasi yang diterbitkan adalah potongan 0,5
    bawaan `src/utils.py:59` yang tidak pernah dipilih dari data. Pada *split*
    random itu tidak merugikan (+0,0002 F1), tetapi menala ambang di validasi
    membeli +0,0478 F1 pada cold_start (0,16) dan +0,0941 pada scaffold (0,18),
    dibayar akurasi −0,0207 dan −0,0587. Dua langkah yang audit **tidak**
    putuskan karena keduanya keputusan produk: (i) pilih titik operasi yang
    sesuai untuk penyaring klinis — *recall* tinggi biasanya lebih berharga
    daripada akurasi — lalu simpan ambangnya di samping koefisien Platt yang
    sudah ada; (ii) sampai itu diputuskan, hentikan perbandingan F1 lintas
    makalah dan pakai AUROC saja, karena F1 pada ambang yang tak pernah ditala
    membandingkan titik operasi arbitrer dengan titik operasi yang sudah ditala
    pihak lain.

20. **Celah ambang itu bias model, bukan prior data (bagian 8.12) — SELESAI
    sebagai pengukuran.** Pergeseran skor train→test mengalahkan pergeseran
    label 9× pada cold-start (−0,0966 vs −0,0109) dan 2,4× pada scaffold
    (−0,2441 vs −0,1022), sementara split random tidak bergeser sama sekali
    (+0,0013). Akibatnya pada scaffold interaksi **sejati** rata-rata diberi
    probabilitas 0,3670, di bawah batas 0,4, sehingga band yang dikirim
    melabeli interaksi nyata rata-rata sebagai "Safe". Yang **belum**
    dikerjakan: menaikkan daya pisah itu sendiri — satu-satunya perbaikan yang
    §7.5 dan §8.12 sama-sama tunjukkan bisa menggeser band (dan §8.7 sudah
    membuktikan arah yang benar: *seed bagging* menurunkan pangsa "Safe"
    cold-start dari 0,5068 ke 0,4236). Terkonfirmasi bukan cacat di sepanjang
    jalan: pemilihan checkpoint memakai val AUROC yang bebas-ambang
    (`kaggle_train.py:151`), dan `nn.BCEWithLogitsLoss()` tanpa `pos_weight`
    (`kaggle_train.py:135`) benar untuk set latih 1:1.

21. **Aturan kurasi menekan alarm palsu model pada obat demo (bagian 7.7) —
    SELESAI sebagai pengukuran, akarnya menunggu butir 14.** 14 dari 190
    pasangan demo dijawab aturan, jadi 92,6% jawaban memang dari model. Dari 14
    itu, 6 berbeda band dan keenamnya searah: model menaikkan pasangan yang
    ditandai aman — Omeprazole + Paracetamol 0,06 → 0,9426, Aspirin +
    Paracetamol 0,12 → 0,7723, Ibuprofen + Paracetamol 0,08 → 0,7344. Pada
    pasangan berbahaya model sepakat (selisih 0,028–0,102 untuk delapan entri
    ≥ 0,8). Artinya mencabut tabel kurasi akan memunculkan peringatan "High"
    pada kombinasi analgesik rutin. Semua pasangan "aman" itu pasangan obat
    ber-*degree* tinggi, jadi ini wujud klinis dari baseline degree-saja 0,8733
    (§1): perbaikan akarnya `degree_matched` negative sampling plus pelatihan
    ulang (butir 14), bukan menambah aturan. Dua aturan tidak terjangkau dari
    dropdown karena Atorvastatin, Amoxicillin dan Clavulanate tidak ada di
    `data/drugs_database.json`.

22. **`make check` di klona baru gagal alih-alih melewati (bagian 10.9) —
    SELESAI.** Pada pohon yang isinya tepat sebuah klona (`git ls-files` plus
    berkas tak-terlacak yang tidak di-ignore, tanpa `data/*.csv`, `*.pt`,
    `*.onnx`), suite memberi 547 lulus / 31 dilewati / 3 gagal / 2 error;
    sekarang 542 lulus / 41 dilewati / 0 gagal. Sebabnya satu: tujuh penjaga
    menguji `result["stage1_backend"] == "unavailable"`, padahal tanpa
    checkpoint tetapi dengan aturan kurasi yang cocok `stage1_predict`
    (`api/app.py:441`) melaporkan `curated_fallback`. Prasyaratnya kini
    terpusat di `tests/_artifacts.py` dan alasan melewatinya menyebut perintah
    yang memperbaikinya. Catatan metodologis di §10.9: simulasi `.gitignore`
    yang tidak memakai git sebagai sumbernya melaporkan 17 tes rusak; angka
    benarnya 5.
