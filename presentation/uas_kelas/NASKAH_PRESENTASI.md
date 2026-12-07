# Naskah Presentasi UAS Kelas · PharmaGNN (15 Menit)

Total estimasi: **≈ 14 menit 06 detik** (846 detik) pada kecepatan bicara kelas 110 kata/menit + jeda klik/pergantian pembicara (sisakan ~1 menit buffer dari alokasi 15 menit).

## Pembagian Waktu 4 Pembicara

| Pembicara | Slide | Estimasi Waktu |
| --- | --- | --- |
| Amanda | Slide 1–4 (4 slide) | 3 menit 20 detik (200 dtk) |
| Aisha | Slide 5–9 (5 slide) | 3 menit 45 detik (225 dtk) |
| Kenny | Slide 10–13 (4 slide) | 3 menit 35 detik (215 dtk) |
| Vaurolla | Slide 14–17 (4 slide) | 3 menit 26 detik (206 dtk) |

> Catatan: Teks di bawah identik dengan speaker notes pada tiap slide di `PharmaGNN_UAS_Presentasi.pptx`. Dihasilkan otomatis oleh `build_kelas_deck.py`.

## Slide 1 · PharmaGNN — Memprediksi interaksi obat dari struktur kimia — Amanda (~52 detik)

Selamat pagi, Pak David dan teman-teman. Kami dari kelompok PharmaGNN: ada saya Amanda, lalu Aisha, Kenny, dan Vaurolla. Di presentasi UAS Deep Learning hari ini, kami ingin menjawab satu pertanyaan penting: bisakah komputer menebak apakah dua obat berbahaya diminum bersamaan, cukup dari struktur kimianya saja? Di kanan slide ini terlihat contoh graf molekul Aspirin yang dibaca model kami. Selama empat belas menit ke depan kami akan bahas masalah, cara uji yang jujur, cara kerja model, sampai batas dan aplikasinya. Mari mulai dari masalah nyatanya.

## Slide 2 · Banyak obat sekaligus memicu risiko interaksi tak terduga — Amanda (~50 detik)

Banyak pasien, terutama lansia, rutin minum tiga sampai lima obat sekaligus setiap hari — kondisi ini disebut polifarmasi. Masalahnya, obat yang aman sendirian bisa berbahaya jika digabung. Contohnya di atas: Warfarin sebagai pengencer darah ditambah Aspirin pereda nyeri bisa memicu perdarahan hebat. Di dataset kami saja ada 1.706 obat unik. Jika semua dipasangkan dua-dua, ada sekitar 1,45 juta kemungkinan pasangan obat. Menguji jutaan kombinasi itu satu per satu di laboratorium jelas mustahil, sehingga kita membutuhkan alat skrining cepat berbasis deep learning.

## Slide 3 · Obat diubah menjadi graf: atom = titik, ikatan = garis — Amanda (~51 detik)

Lalu bagaimana komputer membaca molekul obat? Pertama, dari nama obat seperti Aspirin, kimia punya format teks satu baris bernama SMILES di kotak tengah. Kedua, dengan RDKit, teks SMILES itu diubah menjadi graf molekul nyata di panel kanan: setiap atom menjadi titik — biru untuk karbon, merah untuk oksigen — dan setiap ikatan kimia menjadi garis. Setiap atom juga membawa 24 fitur kimia seperti unsur, muatan, jumlah tetangga, dan cincin. Intinya, model kami belajar langsung dari bentuk graf molekul, bukan menghafal nama merek obatnya.

## Slide 4 · 382.804 pasangan obat: separuh positif, separuh pembanding — Amanda (~47 detik)

Data latih kami berisi 382.804 pasangan obat dari DrugBank melalui Therapeutics Data Commons. Seperti batang di atas, komposisinya tepat lima puluh banding lima puluh: 191.402 pasangan positif yang tercatat berinteraksi, dan 191.402 pasangan negatif acak sintetis sebagai pembanding. Keseimbangan ini mencegah model curang menebak satu kelas terus. Dari seribu tujuh ratus enam obat unik tersebut, ukuran mediannya 24 atom berat, didominasi 71 persen karbon. Selanjutnya Aisha akan menjelaskan bagian terpenting: kenapa cara menguji model sangat menentukan.

## Slide 5 · Nilai ujian tinggi belum tentu paham — bisa saja hafal — Aisha (~49 detik)

Terima kasih, Amanda. Bayangkan ujian di kelas: jika soal ujian akhir persis mirip soal latihan kemarin lalu kita dapat seratus, apakah pasti paham? Belum tentu — bisa saja hafal jawabannya. Di machine learning, pembagian data latih dan uji disebut split. Kalau split-nya bocor, skor tinggi itu menipu. Karena itu kami menguji tiga skenario dari mudah ke sulit: random split, cold-start split, dan scaffold split.

## Slide 6 · Random split: pasangan obat diacak ke seluruh tabel — Aisha (~47 detik)

Pertama, random split. Bayangkan sepuluh obat A sampai J disusun menjadi grid obat kali obat di kiri; tiap kotak adalah satu pasangan, dan diagonal strip tidak dipakai. Di random split, pasangan langsung diacak ke latih biru, validasi kuning, dan uji merah. Lihat baris A yang dibingkai tebal — anggap Warfarin: obat A muncul di biru, kuning, DAN merah sekaligus! Model pun mudah menghafal profil obat A tanpa paham kimianya, seperti ujian memakai soal latihan yang diacak.

## Slide 7 · Cold-start: bagi OBAT dulu, pasangan nyebrang DIBUANG — Aisha (~49 detik)

Kedua, cold-start split. Di sini kami membagi OBAT-nya dulu: A sampai F obat latih, G dan H validasi, I dan J obat uji. Sesuai kode kami, pasangan masuk uji HANYA jika KEDUA obatnya obat uji — blok merah kecil di pojok kanan bawah. Semua kotak abu-abu bertanda silang adalah pasangan nyebrang — satu latih, satu uji — dan semuanya DIBUANG agar nol obat bocor. Efeknya di kanan bawah: 261.359 baris latih berbanding 3.333 baris uji, jujur mewakili obat baru.

## Slide 8 · Scaffold split: bagi per keluarga kerangka molekul — Aisha (~43 detik)

Ketiga, scaffold split. Pasangan nyebrang tetap dibuang, tetapi obat dikelompokkan dulu berdasarkan keluarga kerangka molekul atau Bemis-Murcko scaffold. Di kiri ada empat kerangka cincin berbeda: satu keluarga utuh harus masuk sisi yang sama dan tidak boleh pecah. Di grid kanan terlihat garis hitam pemisah antarkeluarga, dengan seluruh Kerangka 4 masuk blok uji, menghasilkan 200.384 baris latih dan 10.923 baris uji — seperti ujian dengan keluarga molekul baru.

## Slide 9 · Tiga cara menguji, tiga tingkat kesulitan — Aisha (~37 detik)

Tabel ini merangkum ketiganya. Random membagi pasangan seperti soal latihan diacak, AUROC kami 0,9640. Cold-start membagi obat tanpa tumpang tindih, skornya 0,7340. Scaffold membagi keluarga kerangka, paling sulit, skornya 0,6693. Patokan utama kami adalah cold-start rata-rata lima seed karena paling jujur untuk obat baru. Berikutnya Kenny akan menjelaskan cara kerja model dan kenapa angka random split menipu.

## Slide 10 · Enam langkah dari dua graf molekul ke satu peluang — Kenny (~65 detik)

Terima kasih, Aisha. Model PharmaGNN bekerja dalam enam langkah sederhana. Di fase biru, langkah satu sampai tiga memproses obat A dan B terpisah memakai bobot yang sama: pertama, SMILES menjadi graf atom; kedua, lewat tiga lapis GATv2 setiap atom ngobrol dengan tetangganya agar paham lingkungan kimianya; ketiga, seluruh atom diringkas menjadi empat gugus penting per obat. Barulah di fase merah kedua obat bertemu: keempat, gugus A dan B saling lirik lewat cross-attention; kelima, digabung secara simetris; keenam, keluar peluang nol sampai satu. Modelnya ringan, 118.021 parameter, dan memberi peluang 0,837 untuk Warfarin plus Aspirin.

## Slide 11 · Simetri: f(A, B) = f(B, A), tukar urutan hasilnya sama — Kenny (~51 detik)

Satu sifat wajib model interaksi obat adalah simetri: urutan input tidak boleh mengubah prediksi. Minum Warfarin lalu Aspirin sama persis dengan Aspirin lalu Warfarin. Lihat dua jalur di atas: saat kedua obat ditukar, skor dari PharmaGNN tetap sama persis, 0,837, sehingga f(A, B) sama dengan f(B, A). Kami menguncinya di rumus gabungan memakai perkalian elemen dan selisih mutlak. Seperti contoh angka di kanan bawah: tiga kali tujuh sama dengan tujuh kali tiga, dan selisih mutlaknya sama-sama empat — dijamin penuh oleh matematika.

## Slide 12 · Makin jujur cara menguji, makin turun skor AUROC — Kenny (~49 detik)

Ini hasil evaluasi utama dalam metrik AUROC: nol koma lima artinya menebak seperti lempar koin, sedangkan satu koma nol selalu benar membedakan interaksi dan non-interaksi. Batang merah adalah PharmaGNN kami, batang abu-abu pembanding ECFP4 plus XGBoost, dan garis tipis di puncak menunjukkan variasi antar-seed. Di cold-start lima seed kami 0,7340 melawan XGBoost 0,7234; di scaffold lima seed kami 0,6693 melawan 0,6566. Di kanan, random split tiga seed mencapai 0,9640; XGBoost sengaja dikosongkan karena fokus uji kami di obat baru.

## Slide 13 · Kenapa 0,9640 menipu? Hitung popularitas saja 0,8852 — Kenny (~50 detik)

Kalau random split bisa dapat 0,9640, kenapa kami bilang angka itu menipu? Lihat diagram kecil di kiri: obat populer yang punya banyak koneksi cenderung selalu berinteraksi. Kami menguji baseline hitung-popularitas obat tanpa melihat struktur kimia sama sekali, dihitung di seluruh tabel — hasilnya sudah meraih AUROC 0,8852 pada batang kuning! Di random split, obat populer hadir di latih dan uji sehingga mudah dihafal. Maka angka jujur untuk obat baru adalah cold-start, 0,7340. Selanjutnya Vaurolla akan mengulas batasan dan pengembangan proyek kami.

## Slide 14 · Tiga keterbatasan yang kami temukan — Vaurolla (~65 detik)

Terima kasih, Kenny. Kami juga mencatat tiga keterbatasan secara jujur. Pertama, selisih cold-start kami plus 0,0106 di atas XGBoost belum signifikan secara statistik, dengan t 1,255 di bawah batas 2,776. Namun pada uji terpisah memakai bag 5 seed (42 sampai 46), korelasi error keduanya hanya 0,58, sehingga gabungan lima puluh lima puluh naik ke 0,7711. Kedua, pada data eksternal TwoSides, MIMIC, dan FAERS skornya sekitar nol koma lima karena label DrugBank berbeda dari efek samping nyata pasien. Ketiga, error kalibrasi ECE cold-start masih 0,141 — tanda model terlalu percaya diri di obat baru.

## Slide 15 · Menebak jenis interaksi & menggabung data pasien — Vaurolla (~45 detik)

Dari batasan itu kami lanjut ke dua pengembangan. Di panel kiri, model menebak jenis interaksi dari 86 kelas: pada cold-start, top-1 mencapai 0,454 dan top-3 mencapai 0,702 atau sekitar 70 persen — pembanding random top-1 di 0,785. Di panel kanan, kami menggabungkan fitur molekul dengan data pasien MIMIC-IV sebanyak 406.255 admisi dan 172.601 pasien, dipisah ketat per pasien. Hasilnya jelas: molekul saja 0,6252, pasien saja 0,6640, dan hybrid gabungan naik ke 0,6903.

## Slide 16 · Dari model cepat di CPU ke aplikasi untuk orang awam — Vaurolla (~49 detik)

Kami juga membungkus model ini menjadi prototipe aplikasi cek obat untuk orang awam seperti tampilan ponsel di kanan. Tahap pertama memakai model GNN versi ONNX untuk menghitung peluang dari struktur kimia, dengan kecepatan sekitar 0,21 milidetik per pasangan di satu thread CPU laptop tanpa GPU. Tahap kedua menambahkan penyesuaian usia, ginjal, dan genotipe CYP. Perlu kami tegaskan, bobot tahap kedua ini diambil dari literatur dan belum divalidasi secara klinis, sehingga aplikasi ini murni prototipe edukasi dan bukan pengganti dokter.

## Slide 17 · Tiga pelajaran utama dari proyek PharmaGNN — Vaurolla (~47 detik)

Sebagai penutup, ada tiga pelajaran utama dari proyek PharmaGNN. Pertama, cara menguji menentukan arti angka: random 0,9640 mudah menipu, sedangkan cold-start 0,7340 jauh lebih jujur untuk obat baru. Kedua, GNN melengkapi baseline tradisional seperti XGBoost — walau belum unggul signifikan sendirian, gabungannya lebih kuat. Ketiga, lompatan performa berikutnya ada pada konteks klinis pasien, terbukti di fusi MIMIC-IV yang naik dari 0,6252 ke 0,6903. Terima kasih atas perhatian Pak David dan teman-teman, kami persilakan jika ada pertanyaan.
