# Naskah Presentasi Progres UTS · PharmaGNN

Total sekitar 9–10 menit. Bahasa lisan, boleh diucapkan dengan kata-kata sendiri.
Bagian di dalam [kurung siku] adalah aksi, bukan untuk dibaca.

## Slide 1 · Judul

Selamat pagi, Pak David. Kami kelompok PharmaGNN: Amanda, Aisha, Kenny, dan Vaurolla.

Proyek kami mencoba memperkirakan apakah dua obat aman diminum bersamaan, hanya dengan melihat struktur kimianya. Hari ini kami laporkan progres kami: apa yang sudah berjalan, hasil sementaranya, dan apa yang belum selesai.

## Slide 2 · Masalah & tujuan

Banyak orang, terutama lansia, minum beberapa obat sekaligus. Sebagian kombinasi obat bisa berbahaya. Contohnya, obat pengencer darah yang diminum bersama aspirin bisa memicu perdarahan.

Masalahnya, kombinasi obat itu sangat banyak. Dari 1.706 obat di data kami saja, ada sekitar 1,45 juta pasangan. Tidak mungkin semuanya dicek di laboratorium satu per satu.

Jadi tujuan kami ada tiga. Pertama, membuat model yang bisa menebak peluang interaksi dari struktur dua obat. Kedua, mengujinya secara jujur pada obat yang belum pernah dilihat model. Ketiga, membuat modelnya cukup kecil supaya bisa dipakai di aplikasi sederhana.

## Slide 3 · Dataset

Datanya kami ambil dari Therapeutics Data Commons, yang bersumber dari DrugBank. Isinya sekitar 383 ribu pasangan obat. Separuhnya pasangan yang memang tercatat berinteraksi, separuhnya lagi pasangan acak sebagai pembanding.

Setiap obat kami ubah menjadi semacam "peta atom". Atom menjadi titik, dan ikatan antaratom menjadi garis. Peta inilah yang dibaca model.

Bagian yang paling penting ada di bawah. Kami menguji model dengan tiga cara. Cara random paling mudah, karena obat yang diuji sudah pernah dilihat saat latihan. Cara scaffold lebih sulit, karena kerangka molekulnya berbeda. Cara cold-start paling mirip dunia nyata, karena obat yang diuji benar-benar baru bagi model.

## Slide 4 · Cara kerja model

Cara kerjanya ada dua tahap.

Tahap pertama hanya melihat sisi kimia. Model membaca peta atom kedua obat dengan cara yang sama, lalu mencari bagian-bagian penting di tiap molekul. Setelah itu, bagian penting dari obat A "dipertemukan" dengan bagian penting dari obat B. Hasilnya satu angka, yaitu peluang kedua obat berinteraksi. Kami juga memastikan urutan obat tidak berpengaruh, jadi A dengan B hasilnya sama dengan B dengan A.

Tahap kedua menyesuaikan skor tadi dengan kondisi pasien, misalnya usia atau fungsi ginjal. Bagian ini masih tahap awal. Angka penyesuaiannya sebagian kami ambil dari laporan efek samping FDA, sebagian kami tentukan sendiri, dan semuanya belum divalidasi.

## Slide 5 · Hasil

Ini hasil utama kami. Angka yang dipakai namanya AUROC. Sederhananya, 0,5 artinya model hanya menebak asal, dan 1 artinya sempurna.

Batang merah adalah model kami, batang abu-abu adalah metode pembanding yang lebih sederhana dan bukan deep learning.

Di cara random, skor kami 0,95. Kelihatannya tinggi, tapi cara ini terlalu mudah, karena metode sederhana pun bisa mencapai 0,89.

Angka yang paling kami percaya adalah cold-start, yaitu obat yang benar-benar baru. Di sini skor kami sekitar 0,76, sedikit di atas pembanding. Di cara scaffold, model kami dan pembanding masih hampir sama. Itu pekerjaan rumah kami.

Supaya hasilnya bukan kebetulan, cold-start dan scaffold kami ulang tiga kali dengan pengacakan berbeda. Hasilnya cukup stabil.

## Slide 6 · Deployment

Modelnya cukup kecil, kurang dari 1 MB. Untuk sekali menebak satu pasangan obat, model butuh sekitar 0,2 milidetik di laptop biasa. Kalau dihitung lewat aplikasi dari awal sampai akhir, sekitar 6 sampai 8 milidetik.

Kami juga punya 687 tes otomatis untuk memastikan kodenya berjalan benar.

Ada satu yang belum berhasil. Kami mencoba versi model yang lebih dikompres, tapi proses ekspornya gagal. Jadi untuk sekarang kami pakai versi biasa.

## Slide 7 · Demo

[Klik video untuk memutar.]

Ini aplikasi yang kami buat untuk orang awam. Pengguna memilih obatnya, di sini Warfarin dan Aspirin. Lalu pengguna bisa mengisi data pasien. Ini boleh dilewati, tapi di contoh ini kami isi usia 68 tahun. Setelah tombol "Cek" ditekan, hasilnya muncul: berbahaya, 96 dari 100, beserta alasannya dalam bahasa sehari-hari.

Satu catatan dari kami. Pasangan Warfarin dan Aspirin ini ada di daftar aturan yang kami susun sendiri, jadi skor dasarnya diambil dari daftar itu. Skor asli dari model untuk pasangan ini 0,885. Untuk pasangan obat lain yang tidak ada di daftar, skornya sepenuhnya dari model.

## Slide 8 · Status

Kami rangkum progres kami. Di kiri adalah yang sudah berjalan: pengolahan data, pelatihan dan pengujian model, pengulangan percobaan, metode pembanding, ekspor model, dan aplikasi demo.

Di kanan adalah yang belum selesai. Kami ingin jujur soal ini. Model belum kami uji apakah bagian molekul yang dianggap penting memang cocok dengan pengetahuan kimia. Penyesuaian berdasarkan kondisi pasien belum divalidasi. Di cara scaffold, model kami baru setara pembanding. Kami juga masih menunggu akses data rumah sakit MIMIC-IV.

## Slide 9 · Pelajaran

Ada tiga pelajaran besar dari setengah semester ini.

Pertama, skor tinggi belum tentu berarti model pintar. Skor 0,95 di cara random ternyata sebagian karena model sudah mengenal obatnya.

Kedua, selalu pakai pembanding. Tanpa pembanding sederhana, kami tidak akan tahu bahwa di cara scaffold model kami belum lebih unggul.

Ketiga, jangan percaya satu kali percobaan. Setelah diulang tiga kali, angka kami sedikit berubah. Satu angka saja bisa menyesatkan.

## Slide 10 · Rencana & penutup

Sampai UAS ada empat hal yang akan kami kerjakan. Pertama, menguji apakah bagian molekul yang dianggap penting oleh model memang masuk akal secara kimia. Kedua, memperbaiki hasil di cara scaffold. Ketiga, memvalidasi penyesuaian kondisi pasien, termasuk dengan data MIMIC-IV. Keempat, merapikan eksperimen dan menulis laporan akhir.

Sekian dari kami. Terima kasih, Pak. Silakan kalau ada pertanyaan.

---

## Contekan kalau ditanya

Prinsipnya, jawab singkat dan jujur. Kalau tidak yakin, bilang: "Itu belum kami cek, Pak. Kami catat untuk UAS." Jawaban itu lebih aman daripada menebak.

| Kalau ditanya | Jawaban singkat |
|---|---|
| Kenapa pakai GNN? | Molekul memang berbentuk jaringan atom dan ikatan, jadi model yang membaca jaringan (graf) cocok dengan bentuk datanya. |
| Apa itu AUROC? | Ukuran seberapa baik model membedakan pasangan yang berinteraksi dari yang tidak. 0,5 berarti menebak asal, 1 berarti sempurna. |
| Kenapa skor random tinggi tapi yang lain turun? | Di cara random, obat yang diuji sudah pernah dilihat saat latihan, jadi model bisa "hafal". Cold-start lebih jujur karena obatnya baru. |
| Kenapa di scaffold belum lebih baik dari pembanding? | Belum tahu pasti. Itu target kami sampai UAS. |
| Data negatifnya dari mana? | Pasangan acak yang tidak tercatat berinteraksi. Mungkin ada yang sebenarnya berinteraksi tapi belum tercatat. Itu keterbatasan data. |
| Angka penyesuaian pasien dari mana? | Untuk usia, dari laporan efek samping FDA (FAERS). Yang lain kami tentukan sendiri berdasarkan pedoman. Belum divalidasi. |
| Kenapa demo Warfarin + Aspirin pakai daftar aturan? | Untuk beberapa pasangan yang sudah sangat dikenal, kami pakai daftar aturan. Skor asli model untuk pasangan ini 0,885, juga tinggi. |
| Sudah bisa dipakai pasien? | Belum. Ini alat riset tugas kuliah, bukan alat diagnosis. |
| Kenapa tidak ada EDA? | EDA sudah ada di laporan bagian 1, di slide hanya diringkas. Data seimbang 50:50, ±84% obat di bawah 500 Dalton, ±75% lolos semua aturan Lipinski, 1 obat gagal dibaca sehingga 259 pasangan dibuang, dan tiap obat muncul di 224–1.037 pasangan. |
| Ini regresi atau klasifikasi? | Klasifikasi biner (berinteraksi atau tidak). Outputnya peluang 0–1, dan loss-nya BCE. |
| Cutoff "berbahaya" dari mana? | Evaluasi memakai ambang 0,5 karena data seimbang, dan AUROC tidak memakai ambang. Ambang di aplikasi (>0,7 berbahaya, >0,4 hati-hati) ditentukan tim dan belum divalidasi klinis. Skor 96/100 adalah skor risiko, bukan peluang pasti. |
| Pembandingnya apa? | Sidik jari molekul (ECFP4) yang diolah dengan XGBoost. Metode klasik yang umum dipakai. |
