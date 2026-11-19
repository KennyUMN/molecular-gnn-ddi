# Pre-processing dan Sanitasi Dataset PharmaGNN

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

## 1. Gambaran umum pipa pemrosesan data

Pemodelan interaksi antar-obat (*drug-drug interaction* atau DDI) berbasis graf molekuler memerlukan konversi representasi teks kimia menjadi struktur graf komputasional yang bersih, konsisten, dan bebas dari anomali struktural. Pada proyek PharmaGNN, data mentah bersumber dari basis data DrugBank yang diakses melalui repositori Therapeutics Data Commons (TDC). Dataset ini memuat 191.402 pasangan interaksi positif yang tercatat pada DrugBank, dengan total 1.706 obat DrugBank unik (mayoritas molekul kecil; juga peptida, ion logam, dan gas). Satu SMILES (DB11630) tidak dapat diparsing sehingga 259 baris dibuang dan 382.545 baris dipakai.

Pipa pemrosesan data diimplementasikan pada modul `src/dataset.py` dan `data/build_tdc_dataset.py`. Alur kerja terdiri dari tiga tahapan utama: sanitasi struktur kimia menggunakan pustaka RDKit, formulasi graf molekuler dua dimensi (2D) dengan vektor fitur 24 dimensi per atom, serta prosedur pengambilan sampel negatif non-edge seragam acak (seed 42) untuk menghasilkan pasangan non-interaksi seimbang berasio 1:1.

## 2. Sanitasi struktur kimia berbasis RDKit

Data molekuler di dalam basis data publik sering kali memuat variasi notasi penulisan string SMILES (*Simplified Molecular Input Line Entry System*), ketidaksesuaian isomeri stereo, molekul pelarut, serta garam counter-ion sisa formulasi farmasi. Modul pembersih menerapkan rangkaian validasi berurutan sebelum molekul dapat dikonversi menjadi graf komputasional.

### 2.1. Parsing dan standardisasi canonical SMILES

Setiap string SMILES diproses menggunakan fungsi `Chem.MolFromSmiles(smiles, sanitize=True)` dari pustaka RDKit. Operasi sanitasi bawaan RDKit mengeksekusi serangkaian transformasi internal:
1. Pembersihan properti terhitung (*property cache reset*).
2. Standardisasi representasi ikatan resonansi dan sistem cincin terkecil (*Smallest Set of Smallest Rings* atau SSSR).
3. Penetapan ulang aromatisitas cincin sesuai aturan Hückel ($4n + 2$ elektron $\pi$).
4. Penentuan keadaan konjugasi serta hibridisasi orbital setiap atom.

Setelah objek molekul tervalidasi, representasi dikonversi kembali ke bentuk string kanonikal non-stereokimia melalui `Chem.MolToSmiles(mol, isomericSmiles=False)`. Pengabaian informasi stereokimia dilakukan secara sengaja. Pada basis data TDC, sebagian entri memuat penandaan hidrogen eksplisit dan konfigurasi kiralitas stereo `[H][C@]`, sementara basis data referensi formulasi klinis sering kali menggunakan string terdelokalisasi datar. Penggunaan representasi kanonikal non-stereoisomer menjamin bahwa pencocokan identitas obat antar-dataset berjalan konsisten berdasarkan kerangka molekul aktif yang sama. Untuk menghemat waktu eksekusi saat memproses 382.804 baris pasangan interaksi, fungsi `canonical_smiles()` menerapkan mekanisme memoizasi kamus memori lokal.

### 2.2. Validasi valensi kimia dan kekulisasi cincin heteroaromatik

RDKit menjalankan pemeriksaan kekulisasi (*kekulization*) untuk memastikan cincin aromatik dapat didekomposisi menjadi struktur ikatan tunggal dan ganda resonansi yang stabil. Pemeriksaan ini mencakup validasi valensi atom heteroaromatik:
- Atom nitrogen netral dibatasi pada valensi 3, sementara nitrogen kuaterner bermuatan formal +1 diizinkan memiliki valensi 4.
- Atom sulfur divalidasi pada status oksidasi umum (tingkat valensi 2, 4, atau 6).
- Atom oksigen dan halogen diverifikasi agar tidak melampaui batas koordinasi kovalen fisibel.

Jika string SMILES masukan mengandung struktur kimia yang cacat, seperti nitrogen hipervalen tanpa muatan formal penyeimbang atau cincin yang tidak memenuhi kaidah aromatisitas, proses sanitasi RDKit akan gagal dan mengembalikan nilai `None`.

### 2.3. Fragmen garam dan counter-ion (salt stripping): tidak diimplementasikan

Banyak senyawa obat aktif diproduksi dalam bentuk garam kristalin atau solvat guna meningkatkan stabilitas fisik dan kelarutan air, contohnya hidroklorida ($\text{HCl}$), natrium ($\text{Na}^+$), tartrat, maleat, atau sitrat. Pada target biologis *in vivo*, ion anorganik pendamping tersebut terdisosiasi di dalam cairan fisiologis tubuh, sehingga afinitas farmakodinamik sepenuhnya ditentukan oleh entitas molekul organik aktif (*active pharmaceutical ingredient*).

Kode saat ini TIDAK melakukan salt stripping: `smiles_to_graph_rdkit()` mengonversi seluruh SMILES apa adanya, sehingga garam dan counter-ion yang tertulis sebagai fragmen terpisah (dipisah karakter titik) tetap menjadi simpul pada graf. Memilih komponen terhubung terbesar (*largest fragment*) adalah perbaikan yang direncanakan, belum dikerjakan, dan dampaknya terhadap hasil belum diukur.

### 2.4. Penanganan molekul korup dan eliminasi tanpa penggantian nol

Implementasi fungsi `smiles_to_graph` di modul `src/dataset.py` menolak penggunaan fallback diam-diam (*silent fallback*). Apabila sebuah string SMILES tidak dapat diparsing oleh RDKit atau menghasilkan nol atom, fungsi melemparkan galat eksplisit `ValueError`:

```python
def smiles_to_graph(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"unparsable or empty SMILES: {smiles!r}")
    return smiles_to_graph_rdkit(smiles)
```

Pada tingkat dataset (`DDIDataset` dan fungsi `split_dataset`), baris yang memuat string SMILES tidak valid langsung dieliminasi secara terhitung (`dropped_unparsable`). Pada data ini ada 1 obat (DB11630) dengan SMILES tak terparse, sehingga 259 baris dibuang (382.804 menjadi 382.545 baris; tercatat `rows_dropped_unparsable: 259` pada ketiga `summary.json`). Desain ini mencegah injeksi graf artifisial rantai linier atau matriks vektor nol (*zero vector*) yang berpotensi menyamarkan data korup sebagai molekul riil dan meracuni arah gradien pelatihan model.

## 3. Formulasi graf molekuler 2D G = (V, E)

Struktur kimia obat direpresentasikan secara matematis sebagai graf topologi kovalen tidak berarah $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, dengan $\mathcal{V}$ adalah himpunan simpul atom berat dan $\mathcal{E}$ adalah himpunan ikatan kovalen.

### 3.1. Konstruksi topologi tanpa kalkulasi konformer 3D

PharmaGNN sengaja memodelkan molekul pada dimensi topologi 2D tanpa menghitung konformasi tiga dimensi (3D). Perhitungan koordinat medan gaya mekanika molekular (seperti algoritma MMFF94 atau UFF) memerlukan waktu ratusan milidetik per konformer dan sensitif terhadap rotasi ikatan bebas pada suhu fisiologis. Sebaliknya, ekstraksi graf topologis 2D dari representasi SMILES jauh lebih singkat (waktu ekstraksi tidak diukur terpisah). Efisiensi komputasi ini memungkinkan PharmaGNN diintegrasikan pada arsitektur sistem tepi (*edge device*) dan antarmuka klinis dengan latensi rendah.

### 3.2. Spesifikasi matriks fitur simpul 24-dimensi

Setiap simpul atom $v \in \mathcal{V}$ dipetakan ke dalam vektor fitur bernilai riil $x_v \in \mathbb{R}^{24}$. Fitur ini menggabungkan karakteristik unsur kimiawi, hibridisasi orbital, dan topologi ikatan lokal:

| No | Komponen Fitur | Dimensi | Skema Pengkodean | Rentang Nilai |
| :--- | :--- | :---: | :--- | :--- |
| 1 | Simbol Unsur Kimia | 14 | One-Hot Encoding: `[C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, Unknown]` | $\{0, 1\}^{14}$ |
| 2 | Hibridisasi Orbital | 6 | One-Hot Encoding: `[SP, SP2, SP3, SP3D, SP3D2, Unknown]` | $\{0, 1\}^6$ |
| 3 | Derajat Valensi Atom | 1 | Normalisasi Skalar: $\text{TotalDegree} / 6.0$ | $[0.0, 1.0]$ |
| 4 | Muatan Formal Atom | 1 | Nilai Muatan Ionik Asli (integer, tidak dinormalisasi) | $\{-2, \dots, +4\}$ |
| 5 | Status Aromatisitas | 1 | Nilai Boolean: $1.0$ jika berada dalam cincin aromatik, $0.0$ jika alifatik | $\{0.0, 1.0\}$ |
| 6 | Jumlah Atom Hidrogen | 1 | Normalisasi Skalar: $\text{TotalNumHs} / 4.0$ | $[0.0, 1.0]$ |

Total dimensi fitur simpul adalah:
$$\dim(x_v) = 14 + 6 + 1 + 1 + 1 + 1 = 24$$

Elemen kimia di luar 13 unsur yang memiliki slot sendiri dipetakan ke indeks ke-14 (`Unknown`). Normalisasi pembagian dengan konstanta 6,0 pada derajat valensi dan 4,0 pada jumlah hidrogen menjaga kedua fitur tersebut pada skala $[0.0, 1.0]$. Muatan formal diteruskan apa adanya (pada 1.706 obat berkisar $-2$ sampai $+4$), sehingga bukan seluruh fitur kontinu berada di $[0, 1]$.

### 3.3. Matriks konektivitas sisi (edge index)

Konektivitas antar-atom disimpan dalam format Coordinate List (COO) berdimensi $2 \times 2E$, di mana $E$ adalah total ikatan kovalen di dalam molekul. Karena graf ikatan kimia bersifat tidak berarah, setiap ikatan tunggal antara atom $u$ dan atom $v$ didekomposisi menjadi dua sisi terarah bolak-balik:
$$(u \rightarrow v) \quad \text{dan} \quad (v \rightarrow u)$$

Lapisan `GATv2Layer` pada tulang punggung arsitektur PharmaGNN menghitung koefisien atensi langsung berdasarkan proyeksi vektor simpul sumber dan target. Oleh karena itu, vektor atribut ikatan (*edge attributes*) tidak dihitung di dalam `smiles_to_graph_rdkit()`, mengurangi alokasi memori tensor GPU selama pelatihan batch.

### 3.4. Penanganan kasus ekstrem dan molekul atom tunggal

Untuk molekul yang terdiri dari satu atom terisolasi atau ion monoatomik seperti ion litium atau garam yang tidak terhubung, himpunan ikatan bernilai kosong ($E = 0$). Pipa pemrosesan menginisialisasi tensor konektivitas sisi sebagai matriks kosong bertipe integer 64-bit dengan dimensi terdefinisi:
```python
edge_index = torch.empty((2, 0), dtype=torch.long)
```
Inisialisasi ini menjamin bahwa operasi konvolusi graf PyTorch Geometric tetap menerima bentuk tensor yang sah tanpa memicu galat dimensi tak terdefinisi (*out of bounds dimension error*).

## 4. Prosedur negative sampling non-edge seragam acak

### 4.1. Formulasi ketiadaan label negatif eksplisit

Basis data klinis farmakologi seperti DrugBank dan repositori TDC beroperasi di bawah asumsi dunia terbuka (*open-world assumption*). Basis data hanya mencatat pasangan interaksi yang telah terbukti secara positif ($y = 1$). Ketiadaan catatan interaksi antara dua obat tidak membuktikan bahwa kedua obat tersebut aman jika dikonsumsi bersamaan secara klinis. Kondisi ini menyebabkan himpunan data mentah tidak memiliki label negatif terverifikasi ($y = 0$).

Untuk memformulasikan pelatihan model ke dalam tugas klasifikasi biner terawasi (*supervised binary classification*), diperlukan prosedur penarikan sampel negatif (*negative sampling*) dari semesta pasangan obat yang tidak tercatat berinteraksi di dalam graf DDI (satu himpunan obat, bukan graf bipartit).

### 4.2. Algoritma non-edge sampling 1:1

Prosedur pembangkitan sampel negatif diimplementasikan di `data/build_tdc_dataset.py`. Misalkan $\mathcal{D}$ adalah semesta seluruh obat unik dan $\mathcal{E}^+ \subset \mathcal{D} \times \mathcal{D}$ adalah himpunan pasangan interaksi positif. Himpunan pasangan negatif $\mathcal{E}^-$ dibentuk melalui algoritma berikut:

1. Ekstraksi seluruh pasangan positif kanonikal terurut $(d_i, d_j)$ dengan $d_i < d_j$ untuk mengabaikan orientasi urutan pasangan.
2. Inisialisasi generator bilangan acak semu terdistribusi seragam dengan nilai benih tetap (`seed = 42`), sehingga hasil dapat direproduksi.
3. Penarikan sampel dua obat secara acak $d_a, d_b \in \mathcal{D}$ dengan syarat $d_a \neq d_b$.
4. Pengujian keanggotaan: pasangan kandidat $(d_a, d_b)$ diterima ke dalam himpunan $\mathcal{E}^-$ jika dan hanya jika:
   $$(d_a, d_b) \notin \mathcal{E}^+ \quad \text{dan} \quad (d_a, d_b) \notin \mathcal{E}^-$$
5. Pengulangan proses sampling hingga kardinalitas pasangan negatif tepat menyamai kardinalitas pasangan positif:
   $$|\mathcal{E}^-| = |\mathcal{E}^+| = 191.402$$

Hasil akhir proses ini menghasilkan dataset seimbang dengan total $382.804$ pasangan obat ($50\%$ positif dan $50\%$ negatif).

### 4.3. Bias derajat topologi (pintasan identitas obat)

Pada graf interaksi obat biologis riil, distribusi derajat simpul (*node degree*) mengikuti hukum pangkat (*power-law distribution*). Obat antikoagulan dan kardiovaskular populer seperti Warfarin, Aspirin, dan Simvastatin memiliki derajat koneksi interaksi yang sangat tinggi, sementara molekul dengan indikasi langka memiliki sedikit interaksi.

Jika prosedur sampling negatif mengambil entitas obat baru di luar semesta obat positif, model jaringan saraf dapat mengeksploitasi celah berupa perbedaan frekuensi kemunculan obat (*shortcut learning*), di mana model cukup menghafal identitas obat berderajat tinggi untuk memprediksi label tanpa mempelajari pola kimia molekuler. Sampling negatif dibatasi pada semesta obat yang sama ($\mathcal{D}_{\text{neg}} \equiv \mathcal{D}_{\text{pos}}$), tetapi pembatasan ini TIDAK menyeimbangkan frekuensi kemunculan per obat antar kelas: rata-rata derajat sama hanya karena konstruksi, sedangkan korelasi derajat per obat antara graf positif dan negatif kira-kira $-0.91$ (audit). Akibatnya identitas obat saja sudah prediktif; baseline tanpa struktur kimia (frekuensi positif per obat) mencapai AUROC sekitar 0.88 pada random split. Skor random split 0.9493 karena itu sebagian merupakan pintasan, dan angka cold-start/scaffold adalah ukuran yang lebih jujur.

### 4.4. Keterbatasan metodologis negatif sintetis

Rasio keseimbangan 1:1 yang digunakan pada dataset pelatihan merupakan artefak rancangan sintetis untuk keperluan optimasi fungsi rugi *binary cross-entropy*. Pada praktik skrining resep rumah sakit di dunia nyata, prevalensi pasangan obat yang benar-benar berinteraksi merugikan diperkirakan berada pada rasio 1:4 hingga 1:20.

Konsekuensi matematis dari rancangan ini adalah metrik evaluasi seperti Area Under the Precision-Recall Curve (AUPRC) dan F1-score yang diukur pada populasi pengujian mencerminkan *base rate* 50%. Jika model diuji pada populasi dengan prevalensi interaksi rendah khas lingkungan klinis, nilai presisi dan AUPRC dipastikan akan mengalami penurunan kurva secara proporsional sesuai teorema Bayes. Pengungkapan keterbatasan ini dicatat secara terbuka sebagai batasan metodologis dataset latih.

## 5. Ringkasan integritas data dan verifikasi kode

Pipa sanitasi dan pra-pemrosesan diuji secara sistematis melalui modul pengetesan unit `tests/test_pipeline.py`. Pengujian mencakup lima skenario pembuktian integritas data (tidak ada uji untuk salt stripping karena fitur tersebut belum ada):
1. Ketahanan terhadap string kosong dan karakter spasi, yang diverifikasi membangkitkan galat `ValueError`.
2. Kemampuan memproses molekul ionik monoatomik dan garam terpisah tanpa galat ukuran tensor.
3. Eliminasi baris yang memuat struktur SMILES cacat tanpa menyisipkan data tiruan.
4. Uji independensi proses dan stabilitas hasil partisi data berbasis fungsi hash terhadap variasi nilai benih (*seed independence*).
5. Bukti invarian komutatif pada representasi pasangan molekul, menjamin $f(A, B) \equiv f(B, A)$.
