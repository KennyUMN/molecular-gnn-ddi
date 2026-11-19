# Rekayasa Fitur Molekuler dan Parameter Personalisasi Klinis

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

Dokumen ini memaparkan metodologi rekayasa fitur dalam proyek PharmaGNN. Sistem ini memisahkan representasi data menjadi dua lapisan: representasi kimia invarian pada tingkat molekul (Tahap 1) dan modulasi risiko adaptif berbasis parameter klinis pasien (Tahap 2). Pemisahan ini dirancang agar inferensi kimiawi murni tetap konsisten secara deterministik, sementara estimasi risiko akhir dapat disesuaikan secara proporsional dengan kondisi fisiologis dan genetik pasien.

---

## 1. Representasi Graf Molekuler pada Tingkat Atom

Setiap senyawa obat direpresentasikan sebagai graf molekuler tidak berarah $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, dengan $\mathcal{V}$ menyatakan himpunan atom dan $\mathcal{E}$ menyatakan himpunan ikatan kovalen. Konversi dari notasi SMILES (*Simplified Molecular Input Line Entry System*) ke struktur graf dilakukan menggunakan pustaka RDKit melalui fungsi `smiles_to_graph_rdkit`.

### 1.1 Vektor Fitur Simpul Atom ($x_v \in \mathbb{R}^{24}$)

Setiap simpul atom $v \in \mathcal{V}$ dikodekan ke dalam vektor fitur berdimensi 24 yang mencakup sifat fisikokimia lokal:

1. **Simbol Unsur (One-hot 14 dimensi):** Mengidentifikasi unsur kimia yang umum ditemukan pada molekul obat yang disetujui FDA, yaitu karbon (C), nitrogen (N), oksigen (O), belerang (S), fluor (F), fosfor (P), klor (Cl), brom (Br), iodium (I), boron (B), silikon (Si), natrium (Na), kalium (K), serta kategori cadangan (*Unknown*).
2. **Hibridisasi Orbital (One-hot 6 dimensi):** Menentukan geometri ikatan orbital atom, mencakup SP, SP2, SP3, SP3D, SP3D2, dan *Unknown*.
3. **Derajat Valensi (1 dimensi):** Jumlah ikatan total yang terhubung ke atom, dinormalisasi dengan membagi nilainya dengan 6.0 ($\text{TotalDegree} / 6.0$).
4. **Muatan Formal (1 dimensi):** Nilai muatan ionik bersih atom dalam bentuk skalar, diteruskan apa adanya tanpa normalisasi (pada 1.706 obat berkisar $-2$ sampai $+4$).
5. **Aromatisitas Cincin (1 dimensi):** Nilai biner bernilai 1.0 jika atom berada di dalam sistem cincin aromatik terkonjugasi, dan 0.0 jika alifatik.
6. **Jumlah Atom Hidrogen Terikat (1 dimensi):** Jumlah atom hidrogen implisit maupun eksplisit yang terikat pada atom, dinormalisasi dengan membagi nilainya dengan 4.0 ($\text{TotalNumHs} / 4.0$).

### 1.2 Topologi Ikatan Tanpa Fitur Tepi Buatan

Keterhubungan antar-atom direpresentasikan oleh matriks indeks tepi `edge_index` berukuran $[2, 2E]$. Setiap ikatan kimia kovalen diduplikasi dalam dua arah, yaitu $(u \rightarrow v)$ dan $(v \rightarrow u)$, untuk mempertahankan sifat graf tidak berarah.

Model ini tidak mengikutsertakan vektor fitur tepi tambahan (`edge_attr`). Keputusan teknis ini diambil karena lapisan Graph Attention Network v2 (GATv2) yang digunakan menghitung bobot atensi dinamis secara langsung dari interaksi representasi simpul sumber dan simpul target. Meniadakan atribut tepi yang redundan menurunkan beban komputasi memori pada prosesor CPU klinik serta menjaga kompatibilitas penuh selama proses ekspor ke format biner ONNX.

---

## 2. Pengelompokan Substruktur Terpelajari (Soft Substructure Assignment)

Untuk mendeteksi interaksi antar-obat, model perlu mengidentifikasi gugus farmakofor fungsional yang bertanggung jawab atas pengikatan enzim atau pembentukan metabolit toksik.

### 2.1 Keterbatasan Fragmentasi Deterministik Konvensional

Pendekatan terdahulu umumnya mengandalkan aturan fragmentasi kaku seperti algoritma BRICS (*Breaking of Retrosynthetically Interesting Chemical Substructures*) atau dekomposisi kerangka Bemis-Murcko. Metode pemotongan berbasis aturan tersebut memiliki tiga kelemahan mendasar:

1. **Pemutusan Gradien Diferensiabel:** Fragmentasi diskrit memotong ikatan secara heuristik di luar komputasi model. Akibatnya, proses pembentukan fragmen tidak dapat diperbarui melalui perambatan balik gradien (*backpropagation*) selama optimasi fungsi objektif DDI.
2. **Kerusakan Konteks Elektronik Molekul:** Pemotongan kaku menghapus efek resonansi elektron pi dan polarisasi yang melintasi ikatan. Gugus amida atau ester yang terpotong kehilangan keterkaitan elektronik dengan cincin aromatik di dekatnya.
3. **Kekakuan Partisi:** Setiap atom dipaksa menjadi milik satu fragmen tertentu secara biner. Padahal dalam kimia medisinal, sebuah atom dapat berkontribusi secara simultan pada polaritas gugus tetangga dan kerapatan elektron cincin.

### 2.2 Formulasi Klastering Diferensiabel ($K=4$)

PharmaGNN menyelesaikan keterbatasan tersebut melalui modul `SubstructurePooler`. Modul ini mengelompokkan representasi laten atom $h_i \in \mathbb{R}^{64}$ hasil pemrosesan 3 lapisan GATv2 ke dalam $K=4$ token farmakofor fungsional:

Matriks proyeksi terpelajari $W_{\text{assign}} \in \mathbb{R}^{K \times D}$ memproyeksikan fitur setiap atom ke ruang bobot klaster:

$$w_{i, k} = \text{softmax}(W_{\text{assign}} h_i)_k \in \mathbb{R}^K$$

Nilai $w_{i, k}$ menyatakan probabilitas kontinu keanggotaan atom $i$ ke dalam token substruktur ke-$k$. Vektor representasi setiap token substruktur $T_k \in \mathbb{R}^{64}$ dihitung melalui rata-rata tertimbang atom-atom pada molekul tersebut:

$$T_k = \frac{\sum_{i \in \mathcal{V}} w_{i, k} \cdot h_i}{\sum_{i \in \mathcal{V}} w_{i, k} + \epsilon}$$

Konstanta $\epsilon = 10^{-9}$ mencegah pembagian dengan nol. Operasi ini diimplementasikan menggunakan perkalian matriks tensor (`mask_t @ weighted`) dan bukan operasi reduksi scatter yang tidak portabel. Dengan demikian, skala token tetap invarian terhadap variasi jumlah atom dalam molekul serta mendukung inferensi dengan ukuran batch dinamis pada runtime ONNX.

Melalui formulasi ini, model mampu mengelompokkan gugus fungsi utama (seperti cincin fenil, gugus karboksilat, rantai amina alifatik, dan inti heterosiklik) secara end-to-end tanpa memerlukan anotasi aturan manual saat inferensi.

---

## 3. Komparasi terhadap Baseline Fingerprint Molekuler Tradisional

Untuk mengukur efektivitas representasi graf substruktur, model dibandingkan dengan pendekatan berbasis *Extended-Connectivity Fingerprints* (ECFP4 atau Morgan Fingerprints dengan radius 2 dan ukuran 1024 bit).

### 3.1 Spesifikasi Baseline ECFP4

Pada baseline ECFP4, setiap molekul diuraikan menjadi pola lingkaran atomik hingga jarak 2 ikatan menggunakan modul RDKit `rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)`. Representasi pasangan obat dibangun melalui penggabungan komutatif:

$$X(A, B) = \left[ f_A \odot f_B \;\parallel\; |f_A - f_B| \right] \in \mathbb{R}^{2048}$$

Karena vektor $f_A, f_B \in \{0, 1\}^{1024}$ berupa biner:
* Operasi perkalian elemen $f_A \odot f_B$ setara dengan operasi logika bitwise AND (menangkap fitur substruktur yang dimiliki kedua obat).
* Operasi selisih absolut $|f_A - f_B|$ setara dengan operasi logika bitwise XOR (menangkap ketidaksesuaian fitur antar-obat).

Kedua operasi ini memenuhi sifat simetri komutatif $X(A, B) \equiv X(B, A)$.

### 3.2 Evaluasi Keterbatasan ECFP4

Meskipun ECFP4 efisien untuk komputasi cepat, terdapat keterbatasan representasi yang signifikan:

| Parameter Evaluasi | Baseline ECFP4 (Morgan) | Soft Substructure GNN (PharmaGNN) |
| :--- | :--- | :--- |
| **Bentuk Representasi** | Vektor biner statis berdimensi 1024 | Vektor kontinu dinamis $K \times 64$ dimensi |
| **Kapasitas Pembelajaran** | Tetap (aturan hash deterministik) | Terpelajari end-to-end via GATv2 dan $W_{\text{assign}}$ |
| **Masalah Tabrakan (Hash Collision)** | Rentan terjadi pemetaan beberapa pola ke indeks bit yang sama | Tidak ada tabrakan hash; representasi laten kontinu |
| **Struktur Spasial & Topologis** | Struktur lingkungan lokal dilipat tanpa orientasi global | Mempertahankan jalur keterhubungan lengkap graf |
| **Interaksi Antar-Molekul** | Interaksi statis bitwise AND dan XOR | Multi-Head Cross-Attention dinamis antar-substruktur |
| **Generalisasi Scaffold Baru** | Menghafal fragmen kaku; rentan gagal pada senyawa baru | Menangkap geometri farmakofor fungsional adaptif |

Pada evaluasi eksperimental, representasi ECFP4 cenderung menghafal keberadaan bit tertentu pada set data latih. Sebaliknya, representasi substruktur kontinu memungkinkan mekanisme *Bi-Directional Cross-Attention* memodelkan komplementaritas kimiawi antar-gugus secara langsung sebelum diteruskan ke kepala klasifikasi simetris.

---

## 4. Rekayasa Parameter Personalisasi Klinis Pasien (Stage 2)

Model kimia murni pada Tahap 1 menghasilkan probabilitas dasar $S_{\text{mol}} \in [0, 1]$. Namun, manifestasi klinis interaksi obat sangat dipengaruhi oleh variabel farmakokinetik pasien, seperti penurunan klirens metabolik akibat usia lanjut, disfungsi organ ekskresi, atau variasi genetik enzim pemetabolisme.

### 4.1 Formulasi Modulasi Ruang Logit

Penyesuaian risiko dilakukan di ruang logit untuk menjaga nilai probabilitas akhir tetap berada dalam rentang $[0, 1]$ tanpa mengalami pemotongan nilai ekstrem:

$$\text{logit}(S_{\text{mol}}) = \ln\left(\frac{S_{\text{mol}}}{1 - S_{\text{mol}}}\right)$$

$$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}\right)$$

Dengan $\sigma(z) = \frac{1}{1 + e^{-z}}$ adalah fungsi sigmoid.

Sistem menerapkan arsitektur *Three-Tier Graceful Degradation*. Jika profil pasien tidak diisi atau hanya terisi sebagian, sistem tidak menghentikan proses eksekusi, melainkan beralih secara bertingkat:
* **Tier 1 (Fallback Kimia Murni):** Seluruh nilai penalti $\Delta = 0$, sehingga $\text{Risk}_{\text{final}} = S_{\text{mol}}$.
* **Tier 2 (Demografi & Farmakovigilans):** Memperhitungkan usia, status kehamilan, dan komorbiditas hepar.
* **Tier 3 (Lab Kuantitatif, Farmakogenomik, & Suplemen):** Memperhitungkan eGFR ginjal, genotipe CYP450, interval QTc, dan konsumsi jamu herbal.

### 4.2 Kalibrasi Fitur Demografi Berbasis Bukti FDA FAERS

Parameter penalti usia lanjut diturunkan dari basis data farmakovigilans FDA Adverse Event Reporting System (FAERS). Hanya penalti usia dan tabel fungsi alel farmakogenomik yang berasal dari data; penalti kehamilan, hepar, ginjal, kardiak, herbal, serta bobot PM/IM farmakogenomik (+0.45/+0.225) ditetapkan manual dan belum divalidasi terhadap luaran klinis.

Dari analisis disproportionalitas terhadap 29.096 laporan yang mencantumkan usia (hanya untuk 6 pasangan obat: warfarin+aspirin, warfarin+acetaminophen, warfarin+ibuprofen, simvastatin+amiodarone, clopidogrel+omeprazole, digoxin+amiodarone; 4.238 laporan berluaran fatal):
* Kelompok usia 0 sampai 64 tahun mencatat 1.105 kasus fatal dan 8.763 kasus non-fatal.
* Kelompok usia $\ge 65$ tahun mencatat 3.133 kasus fatal dan 16.095 kasus non-fatal.

Nilai *Reporting Odds Ratio* (ROR) untuk pasien geriatri dihitung sebagai berikut:

$$\text{ROR} = \frac{3133 \times 8763}{16095 \times 1105} = \frac{27454479}{17784975} \approx 1.5433$$

Transformasi ke ruang penalti logit menghasilkan nilai:

$$\Delta_{\text{age}} = \ln(1.5433) = +0.4339$$

Nilai ini diterapkan secara otomatis untuk pasien berusia $\ge 65$ tahun. Keterbatasan: ROR pelaporan FAERS kasar (tanpa kontrol perancu) dan bukan probabilitas interaksi; luaran fatal dipilih, sedangkan luaran "serius" menghasilkan $\ln \text{ROR} = -0.2367$ (arah berlawanan); dan penalti ini diterapkan pada semua pasangan obat, bukan hanya enam pasangan sumbernya.

Untuk kondisi fisiologis lainnya, sistem menetapkan penalti klinis:
* **Status Kehamilan:** $\Delta_{\text{preg}} = +0.10$, mempertimbangkan perubahan volume distribusi obat dan keamanan teratogenik.
* **Gangguan Fungsi Hati / Riwayat Ulserasi:** $\Delta_{\text{hep}} = +0.12$, mencerminkan penurunan kapasitas sintesis albumin dan perlambatan metabolisme lintas pertama.

### 4.3 Fitur Nefrologi Kuantitatif: Klirens Ginjal CKD-EPI 2021

Disfungsi ginjal memperlambat eliminasi obat hidrofilik dan metabolit aktifnya. Nilai estimasi laju filtrasi glomerulus (eGFR) dihitung menggunakan persamaan baku 2021 CKD-EPI (*Chronic Kidney Disease Epidemiology Collaboration*) yang tidak lagi menggunakan variabel ras:

$$\text{eGFR} = 142 \times \min\left(\frac{S_{\text{cr}}}{\kappa}, 1\right)^\alpha \times \max\left(\frac{S_{\text{cr}}}{\kappa}, 1\right)^{-1.200} \times 0.9938^{\text{Age}} \times [1.012 \text{ jika perempuan}]$$

Keterangan parameter:
* $S_{\text{cr}}$ adalah konsentrasi serum kreatinin pasien (mg/dL).
* $\kappa = 0.7$ untuk perempuan dan $0.9$ untuk laki-laki.
* $\alpha = -0.241$ untuk perempuan dan $-0.302$ untuk laki-laki.
* $\text{Age}$ adalah usia pasien dalam tahun.

Berdasarkan nilai eGFR tersebut, model menghitung penalti logit fungsi ginjal:

$$\Delta_{\text{renal}} = \min\left(0.25, \max\left(0.0, \left(\frac{90 - \text{eGFR}}{90}\right) \times 0.25\right)\right)$$

Penalti bernilai $0.0$ saat fungsi ginjal berada pada batas normal ($\text{eGFR} \ge 90\text{ mL/min/1.73 m}^2$), meningkat secara linear seiring penurunan fungsi filtrasi, dan mencapai batas maksimum $+0.25$ saat terjadi gagal ginjal terminal ($\text{eGFR} = 0$).

### 4.4 Fitur Farmakogenomik Enzim CYP450 dan Transporter Organik

Variasi alel pada gen pengkode enzim sitokrom P450 mempengaruhi laju eliminasi obat secara signifikan. Proyek ini mengintegrasikan panduan klinis CPIC (*Clinical Pharmacogenetics Implementation Consortium*) dan PharmGKB Level 1A.

Sistem memetakan kombinasi alel pasien ke dalam empat kategori metabolizer fungsional:

| Kategori Fenotipe | Definisi Fungsional Pasangan Alel | Nilai Penalti $\Delta_{\text{pgx}}$ |
| :--- | :--- | :---: |
| **Poor Metabolizer (PM)** | Dua alel tanpa fungsi (*no function*) atau penurunan fungsi (*decreased*) | **+0.45** |
| **Intermediate Metabolizer (IM)** | Satu alel normal berpasangan dengan alel tanpa/penurunan fungsi | **+0.225** |
| **Normal Metabolizer (NM)** | Dua alel fungsi normal (*wild-type*, misalnya $*1/*1$) | **0.00** |
| **Rapid / Ultrarapid Metabolizer** | Membawa alel peningkatan fungsi (*increased*, misalnya $*17$) | **0.00** |

Cakupan genetik dalam sistem mencakup:
* **CYP2C9:** Alel mutan $*2, *3, *5, *6, *11, *13$ (kritis pada metabolisme warfarin, fenitoin, dan celecoxib).
* **CYP2C19:** Alel non-fungsional $*2, *3, *4, *5, *6, *7, *8$ (kritis pada aktivasi klopidogrel dan klirens omeprazole).
* **CYP2D6:** Alel mutan $*3, *4, *5, *6, *7, *8, *11, *12$ (kritis pada antidepresan trisiklik, beta-blocker, dan kodein).
* **CYP3A4:** Alel defisien $*20, *22$ (pemetabolisme lebih dari 50% obat di pasaran).
* **SLCO1B1:** Transporter influks hepar, alel $*5, *15, *17, *37$ (faktor risiko utama miopati dan rhabdomyolysis akibat statin).
* **HLA-B:** Penanda imunogenik varian $*15:02, *57:01, *58:01$ (indikator risiko sindrom Stevens-Johnson akibat karbamazepin dan alopurinol).

### 4.5 Fitur Kardiotoksisitas CredibleMeds dan Interaksi Jamu Herbal

Untuk mencegah morbiditas akibat aritmia jantung fatal, model menyertakan modul risiko elektrokardiogram berbasis data CredibleMeds QTDrugs:
* Obat kategori *Known Risk* atau pasien dengan baseline interval QTc $\ge 470\text{ ms}$: $\Delta_{\text{cardiac}} = +0.35$.
* Obat kategori *Possible Risk* atau baseline interval QTc antara 450 hingga 469 ms: $\Delta_{\text{cardiac}} = +0.20$.
* Obat kategori *Conditional Risk*: $\Delta_{\text{cardiac}} = +0.15$.

Selain itu, sistem memperhitungkan interaksi suplemen dan jamu lokal Indonesia berdasarkan basis data metabolomik KNApSAcK dan Supp.AI:
* **Kunyit (*Curcuma longa*):** Mengandung kurkuminoid yang menghambat CYP3A4 dan P-glikoprotein secara moderat ($\Delta = +0.15$).
* **Sambiloto (*Andrographis paniculata*):** Menghambat agregasi trombosit dan memodulasi CYP2C9, meningkatkan risiko perdarahan bila dikombinasikan dengan antikoagulan ($\Delta = +0.20$).
* **St. John's Wort (*Hypericum perforatum*):** Aktivator poten reseptor PXR yang memicu induksi masif CYP3A4 dan kegagalan terapi imunosupresan ($\Delta = +0.30$).
* **Jus Grapefruit (*Citrus paradisi*):** Mengandung furanokumarin yang menginaktivasi enzim CYP3A4 enterosit usus secara ireversibel ($\Delta = +0.30$).
* **Jahe (*Zingiber officinale*):** Dosis tinggi memperkuat efek antiplatelet ($\Delta = +0.10$).

Total akumulasi penalti herbal dibatasi pada ambang batas aman $\Delta_{\text{herbal}} \le 0.40$.

---

## 5. Ringkasan Matriks Fitur dan Verifikasi Sistem

Tabel berikut menyajikan rekapitulasi seluruh fitur yang direkayasa dalam arsitektur PharmaGNN:

| Komponen Fitur | Dimensi / Skala | Sumber Data / Rujukan Baku | Peran Fungsional dalam Pipeline |
| :--- | :--- | :--- | :--- |
| **Simbol Atom** | One-hot 14D | RDKit / Simbol Periodik FDA | Identitas unsur kimia dasar |
| **Hibridisasi Orbital** | One-hot 6D | RDKit Orbital Model | Konfigurasi spasial ikatan lokal |
| **Valensi & Muatan** | 2D kontinu | RDKit Topology Analysis | Kerapatan elektron dan status ionik |
| **Aromatisitas & H** | 2D kontinu | RDKit Aromaticity Model | Sistem delokalisasi elektron cincin |
| **Konektivitas Graf** | $[2, 2E]$ integer | RDKit MolGraph | Struktur kerangka kovalen molekul |
| **Substructure Pooler** | $K=4 \times 64\text{D}$ | Matriks terpelajari $W_{\text{assign}}$ | Ekstraksi gugus farmakofor fungsional |
| **Cross-Attention** | $K \times K$ matriks | Multihead Attention ($D=64$) | Model afinitas interaksi antar-obat |
| **Simetri Pasangan** | 512D kontinu | Hadamard & Abs-Diff Fusion | Menjamin sifat komutatif $f(A,B) \equiv f(B,A)$ |
| **Penalti Usia $\ge 65$** | Skalar ($+0.4339$) | FDA FAERS (4.238 fatal dari 29.096 laporan berumur, 6 pasangan) | Koreksi kerentanan populasi geriatri |
| **Faktor Kehamilan/Hati** | Skalar ($+0.10 / +0.12$) | Parameter Farmakologi Klinis | Perlindungan kelompok fisiologis rentan |
| **Klirens Ginjal eGFR** | Skalar ($0.0 - 0.25$) | Formula 2021 CKD-EPI | Koreksi eliminasi ekskresi renal |
| **Genotipe CYP450** | Skalar ($0.0 - 0.45$) | CPIC / PharmGKB Level 1A | Koreksi kapasitas metabolik enzim hati |
| **Kardiotoksisitas QTc** | Skalar ($0.0 - 0.35$) | CredibleMeds QTDrugs / EKG | Pencegahan aritmia *Torsades de Pointes* |
| **Suplemen & Jamu** | Skalar ($0.0 - 0.40$) | KNApSAcK / Supp.AI | Deteksi interaksi senyawa herbal lokal |

### 5.1 Verifikasi Empiris

Alur rekayasa fitur di atas telah diverifikasi melalui rangkaian uji otomatis dalam berkas `tests/test_pipeline.py` dan blok eksekusi mandiri `src/personalization.py`:
* Invarian simetri komutatif terbukti terpenuhi secara presisi ($f(A, B) - f(B, A) = 0.0$).
* Mekanisme *graceful degradation* terbukti menjaga kestabilan numerik: input profil kosong menghasilkan nilai identik dengan keluaran Tahap 1 tanpa kesalahan pembulatan logit-sigmoid.
* Pemetaan genotipe ke fenotipe metabolizer lolos 100% pada seluruh varian uji alel CPIC.
