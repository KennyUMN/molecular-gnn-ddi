# Bagian 1: Dataset dan Exploratory Data Analysis (EDA)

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

## 1.1 Sumber Dataset Primer dan Karakteristik Pasangan

Penelitian PharmaGNN menggunakan data interaksi obat dari basis data DrugBank versi 5.1.8 yang diakses melalui repositori Therapeutics Data Commons (TDC) pada modul prediktor interaksi obat multi-instans (`tdc.multi_pred`, kelas `DDI`). Himpunan obatnya berasal dari DrugBank dan sebagian besar berupa molekul kecil, namun juga memuat peptida, ion logam, dan gas; daftar ini tidak dibatasi pada obat yang disetujui FDA.

### Ringkasan Parameter Dataset

Dataset primer mencakup parameter kuantitatif sebagai berikut:

1. **Populasi Obat:** 1.706 obat DrugBank unik (mayoritas molekul kecil). Satu obat (DB11630) memiliki SMILES yang tidak dapat diparsing RDKit sehingga 259 baris pasangan dibuang, menyisakan 382.545 baris yang dipakai pelatihan dan evaluasi (sumber: `data/eda_stats.json`).
2. **Pasangan Interaksi Positif ($y = 1$):** 191.402 pasangan unik setelah pembersihan duplikasi kanonikal. Pada interaksi biner tak berarah, pasangan $(A, B)$ dan pasangan $(B, A)$ disatukan menjadi satu entri berbobot identik.
3. **Penyusunan Pasangan Negatif ($y = 0$):** 191.402 pasangan negatif dibentuk melalui pengambilan sampel non-edge seragam acak (seed 42, dapat direproduksi) dari satu himpunan obat yang sama. Sampel negatif diambil dari pasangan obat yang tidak tercatat memiliki interaksi pada basis data rujukan; ketiadaan catatan bukan bukti ketiadaan interaksi.
4. **Total Pasangan:** 382.804 pasangan dengan rasio kelas seimbang 1:1 (382.545 setelah 259 baris dengan SMILES tak terparse dibuang). Keseimbangan ini mencegah bias mayoritas pada fungsi kerugian (*loss function*) model saat pelatihan.

Setiap struktur molekul direpresentasikan dalam format Simplified Molecular Input Line Entry System (SMILES). Sebelum graf molekuler dibentuk, seluruh string SMILES diproses melalui modul sanitasi RDKit untuk mengecek valensi atom, dan memvalidasi cincin aromatik. Pemisahan fragmen garam pelarut (*salt stripping*) tidak diimplementasikan, sehingga garam dan counter-ion yang ada pada SMILES tetap berada di dalam graf.

---

## 1.2 Analisis Statistik Exploratory Data Analysis (EDA) Molekuler

Analisis statistik terhadap 1.706 molekul obat (dihitung ulang oleh `data/compute_eda_stats.py`, hasil di `data/eda_stats.json`) dilakukan untuk memetakan distribusi topologi, berat molekul, dan sifat fisikokimia yang memengaruhi penyerapan obat dalam tubuh.

### Tabel Statistik Deskriptif Parameter Molekuler

| Parameter Molekuler | Nilai Rata-rata ($\mu$) | Nilai Minimum | Nilai Maksimum | Deviasi Standar ($\sigma$) | Relevansi Biofisika dan Komputasi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Heavy Atom Count (Jumlah Atom Berat)** | 27.39 | 1 | 457 | 23.59 | Menentukan ukuran matriks node feature graf molekuler; median 24 atom; ekor panjang akibat peptida dan biomolekul besar. |
| **Ring Count (Jumlah Cincin)** | 2.92 | 0 | 46 | 2.25 | Mengukur keberadaan inti aromatik dan alisiklik seperti benzena, piridina, dan piperidina yang menjadi fokus atensi substruktur. |
| **Berat Molekul ($M_w$, Dalton)** | 398.63 Da | 6.94 Da | 7.177,25 Da | 346.62 Da | Median 339.33 Da. Sebanyak 83.6% molekul memiliki $M_w < 500$ Da; 75.4% memenuhi keempat aturan Lipinski's Rule of 5. |
| **Ikatan per Atom Berat** | 1.04 | 0.00 | 1.22 | 0.14 | Setara derajat simpul rata-rata 2.08 dalam graf; menunjukkan dominasi rantai dan cincin dengan percabangan terbatas. |
| **Koefisien Partisi (LogP)** | 2.06 | -27.13 | 17.85 | 3.36 | Mengindikasikan lipofilisitas molekul; mayoritas obat berada pada rentang fisiologis optimal untuk absorpsi biologis. |
| **Topological Polar Surface Area (TPSA)** | 99.42 $\text{Å}^2$ | 0.0 $\text{Å}^2$ | 2.404,82 $\text{Å}^2$ | 140.76 $\text{Å}^2$ | Berkorelasi langsung dengan kemampuan senyawa menembus membran sel intestinal ($<140\ \text{Å}^2$) dan sawar darah otak ($<90\ \text{Å}^2$). |

Distribusi berat molekul berekor panjang (median 339.33 Da, rata-rata 398.63 Da, maksimum 7.177,25 Da). Molekul besar merepresentasikan peptida dan biomolekul yang termasuk dalam daftar obat DrugBank; nilai simpangan baku yang besar pada Heavy Atom, $M_w$, dan TPSA berasal dari ekor ini.

---

## 1.3 Distribusi Komposisi Unsur Atom Berat

Komposisi elemen dari seluruh atom berat pada dataset dihitung untuk merancang vektor representasi *one-hot encoding* pada node fitur graf molekuler.

### Proporsi Unsur Kimiawi

- **Karbon (C):** 71.47%
- **Oksigen (O):** 15.26%
- **Nitrogen (N):** 9.73%
- **Sulfur (S):** 1.16%
- **Halogen (Fluor, Klor, Brom, Iodium):** 1.90%
- **Unsur Lain (Fosfor, Boron, Silikon, ion logam, dll.):** 0.48% (sisa)

Dominasi karbon, oksigen, dan nitrogen mencakup 96.46% dari seluruh atom dalam dataset. Temuan ini mendasari penetapan 14 dimensi fitur atom pada PharmaGNN: 13 unsur (C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K) memiliki slot sendiri, termasuk Boron dan Silikon, sedangkan unsur lain (termasuk logam dan gas) dipetakan ke kategori penampung *Unknown*.

---

## 1.4 Taksonomi Pasangan Interaksi Klinis Dominan

Tabel berikut adalah contoh ilustratif pasangan yang ada pada dataset DrugBank (label 1). Kolom tingkat keparahan dan mekanisme berasal dari ringkasan farmakologi penulis, bukan dari dataset (kolom `severity` dataset hanya berisi "Known DDI" untuk positif dan "None" untuk negatif), dan mekanisme belum dirujuk ke sumber spesifik. Contoh dikelompokkan ke dalam beberapa kelas farmakoterapi utama. Pasangan interaksi ini mencakup dua mekanisme primer, yaitu interaksi farmakokinetik (perubahan konsentrasi obat akibat kompetisi enzim dan transporter) dan interaksi farmakodinamik (sinergi atau antagonisme pada reseptor target).

### Tabel Pasangan Interaksi Klinis Utama

| Kategori Terapi | Contoh Pasangan Obat | Mekanisme Farmakologis | Konsekuensi Klinis | Tingkat Keparahan |
| :--- | :--- | :--- | :--- | :--- |
| **Antikoagulan & Antiplatelet** | Warfarin + Aspirin | Aspirin menghambat agregasi trombosit COX-1 dan mendesak ikatan protein plasma Warfarin. | Risiko pendarahan lambung masif dan peningkatan nilai International Normalized Ratio (INR). | Major / Kontraindikasi Relatif |
| **Kardiovaskular & Statin** | Simvastatin + Amiodaron | Amiodaron menghambat isoenzim sitokrom CYP3A4 hati yang memetabolisme Simvastatin. | Akumulasi kadar Simvastatin plasma, memicu rhabdomyolisis dan gagal ginjal akut. | Major |
| **Kardiologi & Hemodinamik** | Sildenafil + Nitrogliserin | Sildenafil menghambat PDE-5 sementara Nitrogliserin meningkatkan kadar cyclic GMP. | Vasodilatasi sistemik masif yang menyebabkan hipotensi refrakter dan kolaps sirkulasi. | Kontraindikasi Absolut |
| **Glikosida Jantung & Anti-aritmia** | Digoksin + Amiodaron | Amiodaron menghambat transporter efluks P-glikoprotein (ABCB1) di tubulus ginjal. | Penurunan klirens ginjal Digoksin hingga 50%, memicu toksisitas digitalis dan aritmia ventrikel. | Major |
| **SSP & Analgesik Opioid** | Tramadol + Flukonazol | Flukonazol menghambat CYP2D6 dan CYP3A4, mengganggu konversi Tramadol ke metabolit aktif M1. | Risiko sindrom serotonin, akumulasi obat induk, dan depresi sistem pernapasan. | Moderate |
| **Onkologi & Imunologi** | Metotreksat + Ibuprofen | Ibuprofen menghambat sekresi tubular ginjal Metotreksat melalui transporter anion organik (OAT1/OAT3). | Toksisitas Metotreksat berat, supresi sumsum tulang belakang, dan pansitopenia fatal. | Major |
| **Kardiologi & Antijamur** | Amiodaron + Flukonazol | Hambatan ganda repolarisasi saluran kalium I_Kr jantung dan inhibisi CYP3A4. | Pemanjangan interval QTc aditif, meningkatkan risiko aritmia *Torsades de Pointes*. | Major |

Pola interaksi di atas menunjukkan bahwa sebagian besar interaksi berisiko tinggi berakar pada modulasi enzim fase I (CYP450) dan sistem ekskresi ginjal.

---

## 1.5 Ekosistem Dataset Pendukung Multi-Sumber

Untuk memperkuat validitas klinis di luar pengujian graf molekuler, PharmaGNN menghubungkan model dengan empat dataset pendukung:

### 1. FDA Adverse Event Reporting System (FAERS)
Data farmakovigilans dari 29.096 laporan yang mencantumkan usia, untuk hanya enam pasangan obat (warfarin+aspirin, warfarin+acetaminophen, warfarin+ibuprofen, simvastatin+amiodarone, clopidogrel+omeprazole, digoxin+amiodarone), bukan seluruh 382.804 pasangan dataset. Dari laporan tersebut, 4.238 berluaran fatal. Analisis ini menghitung rasio odds pelaporan fatal menurut usia.
- **Tabel Kontingensi Mortalitas:**
  - Usia 0–64 tahun: 1.105 kasus fatal dari 9.868 laporan (tingkat fatalitas 11.2%).
  - Usia $\ge 65$ tahun (geriatri): 3.133 kasus fatal dari 19.228 laporan (tingkat fatalitas 16.3%).
- **Reporting Odds Ratio (ROR):** Perhitungan statistik menghasilkan nilai ROR sebesar 1.5433.
- **Penalti Logit Usia:** Logaritma natural dari ROR ($\ln(1.5433) = 0.4339$) diintegrasikan sebagai penalti logit demografi ($\Delta_{\text{age\_65}} = +0.4339$) pada penyesuaian risiko klinis tahap kedua. Keterbatasan: ROR ini kasar (tanpa kontrol perancu), hanya dari enam pasangan di atas, dipilih pada luaran fatal (luaran "serius" memberi arah berlawanan, $\ln \text{ROR} = -0.2367$), dan diterapkan pada semua pasangan obat.

### 2. Pedoman Farmakogenomik CPIC dan PharmGKB
Clinical Pharmacogenetics Implementation Consortium (CPIC) menyediakan katalog alel varian enzim metabolisme hati:
- **Isoenzim CYP450 Terpetakan:** CYP2C9 (metabolisme Warfarin dan Fenitoin), CYP2C19 (bioaktivasi Klopidogrel), CYP2D6 (metabolisme Tamoksifen dan Kodein), serta CYP3A4 (metabolisme Statin).
- **Transporter Hepatik:** Variasi alel *SLCO1B1\*5* yang menyebabkan defisiensi ambilan statin hepatik dan meningkatkan konsentrasi sistemik.
- **Varian HLA Imunogenik:** Anotasi alel *HLA-B\*15:02* yang berisiko tinggi memicu Steven-Johnson Syndrome pada populasi Asia Tenggara yang mengonsumsi Karbamazepin.
- **Penalti Diplotipe:** Pasien dengan status *Poor Metabolizer* memperoleh bobot penalti logit $\Delta_{\text{pgx}} = +0.45$, sedangkan status *Intermediate Metabolizer* memperoleh $\Delta_{\text{pgx}} = +0.225$.

### 3. Basis Data Kardiotoksisitas CredibleMeds QTDrugs
Katalog internasional CredibleMeds mengklasifikasikan risiko pemanjangan interval gelombang QT pada elektrokardiogram (EKG):
- **Kategori Known Risk:** Obat dengan bukti klinis kuat memicu *Torsades de Pointes* (TdP) seperti amiodaron, sotalol, dan eritromisin. Kombinasi obat ini dengan baseline QTc $\ge 470$ ms menghasilkan penalti $\Delta_{\text{cardiac}} = +0.35$.
- **Kategori Conditional Risk:** Obat yang memicu aritmia hanya pada kondisi khusus (seperti hipokalemia atau overdosis), diberikan penalti $\Delta_{\text{cardiac}} = +0.20$ jika baseline QTc berada pada rentang 450 hingga 469 ms.

### 4. Interaksi Fitofarmaka KNApSAcK dan Supp.AI
Basis data metabolomik bahan alam KNApSAcK dan Supp.AI diintegrasikan untuk mendeteksi interaksi obat dengan jamu lokal Indonesia:
- **Kunyit (*Curcuma longa*):** Mengandung kurkumin dan demetokosikurkumin yang menghambat CYP3A4, CYP2C9, dan transporter P-glikoprotein, berpotensi menaikkan kadar plasma obat kardiovaskular.
- **Sambiloto (*Andrographis paniculata*):** Mengandung andrografolid yang menginduksi CYP1A2, mempercepat klirens obat teofilin atau diazepam.
- **Jahe (*Zingiber officinale*):** Kandungan gingerol dan shogaol memiliki sifat antiplatelet ringan yang dapat meningkatkan risiko pendarahan bila dikonsumsi bersama antikoagulan.
- **St. John's Wort & Grapefruit:** Furanokumarin jeruk bali merah (*bergamottin*) menghambat CYP3A4 usus secara ireversibel, sedangkan hiperforin menginduksi CYP3A4 secara kuat.
- **Penalti Suplemen:** Keberadaan konsumsi herbal yang terbukti memodulasi enzim klirens diberikan penalti logit default $\Delta_{\text{herbal}} = +0.15$.

---

## 1.6 Kesimpulan Karakteristik Dataset

Dataset struktur molekuler TDC DrugBank menyediakan keragaman topologi graf untuk pelatihan GNN. Dataset klinis eksternal (FAERS, CPIC, CredibleMeds, KNApSAcK) menjadi acuan penyesuaian skor pada tahap kedua; hanya penalti usia (FAERS) dan tabel fungsi alel farmakogenomik yang diturunkan dari data, sedangkan bobot lain ditetapkan manual dan belum divalidasi terhadap luaran klinis.
