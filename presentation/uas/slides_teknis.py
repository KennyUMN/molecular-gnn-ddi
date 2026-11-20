"""Slide content for the technical PharmaGNN deck (Indonesian).

Every slide follows one tensor through the model: what goes in, what shape it
has, which formula transforms it, and what comes out. Interactive figures live
in assets/teknis.js, keyed by slide id; numbers are read from the run artifacts
and the baked demo, never typed by hand.
"""
import csv
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET = "data/tdc_drugbank_ddi.csv"
CALIBRATION = "runs_kaggle/calibration_audit.json"
THRESHOLD = "runs_kaggle/decision_threshold.json"
TRAIN_SCRIPT = "kaggle_train.py"
MODEL = "src/model.py"
FEATURES = "src/dataset.py"


def load(rel):
    with open(os.path.join(ROOT, rel)) as handle:
        return json.load(handle)


def dataset_stats():
    """Row count, label balance and one real row per label from the training CSV."""
    path = os.path.join(ROOT, DATASET)
    counts, example = {"0": 0, "1": 0}, {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            label = row["interaction"]
            counts[label] += 1
            example.setdefault(label, row)
    return {"n": counts["0"] + counts["1"], "pos": counts["1"], "neg": counts["0"], "example": example}


def thousands(n):
    return f"{n:,}".replace(",", ".")


def shape(*dims):
    return '<span class="shp">[' + " × ".join(str(d) for d in dims) + "]</span>"


def build(numbers, demo):
    data = dataset_stats()
    calib = load(CALIBRATION)
    thresh = load(THRESHOLD)["splits"]
    trace = demo["trace"]
    names = demo["pair"]
    atoms = [len(m["atoms"]) for m in demo["molecules"]]
    bonds = [len(m["bonds"]) for m in demo["molecules"]]
    edges = [len(m["edges"]) for m in trace["mols"]]
    params = demo["params"]
    cold = calib["cold_start"]
    pos_row = data["example"]["1"]
    neg_row = data["example"]["0"]

    slides = []

    def add(**kw):
        slides.append(kw)

    # ---------------------------------------------------------------- INPUT
    add(id="t-peta", ch="Input", tag="Peta tensor", t=50, html=f"""
<h2>Satu pasangan obat, dari teks sampai probabilitas</h2>
<p class="small">Klik tahap mana pun untuk melihat bentuk tensornya. Semua bentuk di bawah adalah
bentuk asli dari forward pass Warfarin + Aspirin (N₁ = {atoms[0]}, N₂ = {atoms[1]} atom).</p>
<div class="pipe">
  <button data-k="0"><b>SMILES</b><i>string</i></button>
  <button data-k="1"><b>Graf</b><i>X {shape('N', 24)}<br>E {shape(2, '2|B|')}</i></button>
  <button data-k="2"><b>Proyeksi</b><i>{shape('N', 64)}</i></button>
  <button data-k="3"><b>3× GATv2</b><i>{shape('N', 64)}</i></button>
  <button data-k="4"><b>Pooling</b><i>{shape(4, 64)}</i></button>
  <button data-k="5"><b>Cross-attn</b><i>{shape(4, 64)} ×2</i></button>
  <button data-k="6"><b>Fusi</b><i>{shape(512)}</i></button>
  <button data-k="7"><b>MLP</b><i>512→128→64→1</i></button>
  <button data-k="8"><b>σ</b><i>p ∈ (0,1)</i></button>
</div>
<div class="pipeinfo card"></div>
""", src=f"{MODEL} · MolecularGNN_DDI.forward",
        say="Ini peta seluruh deck. Setiap kotak adalah satu tahap forward pass, dan di bawahnya "
            "bentuk tensor yang keluar. Dua molekul lewat encoder yang sama (bobotnya di-share), baru "
            "bertemu di cross-attention. [klik] tiap tahap untuk melihat apa yang terjadi.")

    add(id="t-baris", ch="Input", tag="Satu baris data", t=55, html=f"""
<h2>Input mentah: satu baris CSV</h2>
<div class="cols">
  <div>
    <table class="row">
      <tr><th>kolom</th><th>positif (contoh asli)</th><th>negatif (contoh asli)</th></tr>
      <tr><td>drug1_name</td><td>{pos_row['drug1_name']}</td><td>{neg_row['drug1_name']}</td></tr>
      <tr><td>drug1_smiles</td><td class="sm">{pos_row['drug1_smiles']}</td><td class="sm">{neg_row['drug1_smiles']}</td></tr>
      <tr><td>drug2_name</td><td>{pos_row['drug2_name']}</td><td>{neg_row['drug2_name']}</td></tr>
      <tr><td>drug2_smiles</td><td class="sm">{pos_row['drug2_smiles']}</td><td class="sm">{neg_row['drug2_smiles']}</td></tr>
      <tr><td>interaction</td><td><b class="y1">1</b></td><td><b class="y0">0</b></td></tr>
      <tr><td>description</td><td class="sm">{pos_row['description']}</td><td class="sm">{neg_row['description']}</td></tr>
    </table>
  </div>
  <div style="flex:0 0 470px">
    <div class="card">
      <div class="unit">baris</div><div class="big s">{thousands(data['n'])}</div>
      <p class="small">{thousands(data['pos'])} positif (DrugBank, TDC) ·
      {thousands(data['neg'])} negatif hasil sampling</p>
    </div>
    <div class="card" style="margin-top:18px" data-f="1">
      <p class="small"><strong>Label 0 ≠ "terbukti aman".</strong> Label 0 adalah pasangan yang
      <em>tidak tercatat</em> berinteraksi, diambil dengan degree-matched sampling agar model tidak
      bisa menebak dari seberapa populer sebuah obat.</p>
    </div>
  </div>
</div>
""", src=f"{DATASET} · data/build_tdc_dataset.py:sample_negatives",
        say="Input-nya cuma dua string SMILES dan satu label biner. Model tidak melihat nama obat, "
            "tidak melihat deskripsi; nama hanya dipakai untuk split. [klik] Satu hal penting untuk "
            "nanti: label 0 artinya tidak tercatat, bukan terbukti aman. Itu yang membuat target "
            "kita lebih tepat dibaca sebagai peluang daripada kepastian.",
        ask=["Kenapa negatif tidak diambil acak saja? — Karena obat populer punya banyak positif; "
             "sampling acak membuat model bisa menebak dari derajat obat. Degree-matched menghapus jalan pintas itu."])

    add(id="t-fitur", ch="Input", tag="Fitur atom", t=75, html=f"""
<h2>SMILES → matriks fitur atom X</h2>
<div class="tabs molswap"><button data-m="0" class="on">{names[0]}</button><button data-m="1">{names[1]}</button>
<span class="cap small">klik atom di molekul atau baris di matriks</span></div>
<div class="cols fitur">
  <div class="molbox"></div>
  <div>
    <div class="xhead small"></div>
    <div class="xmat"></div>
    <div class="vec"></div>
  </div>
</div>
""", src=f"{FEATURES}:smiles_to_graph_rdkit · RDKit",
        say="RDKit membaca SMILES jadi graf: atom jadi node, ikatan jadi edge. Hidrogen tidak "
            "jadi node, hanya dihitung sebagai fitur. Tiap atom diberi vektor 24 angka: 14 one-hot "
            "elemen, 6 one-hot hibridisasi, lalu derajat dibagi 6, muatan formal, aromatik, dan "
            "jumlah H dibagi 4. [klik] atom mana pun untuk melihat vektornya.",
        ask=["Kenapa tidak pakai fingerprint (ECFP)? — Fingerprint memadatkan struktur jadi bit tetap; "
             "di sini kita ingin model belajar sendiri substruktur mana yang penting, dan bisa melihat bobotnya.",
             "Stereokimia? — Tidak dikodekan; chirality hilang. Ini keterbatasan yang kami catat."])

    add(id="t-edge", ch="Input", tag="Edge & batch", t=60, html=f"""
<h2>Ikatan → edge_index, lalu dua graf jadi satu batch</h2>
<div class="cols">
  <div>
    <div class="adj"></div>
    <p class="small">Adjacency {names[0]} ({atoms[0]}×{atoms[0]}). {bonds[0]} ikatan →
    {edges[0]} edge berarah (i→j dan j→i). Diagonal kosong: tidak ada self-loop.</p>
  </div>
  <div>
    <h3>edge_index {shape(2, edges[0])}</h3>
    <div class="eidx"></div>
    <h3 style="margin-top:26px">Batching ala PyG</h3>
    <pre class="code">x      = cat(X₁, X₂)        {shape(sum(atoms), 24)}
edge   = cat(E₁, E₂ + {atoms[0]})   {shape(2, sum(edges))}
batch  = [0]×{atoms[0]} ++ [1]×{atoms[1]}    {shape(sum(atoms))}</pre>
    <p class="small" data-f="1">Fitur ikatan (7 dim: single/double/triple/aromatic/unknown,
    conjugated, in_ring) sudah dihitung, tapi model yang dipakai dilatih dengan
    <code>edge_dim=None</code>: tipe ikatan tidak masuk ke attention.</p>
  </div>
</div>
""", src=f"{FEATURES} · torch_geometric Batch",
        say="Setiap ikatan disimpan dua kali, satu per arah, karena message passing berjalan dari "
            "source ke destination. Saat batching, graf-graf molekul ditumpuk jadi satu graf besar "
            "yang tidak tersambung; indeks edge molekul kedua digeser sebanyak jumlah atom molekul "
            "pertama, dan vektor batch mencatat atom mana milik molekul mana. [klik] Satu kejujuran: "
            "fitur ikatan ada tapi tidak dipakai model final.")

    # ---------------------------------------------------------------- ENCODER
    add(id="t-proj", ch="Encoder", tag="Proyeksi", t=45, html=f"""
<h2>Proyeksi: 24 fitur diskrit → 64 dimensi kontinu</h2>
<pre class="code big-eq">h⁽⁰⁾ = Dropout( LeakyReLU₀.₂( X Wᵀ + b ) )      W ∈ ℝ^(64×24)</pre>
<div class="cols proj">
  <div><h3>X {shape(atoms[0], 24)}</h3><div class="hm hx"></div></div>
  <div class="arrow">→</div>
  <div><h3>h⁽⁰⁾ {shape(atoms[0], 64)}</h3><div class="hm hp"></div></div>
</div>
<p class="small">Warna: merah negatif, hijau-biru positif, skala per matriks. Baris = atom {names[0]}.</p>
""", src=f"{MODEL}:atom_proj · {params['blocks'][0][2]:,} parameter",
        say="One-hot tidak punya geometri: karbon dan nitrogen sama jauhnya dengan karbon dan "
            "iodium. Lapisan linear ini menempatkan setiap atom di ruang 64 dimensi yang bisa "
            "dipelajari, jadi atom yang berperan mirip bisa berdekatan.")

    add(id="t-gat", ch="Encoder", tag="GATv2", t=95, html=f"""
<h2>GATv2: setiap atom memilih tetangga mana yang didengar</h2>
<div class="cols gat">
  <div style="flex:0 0 640px">
<pre class="code">e_ij = aᵀ · LeakyReLU( W_s h_j + W_d h_i )
α_ij = softmax_j∈N(i) ( e_ij )
h'_i = ‖ₖ₌₁..₄ Σ_j α_ij⁽ᵏ⁾ W_s⁽ᵏ⁾ h_j     (4 head × 16)
h_i  ← LeakyReLU( LN( h'_i + h_i ) )</pre>
    <div class="tabs lay"><span class="cap small">layer</span>
      <button data-l="0" class="on">1</button><button data-l="1">2</button><button data-l="2">3</button></div>
    <div class="ginfo small"></div>
  </div>
  <div class="molbox"></div>
</div>
""", src=f"{MODEL}:GATv2Layer · α dirata-rata atas 4 head, dihitung ulang dari bobot checkpoint",
        say="Ini inti encoder. Skor e_ij dihitung dari pasangan tetangga j dan atom tujuan i; "
            "bedanya dengan GAT biasa, LeakyReLU dipasang sebelum vektor a, jadi peringkat tetangga "
            "bisa berubah tergantung siapa yang bertanya — itu yang disebut attention dinamis. "
            "Softmax dihitung hanya di antara tetangga i, jadi bobot masuk ke tiap atom berjumlah 1. "
            "[klik] atom: tebal garis adalah α ke atom itu, dan lingkaran abu menunjukkan medan "
            "reseptif — setelah layer ℓ, atom sudah menerima informasi dari ℓ lompatan.",
        ask=["Kenapa 3 layer? — 3 lompatan cukup menutup gugus fungsi umum (ester, cincin); lebih dalam "
             "berisiko over-smoothing, embedding atom jadi mirip semua.",
             "Tidak ada self-loop, lalu informasi atom sendiri? — Lewat residual h'_i + h_i."])

    add(id="t-smooth", ch="Encoder", tag="Embedding per layer", t=55, html=f"""
<h2>Apa yang berubah antar layer: kemiripan antar atom</h2>
<div class="tabs lay"><span class="cap small">representasi</span>
  <button data-l="-1" class="on">h⁽⁰⁾ proyeksi</button><button data-l="0">layer 1</button>
  <button data-l="1">layer 2</button><button data-l="2">layer 3</button></div>
<div class="cols">
  <div><div class="hm sim"></div>
  <p class="small">cos(h_i, h_j) antar {atoms[0]} atom {names[0]}. Terang = mirip.</p></div>
  <div><div class="hm emb"></div>
  <p class="small">Matriks embedding {shape(atoms[0], 64)} pada tahap yang sama.</p>
  <div class="card simstat"></div></div>
</div>
""", src="demo_data.json · trace.mols[0].proj / emb[ℓ]",
        say="Di proyeksi, atom yang sama elemennya identik — semua karbon aromatik punya vektor "
            "yang sama persis. Setelah message passing, karbon yang sama itu jadi berbeda karena "
            "lingkungannya berbeda. Di layer 3 sebagian blok mulai menyatu: itu tanda awal "
            "over-smoothing, dan alasan kita berhenti di 3 layer.")

    # ---------------------------------------------------------------- INTERAKSI
    add(id="t-pool", ch="Interaksi", tag="Soft pooling", t=70, html=f"""
<h2>Pooling: N atom → 4 token substruktur</h2>
<div class="cols pool">
  <div style="flex:0 0 560px">
<pre class="code">S = softmax_k( H W_pᵀ + b )       {shape('N', 4)}
t_k = Σ_i S_ik h_i / Σ_i S_ik      {shape(4, 64)}</pre>
    <div class="tabs molswap"><button data-m="0" class="on">{names[0]}</button><button data-m="1">{names[1]}</button></div>
    <div class="hm sassign"></div>
    <p class="small">Baris = atom, kolom = token k. Tiap baris berjumlah 1.</p>
  </div>
  <div><div class="molbox"></div><div class="hm tok"></div></div>
</div>
""", src=f"{MODEL}:SubstructurePooler · {params['blocks'][2][2]} parameter",
        say="Jumlah atom tiap obat beda-beda, padahal tahap berikutnya butuh ukuran tetap. Mean "
            "pooling akan meratakan semuanya jadi satu vektor. Di sini tiap atom dibagi secara lunak "
            "ke 4 kelompok, lalu tiap kelompok dirata-rata dengan bobot itu. Hasilnya selalu 4×64, "
            "berapa pun ukuran molekulnya. Warna atom = kelompok dominannya.",
        ask=["Apakah 4 token itu gugus kimia nyata? — Tidak diawasi; itu kelompok yang dipelajari. "
             "Kadang cocok dengan gugus (misal ester aspirin), tapi kami tidak mengklaim interpretasi kimia."])

    add(id="t-cross", ch="Interaksi", tag="Cross-attention", t=70, html=f"""
<h2>Cross-attention dua arah: obat A bertanya ke obat B</h2>
<pre class="code">A→B:  T_A' = LN( T_A + MHA(Q=T_A, K=T_B, V=T_B) )
B→A:  T_B' = LN( T_B + MHA(Q=T_B, K=T_A, V=T_A) )
MHA:  softmax( Q W_Q (K W_K)ᵀ / √16 ) V W_V   ×4 head</pre>
<div class="cols">
  <div class="crossgrids"></div>
  <p class="small" style="flex:0 0 380px">Satu modul MultiheadAttention dan satu LayerNorm dipakai untuk kedua arah
  (bobot sama). Bobot = rata-rata 4 head; tiap baris berjumlah 1. Nilai dekat 0,25 berarti
  perhatian hampir merata.</p>
</div>
""", src=f"{MODEL}:BiDirectionalCrossAttention · {params['blocks'][3][2]:,} parameter",
        say="Sampai di sini dua obat diproses terpisah. Cross-attention adalah titik pertama "
            "mereka bertemu: tiap token Warfarin menghitung seberapa relevan tiap token Aspirin, "
            "lalu mengambil campuran informasi dari sana, dan sebaliknya. Matriks kiri baris = token "
            "Warfarin, kolom = token Aspirin.")

    add(id="t-fusi", ch="Interaksi", tag="Fusi simetris", t=65, html=f"""
<h2>Fusi: kenapa f(A, B) = f(B, A)</h2>
<pre class="code big-eq">z = [ vec(T_A') ⊙ vec(T_B') ,  | vec(T_A') − vec(T_B') | ]   ∈ ℝ^512</pre>
<div class="strip fz"></div>
<div class="cols" style="margin-top:22px">
  <div class="card"><h3>⊙ (256)</h3><p class="small">Perkalian elemen: besar jika kedua obat
  sama-sama kuat di dimensi yang sama.</p></div>
  <div class="card"><h3>|−| (256)</h3><p class="small">Selisih mutlak: besar jika keduanya berbeda
  di dimensi itu.</p></div>
  <div class="card hl" data-f="1"><h3>Simetri</h3><p class="small">a⊙b = b⊙a dan |a−b| = |b−a|,
  dan cross-attention memakai bobot yang sama untuk kedua arah, jadi menukar urutan obat tidak
  mengubah z. Concat [A, B] biasa tidak punya sifat ini.</p></div>
</div>
""", src=f"{MODEL}:MolecularGNN_DDI.forward · demo_data.json trace.fusion",
        say="Interaksi obat tidak punya urutan: Warfarin plus Aspirin sama dengan Aspirin plus "
            "Warfarin. Kalau kita concat begitu saja, model bisa memberi jawaban berbeda untuk "
            "urutan berbeda. Dua operasi ini komutatif, jadi simetri dijamin oleh arsitektur, bukan "
            "dipelajari. [klik]")

    add(id="t-head", ch="Output", tag="Kepala MLP", t=50, html=f"""
<h2>Kepala klasifikasi: 512 → 1 angka bebas (logit)</h2>
<pre class="code">h₁ = Dropout(LeakyReLU(LN(W₁ z)))   {shape(128)}
h₂ = LeakyReLU(W₂ h₁)               {shape(64)}
ℓ  = W₃ h₂ + b₃                     {shape(1)}   ← tanpa aktivasi</pre>
<div class="strips">
  <div><span class="lab">z 512</span><div class="strip fz"></div></div>
  <div><span class="lab">h₁ 128</span><div class="strip f128"></div></div>
  <div><span class="lab">h₂ 64</span><div class="strip f64"></div></div>
  <div><span class="lab">ℓ</span><div class="logit">{demo['logit']:+.3f}</div></div>
</div>
<p class="small">Logit ℓ bisa bernilai berapa saja di (−∞, +∞). Model tidak pernah
mengeluarkan 0 atau 1 secara langsung.</p>
""", src=f"{MODEL}:classifier · {params['blocks'][4][2]:,} parameter ({100 * params['blocks'][4][2] / params['total']:.0f}% dari total)",
        say="Lapisan terakhir sengaja tanpa aktivasi. Keluarannya, logit, adalah satu bilangan "
            "real. Untuk Warfarin dan Aspirin nilainya 1,635. Pertanyaannya: bagaimana bilangan "
            "bebas ini jadi probabilitas, dan kenapa label 0/1 menghasilkan keluaran berupa rentang.")

    # ---------------------------------------------------------------- OUTPUT
    add(id="t-sigmoid", ch="Output", tag="Logit → p", t=55, html=f"""
<h2>σ: dari logit ke probabilitas</h2>
<div class="cols">
  <div style="flex:0 0 640px">
<pre class="code big-eq">p = σ(ℓ) = 1 / (1 + e^(−ℓ))</pre>
    <p class="small">Geser logit. Titik teal adalah pasangan demo: ℓ = {demo['logit']:.3f} →
    p = {demo['prob']:.3f}.</p>
    <input type="range" class="zr" min="-6" max="6" step="0.01" value="{demo['logit']}">
    <div class="sigread"></div>
    <p class="small">Dibaca sebagai log-odds: ℓ = log( p / (1−p) ). ℓ = 0 berarti p = 0,5;
    tiap +1 pada ℓ mengalikan odds dengan e ≈ 2,72.</p>
  </div>
  <div class="sigplot"></div>
</div>
""", src="torch.sigmoid · BCEWithLogitsLoss menggabungkan σ dan log untuk stabilitas numerik",
        say="Sigmoid memetakan seluruh garis bilangan ke antara 0 dan 1, monoton. Jadi output "
            "model selalu kontinu. Pertanyaan berikutnya adalah kenapa nilai kontinu ini pantas "
            "disebut probabilitas, padahal yang diajarkan ke model hanya 0 dan 1.")

    add(id="t-bce", ch="Output", tag="Kenapa rentang", t=110, html=f"""
<h2>Label 0/1, keluaran rentang: apa yang dioptimalkan BCE</h2>
<div class="cols">
  <div style="flex:0 0 700px">
<pre class="code">L(y, p) = −[ y log p + (1−y) log(1−p) ]

Untuk pasangan dengan fitur x, label y ~ Bernoulli(q),
q = P(y=1 | x):
E[L] = −[ q log p + (1−q) log(1−p) ]
∂E[L]/∂p = 0  ⇒  p* = q</pre>
    <p class="small">Model tidak dilatih untuk menebak 0 atau 1; ia dilatih untuk meminimalkan
    rata-rata BCE, dan minimum itu tercapai tepat di peluang q.</p>
    <div class="qctl"><span class="small">q = fraksi pasangan serupa yang berlabel 1</span>
    <input type="range" class="qr" min="0.02" max="0.98" step="0.01" value="0.7"></div>
    <div class="bceread"></div>
  </div>
  <div class="bceplot"></div>
</div>
""", src=f"{TRAIN_SCRIPT} · nn.BCEWithLogitsLoss",
        say="Ini jawaban inti. Bayangkan 10 pasangan obat yang bagi model terlihat identik, 7 di "
            "antaranya berlabel 1. Kalau model menjawab 1, ia dihukum besar di 3 pasangan sisanya; "
            "kalau menjawab 0, dihukum di 7. Rata-rata hukuman BCE paling kecil justru saat model "
            "menjawab 0,7. Geser q: minimum kurva selalu jatuh tepat di q. Jadi walaupun setiap "
            "label adalah 0 atau 1, keluaran optimalnya adalah peluang bersyarat P(y=1 | x). "
            "Ditambah lagi, label 0 kita adalah negatif sampling, jadi ketidakpastian itu memang nyata.",
        ask=["Apakah itu menjamin p terkalibrasi? — Hanya jika model cukup fleksibel dan data uji "
             "berdistribusi sama dengan data latih. Slide kalibrasi menunjukkan itu tidak berlaku "
             "untuk obat baru (cold-start).",
             "Kenapa bukan MSE? — MSE juga minimum di q, tapi gradiennya lewat σ menghilang saat "
             "prediksi salah dengan yakin; BCE dengan logit memberi gradien p − y yang bersih."])

    add(id="t-ambang", ch="Output", tag="Ambang", t=75, html=f"""
<h2>Dari p ke keputusan 0/1: ambang adalah pilihan, bukan bagian model</h2>
<div class="cols">
  <div style="flex:0 0 560px">
    <p class="small">Geser ambang t: prediksi = 1 jika p ≥ t. Hitungan dari {thousands(cold['n'])}
    pasangan uji cold-start, dikelompokkan per bin 0,1 (tepat di tepi bin). Ini split
    cold-start pra-audit yang tersimpan bersama checkpoint; split bersih berisi {thousands(thresh['cold_start']['n_test'])} pasangan.</p>
    <input type="range" class="tr" min="1" max="9" step="1" value="5">
    <div class="treads"></div>
  </div>
  <div><div class="cm"></div><div class="tdist"></div></div>
</div>
""", src=f"{CALIBRATION} · cold_start.reliability; {THRESHOLD}",
        say="Angka 0 atau 1 baru muncul di sini, setelah kita memilih ambang. Ambang 0,5 hanya "
            "konvensi. Geser: menurunkan ambang menaikkan recall dan menurunkan presisi. Di "
            "data validasi cold-start, ambang terbaik untuk F1 ternyata "
            f"{thresh['cold_start']['validation_tuned']['threshold']}, jauh dari 0,5 — gejala bahwa "
            "probabilitasnya tidak terkalibrasi untuk obat baru.")

    add(id="t-kalib", ch="Output", tag="Kalibrasi", t=85, html=f"""
<h2>Apakah p = 0,8 benar berarti 80%? Reliability diagram</h2>
<div class="tabs sp"><button data-s="random" class="on">random</button>
  <button data-s="scaffold">scaffold</button><button data-s="cold_start">cold-start</button></div>
<div class="cols">
  <div class="relplot"></div>
  <div style="flex:0 0 520px"><div class="relstat"></div><div class="bands"></div>
  <p class="small">Prediksi cold-start dan scaffold berasal dari checkpoint yang dilatih pada split
  pra-audit (sedikit bocor). AUROC sengaja tidak ditampilkan di sini; angka AUROC resmi ada di
  deck utama.</p></div>
</div>
""", src=f"{CALIBRATION} · ECE = Σ_b (n_b/n)·|mean_pred_b − actual_b|",
        say="Kita kelompokkan prediksi per rentang 0,1, lalu cek berapa persen yang benar-benar "
            "berlabel 1. Di split random titiknya hampir di diagonal: p bisa dibaca sebagai "
            "frekuensi. Di cold-start, model terlalu yakin di kedua ujung: prediksi 0,03 ternyata "
            "21% positif, prediksi 0,96 hanya 84%. Jadi 0,837 untuk Warfarin–Aspirin lebih tepat "
            "dibaca sebagai skor peringkat daripada peluang harfiah.")

    # ---------------------------------------------------------------- LATIH
    rows = "".join(
        f"<tr><td>{key}</td><td>{desc}</td><td class='n'>{count:,}</td></tr>"
        for key, desc, count in params["blocks"]
    )
    add(id="t-latih", ch="Latih", tag="Konfigurasi", t=55, html=f"""
<h2>Konfigurasi latih dan anggaran parameter</h2>
<div class="cols">
  <div>
    <table class="row">
      <tr><td>loss</td><td>BCEWithLogitsLoss</td></tr>
      <tr><td>optimizer</td><td>AdamW, lr 1e-3, weight decay 1e-4</td></tr>
      <tr><td>batch / epoch</td><td>256 pasangan / maks. 15 epoch</td></tr>
      <tr><td>scheduler</td><td>ReduceLROnPlateau(max, ×0,5, patience 1) pada val AUROC</td></tr>
      <tr><td>early stop</td><td>patience 4; checkpoint terbaik menurut val AUROC</td></tr>
      <tr><td>dropout</td><td>0,15 (proyeksi, attention GATv2, kepala)</td></tr>
    </table>
  </div>
  <div>
    <table class="row">{rows}
      <tr><td><b>total</b></td><td></td><td class="n"><b>{params['total']:,}</b></td></tr></table>
  </div>
</div>
""", src=f"{TRAIN_SCRIPT}:main · demo_data.json params",
        say="Model kecil: sekitar 118 ribu parameter, dan lebih dari separuhnya ada di kepala MLP, "
            "bukan di GNN. Encoder grafnya hanya sekitar 25 ribu. Model dipilih berdasarkan AUROC "
            "validasi, bukan loss, karena yang kita pedulikan adalah urutan risiko.")

    return slides
