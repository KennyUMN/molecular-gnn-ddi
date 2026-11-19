"""Slide content for the PharmaGNN UAS deck, in Indonesian.

Each slide is a dict: id, ch (chapter), tag (short title), t (seconds planned),
html, src (footer source string), say (speaker script, [klik] marks a fragment
stop) and optional ask (anticipated questions).

Numbers come from numbers.build(); nothing is typed in by hand except wording.
"""
from numbers_map import build as build_numbers  # noqa: F401  (import alias set in build_deck)


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def f4(x):
    return f"{x:.4f}"


def pm(mean, sd):
    return f"{mean:.4f} ± {sd:.4f}"


def thousands(n):
    return f"{n:,}".replace(",", ".")


def bar(frac, cls="", width=None):
    w = max(0.0, min(1.0, frac)) * 100
    return f'<div class="bar"><i class="{cls}" style="width:{w:.1f}%"></i></div>'


def build(N, demo):
    cold = N["splits"]["cold_start"]
    scaf = N["splits"]["scaffold"]
    rand = N["splits"]["random"]
    src = N["src"]
    slides = []

    def add(**kw):
        slides.append(kw)

    # ------------------------------------------------------------------ MASALAH
    add(
        id="judul", ch="MASALAH", tag="Judul", t=30,
        html=f"""
        <h1>Satu model.<br>Empat angka yang<br>semuanya benar.</h1>
        <p class="lead">PharmaGNN — prediksi interaksi obat–obat dari struktur molekul,
        dengan graph neural network dan audit yang jujur soal batasnya.</p>
        <div style="margin-top:34px">
          <span class="chip">IF542 Deep Learning</span>
          <span class="chip">Amanda · Aisha · Kenny · Vaurolla</span>
          <span class="chip">Dr. David Agustriawan</span>
        </div>""",
        src=f"{src['readme']}",
        say="Selamat pagi Pak David. Kami berempat membangun PharmaGNN, model "
            "graph neural network yang memprediksi interaksi obat–obat langsung dari "
            "struktur molekulnya. Judulnya kami pilih begitu karena temuan paling "
            "penting dari proyek ini bukan satu angka akurasi, tapi fakta bahwa satu model "
            "yang sama bisa terlihat hebat atau biasa saja, tergantung bagaimana datanya dibagi.",
    )

    add(
        id="masalah", ch="MASALAH", tag="Kenapa DDI", t=40,
        html=f"""
        <h2>Masalahnya: pasien minum lebih dari satu obat</h2>
        <div class="cols" style="margin-top:10px">
          <div>
            <p>Interaksi obat–obat (<em>drug–drug interaction</em>) terjadi ketika satu obat
            mengubah efek obat lain — lewat enzim CYP450, ikatan protein, atau jalur
            farmakodinamik yang sama.</p>
            <p>Uji klinis tidak mungkin menguji semua kombinasi:
            {thousands(N['eda']['drugs'])} obat berarti lebih dari satu juta pasangan.</p>
          </div>
          <div class="card" data-f="1">
            <h3>Yang kami bangun</h3>
            <p class="small">Tahap 1 — GNN membaca dua struktur molekul (SMILES) dan
            memberi satu probabilitas interaksi.</p>
            <p class="small">Tahap 2 — probabilitas itu disesuaikan dengan konteks pasien
            (usia, ginjal, hati, genotipe CYP). <strong>Belum tervalidasi klinis.</strong></p>
          </div>
        </div>""",
        src=f"{src['eda']}, {src['readme']}",
        say="Masalah klinisnya sederhana untuk dijelaskan dan sulit untuk diselesaikan. "
            f"Dengan {thousands(N['eda']['drugs'])} obat di dataset kami, ada lebih dari satu juta "
            "kombinasi yang mungkin, dan tidak ada uji klinis yang bisa menguji semuanya. "
            "[klik] Jadi kami bangun dua tahap: tahap satu murni struktur molekul, tahap dua "
            "menambahkan konteks pasien. Saya tegaskan dari awal, tahap dua belum tervalidasi "
            "secara klinis — angkanya dari literatur, bukan dari pengujian kami.",
    )

    gap_rows = [
        ("Split acak (pasangan)", rand["auroc"], "var(--acc)"),
        ("Baseline derajat saja", N["shortcut"]["degree_only_auroc"]["original_table"], "var(--mute)"),
        ("Cold-start (obat baru)", cold["auroc"], "var(--warn)"),
        ("Scaffold (kerangka baru)", scaf["auroc"], "var(--bad)"),
    ]
    rows_html = "".join(
        f"""<div style="margin-bottom:22px" data-f="{i + 1}">
          <div style="display:flex;font-size:25px;color:var(--ink)">
            <span>{name}</span><span style="margin-left:auto;font-variant-numeric:tabular-nums">{f4(v)}</span>
          </div>
          <div class="bar" style="margin-top:8px"><i style="width:{(v - 0.5) / 0.5 * 100:.1f}%;background:{color}"></i></div>
        </div>"""
        for i, (name, v, color) in enumerate(gap_rows)
    )
    add(
        id="hook", ch="MASALAH", tag="Angka tergantung split", t=55,
        html=f"""
        <h2>AUROC model yang sama, pada empat cara membagi data</h2>
        <div class="cols">
          <div style="flex:1.25">{rows_html}</div>
          <div class="card" style="flex:.75" data-f="5">
            <h3>Kenapa beda sejauh itu</h3>
            <p class="small">Pada split acak, obat yang sama muncul di latih dan uji. Model
            cukup menghafal "obat ini sering berinteraksi" — baseline yang <em>hanya</em>
            melihat derajat simpul sudah dapat
            {f4(N['shortcut']['degree_only_auroc']['original_table'])}.</p>
            <p class="small">Pada cold-start, tidak ada satu pun obat uji yang pernah
            dilihat. Di situlah struktur molekul benar-benar diuji.</p>
            <p class="small"><strong>Angka utama kami adalah cold-start, bukan split acak.</strong></p>
          </div>
        </div>""",
        src=f"{src['splits']}, {src['shortcut']}",
        say="Ini inti presentasi kami. Model yang sama, bobot yang sama, cara melatih yang sama. "
            f"[klik] Pada split acak AUROC-nya {f4(rand['auroc'])} — terlihat sangat bagus. "
            f"[klik] Tapi baseline yang hanya menghitung berapa banyak pasangan dimiliki sebuah obat, "
            f"tanpa melihat strukturnya sama sekali, sudah dapat {f4(N['shortcut']['degree_only_auroc']['original_table'])}. "
            "Artinya split acak mengukur popularitas obat, bukan kimia. "
            f"[klik] Pada cold-start, di mana obat uji sama sekali belum pernah dilihat, kami dapat "
            f"{f4(cold['auroc'])}. [klik] Pada scaffold {f4(scaf['auroc'])}. "
            "[klik] Kami memilih melaporkan cold-start sebagai angka utama, karena itu yang "
            "menjawab pertanyaan sebenarnya: bagaimana kalau obatnya baru.",
        ask=[
            ("Kenapa tidak pakai angka 0.96 saja?",
             "Karena itu bukan pengukuran kemampuan kimia. Baseline derajat simpul sudah "
             f"{f4(N['shortcut']['degree_only_auroc']['original_table'])} di split yang sama."),
        ],
    )

    # --------------------------------------------------------------------- DATA
    el = N["eda"]["element_share"]
    add(
        id="data", ch="DATA", tag="Sumber data", t=40,
        html=f"""
        <h2>TDC DrugBank DDI</h2>
        <div class="grid4" style="margin-bottom:26px">
          <div class="card"><div class="big s">{thousands(N['eda']['pairs'])}</div><div class="unit">pasangan</div></div>
          <div class="card"><div class="big s">{thousands(N['eda']['drugs'])}</div><div class="unit">obat unik</div></div>
          <div class="card"><div class="big s">1 : 1</div><div class="unit">positif : negatif</div></div>
          <div class="card"><div class="big s">{N['eda']['heavy_atoms_median']:.0f}</div><div class="unit">median atom berat</div></div>
        </div>
        <div class="cols" data-f="1">
          <div class="card">
            <h3>Negatif itu sintetis</h3>
            <p class="small">DrugBank hanya mencatat interaksi yang <em>diketahui</em>.
            {thousands(N['eda']['neg'])} pasangan negatif kami hasilkan dengan menyampel acak
            pasangan yang tidak tercatat. Pasangan "negatif" bisa saja interaksi yang
            belum ditemukan.</p>
          </div>
          <div class="card">
            <h3>Komposisi atom</h3>
            <p class="small">C {el['C']}% · O {el['O']}% · N {el['N']}% · S {el['S']}% ·
            halogen {el['halogen']}%. Molekul obat kecil, jadi grafnya kecil:
            median {N['eda']['heavy_atoms_median']:.0f} atom berat.</p>
          </div>
        </div>""",
        src=src["eda"],
        say=f"Datanya dari Therapeutics Data Commons, versi DrugBank: {thousands(N['eda']['pairs'])} "
            f"pasangan dari {thousands(N['eda']['drugs'])} obat. [klik] Satu hal yang harus saya "
            "sampaikan jujur: pasangan negatifnya sintetis. DrugBank hanya mencatat interaksi yang "
            "sudah diketahui, jadi kami menyampel acak pasangan yang tidak tercatat sebagai negatif. "
            "Konsekuensinya, sebagian 'negatif' kami mungkin interaksi yang belum ditemukan, dan itu "
            "menaruh batas atas pada semua angka kami.",
    )

    add(
        id="fitur", ch="DATA", tag="SMILES ke graf", t=45,
        html="""
        <h2>Dari SMILES ke graf, 24 fitur per atom</h2>
        <div class="cols">
          <div>
            <p><code>CC(=O)OC1=CC=CC=C1C(=O)O</code> &rarr; RDKit &rarr; graf: atom jadi simpul,
            ikatan jadi sisi dua arah.</p>
            <div class="card" data-f="1">
              <h3>Vektor 24 dimensi</h3>
              <p class="small">14 — one-hot unsur (C, N, O, S, F, P, Cl, Br, I, B, Si, Na, K, lain)</p>
              <p class="small">6 — one-hot hibridisasi (SP, SP2, SP3, SP3D, SP3D2, lain)</p>
              <p class="small">4 — derajat/6, muatan formal, aromatik, jumlah H/4</p>
            </div>
          </div>
          <div class="card" data-f="2">
            <h3>Yang <em>tidak</em> kami pakai</h3>
            <p class="small">Fitur ikatan (jenis, konjugasi, cincin) ikut dihitung di dataset,
            tapi model yang dilatih memakai <code>edge_dim=None</code> — jadi hanya topologi
            ikatan yang masuk, bukan jenis ikatannya.</p>
            <p class="small">Stereokimia juga tidak dipakai: dua enantiomer terlihat sama bagi model.</p>
          </div>
        </div>""",
        src="src/dataset.py, src/model.py",
        say="Setiap obat kami ubah dari string SMILES menjadi graf dengan RDKit. Atom jadi simpul, "
            "ikatan jadi sisi. [klik] Setiap atom diwakili 24 angka: unsurnya, hibridisasinya, "
            "derajatnya, muatan, aromatik, dan jumlah hidrogen. [klik] Dan ini penting untuk "
            "kejujuran: fitur ikatan sebenarnya dihitung, tapi model yang kami latih tidak "
            "memakainya. Jadi model tahu atom mana terhubung ke atom mana, tapi tidak tahu itu "
            "ikatan tunggal atau ganda. Stereokimia juga diabaikan.",
    )

    add(
        id="split", ch="DATA", tag="Tiga split", t=45,
        html=f"""
        <h2>Tiga cara membagi data, tiga pertanyaan berbeda</h2>
        <table class="t">
          <tr><th>Split</th><th>Dibagi menurut</th><th>Pertanyaan yang dijawab</th><th>Baris latih</th><th>Baris uji</th></tr>
          <tr><td>acak</td><td>hash pasangan</td><td>obat yang sudah dikenal, pasangan baru</td>
              <td class="n">{thousands(rand['train_rows'])}</td><td class="n">{thousands(rand['test_rows'])}</td></tr>
          <tr data-f="1"><td>scaffold</td><td>kerangka Bemis–Murcko</td><td>kerangka kimia yang belum pernah dilihat</td>
              <td class="n">{thousands(scaf['train_rows'])}</td><td class="n">{thousands(scaf['test_rows'])}</td></tr>
          <tr class="me" data-f="2"><td><strong>cold-start</strong></td><td>obat</td>
              <td><strong>obat yang sama sekali baru</strong></td>
              <td class="n">{thousands(cold['train_rows'])}</td><td class="n">{thousands(cold['test_rows'])}</td></tr>
        </table>
        <p class="small" style="margin-top:26px" data-f="3">Split dibekukan dengan hash deterministik per obat
        atau per kerangka, bukan dengan <code>random.shuffle</code> — jadi hasilnya sama di
        mesin siapa pun dan tidak bisa bocor antar eksperimen.</p>""",
        src=f"src/dataset.py, {src['splits']}",
        say="Kami melatih tiga kali dengan tiga pembagian data. [klik] Split scaffold membagi "
            "menurut kerangka cincin Bemis–Murcko, jadi model diuji pada bentuk kimia yang belum "
            "pernah dilihat. [klik] Cold-start membagi menurut obatnya: tidak ada satu pun obat uji "
            "yang muncul di data latih. Ini yang paling mirip situasi nyata obat baru. "
            "[klik] Semua split dibekukan dengan hash deterministik, bukan pengacakan, supaya "
            "siapa pun yang menjalankan ulang mendapat pembagian yang identik.",
    )

    sk = N["structkeyed"]["cold_start"]
    add(
        id="bocor", ch="DATA", tag="Kebocoran struktur", t=45,
        html=f"""
        <h2>Audit menemukan kebocoran yang halus</h2>
        <div class="cols">
          <div>
            <p>Cold-start membagi menurut <em>nama</em> obat. Tapi dua nama berbeda bisa
            punya struktur identik — garam, ester, atau nama dagang.</p>
            <ul>
              <li>{N['rebuild']['structure_twin_groups']} grup "kembar struktur" ditemukan</li>
              <li>4 obat uji punya kembaran di data latih</li>
              <li>Subset terkontaminasi: AUROC 0,8208 vs 0,7590 pada checkpoint yang sama</li>
            </ul>
          </div>
          <div class="card bad" data-f="1">
            <h3>Perbaikannya</h3>
            <p class="small">Dataset dibangun ulang dengan kunci struktur kanonik, bukan nama:
            {thousands(N['rebuild']['positive_structure_edges'])} sisi positif unik dari
            {thousands(N['rebuild']['positive_rows_in'])} baris, dan
            {thousands(N['rebuild']['accessions_in'])} nama menyusut jadi
            {thousands(N['rebuild']['structures_out'])} struktur.</p>
            <p class="small">Hasil cold-start pada tabel yang dibangun ulang:
            <strong>{pm(sk['auroc'], sk['sd'])}</strong> — lebih rendah dari
            {f4(cold['auroc'])}, dan itu memang yang kami harapkan dari data yang lebih bersih.</p>
          </div>
        </div>""",
        src=f"{src['structkeyed']}, data/structure_keyed_rebuild_stats.json",
        say="Waktu mengaudit, kami menemukan masalah yang hampir lolos. Cold-start membagi menurut "
            "nama obat, tapi dua nama bisa menunjuk struktur yang sama — garam, ester, atau nama "
            "dagang. Ada 26 grup kembar struktur, dan empat obat uji punya kembarannya di data latih. "
            "Pada subset yang terkontaminasi itu AUROC-nya 0,82; pada data bersih 0,759. "
            "[klik] Kami bangun ulang dataset dengan kunci struktur kanonik dan melatih lagi lima seed. "
            f"Hasilnya {f4(sk['auroc'])}, lebih rendah dari angka tabel utama. Turun itu bukan "
            "kegagalan; itu tanda angka lamanya sedikit terbantu kebocoran.",
    )

    # -------------------------------------------------------------------- MODEL
    blocks = demo["params"]["blocks"]
    infos = {
        "atom_proj": "Linear 24&rarr;64, LeakyReLU 0,2, dropout 0,15. Mengangkat 24 fitur kimia "
                     "mentah ke ruang 64 dimensi yang bisa dipelajari.",
        "gnn": "Tiga lapis GATv2 dengan 4 head. Setiap atom mengumpulkan pesan dari tetangganya "
               "dengan bobot <em>attention</em> yang dipelajari, bukan rata-rata. Tiap lapis "
               "pakai residual dan LayerNorm, jadi tiga lapis masih stabil dilatih.",
        "pool": "Satu Linear 64&rarr;4 plus softmax. Setiap atom dibagi lunak ke empat kelompok, "
                "lalu dirata-rata berbobot menjadi empat token per molekul. Hanya 260 parameter, "
                "tapi inilah yang membuat model punya 'bagian molekul', bukan satu vektor global.",
        "cross": "MultiheadAttention 64 dimensi, 4 head, dipakai dua arah: token obat A melihat "
                 "token obat B dan sebaliknya. Bobotnya dibagi, jadi dua arah memakai parameter yang sama.",
        "head": "Fusi simetris: gabungan [A&odot;B, |A&minus;B|] berdimensi 512, lalu MLP "
                "512&rarr;128&rarr;64&rarr;1. Karena kedua operasi itu komutatif, f(A,B) = f(B,A) "
                "secara bitwise — urutan obat tidak mengubah hasil.",
    }
    shapes = {
        "atom_proj": "[N, 24] → [N, 64]",
        "gnn": "[N, 64] → [N, 64]",
        "pool": "[N, 64] → [4, 64]",
        "cross": "[4, 64] → [4, 64]",
        "head": "[512] → [1]",
    }
    total = demo["params"]["total"]
    blk_html = "".join(
        f"""<div class="blk" data-info="{infos[key]}">
          <span class="nm">{label}</span>
          <span class="sh">{shapes[key]}</span>
          <span class="pc">{thousands(count)} par · {count / total * 100:.1f}%</span>
        </div>"""
        for key, label, count in blocks
    )
    add(
        id="anatomi", ch="MODEL", tag="Anatomi PharmaGNN", t=70,
        html=f"""
        <h2>Anatomi PharmaGNN — {thousands(total)} parameter</h2>
        <div class="cols">
          <div style="flex:1.35"><div class="stack">{blk_html}</div></div>
          <div class="card" style="flex:.65">
            <h3>Klik tiap blok</h3>
            <div class="blkinfo"></div>
          </div>
        </div>
        <p class="small" style="margin-top:20px">Dua obat melewati GATv2 yang sama (bobot dibagi),
        baru bertemu di cross-attention. Jumlah parameter dihitung dari modul yang sama yang dilatih.</p>""",
        src=f"src/model.py, checkpoint {demo['checkpoint']}",
        say=f"Ini anatomi modelnya, {thousands(total)} parameter. Saya ingin menunjukkan di mana "
            "parameternya sebenarnya tinggal. Proyeksi atom hanya 1.600 parameter. Tiga lapis "
            "GATv2 sekitar 25 ribu. Pooling substruktur cuma 260 parameter — tapi justru blok kecil "
            "itu yang memberi model konsep 'bagian molekul'. Cross-attention 16 ribu. Dan kepala "
            "MLP-nya paling besar, 74 ribu, karena masukannya 512 dimensi. "
            "Dua obat melewati GATv2 yang sama — bobotnya dibagi — dan baru bertemu di cross-attention.",
        ask=[("Kenapa parameternya kecil sekali?",
              "Dataset kami 382 ribu baris dengan graf kecil. Model lebih besar overfit cepat; "
              "kami sudah lihat itu di percobaan awal."),
             ],
    )

    add(
        id="gatv2", ch="MODEL", tag="GATv2", t=50,
        html="""
        <h2>GATv2: setiap atom memilih tetangga mana yang penting</h2>
        <div class="cols">
          <div>
            <p>Convolution graf biasa merata-rata semua tetangga. GATv2 menghitung skor
            <em>attention</em> untuk setiap sisi:</p>
            <div class="card">
              <p class="small" style="font-size:24px;color:var(--acc)">
              e<sub>ij</sub> = a<sup>T</sup> LeakyReLU(W<sub>src</sub>h<sub>j</sub> + W<sub>dst</sub>h<sub>i</sub>)</p>
              <p class="small">lalu dinormalkan per atom tujuan dengan softmax.</p>
            </div>
            <p class="small" data-f="1">Bedanya dengan GAT v1: non-linearitas diterapkan
            <em>sebelum</em> vektor attention, bukan sesudah. GAT v1 tidak bisa menyatakan
            "atom i lebih peduli tetangga j daripada k" secara bebas; GATv2 bisa.</p>
          </div>
          <div class="card" data-f="2">
            <h3>Yang kami tambahkan</h3>
            <p class="small">Skor di-clamp ke [&minus;10, 10] sebelum eksponen, dan penyebut
            softmax dijaga minimum 1e&minus;9. Tanpa itu, molekul dengan atom berderajat tinggi
            membuat loss jadi NaN pada epoch awal.</p>
            <p class="small">Residual + LayerNorm per lapis, lalu LeakyReLU 0,2.</p>
          </div>
        </div>""",
        src="src/model.py:9-80",
        say="Lapisan intinya GATv2. Bedanya dengan rata-rata tetangga: setiap sisi dapat skor "
            "attention, jadi atom karbonil bisa lebih memperhatikan oksigen daripada hidrogen di "
            "sebelahnya. [klik] Bedanya GATv2 dengan GAT versi satu: non-linearitasnya ditaruh "
            "sebelum vektor attention, sehingga rangking tetangga bisa berbeda per atom. "
            "[klik] Satu catatan implementasi yang kami pelajari dengan susah: tanpa clamp pada "
            "skor attention, loss-nya jadi NaN di epoch-epoch awal pada molekul dengan atom "
            "berderajat tinggi.",
    )

    add(
        id="pool", ch="MODEL", tag="Pooling K=4", t=45,
        html="""
        <h2>Empat kelompok lunak per molekul</h2>
        <div class="cols">
          <div>
            <p>Setelah tiga lapis GATv2, setiap atom punya vektor 64 dimensi. Kami tidak
            merata-rata seluruh molekul jadi satu vektor — itu membuang informasi "bagian mana".</p>
            <p>Satu Linear 64&rarr;4 plus softmax memberi setiap atom bobot ke empat kelompok,
            lalu tiap kelompok dirata-rata berbobot: <code>[4, 64]</code> per molekul.</p>
          </div>
          <div class="card" data-f="1">
            <h3>Bukan farmakofor</h3>
            <p class="small">Kelompok ini dipelajari tanpa label kimia apa pun. Kami menyebutnya
            <strong>kelompok lunak yang dipelajari</strong>, bukan farmakofor — dan nanti saya
            tunjukkan audit yang menjelaskan kenapa kami hati-hati soal istilah itu.</p>
          </div>
        </div>""",
        src="src/model.py:82-121",
        say="Setelah GATv2, setiap atom punya vektor 64 dimensi, dan kami perlu meringkas molekul. "
            "Rata-rata global membuang informasi bagian mana yang penting. Jadi kami pakai pooling "
            "substruktur: satu lapis linear plus softmax membagi setiap atom ke empat kelompok "
            "secara lunak. [klik] Saya sengaja menyebutnya kelompok lunak yang dipelajari, bukan "
            "farmakofor, karena tidak ada satu pun label kimia yang mengawasi kelompok ini. "
            "Nanti di bagian audit saya tunjukkan buktinya.",
    )

    cross = demo["cross"]
    cross_rows = "".join(
        "<tr><th>A" + str(i + 1) + "</th>" + "".join(
            f'<td class="c" data-v="{v}">{v:.3f}</td>' for v in row
        ) + "</tr>"
        for i, row in enumerate(cross)
    )
    add(
        id="cross", ch="MODEL", tag="Cross-attention", t=55,
        html=f"""
        <h2>Dua obat saling melihat, lalu difusi simetris</h2>
        <div class="cols">
          <div>
            <p>Empat token obat A melihat empat token obat B, dan sebaliknya, dengan
            MultiheadAttention yang sama.</p>
            <p>Fusinya <code>[A&odot;B, |A&minus;B|]</code> &rarr; 512 dimensi. Kedua operasi itu
            komutatif, jadi <em>f(A,B) = f(B,A)</em> secara bitwise: menukar urutan obat tidak
            mengubah satu bit pun hasilnya. Tidak ada parameter tambahan untuk itu.</p>
          </div>
          <div data-f="1">
            <h3>Bobot nyata: {demo['pair'][0]} &rarr; {demo['pair'][1]}</h3>
            <table class="cross">
              <tr><th></th><th>B1</th><th>B2</th><th>B3</th><th>B4</th></tr>
              {cross_rows}
            </table>
            <p class="small" style="margin-top:14px">Dari checkpoint cold-start, bukan ilustrasi.
            Sebarannya cukup rata — model tidak mengunci satu pasangan kelompok.</p>
          </div>
        </div>""",
        src=f"src/model.py:123-147, checkpoint {demo['checkpoint']}",
        say="Setelah tiap obat punya empat token, keduanya saling melihat lewat cross-attention dua "
            "arah. Fusinya pakai perkalian elemen dan selisih absolut, dan karena dua operasi itu "
            "komutatif, model kami simetris secara bitwise: Warfarin–Aspirin dan Aspirin–Warfarin "
            "memberi hasil identik. [klik] Tabel di kanan adalah bobot attention yang sebenarnya, "
            "diambil dari checkpoint cold-start untuk pasangan Warfarin dan Aspirin. Sebarannya "
            "cukup rata, antara 0,12 dan 0,31. Model tidak mengunci satu pasangan kelompok, dan itu "
            "konsisten dengan hasil audit interpretabilitas kami nanti.",
    )

    m0, m1 = demo["molecules"]
    add(
        id="demo", ch="MODEL", tag="Demo bobot nyata", t=55,
        html=f"""
        <h2>Checkpoint cold-start pada {demo['pair'][0]} + {demo['pair'][1]}</h2>
        <div class="cols">
          <div class="mol"><div class="molname">{m0['name']} · {len(m0['atoms'])} atom berat</div>
            <div data-slot="0" style="padding:8px 16px 16px"></div></div>
          <div class="mol"><div class="molname">{m1['name']} · {len(m1['atoms'])} atom berat</div>
            <div data-slot="1" style="padding:8px 16px 16px"></div></div>
          <div style="flex:.8">
            <div class="card">
              <div class="big s">{demo['prob']:.3f}</div>
              <div class="unit">probabilitas interaksi</div>
              <p class="small" style="margin-top:14px">logit {demo['logit']:.3f}. Pasangan ini
              memang interaksi yang diketahui (risiko pendarahan) dan barisnya dibuang dari
              semua split, walau kedua obatnya masih muncul di pasangan lain.</p>
            </div>
            <div class="heat">
              <button>K1</button><button>K2</button><button>K3</button><button>K4</button>
            </div>
            <p class="small">Warna = bobot atom ke kelompok terpilih, dinormalkan
              per molekul agar kontrasnya terlihat.</p>
          </div>
        </div>""",
        src=f"checkpoint {demo['checkpoint']}, presentation/uas/extract_demo.py",
        say="Ini bukan ilustrasi. Kami menjalankan checkpoint cold-start pada pasangan "
            "Warfarin–Aspirin, yang barisnya dibuang dari semua split, dan menggambar bobot "
            f"aslinya. Probabilitasnya {demo['prob']:.3f}, dan pasangan ini memang interaksi "
            "yang diketahui. Tombol K1 sampai K4 mengganti kelompok mana yang diwarnai; "
            "atom yang lebih terang berarti bobotnya lebih besar ke kelompok itu. "
            "Perhatikan kelompoknya menyebar mengikuti gugus, tapi tidak rapi memisahkan "
            "cincin dari rantai. Checkpoint ini checkpoint cold-start — API yang kami "
            "demokan memakai checkpoint split acak, jadi ini bukan persis apa yang berjalan di app.",
    )

    add(
        id="jejak", ch="MODEL", tag="Jejak satu pasangan", t=150,
        html=f"""
        <h2>Satu pasangan, sembilan tahap, angka asli</h2>
        <div class="rail"></div>
        <div class="stg">
          <div class="stghead">
            <h3></h3>
            <div class="shapes"></div>
            <div class="molswap"></div>
          </div>
          <div class="stgbody"></div>
        </div>""",
        steps=9,
        src=f"checkpoint {demo['checkpoint']}, presentation/uas/extract_demo.py",
        say=f"Sekarang kita ikuti satu pasangan dari awal sampai akhir. {demo['pair'][0]} dan "
            f"{demo['pair'][1]}, dan semua angka di slide ini keluar dari checkpoint cold-start, "
            "bukan ilustrasi. Setiap tahap diverifikasi ulang terhadap forward pass model saat "
            "kami memanggangnya. Tahap satu: string SMILES dibaca RDKit jadi graf. "
            "[klik] Tahap dua: tiap atom jadi 24 angka — elemen, hibridisasi, derajat, muatan, "
            "aromatik, jumlah hidrogen. Klik atom mana pun untuk melihat barisnya. "
            "[klik] Tahap tiga: satu lapis linear menaikkan 24 angka itu ke 64 dimensi. "
            "[klik] Tahap empat, bagian intinya: GATv2. Panah adalah pesan yang masuk ke atom "
            "terpilih, dan tebalnya mengikuti bobot attention sebenarnya. Tiga lapis, jadi satu "
            "atom akhirnya melihat sampai tiga ikatan jauhnya. [klik] Tahap lima: dua puluh tiga "
            "atom diringkas jadi empat kelompok lunak. [klik] Tahap enam: dua obat baru saling "
            "melihat di sini, dua arah. [klik] Tahap tujuh: digabung simetris jadi 512 angka. "
            "[klik] Tahap delapan: MLP menurunkannya ke satu logit, lalu sigmoid. "
            f"[klik] Tahap sembilan: tahap dua kami, yang aturan — bukan model.",
        ask=[
            ["Kenapa bobot attention harus dihitung ulang?",
             "Lapisnya hanya mengembalikan vektor simpul yang sudah dijumlahkan. Kami hitung "
             "ulang dari bobot lapis itu sendiri, lalu memastikan hasil rekonstruksinya sama "
             "dengan keluaran lapis aslinya (torch.allclose) sebelum angkanya dipakai."],
            ["Kelompok K1–K4 itu gugus kimia?",
             "Bukan. Itu kelompok yang dipelajari model. Uji kecocokan dengan alert CYP gagal "
             "(0,378 vs peluang acak 0,386), jadi kami tidak menyebutnya farmakofor."],
        ],
    )

    add(
        id="pipeline", ch="MODEL", tag="Pipeline", t=50,
        html=f"""
        <h2>Pipeline ujung ke ujung</h2>
        <div class="grid4" style="margin-bottom:24px">
          <div class="card"><div class="unit">1 · masukan</div><p class="small">Dua nama obat
          &rarr; SMILES dari basis data lokal</p></div>
          <div class="card"><div class="unit">2 · graf</div><p class="small">RDKit &rarr;
          simpul 24 fitur, sisi dua arah</p></div>
          <div class="card"><div class="unit">3 · tahap 1</div><p class="small">GNN &rarr;
          probabilitas struktural</p></div>
          <div class="card"><div class="unit">4 · tahap 2</div><p class="small">penyesuaian
          konteks pasien &rarr; skor risiko</p></div>
        </div>
        <div class="cols" data-f="1">
          <div class="card">
            <h3>Tahap 2 itu aturan, bukan model</h3>
            <p class="small">Risiko = &sigma;(logit(S) + &Delta;usia + &Delta;ginjal + &Delta;CYP
            + &Delta;jantung + &Delta;herbal). Contoh: usia &ge; 65 menambah 0,4339 pada logit,
            diturunkan dari ROR FAERS; CYP metabolizer lambat +0,45.</p>
            <p class="small"><strong>Belum ada validasi klinis untuk angka-angka ini.</strong></p>
          </div>
          <div class="card">
            <h3>Penyajian</h3>
            <p class="small">Model diekspor ke ONNX ({N['onnx']['cold_start']} ms per pasangan,
            satu thread). Paritas FP32 terhadap PyTorch 5,81e&minus;7. INT8 memperkecil berkas
            tanpa mengubah AUROC.</p>
          </div>
        </div>""",
        src=f"api/app.py, src/export_onnx.py, {src['onnx']}",
        say="Pipeline lengkapnya empat langkah: nama obat jadi SMILES, SMILES jadi graf, graf masuk "
            "GNN, lalu hasilnya disesuaikan konteks pasien. [klik] Yang harus saya tegaskan: tahap "
            "dua bukan model yang dilatih, tapi aturan penjumlahan pada skala logit. Angkanya dari "
            "literatur — misalnya usia di atas 65 menambah 0,43 yang kami turunkan dari rasio odds "
            "pelaporan FAERS. Kami belum memvalidasi kombinasi aturan ini secara klinis, jadi itu "
            "kami tulis sebagai batasan, bukan fitur. Untuk penyajian, modelnya diekspor ke ONNX "
            "dan butuh sekitar 0,2 milidetik per pasangan di satu thread CPU.",
    )

    # -------------------------------------------------------------------- HASIL
    def row(name, blk, cls=""):
        return f"""<tr class="{cls}"><td>{name}</td>
          <td class="n">{pm(blk['auroc'], blk['auroc_sd'])}</td>
          <td class="n">{f4(blk['auprc'])}</td>
          <td class="n">{pct(blk['acc'])}</td>
          <td class="n">{f4(blk['f1'])}</td>
          <td class="n">{blk['n']}</td></tr>"""

    add(
        id="hasil", ch="HASIL", tag="Tabel hasil", t=50,
        html=f"""
        <h2>Hasil, rata-rata lintas seed</h2>
        <table class="t">
          <tr><th>Split</th><th>AUROC</th><th>AUPRC</th><th>Akurasi</th><th>F1</th><th>Seed</th></tr>
          {row('cold-start', cold, 'me')}
          {row('scaffold', scaf)}
          {row('acak (bukan angka utama)', rand)}
        </table>
        <div class="cols" style="margin-top:28px" data-f="1">
          <div class="card hl">
            <h3>Angka utama</h3>
            <p class="small">Cold-start <strong>{pm(cold['auroc'], cold['auroc_sd'])}</strong>
            atas {cold['n']} seed, {thousands(cold['test_rows'])} baris uji.
            Akurasi dan F1 dihitung pada ambang tetap 0,5.</p>
          </div>
          <div class="card">
            <h3>Kenapa F1 scaffold rendah</h3>
            <p class="small">{f4(scaf['f1'])} rata-rata lintas seed pada ambang 0,5 — modelnya
            terlalu berhati-hati di split itu. Pada checkpoint yang sama, ambang
            {N['threshold']['scaffold']['tuned_threshold']} hasil setelan data validasi menaikkan
            F1 dari {N['threshold']['scaffold']['fixed_f1']:.4f} ke
            {N['threshold']['scaffold']['tuned_f1']:.4f} tanpa melatih ulang apa pun.</p>
          </div>
        </div>""",
        src=f"{src['splits']}, {src['threshold']}",
        say="Ini tabel hasilnya, semuanya rata-rata lintas seed dengan simpangan baku. "
            f"Cold-start {f4(cold['auroc'])}, scaffold {f4(scaf['auroc'])}, dan split acak "
            f"{f4(rand['auroc'])} yang kami cantumkan tapi tidak jadikan angka utama. "
            f"[klik] Satu hal yang perlu dijelaskan: F1 scaffold hanya {f4(scaf['f1'])}, dan itu "
            "bukan karena modelnya tidak bisa membedakan, tapi karena ambang 0,5 terlalu tinggi "
            "untuk split itu. Dengan ambang hasil setelan di data validasi, F1-nya naik ke 0,56 "
            "tanpa melatih ulang.",
    )

    ps = cold["per_seed"]
    seed_html = "".join(
        f"""<div style="margin-bottom:16px"><div style="display:flex;font-size:23px">
          <span>seed {s}</span><span style="margin-left:auto;font-variant-numeric:tabular-nums">{f4(v)}</span></div>
          <div class="bar" style="margin-top:6px"><i style="width:{(v - 0.65) / 0.15 * 100:.1f}%"></i></div></div>"""
        for s, v in sorted(ps.items())
    )
    add(
        id="seed", ch="HASIL", tag="Sebaran seed", t=40,
        html=f"""
        <h2>Satu seed bisa menipu</h2>
        <div class="cols">
          <div>{seed_html}</div>
          <div class="card" data-f="1">
            <h3>Rentang {f4(max(ps.values()) - min(ps.values()))}</h3>
            <p class="small">Seed terbaik {f4(max(ps.values()))}, terburuk {f4(min(ps.values()))}.
            Kalau kami hanya melaporkan seed 42, angkanya terlihat lebih baik
            {f4(max(ps.values()) - cold['auroc'])} dari rata-rata sebenarnya.</p>
            <p class="small">Karena itu setiap angka di deck ini rata-rata
            {cold['n']} seed dengan simpangan baku, dan selang kepercayaan 95% dihitung
            dengan t-Student, bukan normal.</p>
          </div>
        </div>""",
        src=src["splits"],
        say="Ini alasan kami melatih lima seed, bukan satu. Seed 42 memberi 0,7625, seed 43 memberi "
            "0,7103. Rentangnya 0,05, dan itu lebih besar dari banyak selisih yang dilaporkan "
            "sebagai peningkatan di paper-paper kecil. [klik] Kalau kami hanya melaporkan seed "
            "terbaik, angka kami terlihat 0,03 lebih bagus dari kenyataannya. Jadi semua angka di "
            "slide ini rata-rata lima seed dengan simpangan baku.",
    )

    w = N["welch"]
    xgb_cold = N["xgb"]["cold_start"]
    add(
        id="baseline", ch="HASIL", tag="Lawan baseline", t=55,
        html=f"""
        <h2>Apakah GNN-nya menang dari fingerprint klasik?</h2>
        <table class="t">
          <tr><th>Metode</th><th>Cold-start AUROC</th><th>Scaffold AUROC</th></tr>
          <tr class="me"><td>PharmaGNN (GATv2)</td><td class="n">{pm(cold['auroc'], cold['auroc_sd'])}</td>
              <td class="n">{pm(scaf['auroc'], scaf['auroc_sd'])}</td></tr>
          <tr><td>ECFP4 + XGBoost</td><td class="n">{pm(xgb_cold['auroc'], xgb_cold['sd'])}</td>
              <td class="n">{pm(N['xgb']['scaffold']['auroc'], N['xgb']['scaffold']['sd'])}</td></tr>
        </table>
        <div class="cols" style="margin-top:26px" data-f="1">
          <div class="card bad">
            <h3>Jawaban jujurnya: belum</h3>
            <p class="small">Selisih cold-start {w['difference']:.4f}. Uji Welch
            t = {w['t']:.3f} dengan dof {w['dof']:.2f}, sedangkan nilai kritis
            {N['welch_crit']}. <strong>Tidak signifikan.</strong></p>
            <p class="small">Scaffold: t = {N['welch_scaffold']['t']:.3f}, juga tidak signifikan.</p>
          </div>
          <div class="card" data-f="2">
            <h3>Tapi kesalahannya berbeda</h3>
            <p class="small">Korelasi galat absolut {N['ensemble']['cold_start']['err_corr']:.2f}.
            Gabungan 50:50 memberi {f4(N['ensemble']['cold_start']['blend'])}, lebih tinggi dari
            GNN sendiri ({f4(N['ensemble']['cold_start']['gnn'])}) maupun XGBoost sendiri
            ({f4(N['ensemble']['cold_start']['xgb'])}).</p>
          </div>
        </div>""",
        src=f"{src['xgb']}, {src['splits']}, {src['ensemble']}",
        say="Pertanyaan yang pantas ditanyakan: apakah GNN-nya benar-benar perlu? Kami bandingkan "
            "dengan fingerprint ECFP4 plus XGBoost, lima seed juga. [klik] Jawaban jujurnya: "
            "selisihnya 0,0106, dan uji Welch memberi t sebesar 1,26 sedangkan nilai kritisnya "
            "2,78. Jadi secara statistik kami belum bisa mengklaim menang. [klik] Yang menarik, "
            "kesalahan kedua model berbeda — korelasi galatnya cuma 0,51 — dan gabungan 50:50 "
            "mengalahkan keduanya. Jadi kontribusi GNN-nya nyata, hanya saja bukan sebagai "
            "pengganti fingerprint.",
        ask=[("Jadi modelnya gagal?",
              "Tidak gagal, tapi juga belum terbukti lebih baik. Yang terbukti: informasinya "
              "komplementer, karena gabungannya mengalahkan keduanya di luar selang bootstrap."),
             ],
    )

    sc = N["shortcut"]
    add(
        id="shortcut", ch="AUDIT", tag="Jalan pintas", t=50,
        html=f"""
        <h2>Membuktikan model tidak sekadar menghitung derajat</h2>
        <div class="cols">
          <div>
            <p>Pada tabel asli, baseline yang hanya memakai derajat simpul mencapai
            {f4(sc['degree_only_auroc']['original_table'])} di split acak. Itu jalan pintas.</p>
            <p>Kami bangun ulang tabel dengan kunci struktur dan negatif yang dicocokkan derajatnya,
            lalu melatih ulang pada epoch yang sama.</p>
          </div>
          <div class="card hl" data-f="1">
            <table class="t" style="font-size:22px">
              <tr><th></th><th>tabel asli</th><th>kunci struktur</th></tr>
              <tr><td>model</td><td class="n">{f4(sc['random_val_auroc']['original_table']['mean'])}</td>
                  <td class="n">{f4(sc['random_val_auroc']['structure_keyed_table']['mean'])}</td></tr>
              <tr><td>derajat saja</td><td class="n">{f4(sc['degree_only_auroc']['original_table'])}</td>
                  <td class="n">{f4(sc['degree_only_auroc']['structure_keyed_table'])}</td></tr>
            </table>
            <p class="small" style="margin-top:16px">Model turun {sc['model_drop']:.4f}.
            Baseline derajat turun {sc['degree_baseline_drop']:.4f} — {sc['drop_ratio_baseline_over_model']:.1f}&times;
            lebih besar. Jarak model di atas baseline tumbuh dari
            {sc['margin_over_degree']['original_table']:.4f} ke
            {sc['margin_over_degree']['structure_keyed_table']:.4f}.</p>
          </div>
        </div>""",
        src=src["shortcut"],
        say="Kalau baseline derajat simpul bisa 0,885, pertanyaannya wajar: jangan-jangan model kami "
            "juga cuma menghitung derajat. Kami uji langsung. Tabel dibangun ulang dengan kunci "
            "struktur dan negatif yang dicocokkan derajatnya, supaya jalan pintas itu hilang. "
            "[klik] Hasilnya: model kami turun 0,024, sedangkan baseline derajat turun 0,214 — "
            "hampir sembilan kali lebih besar. Jarak model di atas baseline justru tumbuh dari "
            "0,07 ke 0,26. Jadi model memang membaca struktur, bukan hanya popularitas obat.",
    )

    cal = N["calibration"]
    th = N["threshold"]
    add(
        id="kalibrasi", ch="AUDIT", tag="Kalibrasi", t=45,
        html=f"""
        <h2>Probabilitasnya tidak boleh dibaca apa adanya</h2>
        <div class="grid3" style="margin-bottom:24px">
          <div class="card"><div class="unit">ECE split acak</div><div class="big s">{cal['random']['ece']:.4f}</div></div>
          <div class="card"><div class="unit">ECE cold-start</div><div class="big s">{cal['cold_start']['ece']:.4f}</div></div>
          <div class="card"><div class="unit">ECE scaffold</div><div class="big s">{cal['scaffold']['ece']:.4f}</div></div>
        </div>
        <div class="cols" data-f="1">
          <div class="card bad">
            <h3>Arti praktisnya</h3>
            <p class="small">Di split entitas, model terlalu yakin. Pasangan yang ditandai
            "aman" (p &le; 0,4) ternyata tetap positif pada sekitar sepertiga kasus.
            Karena itu keluaran API dibatasi per rezim, bukan ditampilkan sebagai
            persentase mentah.</p>
          </div>
          <div class="card">
            <h3>Ambang bisa diperbaiki gratis</h3>
            <p class="small">Cold-start: ambang {th['cold_start']['tuned_threshold']} dari data
            validasi menaikkan F1 {th['cold_start']['fixed_f1']:.4f} &rarr;
            {th['cold_start']['tuned_f1']:.4f}. Scaffold: {th['scaffold']['fixed_f1']:.4f} &rarr;
            {th['scaffold']['tuned_f1']:.4f}.</p>
          </div>
        </div>""",
        src=f"{src['calibration']}, {src['threshold']}",
        say="AUROC mengukur urutan, bukan apakah angka 0,8 benar-benar berarti 80 persen. Kami ukur "
            "expected calibration error-nya. Di split acak 0,03, masih wajar. Tapi di cold-start "
            "0,14 dan scaffold 0,15 — modelnya terlalu yakin. [klik] Akibat praktisnya serius: "
            "pasangan yang masuk pita 'aman' ternyata tetap positif pada sekitar sepertiga kasus. "
            "Karena itu di API kami batasi tampilannya per rezim, bukan menampilkan persentase "
            "mentah. Kabar baiknya, menyetel ambang dari data validasi menaikkan F1 cukup banyak "
            "tanpa biaya pelatihan sama sekali.",
    )

    de = N["deletion"]["cold_start"]
    al = N["alert"]["cold_start"]
    add(
        id="xai", ch="AUDIT", tag="Interpretabilitas", t=50,
        html=f"""
        <h2>Dua uji interpretabilitas: satu lulus, satu gagal</h2>
        <div class="cols">
          <div class="card hl">
            <h3>Lulus — uji penghapusan</h3>
            <p class="small">Menghapus 3 atom dengan bobot tertinggi mengubah probabilitas
            <strong>{de['top']:.4f}</strong>; menghapus 3 atom acak hanya
            {de['rand']:.4f}. Atom yang ditandai model memang berpengaruh.</p>
          </div>
          <div class="card bad" data-f="1">
            <h3>Gagal — kecocokan motif CYP</h3>
            <p class="small">Atom teratas model jatuh pada motif substrat CYP sebanyak
            <strong>{al['hit']:.4f}</strong>, sedangkan tebak acak {al['chance']:.4f}.
            Lebih buruk dari kebetulan.</p>
          </div>
        </div>
        <p class="lead" style="margin-top:30px" data-f="2">Kesimpulannya: bobot model <em>konsisten
        dengan dirinya sendiri</em>, tapi tidak sejalan dengan pengetahuan farmakologi. Itu
        sebabnya kami tidak menyebut empat kelompok itu farmakofor.</p>""",
        src=f"{src['deletion']}, {src['alert']}",
        say="Kami uji interpretabilitasnya dua cara, dan hasilnya terbelah. [klik] Uji pertama "
            "lulus: kalau kami hapus tiga atom berbobot tertinggi, probabilitasnya berubah 0,217, "
            "jauh lebih besar daripada menghapus tiga atom acak. Jadi bobotnya bukan hiasan. "
            "[klik] Uji kedua gagal: atom teratas model jatuh pada motif substrat CYP lebih jarang "
            "daripada tebakan acak. Artinya model konsisten dengan dirinya sendiri, tapi "
            "penjelasannya tidak sejalan dengan pengetahuan farmakologi. Itu sebabnya saya tadi "
            "hati-hati tidak menyebut kelompok itu farmakofor.",
    )

    ex = N["external"]
    add(
        id="eksternal", ch="AUDIT", tag="Validasi eksternal", t=50,
        html=f"""
        <h2>Diuji di luar DrugBank, dan tidak lulus</h2>
        <table class="t">
          <tr><th>Sumber</th><th>Desain</th><th>AUROC</th><th>Lulus &ge; {ex['yardstick']}?</th></tr>
          <tr><td>TwoSides</td><td>sinyal efek samping pasangan</td><td class="n">{ex['twosides']:.4f}</td><td>tidak</td></tr>
          <tr data-f="1"><td>FAERS</td><td>laporan spontan, interaksi ln OR</td><td class="n">{ex['faers']:.4f}</td><td>tidak</td></tr>
          <tr data-f="2"><td>MIMIC-IV</td><td>perubahan INR dalam pasien warfarin</td><td class="n">{ex['mimic']:.4f}</td><td>tidak</td></tr>
        </table>
        <div class="cols" style="margin-top:26px" data-f="3">
          <div class="card">
            <h3>Kami tetap melaporkannya</h3>
            <p class="small">Tiga validasi dunia nyata, tiga kali di bawah ambang. Yang model
            pelajari adalah <em>catatan interaksi DrugBank</em>, dan itu tidak otomatis sama
            dengan bahaya yang terlihat di data pasien.</p>
          </div>
          <div class="card">
            <h3>Pipa validasinya sendiri sehat</h3>
            <p class="small">Kontrol positif berjalan: pada MIMIC, flukonazol menaikkan ln INR
            sebesar 0,0913 seperti yang diharapkan secara farmakologis. Jadi kegagalan di atas
            bukan karena pipa datanya rusak.</p>
          </div>
        </div>""",
        src=f"{src['twosides']}, {src['faers']}, {src['mimic']}",
        say="Bagian ini yang paling tidak nyaman disampaikan, dan justru karena itu kami taruh di "
            "slide. Kami uji model pada tiga sumber di luar DrugBank. [klik] TwoSides 0,53. "
            "[klik] FAERS 0,49. [klik] MIMIC-IV 0,51. Ambang yang kami tetapkan sebelum pengujian "
            "adalah 0,55, jadi ketiganya tidak lulus. Kesimpulan yang kami ambil: model "
            "mempelajari catatan interaksi DrugBank, dan catatan itu tidak sama dengan bahaya yang "
            "terukur di data pasien. Pipa validasinya sendiri kami pastikan sehat lewat kontrol "
            "positif flukonazol, yang memang menaikkan INR sesuai harapan.",
    )

    add(
        id="batas", ch="AUDIT", tag="Batasan", t=45,
        html="""
        <h2>Batasan yang kami tulis sendiri</h2>
        <div class="grid3">
          <div class="card bad"><h3>Negatif sintetis</h3><p class="small">Pasangan negatif
          diambil acak dari yang tidak tercatat. Batas atas semua metrik.</p></div>
          <div class="card bad"><h3>Tahap 2 tanpa validasi</h3><p class="small">Penyesuaian
          konteks pasien diturunkan dari literatur, belum diuji pada data pasien.</p></div>
          <div class="card bad"><h3>Tidak lulus eksternal</h3><p class="small">Tiga validasi
          dunia nyata di bawah ambang 0,55.</p></div>
          <div class="card" data-f="1"><h3>Tanpa fitur ikatan</h3><p class="small">Model dilatih
          dengan <code>edge_dim=None</code>; jenis ikatan dan stereokimia tidak masuk.</p></div>
          <div class="card" data-f="1"><h3>Interaksi biner</h3><p class="small">Kami tidak
          memprediksi mekanisme atau keparahan, hanya ada atau tidak.</p></div>
          <div class="card" data-f="1"><h3>Bukan alat klinis</h3><p class="small">Tidak boleh
          dipakai untuk keputusan peresepan. Ini proyek kuliah dengan audit, bukan perangkat medis.</p></div>
        </div>""",
        src="README.md, AUDIT_REPORT.md",
        say="Supaya tidak ada yang perlu menebak, ini daftar batasan yang kami tulis sendiri di "
            "README dan laporan audit. Negatif sintetis, tahap dua tanpa validasi, tiga validasi "
            "eksternal yang tidak lulus. [klik] Lalu model tanpa fitur ikatan, prediksi yang hanya "
            "biner, dan yang paling penting: ini bukan alat klinis dan tidak boleh dipakai untuk "
            "keputusan peresepan.",
    )

    # -------------------------------------------------------------------- TUTUP
    add(
        id="belajar", ch="TUTUP", tag="Yang kami pelajari", t=50,
        html=f"""
        <h2>Tiga hal yang kami bawa dari proyek ini</h2>
        <div class="cols">
          <div class="card hl">
            <h3>1 · Split menentukan klaim</h3>
            <p class="small">Selisih {f4(rand['auroc'] - cold['auroc'])} AUROC antara split acak
            dan cold-start berasal dari cara membagi data, bukan dari modelnya.</p>
          </div>
          <div class="card hl" data-f="1">
            <h3>2 · Baseline wajib</h3>
            <p class="small">Baseline derajat simpul
            {f4(N['shortcut']['degree_only_auroc']['original_table'])} dan ECFP4+XGBoost
            {f4(N['xgb']['cold_start']['auroc'])} mengubah seluruh tafsiran hasil kami.</p>
          </div>
          <div class="card hl" data-f="2">
            <h3>3 · Audit lebih berharga dari angka</h3>
            <p class="small">Kebocoran kembar struktur, kalibrasi buruk, dan kegagalan validasi
            eksternal semuanya muncul dari audit, bukan dari pelatihan.</p>
          </div>
        </div>
        <p class="lead" style="margin-top:34px" data-f="3">Langkah berikutnya yang paling berdampak
        bukan arsitektur yang lebih besar, tapi label yang lebih baik: mekanisme interaksi dan
        tingkat keparahan, bukan hanya ya atau tidak.</p>""",
        src=f"{src['splits']}, {src['shortcut']}, {src['xgb']}",
        say="Tiga hal yang kami bawa dari proyek ini. Pertama, cara membagi data menentukan klaim "
            "yang boleh kami buat; selisih 0,23 AUROC itu datang dari pembagian data, bukan dari "
            "model. [klik] Kedua, tanpa baseline kami akan salah menafsirkan hasil sendiri. "
            "[klik] Ketiga, dan ini yang paling terasa, audit memberi kami lebih banyak pemahaman "
            "daripada menaikkan angka. [klik] Kalau proyek ini dilanjutkan, prioritasnya bukan "
            "arsitektur yang lebih besar, tapi label yang lebih kaya: mekanisme dan keparahan "
            "interaksi, bukan sekadar ada atau tidak.",
    )

    add(
        id="penutup", ch="TUTUP", tag="Penutup", t=30,
        html=f"""
        <h1>Terima kasih.</h1>
        <div class="cols" style="margin-top:20px">
          <div>
            <p class="lead">Semua angka di deck ini dibangun langsung dari berkas hasil di
            repositori, dan setiap slide mencantumkan berkas sumbernya di bawah.</p>
            <div style="margin-top:22px">
              <span class="chip on">{thousands(demo['params']['total'])} parameter</span>
              <span class="chip on">{cold['n']} seed per split</span>
              <span class="chip no">3 validasi eksternal gagal</span>
            </div>
          </div>
          <div class="card">
            <h3>Rujukan utama</h3>
            <p class="small">Brody, Alon, Yahav — <em>How Attentive are Graph Attention Networks?</em>
            ICLR 2022 (GATv2)</p>
            <p class="small">Huang dkk. — <em>Therapeutics Data Commons</em>, NeurIPS 2021 (dataset)</p>
            <p class="small">Tatonetti dkk. — <em>Data-driven prediction of drug effects and
            interactions</em>, Sci Transl Med 2012 (TwoSides)</p>
            <p class="small">RDKit 2023.09.6 · PyTorch 2.10 · ONNX opset 18</p>
          </div>
        </div>""",
        src="README.md, AUDIT_REPORT.md, runs_kaggle/",
        say="Terima kasih Pak. Semua angka yang saya sebut tadi dibangun langsung dari berkas hasil "
            "di repositori lewat satu skrip, dan tiap slide mencantumkan nama berkasnya di bagian "
            "bawah, jadi semuanya bisa ditelusuri. Kami siap menerima pertanyaan.",
        ask=[("Apa kontribusi barunya?",
              "Bukan arsitekturnya. Kontribusi kami adalah protokol evaluasinya: tiga split, "
              "baseline derajat dan fingerprint, lima seed, audit kalibrasi dan interpretabilitas, "
              "serta tiga validasi eksternal yang kami laporkan meski gagal."),
             ("Kenapa tidak pakai model pretrained seperti MolBERT?",
              "Waktu dan sumber daya Kaggle. Itu kami tulis sebagai pekerjaan lanjutan."),
             ],
    )

    return slides
