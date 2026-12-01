# Deck presentasi UAS — PharmaGNN

Folder ini berisi dua deck HTML offline mandiri (semua CSS, JS, angka hasil, dan data demo
di-inline sehingga berjalan langsung lewat `file://` tanpa internet) ditambah contekan 1-on-1:

- `index.html` — **deck utama 1-on-1** (15 slide): fokus visual & interaktif cara kerja arsitektur
  dari input SMILES sampai output peluang, minim teks, ramah dijelaskan tanpa jargon berat.
- `CONTEKAN_1ON1.md` — contekan 1 halaman: alur 30 detik, kamus istilah DL → bahasa manusia,
  tombol interaktif yang diklik, dan jawaban cepat Q&A dosen.
- `teknis.html` — **deck pendamping matematis** (16 slide): rumus tensor demi tensor, turunan BCE,
  slider threshold, dan reliability diagram jika dosen bertanya detail matematis.

## Membangun ulang

```bash
.venv/bin/python presentation/uas/extract_demo.py   # perlu RDKit + checkpoint
python3 presentation/uas/build_deck.py              # tulis index.html
python3 presentation/uas/build_teknis.py            # tulis teknis.html
```

| berkas | isi |
| --- | --- |
| `numbers_map.py` | peta angka kanonik; setiap metrik dibaca dari berkas hasil di `runs_kaggle/` atau `data/` |
| `extract_demo.py` | menjalankan checkpoint cold-start pada Warfarin + Aspirin, membekukan bobot dan koordinat 2D ke `demo_data.json` |
| `slides.py` | 15 slide walkthrough arsitektur 1-on-1 + naskah ngobrol & Q&A; tidak ada angka diketik manual |
| `build_deck.py` | menggabung `slides.py` + aset menjadi `index.html` |
| `assets/deck.css` · `assets/walkthrough.css` | tema dasar dan komponen diagram/interaktif 1-on-1 |
| `assets/deck.js` | mesin deck: tata letak, kamera, fragmen, mode peta (`O`), pembicara (`S`), naskah+Q&A (`?script`) |
| `assets/figures.js` · `assets/walkthrough.js` · `assets/trace.js` | seluruh figur interaktif: peta arsitektur SVG, molekul 24 fitur, heatmap proyeksi, panah GATv2 3 lapis, soft pooling, cross-attention 4×4, swap fusi simetris, slider sigmoid, simulasi tahap 2, sandbox 9 tahap |
| `slides_teknis.py` · `build_teknis.py` · `assets/teknis.*` | deck teknis matematis (`teknis.html`) |
| `CONTEKAN_1ON1.md` | lembar contekan cepat sebelum sesi 1-on-1 |

## Kontrol saat menjelaskan

| tombol | aksi |
| --- | --- |
| `→` `space` | slide/tahap berikutnya |
| `←` | mundur |
| `O` | mode peta (lompat ke slide mana saja) |
| `S` | buka jendela pembicara (naskah + Q&A + timer) |
| `F` | layar penuh |
| `Home` `End` | slide pertama / terakhir |

`index.html?script` menampilkan naskah lengkap beserta daftar Q&A per slide (cocok dibaca di HP),
`?presenter` membuka jendela pembicara, `?ov` membuka langsung di mode peta.

## Aturan isi

Angka utama adalah cold-start (5 seed), bukan split acak. Setiap slide mencantumkan berkas
sumbernya di kaki slide, dan `make check` menjaga agar deck tidak mengulang klaim yang sudah
dicabut di audit.
