# Deck presentasi UAS — PharmaGNN

`index.html` adalah satu berkas mandiri: CSS, JavaScript, angka hasil, dan demo model
semuanya diinline, jadi deck berjalan tanpa internet (buka langsung lewat `file://`).

## Membangun ulang

```bash
.venv/bin/python presentation/uas/extract_demo.py   # perlu RDKit + checkpoint
python3 presentation/uas/build_deck.py              # tulis index.html
```

| berkas | isi |
| --- | --- |
| `numbers_map.py` | peta angka kanonik; setiap metrik dibaca dari berkas hasil di `runs_kaggle/` atau `data/` |
| `extract_demo.py` | menjalankan checkpoint cold-start pada Warfarin + Aspirin, membekukan bobot dan koordinat 2D ke `demo_data.json` |
| `slides.py` | 24 slide (teks Indonesia + naskah pembicara); tidak ada angka yang diketik manual |
| `build_deck.py` | menggabung semuanya menjadi `index.html` |
| `assets/deck.css` | tema dan tata letak |
| `assets/deck.js` | mesin deck: tata letak dunia, kamera, fragmen, mode peta/pembicara/naskah |
| `assets/figures.js` | figur interaktif: tumpukan parameter, peta panas molekul, grid cross-attention |
| `assets/trace.js` | slide "Jejak satu pasangan": sembilan tahap dari SMILES sampai peluang, semuanya dari `demo_data.json` |

## Kontrol saat presentasi

| tombol | aksi |
| --- | --- |
| `→` `space` | langkah/fragmen berikutnya |
| `←` | mundur |
| `O` | mode peta (semua slide) |
| `S` | buka jendela pembicara (naskah + timer) |
| `F` | layar penuh |
| `Home` `End` | slide pertama / terakhir |

`index.html?presenter` membuka layar pembicara sendiri, `?script` mencetak naskah
lengkap, `?ov` membuka langsung di mode peta.

## Aturan isi

Angka utama adalah cold-start, bukan split acak. Setiap slide mencantumkan berkas
sumbernya di kaki slide, dan `make check` menjaga agar deck tidak mengulang klaim
yang sudah dicabut di audit.
