# Status `PharmaGNN_Progres_UTS.pdf` — mutakhir

Dibangun ulang 19 November 2026 dari `PharmaGNN_Progres_UTS.pptx` dengan
LibreOffice 26.8.2.2 (`brew install --cask libreoffice`). Kedua klaim yang
ditarik audit sudah hilang dari PDF, diperiksa lewat `pdftotext`:

| Klaim lama (PDF 9 Oktober) | Isi PDF sekarang |
|---|---|
| "Export INT8 gagal (MatMulInteger)" | "Export INT8 graf dynamo berhasil (502,7 KB, paritas AUROC dalam 2e-4); yang dilayani API tetap FP32" |
| "UNIT TEST 71 lulus" | "UNIT TEST 588 lulus" |

Satu temuan tambahan muncul saat pembangunan ulang: kartu "Unit test" di
`build_uts_deck.py:285` masih menyebut **536** sementara slide ringkasan sudah
menyebut 588, dan `tests/test_advertised_test_count.py` tidak menangkapnya
karena label dan nilainya adalah dua string terpisah (`"Unit test", "536
lulus"`), sehingga angkanya tidak pernah bersebelahan dengan kata "test". Pola
untuk bentuk itu sudah ditambahkan ke `COUNT_CLAIM`, diperlihatkan gagal pada
nilai lama, lalu diperbaiki oleh `tools/sync_advertised_test_count.py`.

Perintah untuk menyegarkan PDF setelah mengubah dek:

```bash
.venv/bin/python presentation/uts/build_uts_deck.py
/Applications/LibreOffice.app/Contents/MacOS/soffice --headless --convert-to pdf \
    --outdir presentation/uts presentation/uts/PharmaGNN_Progres_UTS.pptx
```

## Catatan jalur yang tertutup (jangan diulang)

Keynote (`/Applications/Keynote.app`) sudah dicoba dua kali sebagai jalur
konversi lewat AppleScript `open` + `export … as PDF`, sekali dengan batas waktu
bawaan dan sekali dengan `with timeout of 1500 seconds`. Keduanya berhenti pada
`Keynote got an error: AppleEvent timed out. (-1712)` tanpa menulis berkas.
Dugaan penyebabnya adalah video `ppt/media/media1.mp4` (2,5 MB) yang tertanam di
dek; membuang entri itu lewat `zip -d` membuat `.pptx` tidak bisa dibuka Keynote
sama sekali (`Can't make missing value into type document. (-1700)`) karena
relasi OOXML-nya masih menunjuk media yang hilang. LibreOffice menangani dek
yang sama dalam 9 detik, jadi jalur Keynote tidak perlu dibuka lagi.
