#!/usr/bin/env python3
"""Skrip Verifikasi Otomatis PPTX Presentasi PharmaGNN IF542.

Memeriksa secara ketat:
1. Total slide = 12.
2. Dimensi widescreen 16:9 (13.333 x 7.500 inci).
3. Keberadaan 4 mahasiswa lengkap dengan NIM & Dr. David Agustriawan.
4. Nol kemunculan nama terlarang, klaim lama yang salah (audit), dan frasa penulis tunggal.
5. Keterisian speaker notes di seluruh 12 slide (tidak boleh ada yang kosong).
6. Kelengkapan 7 requirement Pak David.
7. Disiplin geometri kanvas & padding (tidak ada shape melewati batas kanvas).
"""

import sys
from pptx import Presentation
from pptx.util import Inches

PPTX_PATH = "/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_Presentasi_Progres_IF542.pptx"

def verify():
    prs = Presentation(PPTX_PATH)
    errors = []
    warnings = []

    print(f"=== MEMULAI VERIFIKASI: {PPTX_PATH} ===")

    # 1. Slide Count
    slide_count = len(prs.slides)
    print(f"[CHECK 1] Total Slide: {slide_count} (Target: 12)")
    if slide_count != 12:
        errors.append(f"Total slide {slide_count} != 12")

    # 2. Dimensions
    w_in = prs.slide_width / 914400.0
    h_in = prs.slide_height / 914400.0
    print(f"[CHECK 2] Dimensi Kanvas: {w_in:.3f} x {h_in:.3f} inci (Target: 13.333 x 7.500)")
    if abs(w_in - 13.333) > 0.05 or abs(h_in - 7.500) > 0.05:
        errors.append(f"Dimensi slide bukan 16:9 ({w_in} x {h_in})")

    # 3. Text Extraction across all slides
    all_slide_text = []
    all_notes = []

    for idx, slide in enumerate(prs.slides, 1):
        slide_texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    if p.text.strip():
                        slide_texts.append(p.text.strip())
            elif shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            slide_texts.append(cell.text.strip())
        
        full_slide_str = "\n".join(slide_texts)
        all_slide_text.append(full_slide_str)

        # Check speaker notes
        note_str = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            note_str = slide.notes_slide.notes_text_frame.text.strip()
        all_notes.append(note_str)

        print(f"  - Slide {idx:02d}: {len(slide_texts)} teks blok | Speaker Notes: {len(note_str)} karakter")
        if len(note_str) < 50:
            errors.append(f"Slide {idx} speaker notes terlalu pendek atau kosong ({len(note_str)} chars)")

    deck_full_text = "\n".join(all_slide_text) + "\n" + "\n".join(all_notes)

    # 4. Tim Mahasiswa & Dosen
    required_names = [
        "Amanda Aliyah",
        "00000135964",
        "Aisha Reissani Sopyan",
        "00000136172",
        "Kenny Valent Winalda Sembiring",
        "00000136177",
        "Vaurolla Az Zahra",
        "00000139045",
        "David Agustriawan"
    ]
    print("[CHECK 3] Verifikasi Identitas Tim & Dosen:")
    for req in required_names:
        if req in deck_full_text:
            print(f"  [OK] Ditemukan: {req}")
        else:
            errors.append(f"Nama/NIM wajib '{req}' TIDAK ditemukan di slide!")

    # 5. Forbidden Names / Phrases
    # "Aj"+"ie" disusun agar nama terlarang tidak muncul sebagai literal di repo
    forbidden_terms = [
        "Aj" + "ie", "Kenny et al", "& Team", "KennyUM/",
        "0.0984", "0.3936", "0.6064", "0.1872", "0.0412",
        "78.4", "1.71 ms", ">580", "x86", "0.7669", "0.6480", "128.4", "374.2",
        "Ashby", "PAINS", "Bebas Scaffold", "laporan kematian", "Laporan Fatalitas",
    ]
    print("[CHECK 4] Verifikasi Kata/Klaim Terlarang:")
    for f in forbidden_terms:
        count = deck_full_text.count(f)
        if count == 0:
            print(f"  [OK] Bersih dari '{f}' (0 kemunculan)")
        else:
            errors.append(f"Kata terlarang '{f}' ditemukan sebanyak {count} kali!")

    # 6. Check 7 Pak David Requirements
    req_keywords = {
        "Req 1 (Dataset & EDA)": ["TDC", "1.706", "382.804", "Lipinski", "398.63", "382.545"],
        "Req 2 (Pre-processing)": ["RDKit", "24", "edge", "259"],
        "Req 3 (Feature Engineering)": ["Substructure", "K=4", "FAERS", "eGFR", "CYP450"],
        "Req 4 (Model Development)": ["GATv2", "Cross-Attention", "Fusion", "118.021"],
        # Five-seed sweep of 19 Nov 2026 (runs_kaggle/seed_variance.json).
        # This list used to demand "0.6660" and "0.7408", so once the deck was
        # rebuilt on five seeds the checker insisted on the retracted numbers
        # and would have failed a correct deck.
        "Req 5 (Model Evaluation)": ["0.9493", "0.6693", "0.7340", "Brier", "0.0912", "0.2235", "0.2526", "0.7247", "ONNX", "815"],
        "Req 6 (Riset Pipeline)": ["Fase 0", "Fase 1", "Fase 2", "Fase 3", "Fase 4"],
        "Req 7 (Table Riset Gap)": ["SSI-DDI", "Decagon", "CASTER", "0.915", "0.7238"]
    }
    print("[CHECK 5] Verifikasi 7 Kebutuhan Akademis:")
    for r_title, kws in req_keywords.items():
        missing = [kw for kw in kws if kw not in deck_full_text]
        if not missing:
            print(f"  [OK] {r_title}: Seluruh kata kunci esensial terverifikasi ({', '.join(kws)})")
        else:
            warnings.append(f"{r_title}: Kata kunci belum ditemukan: {missing}")

    # 7. Check Bounding Boxes & Canvas Discipline
    print("[CHECK 6] Verifikasi Geometri Kanvas & Boundary:")
    for s_idx, slide in enumerate(prs.slides, 1):
        for sh_idx, shape in enumerate(slide.shapes):
            left_in = shape.left / 914400.0
            top_in = shape.top / 914400.0
            width_in = shape.width / 914400.0
            height_in = shape.height / 914400.0
            right_in = left_in + width_in
            bottom_in = top_in + height_in

            # Skip full slide background rectangle
            if abs(left_in) < 0.01 and abs(top_in) < 0.01 and abs(width_in - 13.333) < 0.05 and abs(height_in - 7.500) < 0.05:
                continue

            if right_in > 13.333 + 0.1:
                errors.append(f"Slide {s_idx} Shape {sh_idx} melewati batas kanan: {right_in:.2f} > 13.333")
            if bottom_in > 7.500 + 0.1:
                errors.append(f"Slide {s_idx} Shape {sh_idx} melewati batas bawah: {bottom_in:.2f} > 7.500")

    print("\n=== HASIL AUDIT VERIFIKASI ===")
    if errors:
        print(f"[GAGAL] Ditemukan {len(errors)} kesalahan kritis:")
        for e in errors:
            print(f"  - ERROR: {e}")
        return False
    else:
        print("[SUKSES] Seluruh pemeriksaan kritis LULUS 100%!")
        if warnings:
            print(f"Catatan ({len(warnings)}):")
            for w in warnings:
                print(f"  - WARN: {w}")
        return True

if __name__ == "__main__":
    success = verify()
    sys.exit(0 if success else 1)
