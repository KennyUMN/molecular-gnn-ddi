"""Build the PDF that documents what the 0.4 / 0.7 score bands do and do not prove.

Evidence 1: held-out test predictions (runs_kaggle/*/test_predictions.npz).
Evidence 2: FAERS patient reports (data/faers_ddi_reports_*.{json,csv}).

Usage: python generate_threshold_validation_pdf.py
"""

import collections
import csv
import json
import os
import statistics
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "data"))

from validate_faers_ddi_reports import HIGH_CUT, MEDIUM_CUT, MIN_CASES, TIERS, wilson  # noqa: E402

OUT_PDF = os.path.join(ROOT, "PharmaGNN_Validasi_Tingkat_Kemungkinan_Interaksi.pdf")
FAERS_JSON = os.path.join(ROOT, "data", "faers_ddi_reports_validation.json")
FAERS_CSV = os.path.join(ROOT, "data", "faers_ddi_reports_pairs.csv")
SPLITS = (("random", "Acak (pasangan baru, obat sudah dikenal)"),
          ("cold_start", "Cold-start (obat belum pernah dilihat)"),
          ("scaffold", "Scaffold (kerangka kimia belum pernah dilihat)"))
TIER_LABEL = {"safe": f"Rendah (skor ≤ {MEDIUM_CUT})",
              "medium": f"Sedang ({MEDIUM_CUT} – {HIGH_CUT})",
              "high": f"Tinggi (skor > {HIGH_CUT})"}
TIER_COLOR = {"safe": "#2E6B57", "medium": "#B07A12", "high": "#9E3324"}
PER_1000 = 1000


def tier_masks(p):
    return {"safe": p <= MEDIUM_CUT, "medium": (p > MEDIUM_CUT) & (p <= HIGH_CUT), "high": p > HIGH_CUT}


def heldout_tiers(y, p):
    """Share of true recorded interactions inside each score band."""
    out = {}
    for name, mask in tier_masks(np.asarray(p)).items():
        n, k = int(mask.sum()), int(np.asarray(y)[mask].sum())
        out[name] = {"n": n, "k": k, "rate": k / n if n else None, "ci": wilson(k, n)}
    return out


def crude_faers_tiers(rows):
    """Per-band unadjusted rate of serious 'Drug interaction' reports per 1000 co-reports."""
    out = {}
    for t in TIERS:
        sub = [r for r in rows if r["tier"] == t]
        rates = [PER_1000 * r["cases"] / r["n_both"] for r in sub]
        out[t] = {"n": len(sub),
                  "median_rate": statistics.median(rates) if rates else None,
                  "share_with_cases": sum(r["cases"] >= MIN_CASES for r in sub) / len(sub) if sub else None}
    return out


def independent_examples(examples):
    """Keep example pairs whose sample reports are not shared with another listed pair."""
    seen = collections.Counter(r["safetyreportid"] for e in examples for r in e["sample_reports"])
    return [e for e in examples if all(seen[r["safetyreportid"]] == 1 for r in e["sample_reports"])]


def load_heldout():
    out = {}
    for split, _ in SPLITS:
        z = np.load(os.path.join(ROOT, "runs_kaggle", split, "test_predictions.npz"))
        out[split] = heldout_tiers(z["y"], z["p"])
    return out


def load_faers_rows():
    with open(FAERS_CSV) as f:
        return [{"tier": r["tier"], "group": r["group"], "n_both": int(r["n_both"]),
                 "cases": int(r["serious_interaction_reports"])} for r in csv.DictReader(f)]


# --- figures --------------------------------------------------------------------

def bar_chart(path, groups, values, errors, ylabel, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    width = 0.26
    for i, t in enumerate(TIERS):
        xs = [g + (i - 1) * width for g in range(len(groups))]
        ys = [values[g][t] for g in range(len(groups))]
        err = [[e[t][0] for e in errors], [e[t][1] for e in errors]] if errors else None
        ax.bar(xs, ys, width * 0.92, color=TIER_COLOR[t], label=TIER_LABEL[t], yerr=err,
               error_kw={"lw": 0.8, "capsize": 2})
        for x, y in zip(xs, ys):
            ax.text(x, y, fmt(y), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(groups)), groups, fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def heldout_chart(path, heldout):
    values = [{t: 100 * heldout[s][t]["rate"] for t in TIERS} for s, _ in SPLITS]
    errors = [{t: (100 * (heldout[s][t]["rate"] - heldout[s][t]["ci"][0]),
                   100 * (heldout[s][t]["ci"][1] - heldout[s][t]["rate"])) for t in TIERS} for s, _ in SPLITS]
    bar_chart(path, ["Acak", "Cold-start", "Scaffold"], values, errors,
              "% pasangan yang benar\nberinteraksi (DrugBank)", lambda v: f"{v:.0f}%")


def faers_chart(path, crude_all, crude_unseen):
    values = [{t: c[t]["median_rate"] for t in TIERS} for c in (crude_all, crude_unseen)]
    bar_chart(path, ["Semua pasangan", "Pasangan dengan obat\nyang belum pernah dilihat model"], values, None,
              "Laporan interaksi serius\nper 1000 laporan bersama (median)", lambda v: f"{v:.1f}")


# --- document -------------------------------------------------------------------

def pct(v):
    return f"{100 * v:.1f}%"


def id_num(n):
    return f"{n:,}".replace(",", ".")


def build_story(heldout, faers, crude_all, crude_unseen, figures):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Paragraph, Spacer, Table, TableStyle

    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=6)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5)
    h1 = ParagraphStyle("h1", parent=base["Title"], fontSize=16, leading=20, alignment=0, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], fontSize=12, leading=15, spaceBefore=10, spaceAfter=5)

    def table(rows, widths):
        t = Table([[Paragraph(str(c), small) for c in r] for r in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EDF2")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C0CC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        return t

    def figure(path):
        return Image(path, width=16.5 * cm, height=16.5 * cm * 2.9 / 7.2)

    all_pairs, tiers = faers["all_pairs"], faers["all_pairs"]["tiers"]
    rr = all_pairs["risk_ratio_high_vs_safe"]
    hi = {s: heldout[s]["high"] for s, _ in SPLITS}
    lo_unseen = heldout["cold_start"]["safe"]

    story = [
        Paragraph("Validasi tingkat kemungkinan interaksi PharmaGNN", h1),
        Paragraph(f"Batas skor {MEDIUM_CUT} dan {HIGH_CUT}, diuji pada data uji terpisah dan pada laporan pasien "
                  f"nyata FAERS (data diambil {faers['retrieved']}).", body),

        Paragraph("1. Apa yang diklaim", h2),
        Paragraph("Skor model adalah probabilitas bahwa sepasang obat merupakan interaksi yang tercatat di DrugBank. "
                  "Skor itu tidak mengukur keparahan klinis. Karena itu label lama <i>berbahaya</i> dan "
                  "<i>hati-hati</i> diganti menjadi tiga tingkat kemungkinan interaksi:", body),
        table([["Skor", "Label baru", "Arti"],
               [f"> {HIGH_CUT}", "Kemungkinan interaksi tinggi", "Sebagian besar pasangan di tingkat ini memang berinteraksi."],
               [f"{MEDIUM_CUT} – {HIGH_CUT}", "Kemungkinan interaksi sedang", "Kira-kira separuh pasangan di tingkat ini berinteraksi."],
               [f"≤ {MEDIUM_CUT}", "Kemungkinan interaksi rendah", "Sebagian kecil pasangan berinteraksi. Bukan jaminan aman."]],
              [2.5 * cm, 5.5 * cm, 8.5 * cm]),

        Paragraph("2. Bukti 1: data uji yang tidak pernah dilihat model", h2),
        Paragraph("Untuk setiap pasangan pada data uji, skor model dibandingkan dengan label DrugBank yang "
                  "sebenarnya. Tabel menunjukkan berapa persen pasangan di tiap tingkat yang benar berinteraksi, "
                  "dengan selang kepercayaan 95% (Wilson).", body),
        figure(figures["heldout"]),
        table([["Skenario uji", *[TIER_LABEL[t] for t in TIERS]]] +
              [[label, *[f"{pct(heldout[s][t]['rate'])} dari {id_num(heldout[s][t]['n'])} pasangan<br/>"
                         f"(SK 95%: {pct(heldout[s][t]['ci'][0])} – {pct(heldout[s][t]['ci'][1])})" for t in TIERS]]
               for s, label in SPLITS],
              [5.1 * cm, 3.8 * cm, 3.8 * cm, 3.8 * cm]),
        Spacer(1, 6),
        Paragraph(f"Pada tingkat tinggi, {pct(hi['random']['rate'])} pasangan benar berinteraksi untuk obat yang "
                  f"sudah dikenal, {pct(hi['cold_start']['rate'])} untuk obat yang belum pernah dilihat, dan "
                  f"{pct(hi['scaffold']['rate'])} untuk kerangka kimia baru. Persentase naik dari tingkat rendah ke "
                  f"tinggi pada ketiga skenario, sehingga urutan ketiga tingkat itu terbukti.", body),
        Paragraph(f"Tingkat rendah tidak sama dengan aman. Untuk obat yang belum pernah dilihat model, "
                  f"{pct(lo_unseen['rate'])} pasangan di tingkat rendah tetap berinteraksi.", body),

        Paragraph("3. Bukti 2: laporan pasien nyata (FAERS)", h2),
        Paragraph(f"FAERS adalah basis data laporan efek samping milik FDA ({id_num(faers['n_reports_total'])} "
                  f"laporan). Untuk {id_num(all_pairs['n_pairs'])} pasangan obat, dihitung laporan yang memenuhi "
                  f"tiga syarat: pasien memakai kedua obat, pelapor mencatat reaksi <i>Drug interaction</i>, dan "
                  f"kasusnya serius (rawat inap, mengancam jiwa, cacat, atau meninggal). Ada "
                  f"{id_num(faers['n_outcome_reports_total'])} laporan seperti itu di seluruh FAERS.", body),
        figure(figures["faers"]),
        table([["Ukuran", *[TIER_LABEL[t] for t in TIERS]],
               ["Jumlah pasangan obat", *[id_num(crude_all[t]["n"]) for t in TIERS]],
               ["Laporan interaksi serius per 1000 laporan bersama (median per pasangan)",
                *[f"{crude_all[t]['median_rate']:.1f}" for t in TIERS]],
               [f"Pasangan dengan ≥ {MIN_CASES} laporan interaksi serius",
                *[pct(crude_all[t]["share_with_cases"]) for t in TIERS]],
               ["Sama, hanya pasangan dengan obat yang belum pernah dilihat model (median)",
                *[f"{crude_unseen[t]['median_rate']:.1f}" for t in TIERS]]],
              [6.6 * cm, 3.3 * cm, 3.3 * cm, 3.3 * cm]),
        Spacer(1, 6),
        Paragraph("Pasangan dengan skor lebih tinggi lebih sering dilaporkan pasien nyata mengalami interaksi "
                  "serius, kira-kira dua kali lipat antara tingkat rendah dan tinggi. Pola ini juga muncul pada "
                  "obat yang tidak pernah dilihat model saat pelatihan.", body),

        Paragraph("4. Contoh kasus pasien nyata pada tingkat tinggi", h2),
        Paragraph("Setiap nomor laporan dapat dicari di openFDA "
                  "(api.fda.gov/drug/event.json?search=safetyreportid:NOMOR). Contoh dipilih dari pasangan tingkat "
                  "tinggi dengan laporan terbanyak, jadi contoh ini ilustrasi dan bukan sampel acak. Pasangan yang "
                  "contoh laporannya juga muncul di pasangan lain dikeluarkan.", body),
        table([["Pasangan obat", "Skor", "Laporan interaksi serius / laporan bersama", "Contoh laporan (nomor: reaksi)"]] +
              [[e["pair"].title(), f"{e['model_score']:.3f}",
                f"{id_num(e['serious_interaction_reports'])} / {id_num(e['co_reports'])}",
                "<br/>".join(f"{r['safetyreportid']}: "
                             f"{', '.join(x for x in r['reactions'] if x.lower() != 'drug interaction') or '-'}"
                             for r in e["sample_reports"])]
               for e in independent_examples(faers["high_tier_examples"])],
              [3.6 * cm, 1.3 * cm, 3.1 * cm, 8.5 * cm]),

        Paragraph("5. Batasan", h2),
        Paragraph(f"<b>Uji terkoreksi tidak menunjukkan perbedaan.</b> Angka FAERS di bagian 3 adalah angka mentah. "
                  f"Jika kecenderungan tiap obat secara sendiri-sendiri untuk muncul di laporan interaksi "
                  f"dikurangkan, proporsi pasangan dengan sinyal menjadi {pct(tiers['safe']['signal_rate'])} "
                  f"(rendah), {pct(tiers['medium']['signal_rate'])} (sedang), dan {pct(tiers['high']['signal_rate'])} "
                  f"(tinggi); rasio risiko tinggi terhadap rendah {rr['rr']:.2f} (SK 95%: {rr['lo']:.2f} – "
                  f"{rr['hi']:.2f}). Label DrugBank sendiri juga tidak lolos uji ini (AUROC "
                  f"{all_pairs['auroc_drugbank_known']:.2f}), jadi uji terkoreksi ini tidak cukup peka untuk menilai "
                  f"model mana pun. Kenaikan angka mentah sebagian berasal dari obat yang memang sering terlibat "
                  f"interaksi, bukan dari pasangan spesifiknya.", body),
        Paragraph("<b>Skor bukan ukuran keparahan.</b> Tidak ada data dalam dokumen ini yang membuktikan bahwa "
                  "pasangan tingkat tinggi lebih berbahaya daripada pasangan tingkat sedang. Uji sebelumnya terhadap "
                  "kematian (FAERS), TWOSIDES, dan perubahan INR (MIMIC-IV) juga tidak menunjukkan hubungan itu.", body),
        Paragraph("<b>Data uji berimbang 50:50.</b> Persentase di bagian 2 dihitung pada data dengan separuh pasangan "
                  "positif. Pada pemakaian nyata, pasangan yang berinteraksi lebih jarang, sehingga persentase "
                  "di tiap tingkat akan lebih rendah.", body),
        Paragraph("<b>FAERS adalah laporan sukarela.</b> Laporan bisa terduplikasi, tidak membuktikan sebab-akibat, "
                  "dan obat terkenal lebih sering dilaporkan.", body),

        Paragraph("6. Cara mengulang", h2),
        Paragraph("<font face='Courier'>python data/validate_faers_ddi_reports.py</font> mengambil ulang data FAERS; "
                  "<font face='Courier'>python generate_threshold_validation_pdf.py</font> membuat dokumen ini dari "
                  "<font face='Courier'>runs_kaggle/*/test_predictions.npz</font> dan "
                  "<font face='Courier'>data/faers_ddi_reports_*</font>. Semua angka di atas dihitung langsung dari "
                  "berkas tersebut.", body),
    ]
    return story


def main():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate

    heldout = load_heldout()
    with open(FAERS_JSON) as f:
        faers = json.load(f)
    rows = load_faers_rows()
    crude_all = crude_faers_tiers(rows)
    crude_unseen = crude_faers_tiers([r for r in rows if r["group"] == "unseen_drug"])

    with tempfile.TemporaryDirectory() as tmp:
        figures = {"heldout": os.path.join(tmp, "heldout.png"), "faers": os.path.join(tmp, "faers.png")}
        heldout_chart(figures["heldout"], heldout)
        faers_chart(figures["faers"], crude_all, crude_unseen)
        doc = SimpleDocTemplate(OUT_PDF, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                                title="Validasi tingkat kemungkinan interaksi PharmaGNN")
        doc.build(build_story(heldout, faers, crude_all, crude_unseen, figures))
    print(OUT_PDF)


if __name__ == "__main__":
    main()
