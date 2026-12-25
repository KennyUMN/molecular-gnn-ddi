"""Build the PharmaGNN 1-on-1 UAS slide deck into a single offline index.html.

CSS, engine JS, interactive architecture walkthrough JS, the canonical number
map and the baked model demo are all inlined, so the file works offline via
file:// with no network.

Run: python3 presentation/uas/build_deck.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numbers_map  # noqa: E402
import slides as slides_mod  # noqa: E402

ASSETS = os.path.join(HERE, "assets")
DEMO = os.path.join(HERE, "demo_data.json")
OUT = os.path.join(HERE, "index.html")

META = {
    "title": "PharmaGNN — Cara Kerja Arsitektur (Input → Output)",
    "short": "PharmaGNN · IF542",
    "sub": "Walkthrough 1-on-1 · Amanda · Aisha · Kenny · Vaurolla — Dr. David Agustriawan",
}


def read(name):
    with open(os.path.join(ASSETS, name)) as handle:
        return handle.read()


def render(meta, numbers, demo, deck, scripts, styles=("deck.css",)):
    """Inline styles, the payload and the scripts into one offline HTML page."""
    payload = {
        "meta": meta,
        "demo": demo,
        "numbers": numbers,
        "slides": [
            {
                "id": s["id"], "ch": s["ch"], "tag": s["tag"], "t": s.get("t", 0),
                "html": s["html"], "src": s.get("src", ""), "say": s.get("say", ""),
                "ask": s.get("ask", []), "steps": s.get("steps", 0),
            }
            for s in deck
        ],
    }
    css = "\n".join(read(name) for name in styles)
    js = "\n".join(f"<script>\n{read(name)}\n</script>" for name in scripts)
    return f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{meta['title']}</title>
<style>
{css}
</style>
</head>
<body>
<script>window.__D = {json.dumps(payload, ensure_ascii=False)};</script>
{js}
</body>
</html>
"""


def write(out, html, deck):
    with open(out, "w") as handle:
        handle.write(html)
    total = sum(s.get("t", 0) for s in deck)
    kb = os.path.getsize(out) / 1024
    print(f"wrote {out} — {len(deck)} slide, rencana {total // 60}m{total % 60:02d}s, {kb:.0f} KiB")


def build_hybrid_scenarios(demo):
    """Evaluate real Warfarin + Aspirin scenarios on the trained HybridMultimodalDDI."""
    root = os.path.dirname(os.path.dirname(HERE))
    if root not in sys.path:
        sys.path.insert(0, root)
    from api.app import DRUG_DB, build_prediction

    w, a = DRUG_DB["Warfarin"], DRUG_DB["Aspirin"]
    specs = [
        ("unimodal", "Obat Saja (Unimodal)", "Tanpa data pasien — cabang TDC DrugBank", None),
        (
            "young",
            "Pasien Muda Sehat",
            "Usia 28 · eGFR 115 · INR 1,0 · K 4,0",
            {"age": 28, "is_female": False, "egfr": 115.0, "inr": 1.0, "potassium": 4.0},
        ),
        (
            "partial",
            "Profil Parsial (Tanpa Lab RS)",
            "Usia 68 · eGFR 48 · 8 fitur lain di-masking",
            {"age": 68, "egfr": 48.0},
        ),
        (
            "highrisk",
            "Lansia Risiko Tinggi",
            "Usia 82 · eGFR 24 · INR 3,8 · K 5,6 · gangguan hati",
            {
                "age": 82, "is_female": True, "egfr": 24.0, "inr": 3.8,
                "potassium": 5.6, "alt": 180.0, "ast": 210.0, "bilirubin": 3.4,
                "hepatic_impairment": True,
            },
        ),
    ]
    out = []
    for key, label, desc, profile in specs:
        res = build_prediction(w, a, patient_profile=profile, drug1="Warfarin", drug2="Aspirin")
        out.append({
            "key": key,
            "label": label,
            "desc": desc,
            "mode": res["prediction_mode"],
            "source": res["outcome_source"],
            "prob": round(float(res["personalized_risk_score"]), 4),
            "raw_gnn_prob": round(float(demo["prob"]), 4),
            "risk_level": res["risk_level"],
            "observed": res["patient_factors_used"].get("observed_features", []),
            "thresholds": res["multimodal"].get("risk_thresholds"),
            "predicted_type": res.get("predicted_interaction_type"),
            "type_prediction": res.get("interaction_type_prediction"),
        })
    return out


def main():
    numbers = numbers_map.build()
    with open(DEMO) as handle:
        demo = json.load(handle)
    demo["hybrid_scenarios"] = build_hybrid_scenarios(demo)
    deck = slides_mod.build(numbers, demo)
    html = render(
        META, numbers, demo, deck,
        scripts=("figures.js", "walkthrough.js", "trace.js", "deck.js"),
        styles=("deck.css", "walkthrough.css"),
    )
    write(OUT, html, deck)


if __name__ == "__main__":
    main()
