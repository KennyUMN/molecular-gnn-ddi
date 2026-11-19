"""How much of the demo is the model, and how far the model is from the rules.

`api/app.py:80` holds `KNOWN_RULES`, 16 author-curated pairs with hand-written
probabilities. `find_clinical_rule` (api/app.py:187) is consulted BEFORE the
model, so for those pairs the number a user sees was typed by a human, not
predicted. The table is honest about this — `CURATED_SOURCE` reads
"author-curated (no per-rule citation; not a model output)" and travels in the
response — but two things were never measured.

First, coverage: `data/drugs_database.json` holds 20 drugs, so the demo spans
190 unordered pairs. What share of them does the model actually answer?

Second, and the reason this matters: for the 16 pairs a rule covers, how far is
the model from the curated number? The curated pairs are the demo's showpieces
(Warfarin+Aspirin, Sildenafil+Nitroglycerin). If the model disagrees sharply
with them, then the most convincing cases a reviewer will click are exactly the
ones the model is never asked about, and the demo's persuasiveness does not
transfer to the model's accuracy.

Writes runs_kaggle/curated_rule_coverage.json.
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import (  # noqa: E402
    DRUG_DB,
    KNOWN_RULES,
    find_clinical_rule,
    prediction_regime,
    stage1_predict,
)
from src.utils import likelihood_band  # noqa: E402

# Beyond this the curated number and the model's are not the same answer: at
# 0.3 apart one side can be inside the Safe band while the other is High.
DISAGREEMENT = 0.3
OUTPUT = ROOT / "runs_kaggle" / "curated_rule_coverage.json"


def _model_probability(name1, name2):
    smiles1, smiles2 = DRUG_DB.get(name1), DRUG_DB.get(name2)
    if not smiles1 or not smiles2:
        return None, None, "no_structure"
    regime = prediction_regime(smiles1, smiles2)
    # stage1_predict wants the whole regime dict, not its label: it reads
    # `unseen_drugs` from it to decide whether to serve the cold-start bag.
    # Returns (probability, attribution, backend); a None probability means
    # every path including the curated fallback declined.
    prob, _attribution, backend = stage1_predict(
        name1, name2, smiles1, smiles2, regime=regime)
    if prob is None:
        return None, regime.get("regime"), backend
    return float(prob), regime.get("regime"), backend


def main():
    names = sorted(DRUG_DB)
    pairs = list(itertools.combinations(names, 2))
    covered, rows = [], []
    for name1, name2 in pairs:
        rule = find_clinical_rule(name1, name2, DRUG_DB.get(name1),
                                  DRUG_DB.get(name2))
        if rule is None:
            continue
        covered.append((name1, name2))
        model_prob, regime, backend = _model_probability(name1, name2)
        if model_prob is None or not backend.startswith("gnn"):
            # A non-GNN backend means stage1_predict fell through to the
            # curated rule itself, so comparing it against that rule would
            # compare the table with a copy of itself.
            rows.append({"pair": [name1, name2], "error": "no model answer",
                         "backend": backend})
            continue
        gap = model_prob - rule["prob"]
        rows.append({
            "pair": [name1, name2],
            "curated_prob": float(rule["prob"]),
            "curated_severity": rule["severity"],
            "model_prob": model_prob,
            "model_band": likelihood_band(model_prob)[0],
            "regime": regime,
            "backend": backend,
            "gap_model_minus_curated": float(gap),
            "same_band": (
                likelihood_band(model_prob)[0]
                == likelihood_band(rule["prob"])[0]
            ),
        })

    scored = [r for r in rows if "model_prob" in r]
    disagreements = [r for r in scored if abs(r["gap_model_minus_curated"])
                     > DISAGREEMENT]
    report = {
        "why": (
            "the curated pairs are the demo's showpieces; nobody had measured "
            "how far the model is from the numbers they display"
        ),
        "demo_drugs": len(names),
        "demo_pairs": len(pairs),
        "rules_in_table": len(KNOWN_RULES),
        "pairs_answered_by_a_rule": len(covered),
        "pairs_answered_by_the_model": len(pairs) - len(covered),
        "share_answered_by_the_model": (len(pairs) - len(covered)) / len(pairs),
        "disagreement_threshold": DISAGREEMENT,
        "n_scored": len(scored),
        "n_disagreements": len(disagreements),
        "n_band_mismatches": sum(1 for r in scored if not r["same_band"]),
        "mean_absolute_gap": (
            sum(abs(r["gap_model_minus_curated"]) for r in scored) / len(scored)
            if scored else None
        ),
        "model_lower_than_curated": sum(
            1 for r in scored if r["gap_model_minus_curated"] < 0
        ),
        "rows": sorted(rows, key=lambda r: -abs(
            r.get("gap_model_minus_curated", 0.0))),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                     indent=2))
    for row in report["rows"]:
        print(row)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
