"""Bootstrap 95% CIs for the 4 pre-specified external clinical gates.

Table 7 of the JMIR manuscript prints 1 AUROC per gate with no interval, so a
reader cannot tell a gate that fails decisively from 1 that fails inside noise.
Every gate stored its per-pair rows, including the FAERS "Drug interaction"
report gate, whose per-pair table (data/faers_ddi_reports_pairs.csv) was found
after an earlier version of this tool recorded it as aggregate-only.

Two resampling units run per gate slice, because pairs that share a drug are
not independent (1 TwoSides drug appears in 659 of the 7,662 unseen-drug pairs):

  pair bootstrap  -- resample evaluated pairs with replacement. Optimistic: it
                     treats pairs sharing an endpoint drug as independent.
  drug bootstrap  -- two-way dyadic resampling over endpoint drugs. Each
                     replicate draws drugs with replacement and weights a pair
                     by the product of its 2 endpoint draw counts, so a drug
                     enters or leaves a replicate with all of its pairs. This is
                     the interval a reader should quote against the 0.55
                     yardstick.

The MIMIC-IV warfarin gate already resamples partner drugs, so its 2 units
coincide and only the pair bootstrap is reported. Point estimates are recomputed
from the stored rows and checked against the numbers the validation runs
published; a mismatch aborts.

Usage: .venv/bin/python tools/external_gate_cis.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs_local" / "external_gate_cis.json"
RESAMPLES = 2000
RNG_SEED = 42
POINT_TOLERANCE = 5e-4


def _weighted_auroc_class():
    """Reuse the exact weighted Mann-Whitney AUROC, never a second copy of it."""
    path = ROOT / "scripts" / "audit_scaffold_cluster_bootstrap.py"
    spec = importlib.util.spec_from_file_location("audit_scaffold_cluster_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WeightedAuroc


WeightedAuroc = _weighted_auroc_class()


def auroc_drug_ci(labels, scores, names_a, names_b,
                  resamples: int = RESAMPLES, seed: int = RNG_SEED) -> dict:
    """Two-way dyadic bootstrap over endpoint drugs; degenerate draws dropped."""
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    keys = [str(v).strip().lower() for v in list(names_a) + list(names_b)]
    index_of = {k: i for i, k in enumerate(sorted(set(keys)))}
    half = len(y)
    side_a = np.array([index_of[k] for k in keys[:half]])
    side_b = np.array([index_of[k] for k in keys[half:]])
    n_clusters = len(index_of)
    scorer = WeightedAuroc(y, s)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
        value = scorer((counts[side_a] * counts[side_b]).astype(float))
        if np.isfinite(value):
            draws.append(value)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "resamples_used": len(draws),
        "n_drugs": n_clusters,
        "largest_drug_pair_count": int(np.bincount(np.concatenate([side_a, side_b]),
                                                   minlength=n_clusters).max()),
    }


def auroc_ci(labels, scores, resamples: int = RESAMPLES, seed: int = RNG_SEED) -> dict:
    """Percentile bootstrap over evaluated pairs; degenerate draws are dropped."""
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        idx = rng.integers(0, len(y), len(y))
        yi = y[idx]
        if yi.min() == yi.max():
            continue
        draws.append(roc_auc_score(yi, s[idx]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "auroc": round(point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "resamples_used": len(draws),
    }


def _slice(frame: pd.DataFrame, score_col: str, label_col: str, published: dict) -> dict:
    y = frame[label_col].astype(int).to_numpy()
    cols = ("a", "b") if "a" in frame.columns else ("drug_a", "drug_b")
    names_a, names_b = frame[cols[0]].to_numpy(), frame[cols[1]].to_numpy()
    known = frame["drugbank_known"].astype(float).to_numpy()
    out = {
        "n_pairs": int(len(frame)),
        "n_signal": int(y.sum()),
        "signal_rate": round(float(y.mean()), 4),
        "model": auroc_ci(y, frame[score_col].to_numpy()),
        "drugbank_known": auroc_ci(y, known),
        "model_drug_bootstrap": auroc_drug_ci(y, frame[score_col].to_numpy(), names_a, names_b),
        "drugbank_known_drug_bootstrap": auroc_drug_ci(y, known, names_a, names_b),
    }
    for key, recomputed in (("n_pairs", out["n_pairs"]), ("n_signal", out["n_signal"])):
        if published.get(key) != recomputed:
            raise SystemExit(f"{key} {recomputed} disagrees with the published {published.get(key)}")
    for key, recomputed in (("auroc_model", out["model"]["auroc"]),
                            ("auroc_drugbank_known", out["drugbank_known"]["auroc"])):
        if abs(published[key] - recomputed) > POINT_TOLERANCE:
            raise SystemExit(f"{key} {recomputed} disagrees with the published {published[key]}")
    return out


def twosides() -> dict:
    published = json.loads((ROOT / "data" / "twosides_validation.json").read_text(encoding="utf-8"))
    pairs = pd.read_csv(ROOT / "data" / "twosides_validation_pairs.csv")
    return {
        "all_pairs": _slice(pairs, "score", "signal", published["yardstick_all_pairs"]),
        "unseen_drug": _slice(pairs[pairs.group == "unseen_drug"], "score", "signal",
                              published["primary_unseen_drug"]),
    }


def faers_death() -> dict:
    published = json.loads((ROOT / "data" / "faers_validation.json").read_text(encoding="utf-8"))
    pairs = pd.read_csv(ROOT / "data" / "faers_validation_pairs.csv")
    pairs = pairs[pairs.ln_or_interaction.notna()]  # evaluate() skipped unestimable strata
    return {
        "all_pairs": _slice(pairs, "model_score", "signal", published["yardstick_all_pairs"]),
        "unseen_drug": _slice(pairs[pairs.group == "unseen_drug"], "model_score", "signal",
                              published["primary_unseen_drug"]),
    }


def mimic_inr() -> dict:
    """The gate scores excess ln(INR) against DrugBank-known status, not pairs."""
    published = json.loads((ROOT / "data" / "mimic_inr_validation.json").read_text(encoding="utf-8"))
    partners = published["partners"]
    known = np.array([bool(p["drugbank_known"]) for p in partners])
    excess = np.array([float(p["excess_ln_inr"]) for p in partners])
    yardstick = auroc_ci(known, excess)
    if abs(published["yardstick"]["auroc_known_vs_excess"] - yardstick["auroc"]) > POINT_TOLERANCE:
        raise SystemExit("MIMIC-IV yardstick AUROC disagrees with the published value")
    return {
        "partners": {
            "n_partners": len(partners),
            "n_known": int(known.sum()),
            "n_unknown": int((~known).sum()),
            "drugbank_known_vs_excess": yardstick,
            "model_vs_excess_rank": {
                "note": published["model_all"],
                "spearman_not_recomputed": True,
            },
        }
    }


def faers_interaction_reports() -> dict:
    """Per-pair rows from data/faers_ddi_reports_pairs.csv, plus the tier rates."""
    published = json.loads((ROOT / "data" / "faers_ddi_reports_validation.json").read_text(encoding="utf-8"))
    pairs = pd.read_csv(ROOT / "data" / "faers_ddi_reports_pairs.csv")
    out = {"per_pair_scores_archived": True,
           "per_pair_source": "data/faers_ddi_reports_pairs.csv"}
    for slice_name, frame in (("all_pairs", pairs),
                              ("unseen_drug", pairs[pairs.group == "unseen_drug"])):
        block = published[slice_name]
        computed = _slice(frame, "model_score", "signal", block)
        computed["tier_signal_rate_ci95"] = {tier: block["tiers"][tier]["signal_rate_ci95"]
                                             for tier in ("safe", "medium", "high")}
        out[slice_name] = computed
    return out


def main() -> None:
    payload = {
        "resampling_unit": "evaluated pair (partner drug for the MIMIC-IV warfarin gate)",
        "second_resampling_unit": "endpoint drug, two-way dyadic (model_drug_bootstrap keys)",
        "resamples": RESAMPLES,
        "seed": RNG_SEED,
        "gates": {
            "twosides": twosides(),
            "faers_fatal_interaction_or": faers_death(),
            "faers_interaction_reports": faers_interaction_reports(),
            "mimic_inr": mimic_inr(),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(payload["gates"], indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
