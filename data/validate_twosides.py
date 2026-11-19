"""External check of Stage 1 predictions against TWOSIDES (Tatonetti et al. 2012).

TWOSIDES gives, per drug pair x adverse event, a PRR from FAERS reports with
both drugs (A, B) vs propensity-matched control reports (C, D). Matching on
the patients' other drugs/indications removes much of the "sicker patients"
confounding that made the crude FAERS-death check (validate_faers.py) fail its
yardstick. Public data: all outputs may be committed.

Pre-specified before the first run:
  * Drugs        : DrugBank names (data/drugs_tdc.json) equal, case-insensitive,
                   to a TWOSIDES RxNorm concept name.
  * Evaluable    : pairs with >= MIN_PAIR_REPORTS reports (A + B).
  * Strong signal: one (pair, event) row with A >= MIN_EVENT_CASES, PRR >= 2 and
                   ln PRR - Z_STRICT * PRR_error > 0 (PRR_error = SE of ln PRR,
                   checked against the A/B/C/D cells; Z_STRICT ~ p < 0.001).
  * Label        : pair is positive if it has >= 1 strong signal.
  * Model        : runs_kaggle/cold_start/best_model.pt (both orders averaged).
  * Primary      : AUROC(model -> label) on pairs with >= 1 cold-start TEST drug.
  * Yardstick    : AUROC(DrugBank-known -> label) on all evaluable pairs must be
                   >= YARDSTICK_MIN, else the result is reported as uninformative.
  * Baseline     : log(A + B) (report volume only).

Usage: python data/validate_twosides.py   (streams ~740 MB once, keeps a small
per-pair summary in data/twosides_pairs.csv, reused on reruns)
"""
import gzip
import json
import math
import os
import re
import sys
import time
import urllib.request

import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA_DIR)
from validate_faers import label_pairs, score_pairs  # noqa: E402

URL = "https://tatonettilab-resources.s3.amazonaws.com/nsides/TWOSIDES.csv.gz"
PAIRS_CSV = os.path.join(DATA_DIR, "twosides_pairs.csv")
OUT_JSON = os.path.join(DATA_DIR, "twosides_validation.json")
OUT_ROWS = os.path.join(DATA_DIR, "twosides_validation_pairs.csv")
CHUNK = 1_000_000
MIN_PAIR_REPORTS = 50
MIN_EVENT_CASES = 5
MIN_PRR = 2.0
Z_STRICT = 3.29
YARDSTICK_MIN = 0.55
NUM_COLS = ["A", "B", "PRR", "PRR_error"]
COLS = ["drug_1_concept_name", "drug_2_concept_name"] + NUM_COLS


def drug_names():
    """lower-case DrugBank name -> DrugBank id."""
    with open(os.path.join(DATA_DIR, "drugs_tdc.json")) as f:
        keys = json.load(f)
    out = {}
    for k in keys:
        m = re.match(r"^(.*)\s+\((DB\d+)\)$", k)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def strong(frame):
    """Boolean mask of strong (pair, event) signals."""
    lo = frame["PRR"].clip(lower=1e-12).map(math.log) - Z_STRICT * frame["PRR_error"]
    return (frame["A"] >= MIN_EVENT_CASES) & (frame["PRR"] >= MIN_PRR) & (lo > 0)


def reduce_chunk(chunk, names):
    """Per-pair aggregate of one chunk, keeping pairs whose drugs we know."""
    a = chunk["drug_1_concept_name"].str.lower()
    b = chunk["drug_2_concept_name"].str.lower()
    keep = a.isin(names) & b.isin(names) & a.ne(b)
    c = chunk[keep].assign(d1=a[keep], d2=b[keep])
    num = c[NUM_COLS].apply(pd.to_numeric, errors="coerce")
    valid = num.notna().all(axis=1)
    reduce_chunk.malformed += int((~valid).sum())
    c = c[valid].assign(**{k: num.loc[valid, k] for k in NUM_COLS})
    lo, hi = c[["d1", "d2"]].min(axis=1), c[["d1", "d2"]].max(axis=1)
    c = c.assign(d1=lo, d2=hi, strong=strong(c), reports=c["A"] + c["B"])
    return c.groupby(["d1", "d2"]).agg(reports=("reports", "max"), n_events=("strong", "size"),
                                       n_strong=("strong", "sum"))


reduce_chunk.malformed = 0


def build_pair_table(names):
    if os.path.exists(PAIRS_CSV):
        return pd.read_csv(PAIRS_CSV)
    parts, rows = [], 0
    with urllib.request.urlopen(URL, timeout=300) as r, gzip.open(r, "rt") as f:
        for chunk in pd.read_csv(f, usecols=COLS, chunksize=CHUNK, dtype=str):
            rows += len(chunk)
            parts.append(reduce_chunk(chunk, names))
    pairs = pd.concat(parts).groupby(level=[0, 1]).agg(
        reports=("reports", "max"), n_events=("n_events", "sum"), n_strong=("n_strong", "sum")).reset_index()
    pairs.attrs["rows_streamed"] = rows
    pairs.to_csv(PAIRS_CSV, index=False)
    print(f"streamed {rows} TWOSIDES rows -> {len(pairs)} known-drug pairs "
          f"({reduce_chunk.malformed} malformed known-drug rows skipped)")
    return pairs


def evaluate(rows):
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.array([r["signal"] for r in rows])
    out = {"n_pairs": len(rows), "n_signal": int(y.sum())}
    if len(rows) < 10 or y.all() or not y.any():
        return {**out, "note": "too few pairs or one class only"}
    score = np.array([r["score"] for r in rows])

    def auc(x):
        return round(float(roc_auc_score(y, x)), 4)

    edges = np.quantile(score, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(score, edges)
    return {**out,
            "auroc_model": auc(score),
            "auprc_model": round(float(average_precision_score(y, score)), 4),
            "auroc_drugbank_known": auc([r["drugbank_known"] for r in rows]),
            "auroc_volume": auc([math.log(r["n_ab"]) for r in rows]),
            "spearman_model_vs_n_strong": round(float(spearmanr(score, [r["n_strong"] for r in rows])[0]), 4),
            "signal_rate_by_score_quintile": [round(float(y[bins == q].mean()), 3) for q in range(5)]}


def main():
    names = drug_names()
    pairs = build_pair_table(names)
    pairs = pairs[pairs["reports"] >= MIN_PAIR_REPORTS]
    # validate_faers helpers key drugs by an upper-case term
    term_to_id = {n.upper(): i for n, i in names.items()}
    rows = [{"a": r.d1.upper(), "b": r.d2.upper(), "n_ab": int(r.reports), "n_strong": int(r.n_strong),
             "n_events": int(r.n_events), "signal": r.n_strong > 0}
            for r in pairs.itertuples(index=False)]
    print(f"evaluable pairs (>= {MIN_PAIR_REPORTS} reports): {len(rows)}")
    rows = label_pairs(score_pairs(rows, term_to_id), term_to_id)

    groups = ["unseen_drug", "seen_drugs_new_pair", "seen_pair", "val_drug"]
    result = {
        "retrieved": time.strftime("%Y-%m-%d"),
        "source": URL,
        "rules": {"min_pair_reports": MIN_PAIR_REPORTS, "min_event_cases": MIN_EVENT_CASES,
                  "min_prr": MIN_PRR, "z": Z_STRICT, "yardstick_min_auroc": YARDSTICK_MIN},
        "yardstick_all_pairs": evaluate(rows),
        "primary_unseen_drug": evaluate([r for r in rows if r["group"] == "unseen_drug"]),
        "by_group": {g: evaluate([r for r in rows if r["group"] == g]) for g in groups},
    }
    yard = result["yardstick_all_pairs"].get("auroc_drugbank_known")
    result["yardstick_informative"] = yard is not None and yard >= YARDSTICK_MIN
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=1)
    pd.DataFrame([{k: r[k] for k in ("a", "b", "group", "drugbank_known", "score", "n_ab", "n_strong", "signal")}
                  for r in rows]).to_csv(OUT_ROWS, index=False, float_format="%.4f")
    print(json.dumps({k: result[k] for k in ("yardstick_informative", "yardstick_all_pairs", "primary_unseen_drug")},
                     indent=1))


if __name__ == "__main__":
    main()
