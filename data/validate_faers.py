"""External real-world check of Stage 1 predictions against FAERS (openFDA).

Question: do drug pairs the model scores as interacting show an interaction
signal in human adverse-event reports? FAERS is public, so every output here
(per-pair counts, scores) may be committed.

Pre-specified before the first live run:
  * Drugs        : DrugBank names in data/drugs_tdc.json whose upper-cased name
                   equals an openFDA `generic_name.exact` term in the top-999
                   list (salt variants such as "WARFARIN SODIUM" are not merged).
  * Outcome      : death (seriousnessdeath:1).
  * Interaction  : ln OR_both - ln OR_A_only - ln OR_B_only, each vs reports with
                   neither drug; Woolf SE over the 8 cells. This keeps a
                   high-death drug A from looking like an interaction with a
                   low-death drug B.
  * Evaluable    : N(A&B) >= MIN_BOTH_REPORTS, no censored count (a partner
                   missing from a full 999-term list is unknown, not 0), every
                   cell > 0.
  * Signal       : 95% CI lower bound > 0 and deaths with both >= MIN_BOTH_DEATHS.
  * Model        : runs_kaggle/cold_start/best_model.pt, score averaged over
                   both drug orders.
  * Primary      : AUROC(model score -> signal) on pairs with >= 1 cold-start
                   TEST drug (never seen in training). Seen pairs: secondary.
  * Yardstick    : AUROC(DrugBank-known -> signal) on all evaluable pairs. Below
                   YARDSTICK_MIN the FAERS signal does not track known DDIs and
                   the validation is reported as uninformative.
  * Baselines    : log N(A&B) and log(N_A * N_B) (report-volume only), so a
                   model that only learned drug popularity is visible.

Usage: python data/validate_faers.py   (needs torch/rdkit; ~760 cached queries)
"""
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DATA_DIR)
sys.path.insert(0, ROOT)
sys.path.insert(0, DATA_DIR)

OPENFDA = "https://api.fda.gov/drug/event.json"
UA = {"User-Agent": "molecular-gnn-ddi-build/1.0 (dataset build; contact: local)"}
FIELD = "patient.drug.openfda.generic_name.exact"
DEATH = "seriousnessdeath:1"
LIMIT = 999  # openFDA without an API key rejects limit=1000
CACHE_DIR = os.path.join(DATA_DIR, "faers_cache")
SLEEP_S = 0.3
RETRIES = 4
BACKOFF_S = 10
MIN_BOTH_REPORTS = 100
MIN_BOTH_DEATHS = 3
Z95 = 1.959964
YARDSTICK_MIN = 0.55
CHECKPOINT = os.path.join(ROOT, "runs_kaggle", "cold_start", "best_model.pt")
OUT_JSON = os.path.join(DATA_DIR, "faers_validation.json")
OUT_CSV = os.path.join(DATA_DIR, "faers_validation_pairs.csv")


# --- openFDA ------------------------------------------------------------------
def fetch(params):
    """GET with an on-disk cache so reruns resume. Returns parsed JSON."""
    url = OPENFDA + "?" + urllib.parse.urlencode(params, safe=':"+')
    path = os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest() + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:  # openFDA: no matching records
                data = {"results": [], "meta": {"results": {"total": 0}}}
                break
            if e.code == 429:
                sys.exit("openFDA rate limit (429). Rerun later; cached queries are reused.")
            if e.code < 500 or attempt == RETRIES - 1:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == RETRIES - 1:
                raise
        time.sleep(BACKOFF_S * (attempt + 1))
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    time.sleep(SLEEP_S)
    return data


def co_counts(term, deaths):
    search = f'{FIELD}:"{term}"' + (f"+AND+{DEATH}" if deaths else "")
    res = fetch({"search": search, "count": FIELD, "limit": LIMIT})["results"]
    return {r["term"]: r["count"] for r in res}, len(res) >= LIMIT


def total(deaths):
    params = {"search": DEATH, "limit": 1} if deaths else {"limit": 1}
    return fetch(params)["meta"]["results"]["total"]


def faers_drugs():
    """openFDA term -> DrugBank id, for exact-name matches in the top-999 list."""
    with open(os.path.join(DATA_DIR, "drugs_tdc.json")) as f:
        keys = json.load(f)
    by_name = {}
    for k in keys:
        m = re.match(r"^(.*)\s+\((DB\d+)\)$", k)
        if m:
            by_name[m.group(1).upper()] = m.group(2)
    top = fetch({"count": FIELD, "limit": LIMIT})["results"]
    return {r["term"]: by_name[r["term"]] for r in top if r["term"] in by_name}


# --- statistics (pure) ----------------------------------------------------------
def lookup(counts, full, term):
    """Count of `term` in a co-count list; None if censored (absent from a full list)."""
    if term in counts:
        return counts[term]
    return None if full else 0


def strata(n_ab, d_ab, n_a, d_a, n_b, d_b, n_all, d_all):
    """8 cells (deaths, survivors) for both / A-only / B-only / neither."""
    groups = [(d_ab, n_ab), (d_a - d_ab, n_a - n_ab), (d_b - d_ab, n_b - n_ab),
              (d_all - d_a - d_b + d_ab, n_all - n_a - n_b + n_ab)]
    return [c for d, n in groups for c in (d, n - d)]


def interaction(cells):
    """ln OR_both - ln OR_A - ln OR_B vs neither; None if any cell <= 0."""
    if min(cells) <= 0:
        return None
    lo = [math.log(cells[i] / cells[i + 1]) for i in range(0, 8, 2)]
    est = lo[0] - lo[1] - lo[2] + lo[3]
    se = math.sqrt(sum(1 / c for c in cells))
    return {"est": est, "lo": est - Z95 * se, "hi": est + Z95 * se}


def is_signal(est, d_ab):
    return est is not None and est["lo"] > 0 and d_ab >= MIN_BOTH_DEATHS


# --- pairs ----------------------------------------------------------------------
def build_pairs(terms):
    n_all, d_all = total(False), total(True)
    lists = {t: (co_counts(t, False), co_counts(t, True)) for t in terms}
    rows, censored = [], 0
    for a in terms:
        (all_a, full_a), (dead_a, dfull_a) = lists[a]
        for b in terms:
            if b <= a or all_a.get(b, 0) < MIN_BOTH_REPORTS:
                continue
            (all_b, _), (dead_b, _) = lists[b]
            n_ab, d_ab = all_a[b], lookup(dead_a, dfull_a, b)
            n_a, n_b = all_a.get(a), all_b.get(b)
            d_a, d_b = dead_a.get(a, 0), dead_b.get(b, 0)
            if None in (d_ab, n_a, n_b):
                censored += 1
                continue
            est = interaction(strata(n_ab, d_ab, n_a, d_a, n_b, d_b, n_all, d_all))
            rows.append({"a": a, "b": b, "n_ab": n_ab, "d_ab": d_ab, "n_a": n_a, "n_b": n_b,
                         "est": est, "signal": is_signal(est, d_ab)})
    return rows, censored, n_all, d_all


def score_pairs(rows, term_to_id):
    import torch

    from src.dataset import collate_ddi_batch, smiles_to_graph
    from src.export_onnx import load_trained_model

    with open(os.path.join(DATA_DIR, "drugs_tdc.json")) as f:
        smiles = {re.search(r"\((DB\d+)\)$", k).group(1): s for k, s in json.load(f).items() if re.search(r"\((DB\d+)\)$", k)}
    graphs = {}
    for t, dbid in term_to_id.items():
        try:
            graphs[t] = smiles_to_graph(smiles[dbid])
        except ValueError:  # unparsable SMILES: the training pipeline drops these too
            continue
    model = load_trained_model(CHECKPOINT)

    def probs(pairs):
        batch = collate_ddi_batch([{"d1_name": a, "d2_name": b, "d1_graph": graphs[a], "d2_graph": graphs[b],
                                    "label": torch.tensor(0.0)} for a, b in pairs])
        with torch.no_grad():
            return model(batch["d1"], batch["d2"])["prob"].tolist()

    scored = [r for r in rows if r["a"] in graphs and r["b"] in graphs]
    for i in range(0, len(scored), 256):
        chunk = scored[i:i + 256]
        fwd = probs([(r["a"], r["b"]) for r in chunk])
        rev = probs([(r["b"], r["a"]) for r in chunk])
        for r, p, q in zip(chunk, fwd, rev):
            r["score"] = (p + q) / 2
    return scored


def label_pairs(rows, term_to_id):
    import pandas as pd

    from src.dataset import split_dataset

    df = pd.read_csv(os.path.join(DATA_DIR, "tdc_drugbank_ddi.csv"), usecols=["drug1_name", "drug2_name", "interaction"])
    known = {frozenset(p) for p in df.loc[df.interaction == 1, ["drug1_name", "drug2_name"]].itertuples(index=False)}
    full = pd.read_csv(os.path.join(DATA_DIR, "tdc_drugbank_ddi.csv"))
    train, _, test = split_dataset(full, "cold_start", require_holdout=True)
    train_pairs = {frozenset(p) for p in train[["drug1_name", "drug2_name"]].itertuples(index=False)}
    train_drugs = set(train.drug1_name) | set(train.drug2_name)
    test_drugs = set(test.drug1_name) | set(test.drug2_name)
    for r in rows:
        ia, ib = term_to_id[r["a"]], term_to_id[r["b"]]
        pair = frozenset((ia, ib))
        r["drugbank_known"] = pair in known
        if ia in test_drugs or ib in test_drugs:
            r["group"] = "unseen_drug"
        elif pair in train_pairs:
            r["group"] = "seen_pair"
        elif ia in train_drugs and ib in train_drugs:
            r["group"] = "seen_drugs_new_pair"
        else:
            r["group"] = "val_drug"
    return rows


# --- evaluation -----------------------------------------------------------------
def evaluate(rows):
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score

    ev = [r for r in rows if r["est"] is not None]
    y = np.array([r["signal"] for r in ev])
    out = {"n_pairs": len(ev), "n_signal": int(y.sum())}
    if len(ev) < 10 or y.all() or not y.any():
        return {**out, "note": "too few pairs or one class only"}

    def auc(x):
        return round(float(roc_auc_score(y, x)), 4)

    score = np.array([r["score"] for r in ev])
    out.update(
        auroc_model=auc(score),
        auprc_model=round(float(average_precision_score(y, score)), 4),
        auroc_drugbank_known=auc([r["drugbank_known"] for r in ev]),
        auroc_volume_pair=auc([math.log(r["n_ab"]) for r in ev]),
        auroc_volume_drugs=auc([math.log(r["n_a"] * r["n_b"]) for r in ev]),
        spearman_model_vs_est=round(float(spearmanr(score, [r["est"]["est"] for r in ev])[0]), 4),
    )
    edges = np.quantile(score, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(score, edges)
    out["signal_rate_by_score_quintile"] = [round(float(y[bins == q].mean()), 3) for q in range(5)]
    return out


def positive_controls(rows):
    """Descriptive only: known interacting pairs (calibrate_deltas.PAIRS)."""
    from calibrate_deltas import PAIRS

    index = {frozenset((r["a"], r["b"])): r for r in rows}
    out = {}
    for a, b in PAIRS:
        r = index.get(frozenset((a.upper(), b.upper())))
        if r is None:
            out[f"{a}+{b}"] = "not evaluable (unmatched name or < min co-reports)"
            continue
        e = r["est"]
        out[f"{a}+{b}"] = {"model_score": round(r["score"], 4), "n_both": r["n_ab"], "signal": r["signal"],
                           "ln_or_interaction": round(e["est"], 4) if e else None,
                           "ci95": [round(e["lo"], 4), round(e["hi"], 4)] if e else None}
    return out


def main():
    term_to_id = faers_drugs()
    print(f"FAERS-matched drugs: {len(term_to_id)}")
    rows, censored, n_all, d_all = build_pairs(sorted(term_to_id))
    print(f"pairs with >= {MIN_BOTH_REPORTS} co-reports: {len(rows)} (+{censored} censored, excluded)")
    rows = label_pairs(score_pairs(rows, term_to_id), term_to_id)

    groups = ["unseen_drug", "seen_drugs_new_pair", "seen_pair", "val_drug"]
    result = {
        "retrieved": time.strftime("%Y-%m-%d"),
        "source": "openFDA drug/event (FAERS)",
        "n_reports_total": n_all, "n_deaths_total": d_all,
        "n_faers_drugs": len(term_to_id), "n_censored_pairs_excluded": censored,
        "rules": {"min_both_reports": MIN_BOTH_REPORTS, "min_both_deaths": MIN_BOTH_DEATHS,
                  "signal": "interaction ln OR 95% CI lower bound > 0", "yardstick_min_auroc": YARDSTICK_MIN},
        "yardstick_all_pairs": evaluate(rows),
        "primary_unseen_drug": evaluate([r for r in rows if r["group"] == "unseen_drug"]),
        "by_group": {g: evaluate([r for r in rows if r["group"] == g]) for g in groups},
    }
    result["positive_controls"] = positive_controls(rows)
    yard = result["yardstick_all_pairs"].get("auroc_drugbank_known")
    result["yardstick_informative"] = yard is not None and yard >= YARDSTICK_MIN
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=1)
    with open(OUT_CSV, "w") as f:
        f.write("drug_a,drug_b,group,drugbank_known,model_score,n_both,deaths_both,ln_or_interaction,ci_lo,ci_hi,signal\n")
        for r in rows:
            e = r["est"] or {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}
            f.write(f'{r["a"]},{r["b"]},{r["group"]},{int(r["drugbank_known"])},{r["score"]:.4f},{r["n_ab"]},'
                    f'{r["d_ab"]},{e["est"]:.4f},{e["lo"]:.4f},{e["hi"]:.4f},{int(r["signal"])}\n')
    print(json.dumps({k: result[k] for k in ("yardstick_informative", "yardstick_all_pairs", "primary_unseen_drug")}, indent=1))


if __name__ == "__main__":
    main()
