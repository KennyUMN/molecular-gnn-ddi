"""Do predicted warfarin interactions raise INR in real patients? (MIMIC-IV 3.1)

Answers the question "is a predicted DDI real in people" with a
mechanism-specific lab outcome and a within-patient design, which the
spontaneous-report checks (validate_faers.py, validate_twosides.py) could not.

Pre-specified before any INR data was read:
  * Anchor       : warfarin (prescriptions.drug matched by name).
  * Event        : partner drug X first started in an admission at t0, while a
                   warfarin order is active at t0 and warfarin was first started
                   >= WARFARIN_RUN_IN_H before t0 (so INR is not rising simply
                   because warfarin was just started). One event per (admission, X).
  * Outcome      : y = ln(max INR in (t0, t0 + POST_H] / last INR in
                   [t0 - PRE_H, t0]). Both values required.
  * Reference    : all events pooled (any new drug started on stable warfarin),
                   an active comparator for "a new drug was started".
  * Effect       : excess_X = mean y_X - mean y_all, Welch SE, 95% CI.
                   Partner evaluable if >= MIN_EVENTS events.
  * Yardstick    : DrugBank-known warfarin partners must show more excess than
                   the rest: AUROC(known -> excess) >= YARDSTICK_MIN and one-sided
                   Mann-Whitney p < 0.05. If not, the script stops BEFORE any
                   model metric is computed and reports the check uninformative.
  * Model        : cold-start checkpoint, score(warfarin, X) both orders.
                   Primary: Spearman(score, excess) and AUROC(score -> excess CI
                   lower bound > 0). Partners that are cold-start TEST drugs
                   are reported as the unseen subset.
  * Controls     : fluconazole, amiodarone, metronidazole, trimethoprim
                   (TMP-SMX) are named positive controls, descriptive only.

Output holds partner-level aggregates only (every partner n >= MIN_EVENTS >= 11).
Drug-name matching is by whole word, so salts and combination products map to
their components; this is a crude observational check, not a causal estimate.

Usage: python data/validate_mimic_inr.py
"""
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA_DIR)
from validate_faers import label_pairs, score_pairs  # noqa: E402
from validate_twosides import drug_names  # noqa: E402

MIMIC_DIR = os.path.expanduser(os.environ.get("MIMIC_DIR", "~/data/mimiciv/3.1"))
OUT_JSON = os.path.join(DATA_DIR, "mimic_inr_validation.json")
ANCHOR = "warfarin"
WARFARIN_RUN_IN_H = 72
PRE_H = 48
POST_H = 7 * 24
MIN_EVENTS = 30
SMALL_CELL = 11
YARDSTICK_MIN = 0.55
ALPHA = 0.05
Z95 = 1.959964
CHUNK = 2_000_000
CONTROLS = ["fluconazole", "amiodarone", "metronidazole", "trimethoprim"]
assert MIN_EVENTS >= SMALL_CELL


def _path(rel):
    return os.path.join(MIMIC_DIR, "hosp", rel)


def name_matcher(names):
    """Compiled whole-word regex over DrugBank names, longest first."""
    alts = sorted((re.escape(n) for n in names if len(n) >= 4), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(alts) + r")\b")


def map_drug_strings(strings, matcher):
    """MIMIC drug string -> set of DrugBank names it mentions."""
    return {s: set(matcher.findall(str(s).lower())) for s in strings}


def load_prescriptions(names):
    """Rows (hadm_id, name, start, stop) for matched drugs in warfarin admissions."""
    cols = ["hadm_id", "drug", "starttime", "stoptime"]
    matcher, cache, parts = name_matcher(names), {}, []
    for chunk in pd.read_csv(_path("prescriptions.csv.gz"), usecols=cols, chunksize=CHUNK):
        chunk = chunk.dropna(subset=["hadm_id", "drug", "starttime"])
        new = [s for s in chunk["drug"].unique() if s not in cache]
        cache.update(map_drug_strings(new, matcher))
        chunk = chunk.assign(name=chunk["drug"].map(lambda s: sorted(cache[s])))
        parts.append(chunk.explode("name").dropna(subset=["name"])[["hadm_id", "name", "starttime", "stoptime"]])
    rx = pd.concat(parts)
    warf_hadm = set(rx.loc[rx["name"] == ANCHOR, "hadm_id"])
    rx = rx[rx["hadm_id"].isin(warf_hadm)].copy()
    rx["start"] = pd.to_datetime(rx["starttime"])
    rx["stop"] = pd.to_datetime(rx["stoptime"]).fillna(rx["start"])
    return rx[["hadm_id", "name", "start", "stop"]]


def find_events(rx):
    """(hadm_id, partner, t0) for partners first started on stable warfarin."""
    warf = rx[rx["name"] == ANCHOR]
    first_warf = warf.groupby("hadm_id")["start"].min()
    firsts = rx[rx["name"] != ANCHOR].groupby(["hadm_id", "name"])["start"].min().reset_index(name="t0")
    firsts = firsts[firsts["t0"] - firsts["hadm_id"].map(first_warf) >= pd.Timedelta(hours=WARFARIN_RUN_IN_H)]
    active = firsts.merge(warf[["hadm_id", "start", "stop"]], on="hadm_id")
    active = active[(active["start"] <= active["t0"]) & (active["t0"] <= active["stop"])]
    return active[["hadm_id", "name", "t0"]].drop_duplicates(["hadm_id", "name"])


def inr_series():
    items = pd.read_csv(_path("d_labitems.csv.gz"), usecols=["itemid", "label", "fluid"])
    ids = items.loc[items["label"].str.strip().str.lower().eq("inr(pt)") & items["fluid"].str.lower().eq("blood"), "itemid"]
    lab = pd.read_csv(_path("labevents_inr.csv.gz"), usecols=["hadm_id", "itemid", "charttime", "valuenum"])
    lab = lab[lab["itemid"].isin(set(ids))].dropna(subset=["hadm_id", "valuenum"])
    lab = lab[lab["valuenum"] > 0]
    lab["t"] = pd.to_datetime(lab["charttime"])
    return {h: (g["t"].to_numpy(), g["valuenum"].to_numpy()) for h, g in lab.sort_values("t").groupby("hadm_id")}


def outcome(times, values, t0):
    """ln(max post / last pre) or None."""
    t0 = np.datetime64(t0)
    pre = (times >= t0 - np.timedelta64(PRE_H, "h")) & (times <= t0)
    post = (times > t0) & (times <= t0 + np.timedelta64(POST_H, "h"))
    if not pre.any() or not post.any():
        return None
    return float(np.log(values[post].max() / values[pre][-1]))


def partner_effects(events):
    """Per-partner excess over the pooled mean, Welch CI; partners with >= MIN_EVENTS."""
    ref = events["y"].to_numpy()
    out = {}
    for name, y in events.groupby("name")["y"]:
        y = y.to_numpy()
        if len(y) < MIN_EVENTS:
            continue
        excess = y.mean() - ref.mean()
        se = np.sqrt(y.var(ddof=1) / len(y) + ref.var(ddof=1) / len(ref))
        out[name] = {"n_events": int(len(y)), "excess": excess, "lo": excess - Z95 * se, "hi": excess + Z95 * se}
    return out


def yardstick(known, excess):
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score

    known, excess = np.asarray(known, bool), np.asarray(excess, float)
    if known.all() or not known.any():
        return {"passed": False, "note": "one class only"}
    auc = float(roc_auc_score(known, excess))
    p = float(mannwhitneyu(excess[known], excess[~known], alternative="greater").pvalue)
    return {"auroc_known_vs_excess": round(auc, 4), "mannwhitney_p": round(p, 5),
            "n_known": int(known.sum()), "n_unknown": int((~known).sum()),
            "passed": auc >= YARDSTICK_MIN and p < ALPHA}


def model_metrics(rows):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    score = np.array([r["score"] for r in rows])
    excess = np.array([r["excess"] for r in rows])
    signal = np.array([r["lo"] > 0 for r in rows])
    out = {"n_partners": len(rows), "n_signal": int(signal.sum()),
           "spearman_score_vs_excess": round(float(spearmanr(score, excess)[0]), 4)}
    if signal.any() and not signal.all():
        out["auroc_score_vs_signal"] = round(float(roc_auc_score(signal, score)), 4)
        out["auroc_known_vs_signal"] = round(float(roc_auc_score(signal, [r["drugbank_known"] for r in rows])), 4)
    return out


def main():
    names = drug_names()
    rx = load_prescriptions(names)
    events = find_events(rx)
    inr = inr_series()
    ys = [outcome(*inr[h], t0) if h in inr else None for h, t0 in zip(events["hadm_id"], events["t0"])]
    events = events.assign(y=ys).dropna(subset=["y"])
    effects = partner_effects(events)
    print(f"events with pre+post INR: {len(events)} | partners with >= {MIN_EVENTS} events: {len(effects)}")

    term_to_id = {n.upper(): i for n, i in names.items()}
    rows = [{"a": ANCHOR.upper(), "b": n.upper(), **e} for n, e in effects.items()]
    rows = label_pairs(score_pairs(rows, term_to_id), term_to_id)

    gate = yardstick([r["drugbank_known"] for r in rows], [r["excess"] for r in rows])
    result = {
        "retrieved": time.strftime("%Y-%m-%d"),
        "design": "within-patient INR change after starting drug X on stable warfarin vs any new drug",
        "rules": {"warfarin_run_in_h": WARFARIN_RUN_IN_H, "pre_h": PRE_H, "post_h": POST_H,
                  "min_events": MIN_EVENTS, "yardstick_min_auroc": YARDSTICK_MIN, "alpha": ALPHA},
        "n_events": int(len(events)), "n_partners": len(rows),
        "reference_mean_ln_inr_ratio": round(float(events["y"].mean()), 4),
        "yardstick": gate,
        "partners": sorted(({"partner": r["b"].lower(), "n_events": r["n_events"],
                             "excess_ln_inr": round(r["excess"], 4), "ci95": [round(r["lo"], 4), round(r["hi"], 4)],
                             "drugbank_known": r["drugbank_known"], "group": r["group"],
                             "model_score": round(r["score"], 4)} for r in rows),
                           key=lambda d: -d["excess_ln_inr"]),
        "controls": {c: next(({"n_events": r["n_events"], "excess_ln_inr": round(r["excess"], 4),
                               "ci95": [round(r["lo"], 4), round(r["hi"], 4)]}
                              for r in rows if r["b"] == c.upper()), "not evaluable (< min events)")
                     for c in CONTROLS},
    }
    if gate["passed"]:
        result["model_all"] = model_metrics(rows)
        unseen = [r for r in rows if r["group"] == "unseen_drug"]
        result["model_unseen_partner"] = model_metrics(unseen) if len(unseen) >= 5 else {"n_partners": len(unseen)}
    else:
        result["model_all"] = "not computed: yardstick failed (pre-specified stop)"
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ("n_events", "n_partners", "yardstick", "controls", "model_all")}, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # exception messages can quote MIMIC cell values: print type + location only
        frame = traceback.extract_tb(e.__traceback__)[-1]
        sys.exit(f"{type(e).__name__} at {os.path.basename(frame.filename)}:{frame.lineno}")
