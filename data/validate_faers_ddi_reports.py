"""Do the 0.4 / 0.7 risk thresholds separate drug pairs that harmed real patients?

Outcome (FAERS, openFDA): a report that lists both drugs, is coded by its
reporter with the MedDRA term "Drug interaction", and is serious (death,
hospitalisation, life-threatening, disability). This is the most direct
patient-level evidence FAERS holds that a pair interacted and caused harm.

Pre-specified before the first live run:

* Pairs     : every pair in faers_validation_pairs.csv (>= 100 co-reports,
              already scored by the cold-start checkpoint and labelled by group).
* Signal    : interaction contrast (validate_faers.interaction) on the outcome,
              95% CI lower bound > 0, and >= MIN_CASES outcome reports with both
              drugs. A pair with no outcome report counts as "no signal".
* Tiers     : Safe (score <= 0.4), Medium (0.4 - 0.7), High (> 0.7), the cut-offs
              used in api/app.py.
* Primary   : signal rate High vs Safe (risk ratio, 95% CI), on all pairs and on
              pairs with a drug the model never saw in training.
* Yardstick : AUROC(DrugBank-known -> signal) on all pairs must reach
              YARDSTICK_MIN, otherwise the outcome does not track known DDIs.
* Baseline  : log N(A&B), to show what report volume alone explains.

Usage: python data/validate_faers_ddi_reports.py   (~380 cached openFDA queries)
"""

import csv
import json
import math
import os
import sys
import time

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA_DIR)

from validate_faers import FIELD, LIMIT, Z95, fetch, interaction, lookup, strata  # noqa: E402

OUTCOME = 'patient.reaction.reactionmeddrapt.exact:"DRUG INTERACTION"+AND+serious:1'
MIN_CASES = 3
YARDSTICK_MIN = 0.55
MEDIUM_CUT = 0.4
HIGH_CUT = 0.7
TIERS = ("safe", "medium", "high")
N_EXAMPLES = 15
N_CASE_REPORTS = 3
IN_CSV = os.path.join(DATA_DIR, "faers_validation_pairs.csv")
OUT_JSON = os.path.join(DATA_DIR, "faers_ddi_reports_validation.json")
OUT_CSV = os.path.join(DATA_DIR, "faers_ddi_reports_pairs.csv")


# --- openFDA ------------------------------------------------------------------

def co_counts(term, outcome):
    search = f'{FIELD}:"{term}"' + (f"+AND+{OUTCOME}" if outcome else "")
    res = fetch({"search": search, "count": FIELD, "limit": LIMIT})["results"]
    return {r["term"]: r["count"] for r in res}, len(res) >= LIMIT


def total(outcome):
    params = {"search": OUTCOME, "limit": 1} if outcome else {"limit": 1}
    return fetch(params)["meta"]["results"]["total"]


def case_reports(a, b):
    """A few individual patient reports for one pair (id, reactions, outcome flags)."""
    search = f'{FIELD}:"{a}"+AND+{FIELD}:"{b}"+AND+{OUTCOME}'
    res = fetch({"search": search, "limit": N_CASE_REPORTS})["results"]
    flags = ("seriousnessdeath", "seriousnesslifethreatening", "seriousnesshospitalization",
             "seriousnessdisabling")
    return [{"safetyreportid": r["safetyreportid"],
             "received": r.get("receivedate"),
             "outcomes": [f.replace("seriousness", "") for f in flags if r.get(f) == "1"],
             "reactions": [x["reactionmeddrapt"] for x in r["patient"]["reaction"]]}
            for r in res]


# --- statistics (pure) ----------------------------------------------------------

def tier(score):
    if score > HIGH_CUT:
        return "high"
    return "medium" if score > MEDIUM_CUT else "safe"


def is_signal(est, cases):
    return est is not None and est["lo"] > 0 and cases >= MIN_CASES


def wilson(k, n):
    """95% Wilson interval for a proportion."""
    if n == 0:
        return None
    p = k / n
    centre = p + Z95 ** 2 / (2 * n)
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2))
    denom = 1 + Z95 ** 2 / n
    return [(centre - half) / denom, (centre + half) / denom]


def risk_ratio(k1, n1, k0, n0):
    """Risk ratio of group 1 vs group 0 with a 95% CI; None if any count is 0."""
    if min(k1, k0, n1, n0) <= 0:
        return None
    est = math.log((k1 / n1) / (k0 / n0))
    se = math.sqrt(1 / k1 - 1 / n1 + 1 / k0 - 1 / n0)
    return {"rr": math.exp(est), "lo": math.exp(est - Z95 * se), "hi": math.exp(est + Z95 * se)}


def tier_table(rows):
    out = {}
    for t in TIERS:
        sub = [r for r in rows if r["tier"] == t]
        k, n = sum(r["signal"] for r in sub), len(sub)
        reports, cases = sum(r["n_ab"] for r in sub), sum(r["x_ab"] for r in sub)
        out[t] = {"n_pairs": n, "n_signal": k,
                  "signal_rate": round(k / n, 4) if n else None,
                  "signal_rate_ci95": [round(v, 4) for v in wilson(k, n)] if n else None,
                  "co_reports": reports, "serious_interaction_reports": cases,
                  "cases_per_1000_co_reports": round(1000 * cases / reports, 2) if reports else None}
    return out


def evaluate(rows):
    from sklearn.metrics import roc_auc_score

    table = tier_table(rows)
    out = {"n_pairs": len(rows), "n_signal": sum(r["signal"] for r in rows), "tiers": table}
    for name, t in (("high_vs_safe", "high"), ("medium_vs_safe", "medium")):
        rr = risk_ratio(table[t]["n_signal"], table[t]["n_pairs"],
                        table["safe"]["n_signal"], table["safe"]["n_pairs"])
        out[f"risk_ratio_{name}"] = {k: round(v, 3) for k, v in rr.items()} if rr else None
    y = [r["signal"] for r in rows]
    if len(set(y)) == 2:
        out["auroc_model"] = round(float(roc_auc_score(y, [r["score"] for r in rows])), 4)
        out["auroc_drugbank_known"] = round(float(roc_auc_score(y, [r["known"] for r in rows])), 4)
        out["auroc_volume_pair"] = round(float(roc_auc_score(y, [math.log(r["n_ab"]) for r in rows])), 4)
    return out


# --- pairs ----------------------------------------------------------------------

def load_scored_pairs():
    with open(IN_CSV) as f:
        return [{"a": r["drug_a"], "b": r["drug_b"], "group": r["group"], "known": int(r["drugbank_known"]),
                 "score": float(r["model_score"]), "n_ab": int(r["n_both"])} for r in csv.DictReader(f)]


def add_outcome(pairs):
    """Attach outcome counts, the interaction estimate, signal and tier to each pair."""
    n_all, x_all = total(False), total(True)
    terms = sorted({t for p in pairs for t in (p["a"], p["b"])})
    lists = {t: (co_counts(t, False)[0], co_counts(t, True)) for t in terms}
    rows, censored = [], 0
    for p in pairs:
        all_a, (out_a, full_a) = lists[p["a"]]
        all_b, (out_b, _) = lists[p["b"]]
        x_ab = lookup(out_a, full_a, p["b"])
        n_a, n_b = all_a.get(p["a"]), all_b.get(p["b"])
        if None in (x_ab, n_a, n_b):
            censored += 1
            continue
        cells = strata(p["n_ab"], x_ab, n_a, out_a.get(p["a"], 0), n_b, out_b.get(p["b"], 0), n_all, x_all)
        est = interaction(cells)
        rows.append({**p, "x_ab": x_ab, "est": est, "signal": is_signal(est, x_ab), "tier": tier(p["score"])})
    return rows, censored, n_all, x_all


def examples(rows):
    """High-tier pairs with the most serious interaction reports, with sample case reports."""
    top = sorted((r for r in rows if r["tier"] == "high" and r["signal"]), key=lambda r: -r["x_ab"])
    return [{"pair": f'{r["a"]} + {r["b"]}', "model_score": r["score"], "drugbank_known": bool(r["known"]),
             "group": r["group"], "co_reports": r["n_ab"], "serious_interaction_reports": r["x_ab"],
             "ln_or_interaction": round(r["est"]["est"], 3),
             "ci95": [round(r["est"]["lo"], 3), round(r["est"]["hi"], 3)],
             "sample_reports": case_reports(r["a"], r["b"])} for r in top[:N_EXAMPLES]]


def write_csv(rows):
    with open(OUT_CSV, "w") as f:
        f.write("drug_a,drug_b,group,drugbank_known,model_score,tier,n_both,serious_interaction_reports,"
                "ln_or_interaction,ci_lo,ci_hi,signal\n")
        for r in rows:
            e = r["est"] or {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}
            f.write(f'{r["a"]},{r["b"]},{r["group"]},{r["known"]},{r["score"]:.4f},{r["tier"]},{r["n_ab"]},'
                    f'{r["x_ab"]},{e["est"]:.4f},{e["lo"]:.4f},{e["hi"]:.4f},{int(r["signal"])}\n')


def main():
    rows, censored, n_all, x_all = add_outcome(load_scored_pairs())
    unseen = [r for r in rows if r["group"] == "unseen_drug"]
    result = {
        "retrieved": time.strftime("%Y-%m-%d"),
        "source": "openFDA drug/event (FAERS)",
        "outcome": 'serious report coded with MedDRA PT "Drug interaction"',
        "n_reports_total": n_all, "n_outcome_reports_total": x_all,
        "n_censored_pairs_excluded": censored,
        "rules": {"min_cases": MIN_CASES, "medium_cut": MEDIUM_CUT, "high_cut": HIGH_CUT,
                  "signal": "interaction ln OR 95% CI lower bound > 0", "yardstick_min_auroc": YARDSTICK_MIN},
        "all_pairs": evaluate(rows),
        "unseen_drug": evaluate(unseen),
        "new_pairs_not_in_drugbank": evaluate([r for r in rows if not r["known"]]),
    }
    yard = result["all_pairs"].get("auroc_drugbank_known")
    result["yardstick_informative"] = yard is not None and yard >= YARDSTICK_MIN
    result["high_tier_examples"] = examples(rows)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=1)
    write_csv(rows)
    print(json.dumps({k: v for k, v in result.items() if k != "high_tier_examples"}, indent=1))


if __name__ == "__main__":
    main()
