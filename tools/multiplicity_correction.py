"""Holm-Bonferroni correction over the pre-specified head-to-head AUROC family.

Audit follow-up: every structure-keyed head-to-head claim in the manuscript was
tested with its own 2-sided Welch t test at alpha=.05, with no correction for
the fact that 4 such tests form 1 family of primary comparisons. This script
recomputes each test from the stored per-seed test AUROCs, applies step-down
Holm-Bonferroni within that family, and writes the adjusted P values so the
manuscript can report them instead of the raw ones.

The family is fixed here, not discovered: PharmaGNN versus each of the 3
baselines on the structure-keyed benchmark, taking cold-start for the
fingerprint baseline (the only split on which the headline cold-start claim is
made) and the shared scaffold fold for all 3 architectures.
"""
from __future__ import annotations

import json
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs_kaggle" / "multiplicity_correction.json"
SEEDS = (42, 43, 44, 45, 46)


SAME_SPLIT = ROOT / "runs_local" / "scaffold_same_split_comparison.json"


def _same_split() -> dict:
    """The one artifact in which PharmaGNN and all 3 baselines share a test set."""
    return json.loads(SAME_SPLIT.read_text(encoding="utf-8"))


def _gnn_cold() -> list[float]:
    vals = []
    for seed in SEEDS:
        path = ROOT / "runs_kaggle" / "seeds_structkeyed" / f"cold_start_s{seed}" / "summary.json"
        vals.append(float(json.loads(path.read_text(encoding="utf-8"))["test"]["auroc"]))
    return vals


def _gnn_scaffold() -> list[float]:
    per_seed = _same_split()["pharmagnn"]["per_seed_auroc"]
    return [float(per_seed[str(seed)]) for seed in SEEDS]


def _scaffold_baseline(key: str) -> list[float]:
    per_seed = _same_split()["baselines"][key]["per_seed_auroc"]
    return [float(per_seed[str(seed)]) for seed in SEEDS]


def _xgb(split: str) -> list[float]:
    payload = json.loads((ROOT / "runs_kaggle" / "baseline_ecfp4_xgb_structkeyed_seeds.json").read_text(encoding="utf-8"))
    per_seed = payload[split]["per_seed"]
    return [float(per_seed[str(seed)]["auroc"]) for seed in SEEDS]


def _head_to_head(filename: str, split: str, key: str) -> list[float]:
    payload = json.loads((ROOT / "runs_kaggle" / filename).read_text(encoding="utf-8"))
    per_seed = payload[split][key]["per_seed_auroc"]
    return [float(per_seed[str(seed)]) for seed in SEEDS]


SSI_FILE = "head_to_head_ssi_ddi_structkeyed.json"
GMPNN_FILE = "head_to_head_gmpnn_cs_structkeyed.json"


def _sd(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def _gnn_cold_auprc() -> list[float]:
    vals = []
    for seed in SEEDS:
        path = ROOT / "runs_kaggle" / "seeds_structkeyed" / f"cold_start_s{seed}" / "summary.json"
        vals.append(float(json.loads(path.read_text(encoding="utf-8"))["test"]["auprc"]))
    return vals


def _h2h_auprc(filename: str, split: str, key: str) -> dict:
    payload = json.loads((ROOT / "runs_kaggle" / filename).read_text(encoding="utf-8"))
    block = payload[split][key]["auprc"]
    return {"mean": round(float(block["mean"]), 4), "sd": round(float(block["sd"]), 4), "n": int(block["n"]),
            "source": f"runs_kaggle/{filename}"}


def _xgb_auprc(split: str) -> dict:
    name = "baseline_ecfp4_xgb_structkeyed_seeds.json"
    payload = json.loads((ROOT / "runs_kaggle" / name).read_text(encoding="utf-8"))[split]
    return {"mean": round(float(payload["auprc_mean"]), 4), "sd": round(float(payload["auprc_sd"]), 4),
            "n": len(payload["per_seed"]), "source": f"runs_kaggle/{name}"}


def _xgb_twin_auprc(split: str) -> dict:
    """Twin-clean ECFP4+XGBoost AUPRC spread, for the Table 4 twin-clean rows."""
    name = "baseline_ecfp4_xgb_seeds.json"
    per_seed = json.loads((ROOT / "runs_kaggle" / name).read_text(encoding="utf-8"))[split]["per_seed"]
    vals = [float(per_seed[str(seed)]["auprc"]) for seed in SEEDS if str(seed) in per_seed]
    return {"mean": round(sum(vals) / len(vals), 4), "sd": round(_sd(vals), 4), "n": len(vals),
            "source": f"runs_kaggle/{name}"}


def auprc_table() -> dict:
    """Across-seed AUPRC mean and SD for every Table 4 structure-keyed row."""
    cold_gnn = _gnn_cold_auprc()
    scaf_gnn = _same_split()["pharmagnn"]["auprc"]
    return {
        "cold_start": {
            "pharmagnn": {"mean": round(sum(cold_gnn) / len(cold_gnn), 4), "sd": round(_sd(cold_gnn), 4),
                          "n": len(cold_gnn), "source": "runs_kaggle/seeds_structkeyed/cold_start_s*/summary.json"},
            "ecfp4_xgb": _xgb_auprc("cold_start"),
            "ssi_ddi": _h2h_auprc(SSI_FILE, "cold_start", "ssi_ddi"),
            "gmpnn_cs": _h2h_auprc(GMPNN_FILE, "cold_start", "gmpnn_cs"),
        },
        "scaffold": {
            "pharmagnn": {"mean": round(float(scaf_gnn["mean"]), 4), "sd": round(float(scaf_gnn["sd"]), 4),
                          "n": int(scaf_gnn["n"]), "source": "runs_local/scaffold_same_split_comparison.json"},
            "ecfp4_xgb": _xgb_auprc("scaffold"),
            "ssi_ddi": _h2h_auprc(SSI_FILE, "scaffold", "ssi_ddi"),
            "gmpnn_cs": _h2h_auprc(GMPNN_FILE, "scaffold", "gmpnn_cs"),
        },
        "twin_clean": {
            "ecfp4_xgb_cold_start": _xgb_twin_auprc("cold_start"),
            "ecfp4_xgb_scaffold": _xgb_twin_auprc("scaffold"),
        },
    }


def welch(a: list[float], b: list[float]) -> dict:
    result = stats.ttest_ind(a, b, equal_var=False)
    return {
        "mean_a": round(sum(a) / len(a), 4),
        "mean_b": round(sum(b) / len(b), 4),
        "diff": round(sum(a) / len(a) - sum(b) / len(b), 4),
        "t": round(float(result.statistic), 3),
        "df": round(float(result.df), 2),
        "p_raw": float(result.pvalue),
    }


def holm(tests: dict) -> dict:
    """Step-down Holm-Bonferroni with monotonicity enforced."""
    ordered = sorted(tests.items(), key=lambda kv: kv[1]["p_raw"])
    m = len(ordered)
    running = 0.0
    for rank, (name, test) in enumerate(ordered):
        adjusted = min(1.0, (m - rank) * test["p_raw"])
        running = max(running, adjusted)
        test["p_holm"] = running
        test["holm_rank"] = rank + 1
        test["significant_at_05_after_holm"] = running < 0.05
    return tests


def main() -> None:
    gnn_cold = _gnn_cold()
    gnn_scaf = _gnn_scaffold()
    tests = {
        "cold_start_pharmagnn_vs_ecfp4_xgb": welch(gnn_cold, _xgb("cold_start")),
        "scaffold_pharmagnn_vs_ecfp4_xgb": welch(gnn_scaf, _scaffold_baseline("ecfp4_xgb")),
        "scaffold_pharmagnn_vs_gmpnn_cs": welch(gnn_scaf, _scaffold_baseline("gmpnn_cs")),
        "scaffold_pharmagnn_vs_ssi_ddi": welch(gnn_scaf, _scaffold_baseline("ssi_ddi")),
    }
    # Secondary, unadjusted: PharmaGNN against the 2 GNN baselines on cold-start.
    # Reported outside the Holm family because the pre-specified cold-start claim
    # is PharmaGNN versus the fingerprint baseline.
    secondary = {
        "cold_start_pharmagnn_vs_ssi_ddi": welch(gnn_cold, _head_to_head(SSI_FILE, "cold_start", "ssi_ddi")),
        "cold_start_pharmagnn_vs_gmpnn_cs": welch(gnn_cold, _head_to_head(GMPNN_FILE, "cold_start", "gmpnn_cs")),
    }
    payload = {
        "family": "pre-specified primary head-to-head AUROC comparisons on the structure-keyed benchmark",
        "n_tests": len(tests),
        "method": "step-down Holm-Bonferroni, 2-sided Welch t tests, alpha=.05",
        "seeds": list(SEEDS),
        "scaffold_source": "runs_local/scaffold_same_split_comparison.json (all 4 models on the same 8,873-row fold)",
        "cold_start_source": "runs_kaggle/seeds_structkeyed + runs_kaggle/baseline_ecfp4_xgb_structkeyed_seeds.json",
        "tests": holm(tests),
        "secondary_tests": secondary,
        "secondary_note": "unadjusted 2-sided Welch t tests, reported as secondary analyses",
        "auprc": auprc_table(),
    }
    payload["all_significant_after_holm"] = all(t["significant_at_05_after_holm"] for t in tests.values())
    payload["max_p_holm"] = max(t["p_holm"] for t in tests.values())
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
