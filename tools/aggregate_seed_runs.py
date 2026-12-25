"""Collapse per-seed training runs into the mean +/- sd that every document must quote.

The audit's recommendation 8 is that no entity-split number may be published as a
single seed: measured sd on cold-start was 0.0366, wide enough that one run can
land on either side of the fingerprint baseline. This tool reads the per-seed
`summary.json` files a retraining sweep leaves behind and writes one JSON with
mean, sd and a two-sample Welch t-test against the ECFP4+XGBoost baseline when
that baseline also has seeds.

Usage:
    .venv/bin/python tools/aggregate_seed_runs.py runs2 \
        --baseline runs2/baseline_ecfp4_xgb_seeds.json \
        --out runs_kaggle/seed_variance.json
"""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

METRICS = ("auroc", "auprc", "accuracy", "f1", "precision", "recall")
RUN_DIR = re.compile(r"^(?P<split>random|cold_start|scaffold)_s(?P<seed>\d+)$")


def collect(root):
    """Map split -> {seed: test metrics} from <root>/<split>_s<seed>/summary.json."""
    runs = {}
    for path in sorted(Path(root).iterdir()):
        match = RUN_DIR.match(path.name)
        if not match or not (path / "summary.json").is_file():
            continue
        summary = json.loads((path / "summary.json").read_text())
        runs.setdefault(match["split"], {})[int(match["seed"])] = {
            "test": summary.get("test", {}),
            "best_val_auroc": summary.get("best_val_auroc"),
            "epochs_run": summary.get("epochs_run"),
            # All three row counts, not just test: a consumer that reads the
            # split sizes from the pre-audit runs_kaggle/<split>/summary.json
            # while reading the metrics from here would print a leaked split's
            # train count beside a clean split's AUROC.
            "train_rows": summary.get("train_rows"),
            "val_rows": summary.get("val_rows"),
            "test_rows": summary.get("test_rows"),
            # Written by kaggle_train.py since 2026-12-19; older runs have None.
            "rdkit_version": summary.get("rdkit_version"),
        }
    return runs


def provenance_conflicts(runs):
    """Splits whose seeds were not all cut by the same RDKit build.

    A scaffold split is defined by RDKit's Murcko scaffold, so two RDKit
    builds produce two different test sets under the same `--split scaffold`.
    Averaging across that boundary, or Welch-testing against a baseline cut by
    the other build, reports a split difference as a model difference: the
    published +0.0255 PharmaGNN-vs-GMPNN-CS scaffold margin was one such
    comparison (8,871 rows against 8,873) and became +0.0355 once both sides
    were scored on one set, then +0.0420 once the baseline was also retrained
    on PharmaGNN's own 60-epoch budget, and +0.0384 once both baseline encoders
    stopped dropping isolated atoms. Row counts catch the same hazard for runs trained
    before `rdkit_version` was recorded, which is why both are checked.
    """
    conflicts = []
    for split, seeds in sorted(runs.items()):
        builds = {s: v["rdkit_version"] for s, v in sorted(seeds.items())}
        if None in builds.values() and len(set(builds.values())) > 1:
            # Unknown next to known is not agreement: equal row counts can come
            # from two builds, so the unrecorded seed may not share the split.
            conflicts.append(
                f"{split}: some seeds record rdkit_version and others do not "
                f"({builds}); retrain the unrecorded seeds or aggregate them apart")
        for field in ("rdkit_version", "train_rows", "val_rows", "test_rows"):
            seen = {s: v[field] for s, v in sorted(seeds.items()) if v[field] is not None}
            if len(set(seen.values())) > 1:
                conflicts.append(
                    f"{split}: seeds disagree on {field} ({seen}); they were not "
                    "cut by the same split and must not be averaged together")
    return conflicts


def summarize(values):
    """mean, sd and 95% CI half-width of a small sample (t critical, dof = n-1)."""
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return {"mean": round(mean, 4), "sd": 0.0, "n": n}
    sd = statistics.stdev(values)
    # Keyed by degrees of freedom, which is what the lookup passes. The table
    # was keyed by n while being read with n - 1, so every CI was computed with
    # one dof too few: at n = 5 it took 3.182 (dof 3) instead of 2.776 (dof 4)
    # and overstated the interval by 15%.
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}.get(n - 1, 1.96)
    return {
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "n": n,
        "ci95_half_width": round(t_crit * sd / math.sqrt(n), 4),
    }


def welch_t(a, b):
    """Two-sample Welch t statistic; returns None when either side has one value.

    Welch rather than Student because the GNN and the fingerprint baseline have
    no reason to share a variance, and rather than the one-sample test the audit
    used because the baseline now has seeds of its own.
    """
    if len(a) < 2 or len(b) < 2:
        return None
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0.0:
        return None
    t = (ma - mb) / se
    dof = (va / len(a) + vb / len(b)) ** 2 / (
        (va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    return {"t": round(t, 3), "dof": round(dof, 2),
            "difference": round(ma - mb, 4)}


def baseline_aurocs(path):
    """split -> [auroc per seed] from baseline_fingerprint.py --seeds output."""
    if not path or not Path(path).is_file():
        return {}
    raw = json.loads(Path(path).read_text())
    out = {}
    for split, entry in raw.items():
        per_seed = entry.get("per_seed")
        if per_seed:
            out[split] = [v["auroc"] for v in per_seed.values() if "auroc" in v]
        elif "auroc" in entry:
            out[split] = [entry["auroc"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding <split>_s<seed>/ run folders")
    ap.add_argument("--baseline", default=None,
                    help="baseline_ecfp4_xgb_seeds.json for the t-test")
    ap.add_argument("--out", default="runs_kaggle/seed_variance.json")
    a = ap.parse_args()

    runs = collect(a.root)
    if not runs:
        raise SystemExit(f"no <split>_s<seed>/summary.json under {a.root}")
    conflicts = provenance_conflicts(runs)
    if conflicts:
        raise SystemExit("split provenance mismatch:\n  " + "\n  ".join(conflicts))
    base = baseline_aurocs(a.baseline)

    report = {}
    for split, seeds in sorted(runs.items()):
        entry = {
            "seeds": sorted(seeds),
            "train_rows": sorted({v["train_rows"] for v in seeds.values()}),
            "val_rows": sorted({v["val_rows"] for v in seeds.values()}),
            "test_rows": sorted({v["test_rows"] for v in seeds.values()}),
            "rdkit_version": sorted({v["rdkit_version"] for v in seeds.values()},
                                    key=str),
            "epochs_run": {s: v["epochs_run"] for s, v in sorted(seeds.items())},
            "per_seed_auroc": {s: round(float(v["test"].get("auroc", float("nan"))), 4)
                               for s, v in sorted(seeds.items())},
        }
        for metric in METRICS:
            values = [float(v["test"][metric]) for v in seeds.values()
                      if metric in v["test"]]
            if values:
                entry[metric] = summarize(values)
        if split in base:
            gnn = [float(v["test"]["auroc"]) for v in seeds.values()
                   if "auroc" in v["test"]]
            entry["vs_ecfp4_xgb"] = {
                "baseline_auroc": summarize(base[split]),
                "welch": welch_t(gnn, base[split]),
                "significant_at_0.05": None,
            }
            welch = entry["vs_ecfp4_xgb"]["welch"]
            if welch:
                # Two-sided 0.05 critical value, looked up on the Welch dof
                # rounded down; the nearest smaller dof is the conservative pick.
                table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                         6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
                crit = table.get(int(welch["dof"]), 2.228)
                entry["vs_ecfp4_xgb"]["t_critical_0.05"] = crit
                entry["vs_ecfp4_xgb"]["significant_at_0.05"] = abs(welch["t"]) > crit
        report[split] = entry

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    for split, entry in report.items():
        auroc = entry.get("auroc", {})
        line = (f"{split:<11} AUROC {auroc.get('mean')} +/- {auroc.get('sd')} "
                f"(n={auroc.get('n')}, test_rows={entry['test_rows']})")
        comparison = entry.get("vs_ecfp4_xgb", {})
        welch = comparison.get("welch")
        if welch:
            line += (f"  vs XGB {comparison['baseline_auroc']['mean']}: "
                     f"diff {welch['difference']:+}, t={welch['t']}, "
                     f"significant={comparison['significant_at_0.05']}")
        print(line)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
