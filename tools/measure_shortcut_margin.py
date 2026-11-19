"""How much of the random-split score survives when the degree shortcut is removed.

Section 1 measured that drug degree alone reaches AUROC 0.8733 against the
model's 0.9492, and read that as "chemistry contributes about 0.07". That is a
statement about the shortcut being *sufficient*, and it is easy to misread as the
model *depending* on it. The structure-keyed rebuild (Sec 2.4) removes most of
the shortcut, so the two readings come apart and can be told apart.

The comparison has to be made at a matched epoch. Both sweeps ran the random
split to their epoch cap with validation AUROC still climbing — 60 on the
original table, 40 on the rebuilt one — so their final test numbers differ by
training budget as well as by table. Validation AUROC at the same epoch is the
apples-to-apples figure, and it is what this writes out.

    .venv/bin/python tools/measure_shortcut_margin.py
"""
import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def val_auroc_at(summary_path, epoch):
    history = json.loads(Path(summary_path).read_text())["history"]
    for row in history:
        if row["epoch"] == epoch:
            return float(row["val"]["auroc"])
    raise SystemExit(f"{summary_path} has no epoch {epoch}")


def sweep_val(root, split, epoch):
    values = {}
    for path in sorted(Path(root).glob(f"{split}_s*")):
        if (path / "summary.json").is_file():
            values[path.name[-2:]] = val_auroc_at(path / "summary.json", epoch)
    if not values:
        raise SystemExit(f"no {split}_s*/summary.json under {root}")
    ordered = [values[k] for k in sorted(values)]
    return {
        "per_seed": {k: round(v, 4) for k, v in sorted(values.items())},
        "mean": round(statistics.fmean(ordered), 4),
        "sd": round(statistics.stdev(ordered), 4) if len(ordered) > 1 else 0.0,
        "n": len(ordered),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=40,
                    help="matched epoch; both sweeps must have reached it")
    ap.add_argument("--original", default="runs_kaggle/seeds")
    ap.add_argument("--rebuilt", default="runs_kaggle/seeds_structkeyed")
    ap.add_argument("--rebuild-stats",
                    default="data/structure_keyed_rebuild_stats.json")
    ap.add_argument("--out", default="runs_kaggle/shortcut_margin.json")
    a = ap.parse_args()

    stats = json.loads((ROOT / a.rebuild_stats).read_text())
    original = sweep_val(ROOT / a.original, "random", a.epoch)
    rebuilt = sweep_val(ROOT / a.rebuilt, "random", a.epoch)

    degree_original = round(stats["degree_only_auroc_in"], 4)
    degree_rebuilt = round(stats["degree_only_auroc_out"], 4)
    margin_original = round(original["mean"] - degree_original, 4)
    margin_rebuilt = round(rebuilt["mean"] - degree_rebuilt, 4)

    report = {
        "matched_epoch": a.epoch,
        "note": ("Validation AUROC at a matched epoch, because both random "
                 "sweeps stopped at their epoch cap with validation AUROC "
                 "still rising. Degree-only AUROC is a whole-table figure from "
                 "the rebuild stats, not a test-split figure, so the margins "
                 "below compare a model's validation score against a "
                 "shortcut's table-wide score."),
        "random_val_auroc": {"original_table": original,
                             "structure_keyed_table": rebuilt},
        "degree_only_auroc": {"original_table": degree_original,
                              "structure_keyed_table": degree_rebuilt},
        "model_drop": round(original["mean"] - rebuilt["mean"], 4),
        "degree_baseline_drop": round(degree_original - degree_rebuilt, 4),
        "margin_over_degree": {"original_table": margin_original,
                               "structure_keyed_table": margin_rebuilt},
        "margin_growth_factor": round(margin_rebuilt / margin_original, 2),
        "drop_ratio_baseline_over_model": round(
            (degree_original - degree_rebuilt)
            / (original["mean"] - rebuilt["mean"]), 1),
    }
    out = ROOT / a.out
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
