"""PharmaGNN vs the scaffold baselines with every model scored on one test set.

The 5-seed PharmaGNN scaffold runs in runs_kaggle/seeds_structkeyed/ were
trained on Kaggle, whose RDKit build assigns a few Murcko scaffolds
differently: their split is 199,369 / 4,855 / 8,871 rows. ECFP4+XGBoost,
SSI-DDI and GMPNN-CS were trained locally on 199,496 / 4,840 / 8,873. A
Welch test across two different test sets compares the sets as much as the
models, so PharmaGNN was retrained locally (runs_local/seeds_structkeyed/,
same kaggle_train.py, --epochs 60 --patience 10, seeds 42-46).

This tool refuses to compare unless the locally rebuilt scaffold test set
matches every baseline's saved y_true row for row, and the same holds for
PharmaGNN: each run needs the test_predictions.npz that
tools/score_seed_runs.py writes from its checkpoint, whose labels must match
the local split row for row and whose AUROC must reproduce the one the run
recorded at train time. Matching split sizes alone are not accepted, because
two RDKit builds can cut different pairs into the same 8,873 rows.

    .venv/bin/python tools/score_seed_runs.py runs_local/seeds_structkeyed \
        --data data/tdc_drugbank_ddi_structkeyed.csv

    .venv/bin/python tools/compare_scaffold_same_split.py
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASELINES = {
    "gmpnn_cs": ("runs_kaggle/head_to_head_gmpnn_cs_structkeyed.json", "runs_kaggle/head_to_head_preds",
                 "structkeyed_gmpnn_cs_scaffold_s{seed}.npz"),
    "ssi_ddi": ("runs_kaggle/head_to_head_ssi_ddi_structkeyed.json", "runs_kaggle/head_to_head_preds",
                "structkeyed_ssi_ddi_scaffold_s{seed}.npz"),
    "ecfp4_xgb": ("runs_kaggle/baseline_ecfp4_xgb_structkeyed_seeds.json", "runs_kaggle/head_to_head_preds_xgb",
                  "xgb_scaffold_s{seed}.npz"),
}


def summarize(values):
    n = len(values)
    return {"mean": round(statistics.fmean(values), 4),
            "sd": round(statistics.stdev(values), 4) if n > 1 else None, "n": n}


def welch(a, b):
    """Welch t, Welch-Satterthwaite dof and two-sided P for mean(a) - mean(b)."""
    from scipy import stats

    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    t = (statistics.fmean(a) - statistics.fmean(b)) / math.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return {"difference": round(statistics.fmean(a) - statistics.fmean(b), 4),
            "t": round(t, 3), "dof": round(dof, 2),
            "p_two_sided": round(float(2 * stats.t.sf(abs(t), dof)), 4)}


def baseline_seed_aurocs(name, report_path):
    raw = json.loads((ROOT / report_path).read_text())["scaffold"]
    if name == "ecfp4_xgb":
        return {int(s): v["auroc"] for s, v in raw["per_seed"].items()}
    return {int(s): v for s, v in raw[name]["per_seed_auroc"].items()}


def pharmagnn_seed_aurocs(root):
    """seed -> test AUROC, the set of split sizes seen, and the RDKit builds.

    `rdkit_version` has only been written into summary.json since 2026-12-19
    (kaggle_train.py), so runs older than that report None rather than lying
    about which build cut their scaffolds.
    """
    runs, auprc, sizes, rdkit_versions = {}, {}, set(), set()
    for path in sorted((ROOT / root).glob("scaffold_s*/summary.json")):
        summary = json.loads(path.read_text())
        seed = int(path.parent.name.split("_s")[-1])
        runs[seed] = summary["test"]["auroc"]
        if "auprc" in summary["test"]:
            auprc[seed] = summary["test"]["auprc"]
        sizes.add((summary["train_rows"], summary["val_rows"], summary["test_rows"]))
        rdkit_versions.add(summary.get("rdkit_version"))
    return runs, auprc, sizes, rdkit_versions


def pharmagnn_test_set_mismatches(root, seeds, y_local):
    """Why a PharmaGNN run cannot be shown to have used the local test set.

    The rescored AUROC has to match the train-time one: labels alone would
    only prove the rescoring used the local split, which it does by
    construction. A checkpoint whose recorded AUROC reappears on the local set
    was evaluated on that set when it was trained.
    """
    from sklearn.metrics import roc_auc_score

    problems = []
    for seed in sorted(seeds):
        run = ROOT / root / f"scaffold_s{seed}"
        preds = run / "test_predictions.npz"
        if not preds.is_file():
            problems.append(f"{preds} missing; run tools/score_seed_runs.py on {root}")
            continue
        saved = np.load(preds)
        if saved["y"].shape != y_local.shape or not np.array_equal(saved["y"], y_local):
            problems.append(f"{preds} labels differ from the local scaffold test set")
            continue
        recorded = json.loads((run / "summary.json").read_text())["test"]["auroc"]
        rescored = roc_auc_score(saved["y"], saved["p"])
        if round(rescored, 4) != round(recorded, 4):
            problems.append(f"seed {seed}: checkpoint rescored on the local split gives "
                            f"AUROC {rescored:.4f}, its summary recorded {recorded:.4f}")
    return problems


def local_scaffold_split(data):
    import pandas as pd

    from src.dataset import split_dataset

    train, val, test = split_dataset(pd.read_csv(ROOT / data), "scaffold", require_holdout=True)
    return (len(train), len(val), len(test)), test["interaction"].to_numpy(dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tdc_drugbank_ddi_structkeyed.csv")
    ap.add_argument("--pharmagnn", default="runs_local/seeds_structkeyed")
    ap.add_argument("--kaggle_pharmagnn", default="runs_kaggle/seeds_structkeyed")
    ap.add_argument("--out", default="runs_local/scaffold_same_split_comparison.json")
    a = ap.parse_args()

    import rdkit

    sizes, y_local = local_scaffold_split(a.data)
    gnn, gnn_auprc, gnn_sizes, gnn_rdkit = pharmagnn_seed_aurocs(a.pharmagnn)
    if len(gnn) < 2:
        sys.exit(f"need at least 2 PharmaGNN seeds under {a.pharmagnn}, found {sorted(gnn)}")
    if gnn_sizes != {sizes}:
        sys.exit(f"PharmaGNN runs report split sizes {gnn_sizes}, local split is {sizes}")
    recorded = {v for v in gnn_rdkit if v is not None}
    if recorded - {rdkit.__version__}:
        sys.exit(f"PharmaGNN runs were cut by RDKit {sorted(recorded)}, this "
                 f"interpreter rebuilt the split with {rdkit.__version__}")
    problems = pharmagnn_test_set_mismatches(a.pharmagnn, gnn, y_local)
    if problems:
        sys.exit("cannot show PharmaGNN used the local test set:\n  " + "\n  ".join(problems))

    baselines = {}
    for name, (report, pred_dir, pattern) in BASELINES.items():
        per_seed = baseline_seed_aurocs(name, report)
        for seed in per_seed:
            pred = ROOT / pred_dir / pattern.format(seed=seed)
            if not pred.is_file():
                sys.exit(f"missing {pred}: cannot prove {name} seed {seed} used this test set")
            y_true = np.load(pred)["y_true"]
            if y_true.shape != y_local.shape or not np.array_equal(y_true, y_local):
                sys.exit(f"{pred} was scored on a different test set than the local split")
        baselines[name] = per_seed

    gnn_values = [gnn[s] for s in sorted(gnn)]
    kaggle, _, kaggle_sizes, kaggle_rdkit = pharmagnn_seed_aurocs(a.kaggle_pharmagnn)
    out = {
        "why": __doc__.strip().splitlines()[0],
        "rdkit": rdkit.__version__,
        "split_rows": dict(zip(("train", "val", "test"), sizes)),
        "test_set_identity": ("local scaffold y_true matches every baseline seed's saved y_true row for row; "
                              "every PharmaGNN checkpoint rescored on it matches its saved labels row for row "
                              "and reproduces its train-time AUROC to 4 dp"),
        "pharmagnn_rdkit_recorded": sorted(gnn_rdkit, key=str),
        "pharmagnn": {"source": a.pharmagnn, "per_seed_auroc": {str(s): round(v, 4) for s, v in sorted(gnn.items())},
                      "auroc": summarize(gnn_values),
                      # The manuscripts quote this beside the AUROC, so it has
                      # to come from the same artifact or it cannot be pinned.
                      "auprc": summarize([gnn_auprc[s] for s in sorted(gnn_auprc)]) if gnn_auprc else None},
        "pharmagnn_kaggle_split_reference": {
            "source": a.kaggle_pharmagnn,
            "split_rows": [dict(zip(("train", "val", "test"), s)) for s in sorted(kaggle_sizes)],
            "rdkit_recorded": sorted(kaggle_rdkit, key=str),
            "per_seed_auroc": {str(s): round(v, 4) for s, v in sorted(kaggle.items())},
            "auroc": summarize([kaggle[s] for s in sorted(kaggle)]) if kaggle else None,
            "note": "different test set; superseded for every scaffold comparison by the pharmagnn block",
        },
        "baselines": {},
    }
    for name, per_seed in baselines.items():
        values = [per_seed[s] for s in sorted(per_seed)]
        out["baselines"][name] = {"per_seed_auroc": {str(s): v for s, v in sorted(per_seed.items())},
                                  "auroc": summarize(values),
                                  "pharmagnn_minus_baseline": welch(gnn_values, values)}

    target = ROOT / a.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
