"""Single source of split metrics for every PDF/deck generator.

`runs_kaggle/<split>/summary.json` was written before `_merge_structural_twins`
(src/dataset.py:139) removed the cold-start structural-twin leak. Its cold-start
entry still reports AUROC 0.7623 on a 3,493-row test set that held 160 pairs
sharing a canonical structure with a training drug. Every generator that reads
summary.json directly therefore republishes a retracted number.

`runs_kaggle/audit_rescored_metrics.json` holds the same checkpoints re-scored on
the splits as they exist now (cold-start 0.7590 on 3,333 rows). Prefer it, and
fall back to the raw summaries only when it is missing.

Single-seed figures. Architecture-level claims must not use them at all: call
`load_seed_variance()` for the retraining sweep of 19 Nov 2026 (cold-start
0.7340 +- 0.0187 and scaffold 0.6693 +- 0.0281 over five seeds, random
0.9640 +- 0.0007 over three). `load_split_metrics()` stays single-seed because
the artifact-level numbers it feeds — ONNX sizes, latency, calibration fitted
against the served checkpoint — belong to one checkpoint and would be wrong as
a mean over seeds.
"""
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = ("random", "scaffold", "cold_start")
RESCORED_PATH = os.path.join(PROJECT_ROOT, "runs_kaggle",
                             "audit_rescored_metrics.json")


def raw_summary(split):
    """The original Kaggle run summary, including artifact sizes and history."""
    path = os.path.join(PROJECT_ROOT, "runs_kaggle", split, "summary.json")
    with open(path) as handle:
        return json.load(handle)


def load_split_metrics():
    """Return {split: metrics dict} with AUROC/AUPRC/accuracy/f1 per split."""
    try:
        with open(RESCORED_PATH) as handle:
            return dict(json.load(handle)["splits"])
    except (OSError, KeyError, ValueError):
        return {split: raw_summary(split)["test"] for split in SPLITS}


SEED_VARIANCE_PATH = os.path.join(PROJECT_ROOT, "runs_kaggle",
                                  "seed_variance.json")
STRUCTURE_KEYED_VARIANCE_PATH = os.path.join(
    PROJECT_ROOT, "runs_kaggle", "seed_variance_structkeyed.json")


def load_seed_variance(structure_keyed=False):
    """Return {split: {metric: {mean, sd, n, ...}}} from the retraining sweep.

    This is the source for every architecture-level claim: a mean with its own
    standard deviation and seed count, so a generator cannot quote a spread the
    sweep never measured. Pass structure_keyed=True for the rebuilt table of
    AUDIT_REPORT.md section 2.4; that table is not the project's headline yet,
    so it is opt-in rather than the default.

    Raises rather than falling back: a generator that silently prints
    single-seed numbers where mean +- sd was intended is the exact failure
    priority item 8 exists to prevent.
    """
    path = STRUCTURE_KEYED_VARIANCE_PATH if structure_keyed else SEED_VARIANCE_PATH
    with open(path) as handle:
        return json.load(handle)


def format_mean_sd(entry, digits=4, percent=False):
    """'mean +- sd' for one metric entry, marking a lone run as such."""
    mean, sd, n = entry["mean"], entry["sd"], entry["n"]
    if percent:
        text = f"{mean * 100:.2f}% +- {sd * 100:.2f}"
    else:
        text = f"{mean:.{digits}f} +- {sd:.{digits}f}"
    return text if n > 1 else f"{text} (1 seed)"
