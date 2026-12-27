"""The structure-keyed blend artifact must still describe the runs it summarises.

`runs_local/structkeyed_scaffold_blend.json` backs the sentence in Representation
Complementarity that answers the obvious reviewer question: the manuscript's
ensemble numbers come from the twin-clean TDC checkpoints, so does the
complementarity survive the structure-keyed rebuild? The manuscript prints the
stored numbers, so a stale artifact silently publishes an old answer.

Checked here: the artifact is younger than the data and prediction files behind
it, its per-seed PharmaGNN AUROCs still agree with the same-split comparison the
head-to-head section is built on, and its bag and blend arithmetic is
reproducible from the saved prediction files (recomputed from the npz label
vectors, which the generator already verified row for row against the live
split, so no RDKit split rebuild is needed here).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from _artifacts import checkout_write_skew, need_sources

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_structkeyed_blend.py"
ARTIFACT = ROOT / "runs_local" / "structkeyed_scaffold_blend.json"
SAME_SPLIT = ROOT / "runs_local" / "scaffold_same_split_comparison.json"

REGENERATE = ".venv/bin/python scripts/audit_structkeyed_blend.py"
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the local scaffold sweep is "
           f"not in this clone); regenerate it with `{REGENERATE}`")


def _load_script():
    spec = importlib.util.spec_from_file_location("audit_structkeyed_blend", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()
audit = script.load_module(script.ACYCLIC_AUDIT)
MODELS = ("pharmagnn", "ecfp4_xgboost")


@pytest.fixture(scope="module")
def blend():
    if not ARTIFACT.is_file():
        pytest.skip(MISSING)
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictions():
    """Label and probability vectors per model, straight from the saved npz files."""
    out = {}
    for model in MODELS:
        paths, y_key, p_key = audit.PRED_SOURCES[model]
        per_seed = {}
        for seed, path in sorted(paths.items()):
            if not path.is_file():
                pytest.skip(f"missing predictions for {model} seed {seed}: {path}")
            npz = np.load(path, allow_pickle=True)
            per_seed[int(seed)] = (npz[y_key].astype(float), npz[p_key].astype(float))
        out[model] = per_seed
    return out


def _sources() -> list[Path]:
    paths = [audit.DATA]
    for model in MODELS:
        per_seed, _, _ = audit.PRED_SOURCES[model]
        paths.extend(per_seed.values())
    # Every source the script treats as mandatory must exist, or the
    # freshness check below would silently pass on a deleted input.
    # Returns only the present ones, so one gitignored dataset being
    # absent does not stop the per-seed prediction files being checked.
    return need_sources(*paths)


def test_artifact_is_newer_than_its_sources(blend):
    sources = _sources()
    stamp = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, *sources)
    stale = [str(p.relative_to(ROOT)) for p in sources if p.stat().st_mtime > stamp]
    assert not stale, (f"{ARTIFACT.relative_to(ROOT)} is older than {stale}; "
                       f"regenerate it with `{REGENERATE}`")


def test_fold_shape_and_seed_coverage(blend, predictions):
    assert blend["test_rows"] == 8873
    assert blend["test_positives"] == 4434
    assert blend["blend_weight"] == 0.5
    assert blend["resamples"] >= 2000
    for model in MODELS:
        assert blend["seeds_per_model"][model] == sorted(predictions[model])
        assert len(predictions[model]) == 5


def test_every_seed_shares_one_label_vector(predictions):
    reference = None
    for model, per_seed in predictions.items():
        for seed, (y, _) in per_seed.items():
            if reference is None:
                reference = y
            assert np.array_equal(y, reference), (
                f"{model} seed {seed} is scored on a different row order; "
                "the bag average would mix pairs")


def test_per_seed_aurocs_match_the_same_split_comparison(blend):
    if not SAME_SPLIT.is_file():
        pytest.skip(f"{SAME_SPLIT.relative_to(ROOT)} absent")
    same = json.loads(SAME_SPLIT.read_text(encoding="utf-8"))
    recorded = {str(k): round(float(v), 4)
                for k, v in same["pharmagnn"]["per_seed_auroc"].items()}
    assert blend["per_seed_auroc"]["pharmagnn"] == recorded


def test_bag_and_blend_metrics_are_reproducible(blend, predictions):
    labels = next(iter(predictions["pharmagnn"].values()))[0]
    bags = {model: np.mean([p for _, p in per_seed.values()], axis=0)
            for model, per_seed in predictions.items()}
    expected = {
        "pharmagnn_bag": bags["pharmagnn"],
        "xgb_bag": bags["ecfp4_xgboost"],
        "blend": 0.5 * bags["pharmagnn"] + 0.5 * bags["ecfp4_xgboost"],
    }
    for name, probs in expected.items():
        stored = blend["bag_metrics"][name]
        assert stored["auroc"] == pytest.approx(roc_auc_score(labels, probs), abs=5e-5)
        assert stored["auprc"] == pytest.approx(average_precision_score(labels, probs), abs=5e-5)
        assert stored["brier"] == pytest.approx(np.mean((probs - labels) ** 2), abs=5e-5)


def test_blend_beats_both_bags_and_intervals_agree(blend):
    metrics = blend["bag_metrics"]
    assert metrics["blend"]["auroc"] > metrics["pharmagnn_bag"]["auroc"]
    assert metrics["blend"]["auroc"] > metrics["xgb_bag"]["auroc"]
    assert metrics["blend"]["brier"] < metrics["pharmagnn_bag"]["brier"]
    for key, bag in (("vs_pharmagnn_bag", "pharmagnn_bag"), ("vs_xgb_bag", "xgb_bag")):
        gain = blend["blend_gain"][key]
        assert gain["difference"] == pytest.approx(
            metrics["blend"]["auroc"] - metrics[bag]["auroc"], abs=1e-4)
        low, high = gain["ci95_lo"], gain["ci95_hi"]
        assert low < high
        assert low <= gain["difference"] <= high


def test_error_correlation_is_a_correlation(blend):
    assert 0.0 < blend["error_correlation"] < 1.0
