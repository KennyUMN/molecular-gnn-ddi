"""Shared preconditions for tests that need files `.gitignore` keeps out of git.

Audit 10.9. `data/*.csv`, `*.pt` and `*.onnx` are gitignored, so a fresh clone
has the code and every measurement JSON but none of the dataset or the
checkpoints. Measured on a binaries-absent copy of the tree, `make check` came
back with 9 failures and 8 collection errors — red output that reads like
broken code when the only thing missing is a 68 MB download.

Thirty-one tests already skipped correctly, so the convention existed; these
helpers put it in one place so the skip reason can name the command that fixes
it instead of each module inventing its own wording.

Deliberately `exists()` rather than an environment flag: a machine that has the
file must never be able to skip the test that reads it.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "tdc_drugbank_ddi.csv"
SERVED_CHECKPOINT = ROOT / "runs_kaggle" / "random" / "best_model.pt"

DATASET_HINT = (
    f"{DATASET.relative_to(ROOT)} is gitignored (68 MB); rebuild it with "
    "`python data/build_tdc_dataset.py` (needs PyTDC)"
)
CHECKPOINT_HINT = (
    f"{SERVED_CHECKPOINT.relative_to(ROOT)} is gitignored; train it with "
    "`python kaggle_train.py --split random --data data/tdc_drugbank_ddi.csv` "
    "or copy the Kaggle run artifacts into runs_kaggle/"
)

requires_dataset = pytest.mark.skipif(not DATASET.exists(), reason=DATASET_HINT)
requires_served_checkpoint = pytest.mark.skipif(
    not SERVED_CHECKPOINT.exists(), reason=CHECKPOINT_HINT)


def need_dataset():
    """Call from inside a fixture or helper, where a marker cannot reach."""
    if not DATASET.exists():
        pytest.skip(DATASET_HINT)


def skip_unless_model_backend(result):
    """Skip when the prediction did not come from the GNN.

    Audit 10.9 found seven guards written as
    `result["stage1_backend"] == "unavailable"`, which names the wrong
    sentinel: with the checkpoints absent but a curated rule matching the pair,
    `stage1_predict` (api/app.py:441) answers from the rule and reports
    `curated_fallback`. The guards therefore missed on a fresh clone and the
    tests failed on an assertion about calibration instead of skipping.

    Whitelisting `gnn*` rather than blacklisting the two known fallbacks keeps a
    future third fallback from reopening the same hole.
    """
    if result is None or not str(result.get("stage1_backend", "")).startswith("gnn"):
        backend = None if result is None else result.get("stage1_backend")
        pytest.skip(f"no GNN backend in this environment (backend={backend!r}); "
                    f"{CHECKPOINT_HINT}")


def need_checkpoints(*paths):
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"{CHECKPOINT_HINT}; missing: "
                    + ", ".join(str(p) for p in missing))
