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
import subprocess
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


# A clone has the code and every tracked measurement JSON, but none of the
# gitignored inputs those measurements were built from, and no record of when
# anything was written. The two helpers below keep the provenance guards that
# read either one from reporting a clean clone as broken code. Measured on a
# clone of this tree, they are the difference between 7 red tests and 0.
CHECKOUT_WRITE_SKEW_SECONDS = 5.0


def _rel(path) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _git(*args, stdin: str | None = None):
    """Run git at ROOT. Returns None when git cannot answer, so callers stay strict."""
    try:
        done = subprocess.run(
            ("git",) + args, cwd=ROOT, input=stdin,
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done


def need_sources(*paths) -> list[Path]:
    """Return the inputs that are present, failing on any tracked one that is gone.

    The freshness guards each assert that every file an artifact was built from
    still exists, so a deleted input cannot make the staleness comparison
    vacuously pass. On a fresh clone the datasets and checkpoints are absent by
    design, which turned a 68 MB download into 5 red tests. Asks git which paths
    are ignored instead of matching patterns here; a path git tracks and that is
    genuinely gone still fails the assertion.

    Returns the present subset rather than skipping outright, because these
    guards each hang 10 to 20 tracked prediction files behind one ignored CSV,
    and skipping on that CSV would stop checking all of them. Skips only when no
    input is left to compare.
    """
    present = [Path(p) for p in paths if Path(p).is_file()]
    missing = [Path(p) for p in paths if not Path(p).is_file()]
    if missing:
        rels = [_rel(p) for p in missing]
        done = _git("check-ignore", "--stdin", stdin="\n".join(rels))
        # check-ignore exits 1 when nothing matched, which is an answer, not a failure.
        answered = done is not None and done.returncode in (0, 1)
        reported = {line.strip() for line in done.stdout.splitlines()} if answered else set()
        tracked_and_gone = [r for r in rels if r not in reported]
        assert not tracked_and_gone, (
            f"source files the artifact was built from are gone: {tracked_and_gone}")
    if not present:
        pytest.skip("every input is absent because .gitignore keeps it out of git; "
                    "rebuild or download them to run this")
    return present


def checkout_write_skew(*paths) -> float:
    """Seconds an artifact may lag its sources before it counts as stale.

    Normally zero: a regenerated input must leave its artifact behind. But
    `git checkout` writes a tree in alphabetical order, so a fresh clone stamps
    `data/` milliseconds before `runs_local/` and `runs_local/` before `tools/`
    (measured on a clone of this tree: 20 ms), which two guards read as a stale
    artifact. When git reports every path byte-identical to HEAD, no input has
    been regenerated since the commit and those timestamps are only checkout's
    write order, so the ordering within one window carries no information.
    Regenerating a *tracked* input makes it dirty, which drops the allowance
    back to zero and leaves the guard exactly as strict as it was written to be.
    `git status` says nothing about an ignored input, so for those the allowance
    stays at 5 s and a regeneration finishing within 5 s of its artifact is not
    caught; anything later still is.
    """
    done = _git("status", "--porcelain", "--", *[_rel(p) for p in paths])
    if done is None or done.returncode != 0:
        return 0.0
    return 0.0 if done.stdout.strip() else CHECKOUT_WRITE_SKEW_SECONDS
