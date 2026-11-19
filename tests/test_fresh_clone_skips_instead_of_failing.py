"""A clone without the gitignored binaries must skip, never fail.

Audit 10.9. `data/*.csv`, `*.pt` and `*.onnx` are gitignored, so a fresh clone
has every measurement JSON but neither the 68 MB dataset nor the checkpoints.
Measured on a tree built from `git ls-files` plus the untracked-but-not-ignored
files, the suite came back 547 passed, 31 skipped, 3 failed, 2 errors; after the
fix, 542 passed, 41 skipped, 0 failed.

The three failures all had the same cause, and it is the cause worth pinning:
seven guards were written as

    if result is None or result["stage1_backend"] == "unavailable":
        pytest.skip(...)

`"unavailable"` is only what `stage1_predict` (api/app.py:441) reports when no
curated rule matches either. With the checkpoints absent and a rule matching,
it answers from the rule and reports `curated_fallback`, so the guard missed and
the test failed on an assertion about calibration — output that reads like a
broken model when the only thing missing is a download.

Expressed as a text check rather than a run of the whole suite in a clean tree:
a recursive pytest would cost a minute per invocation, and the defect is a
sentinel name, which text can see.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
HELPER = TESTS / "_artifacts.py"
# The sentinel that does not mean "no model": api/app.py returns it only when
# the curated table has nothing either.
WRONG_SENTINEL = '"stage1_backend"] == "unavailable"'


def test_the_shared_helper_exists():
    assert HELPER.exists(), (
        "tests/_artifacts.py holds the single definition of the skip reasons; "
        "without it each module invents its own wording again"
    )


def test_no_test_skips_on_the_wrong_sentinel():
    offenders = []
    for path in sorted(TESTS.glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            if WRONG_SENTINEL in line and "skip_unless_model_backend" not in text:
                offenders.append(f"{path.name}:{number}")
    assert not offenders, (
        "these guards treat 'unavailable' as the only no-model sentinel and "
        "will fail rather than skip on a fresh clone, because a matching "
        "curated rule makes the backend 'curated_fallback'; call "
        "`skip_unless_model_backend(result)` from tests/_artifacts.py instead: "
        + ", ".join(offenders)
    )


def test_the_helper_whitelists_rather_than_blacklists():
    """A blacklist of known fallbacks reopens the hole on the next fallback."""
    text = HELPER.read_text(encoding="utf-8")
    assert 'startswith("gnn")' in text, (
        "skip_unless_model_backend must accept only gnn* backends; naming the "
        "fallbacks instead lets a future third fallback slip through"
    )


def test_the_skip_reasons_name_a_command_the_reader_can_run():
    text = HELPER.read_text(encoding="utf-8")
    assert "data/build_tdc_dataset.py" in text
    assert "kaggle_train.py" in text


def test_the_preconditions_are_file_existence_not_an_environment_flag():
    """A machine that has the file must not be able to skip the test."""
    text = HELPER.read_text(encoding="utf-8")
    assert "exists()" in text
    for flag in ("os.environ", "getenv", "environb"):
        assert flag not in text, (
            f"{flag}: an env flag would let a configured CI skip the "
            "measurements silently. The prose word 'environment' is fine; the "
            "lookup is not."
        )
