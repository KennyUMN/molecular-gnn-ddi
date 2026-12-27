"""A reviewer's fresh clone must come back green, and still catch a stale artifact.

The provenance guards in `tests/test_*_is_live.py` read two things a clone does
not carry: the gitignored datasets and checkpoints the measurement JSONs were
built from, and timestamps that say when each file was written. Measured on a
clone of this tree at 8d9dc2d, that cost 7 failures out of 1054 after
`make submission` -- five guards hard-asserting on a 68 MB download that is
absent by design, and two reading `git checkout`'s alphabetical write order
(20 ms between `runs_local/` and `tools/`) as a regenerated input.

A JMIR reviewer follows the Data Availability statement, clones the repository
and runs `make check`, so red output there reads as broken code. These tests
pin both halves of the fix in `tests/_artifacts.py`: absent *gitignored* inputs
skip, absent *tracked* inputs still fail, and the timestamp allowance is zero
for anything git reports as locally modified.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from _artifacts import CHECKOUT_WRITE_SKEW_SECONDS, ROOT, checkout_write_skew, need_sources


def test_absent_gitignored_inputs_skip_instead_of_failing():
    """`data/*.csv` is gitignored, so a clone legitimately has none of it."""
    absent = ROOT / "data" / "a_gitignored_name_no_clone_would_carry.csv"
    assert not absent.exists(), "fixture path must not exist"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(absent)], cwd=ROOT)
    assert ignored.returncode == 0, (
        f"{absent.relative_to(ROOT)} is no longer gitignored, so this test "
        "proves nothing; pick another ignored path")
    # pytest.skip.Exception derives from BaseException, so it must be named
    # outright; pytest.raises(Exception) lets it through and skips this test.
    with pytest.raises(pytest.skip.Exception, match="keeps it out of git"):
        need_sources(absent)


def test_one_absent_ignored_input_still_leaves_the_others_checked():
    """These guards hang 10 to 20 tracked prediction files behind one ignored CSV.

    Skipping outright on that CSV stopped checking all of them, so an edited
    tracked input with no regenerated artifact would have gone green.
    """
    absent = ROOT / "data" / "a_gitignored_name_no_clone_would_carry.csv"
    present = ROOT / "paper" / "jmir" / "numbers.tex"
    assert need_sources(absent, present) == [present]


def test_an_absent_tracked_input_still_fails():
    """The guard exists so a deleted input cannot make a staleness check vacuous."""
    tracked = ROOT / "paper" / "jmir" / "a_tracked_name_that_is_gone.tex"
    assert not tracked.exists()
    assert subprocess.run(["git", "check-ignore", "-q", str(tracked)],
                          cwd=ROOT).returncode != 0, "fixture must not be gitignored"
    with pytest.raises(AssertionError, match="are gone"):
        need_sources(tracked)


def test_present_inputs_neither_skip_nor_fail():
    need_sources(ROOT / "paper" / "jmir" / "numbers.tex", ROOT / "README.md")


def test_the_timestamp_allowance_follows_what_git_reports(monkeypatch):
    """Zero for a modified input, the checkout window for a pristine one.

    Driven through a stubbed git rather than the real working tree: keying it to
    whether numbers.tex happens to be dirty meant the test skipped on every clean
    checkout, so a `checkout_write_skew` that always returned 5.0 would have
    passed the suite from the commit onwards.
    """
    import _artifacts

    class _Done:
        def __init__(self, stdout):
            self.returncode = 0
            self.stdout = stdout

    monkeypatch.setattr(_artifacts, "_git", lambda *a, **k: _Done(" M paper/jmir/numbers.tex\n"))
    assert _artifacts.checkout_write_skew(ROOT / "paper" / "jmir" / "numbers.tex") == 0.0

    monkeypatch.setattr(_artifacts, "_git", lambda *a, **k: _Done(""))
    assert _artifacts.checkout_write_skew(ROOT / "paper" / "jmir" / "numbers.tex") == (
        CHECKOUT_WRITE_SKEW_SECONDS)

    monkeypatch.setattr(_artifacts, "_git", lambda *a, **k: _Done.__new__(_Done) or None)
    # A non-zero git exit must not hand out the allowance either.
    class _Failed:
        returncode = 128
        stdout = ""
    monkeypatch.setattr(_artifacts, "_git", lambda *a, **k: _Failed())
    assert _artifacts.checkout_write_skew(ROOT / "paper" / "jmir" / "numbers.tex") == 0.0


def test_the_allowance_covers_a_checkout_write_window_but_not_a_rerun():
    """Wide enough for alphabetical write order, far short of any real rerun."""
    assert 1.0 <= CHECKOUT_WRITE_SKEW_SECONDS <= 30.0


def test_an_unreadable_repo_keeps_the_guards_strict(monkeypatch):
    """With git unavailable the helpers must not hand out a free pass."""
    import _artifacts

    monkeypatch.setattr(_artifacts, "_git", lambda *a, **k: None)
    assert _artifacts.checkout_write_skew(ROOT / "README.md") == 0.0
    with pytest.raises(AssertionError, match="are gone"):
        _artifacts.need_sources(ROOT / "data" / "absent_while_git_is_unreadable.csv")


def _live_guards() -> list[Path]:
    """Every `*_is_live` and `*_are_live` module. The narrower `test_*_is_live.py`
    glob silently excluded test_external_gate_cis_are_live.py, one of the guards
    this fix exists for."""
    found = sorted(Path(ROOT / "tests").glob("test_*live.py"))
    assert (ROOT / "tests" / "test_external_gate_cis_are_live.py") in found
    assert len(found) >= 8, f"only {len(found)} live guards matched; check the glob"
    return found


def test_no_live_guard_hard_asserts_on_a_gitignored_input():
    """Every pattern this fix replaced must stay gone, not just the first one."""
    banned = (
        'assert not missing, f"source files the artifact was built from are gone',
        "assert source.is_file(), source",
        "assert path.is_file(), rel",
    )
    offenders = {}
    for path in _live_guards():
        text = path.read_text(encoding="utf-8")
        hits = [b for b in banned if b in text]
        if hits:
            offenders[path.name] = hits
    assert not offenders, (
        "these guards still fail instead of skipping when a gitignored input is "
        f"absent; call need_sources() instead: {offenders}")


def test_every_timestamp_guard_routes_through_the_helpers():
    """A new guard that compares mtimes directly would reopen the clone failures."""
    stragglers = [
        path.name for path in _live_guards()
        if "st_mtime" in path.read_text(encoding="utf-8")
        and "checkout_write_skew(" not in path.read_text(encoding="utf-8")
    ]
    assert not stragglers, (
        "these guards compare timestamps without allowing for git checkout's write "
        f"order, so they fail on a fresh clone: {stragglers}")


def test_the_submission_package_guards_key_off_a_generated_deliverable():
    """`submission_package/` exists in a clone, so its presence proves nothing.

    `SUBMISSION_FORM.md` is tracked and every other upload is generated and
    gitignored, so a module-level `PKG_DIR.is_dir()` guard never fired and six
    guards failed on a clone that had simply not run `make submission` yet.
    """
    pkg = ROOT / "paper" / "jmir" / "submission_package"
    tracked = subprocess.run(["git", "ls-files", "--", str(pkg)],
                             cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert tracked == ["paper/jmir/submission_package/SUBMISSION_FORM.md"], (
        "the set of tracked files under submission_package/ changed; recheck what the "
        f"module-level skip should key off: {tracked}")
    guard = (ROOT / "tests" / "test_submission_package_is_current.py").read_text(encoding="utf-8")
    assert "if not PKG_DIR.is_dir():" not in guard, (
        "the directory-presence guard is back; key the skip to a generated deliverable")
    assert "allow_module_level=True" not in guard, (
        "a module-level skip stops collection, which hides eight tests from the "
        "suite-size guard on a fresh clone; use pytestmark instead")
    assert "pytestmark = pytest.mark.skipif(" in guard and "not MANUSCRIPT.is_file()," in guard
