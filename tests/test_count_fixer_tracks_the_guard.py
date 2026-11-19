"""The tool that fixes advertised counts must cover what the guard checks.

tests/test_advertised_test_count.py tells you which documents are stale. Fixing
them used to be two throwaway scripts in a scratchpad, each carrying its own
hand-written list of files and phrases. That is the same defect the guard exists
to catch, one level up: a site the list forgot stayed stale, and a restart wiped
the scripts entirely, so the next person re-derived the list by eye.

tools/sync_advertised_test_count.py imports the guard and reuses its map,
pattern, sweep and quotation markers. These tests pin that reuse, so the tool
cannot drift into keeping a private list of its own.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "sync_advertised_test_count.py"

sys.path.insert(0, str(ROOT / "tests"))
import test_advertised_test_count as guard  # noqa: E402

# Names the tool must take from the guard rather than restate.
BORROWED_NAMES = (
    "ADVERTISED",
    "COUNT_CLAIM",
    "IGNORED_NUMBERS",
    # The exemption rule is borrowed whole rather than the marker list and the
    # window separately: a fixer that reimplemented the rule could rewrite a
    # number a document quotes on purpose and destroy the retraction.
    "_quotation_window",
    "_swept_files",
    "_collected_test_count",
)


def _tool_source():
    return TOOL.read_text(encoding="utf-8")


def test_the_fixer_exists_and_is_in_the_repository():
    """A scratchpad script does not survive a restart; a repo tool does."""
    assert TOOL.exists(), (
        "tools/sync_advertised_test_count.py is missing. Without it the fix "
        "for a count-drift failure is hand-written again every time."
    )


def test_the_fixer_imports_the_guard():
    tree = ast.parse(_tool_source())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "test_advertised_test_count" in imported, (
        "the fixer must import the guard module so the two cannot disagree "
        f"about which files state a suite size; it imports {sorted(imported)}"
    )


def test_the_fixer_reads_every_borrowed_name_from_the_guard():
    source = _tool_source()
    missing = [name for name in BORROWED_NAMES if f"guard.{name}" not in source]
    assert not missing, (
        "the fixer must take these from the guard instead of restating them: "
        f"{missing}"
    )


def test_the_fixer_keeps_no_hardcoded_list_of_documents():
    """A literal path in the fixer is a site list reappearing by the back door."""
    source = _tool_source()
    # Allow the tool's own docstring usage examples and its own path.
    code_lines = [
        line for line in source.splitlines()
        if not line.lstrip().startswith("#")
    ]
    body = "\n".join(code_lines)
    body = body.split('"""', 2)[-1] if body.count('"""') >= 2 else body
    offenders = re.findall(
        r"[\"'][^\"'\n]*(?:\.md|\.html|\.ipynb)[\"']", body
    )
    assert not offenders, (
        "the fixer names documents directly, which is the hand-written list "
        f"the guard exists to make unnecessary: {offenders}"
    )


def test_a_dry_run_reports_nothing_to_change_when_the_suite_matches():
    """Guard green and fixer idle must mean the same thing.

    If the fixer still finds work while the guard passes, one of them reads a
    file the other does not, and the next drift gets fixed only half way.
    """
    result = subprocess.run(
        [sys.executable, str(TOOL), "--dry-run", str(guard._collected_test_count())],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    match = re.search(r"(\d+) claim\(s\) to update", result.stdout)
    assert match, f"unexpected tool output:\n{result.stdout[-2000:]}"
    pending = int(match.group(1))
    assert pending == 0, (
        "the guard passes but the fixer would still rewrite "
        f"{pending} claim(s):\n{result.stdout[-2000:]}"
    )
