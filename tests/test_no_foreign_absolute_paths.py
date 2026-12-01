"""Build scripts must not hardcode a path belonging to another machine or tool.

Four generators used to copy their output into
/Users/kennyvws/.gemini/antigravity-cli/brain/<uuid>/, a per-session scratch
directory owned by a different CLI. That directory no longer exists, so each
script crashed on its final line after doing all its real work, and on any other
machine it never existed at all. The mirror is now opt-in through
PHARMAGNN_MIRROR_DIR, and this test keeps the pattern from coming back.
"""
import ast
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".venv", ".git", "node_modules", "__pycache__", "htmlcov",
             ".serena", ".impeccable"}

# A path under a developer's home that is NOT this repository. The repo's own
# absolute paths are a separate (lesser) style issue; a foreign tool's session
# directory is a hard portability break.
FOREIGN = re.compile(
    r"""['"](/Users/[^/'"]+/(?!projects/molecular-gnn-ddi)[^'"]*|/home/[^'"]*)['"]"""
)
ALLOWED_HOME_PREFIXES = ("/Users/kennyvws/Downloads",)


def _python_files():
    for path in ROOT.rglob("*.py"):
        if SKIP_DIRS & set(path.parts):
            continue
        yield path


def test_no_script_hardcodes_a_foreign_home_path():
    offenders = []
    for path in _python_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in FOREIGN.finditer(text):
            value = match.group(1)
            if value.startswith(ALLOWED_HOME_PREFIXES):
                continue
            line = text[: match.start()].count("\n") + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line} -> {value}")
    assert not offenders, (
        "hardcoded foreign absolute paths break these scripts on every other "
        "machine:\n" + "\n".join(offenders)
    )


@pytest.mark.parametrize("script", [
    "archive/generators/generate_pdf_report.py",
    "archive/generators/build_full_zip.py",
    "archive/generators/update_submission_zip.py",
    "archive/generators/generate_table_only_pdf.py",
])
def test_mirror_helper_is_opt_in_and_tolerates_a_missing_target(script):
    """`_mirror` must be a no-op when PHARMAGNN_MIRROR_DIR is unset or bogus."""
    source = (ROOT / script).read_text(encoding="utf-8")
    tree = ast.parse(source)
    func = next(
        (n for n in tree.body
         if isinstance(n, ast.FunctionDef) and n.name == "_mirror"),
        None,
    )
    assert func is not None, f"{script} lost its _mirror helper"

    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), script, "exec"),
         namespace)
    mirror = namespace["_mirror"]

    saved = os.environ.pop("PHARMAGNN_MIRROR_DIR", None)
    try:
        assert mirror(__file__) is False
        os.environ["PHARMAGNN_MIRROR_DIR"] = "/nonexistent/mirror/target"
        assert mirror(__file__) is False
    finally:
        os.environ.pop("PHARMAGNN_MIRROR_DIR", None)
        if saved is not None:
            os.environ["PHARMAGNN_MIRROR_DIR"] = saved


def test_mirror_actually_copies_when_the_target_exists(tmp_path):
    source = (ROOT / "archive/generators/generate_pdf_report.py").read_text(encoding="utf-8")
    func = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "_mirror")
    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "x", "exec"), namespace)

    payload = tmp_path / "artifact.pdf"
    payload.write_bytes(b"%PDF-1.4 stub")
    dest = tmp_path / "mirror"
    dest.mkdir()

    saved = os.environ.get("PHARMAGNN_MIRROR_DIR")
    os.environ["PHARMAGNN_MIRROR_DIR"] = str(dest)
    try:
        assert namespace["_mirror"](str(payload)) is True
        assert (dest / "artifact.pdf").read_bytes() == b"%PDF-1.4 stub"
        assert namespace["_mirror"](str(payload), "renamed.pdf") is True
        assert (dest / "renamed.pdf").exists()
    finally:
        os.environ.pop("PHARMAGNN_MIRROR_DIR", None)
        if saved is not None:
            os.environ["PHARMAGNN_MIRROR_DIR"] = saved
