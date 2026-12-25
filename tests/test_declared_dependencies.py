"""Every third-party module the repository imports must be declared in a
requirements file.

The audit found 16 PDF generators importing `reportlab`, 3 deck builders
importing `pptx`, 3 scripts importing `pymupdf`/`fitz` and one importing
`playwright`, none of which appeared in any requirements file. A fresh clone
that followed the documented install instructions could run the model but
could not regenerate a single deliverable, and the failure surfaced only as
`ModuleNotFoundError` deep inside a report build.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {
    ".venv",
    ".git",
    "node_modules",
    "build",
    ".serena",
    ".impeccable",
    "__pycache__",
    "runs_kaggle",
    "runs2",
    "archive",
}

# Import names that differ from their distribution name on PyPI.
MODULE_TO_DISTRIBUTION = {
    "sklearn": "scikit-learn",
    "tdc": "pytdc",
    "fitz": "pymupdf",
    "pptx": "python-pptx",
    "docx": "python-docx",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "PIL": "pillow",
}

# Modules provided by this repository rather than by a package.
LOCAL_PACKAGES = {"src", "api", "data", "tests", "paper", "docs"}


def _git_visible_python_files() -> list[Path] | None:
    """Python files a fresh clone would receive, or None when git cannot answer.

    Gitignored scratch directories (local deck experiments, scraped assets) ship
    with nobody, so an import of theirs cannot be a missing dependency for
    anyone but their author. Untracked-but-not-ignored files are included: they
    are about to become part of the clone.
    """
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard", "--", "*.py"],
            capture_output=True, text=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    paths = [REPO_ROOT / name for name in done.stdout.split("\0") if name]
    visible = [
        p for p in paths
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    return visible or None


def _python_files() -> list[Path]:
    visible = _git_visible_python_files()
    if visible is not None:
        return visible
    files = []
    for path in REPO_ROOT.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


def _repo_module_names() -> set[str]:
    """Modules satisfied by a .py file in this repository.

    Tests and generators import repo-root (and archived generator) helpers such
    as `train`, `validate_twosides`, and `generate_threshold_validation_pdf`
    after extending sys.path, so any .py stem in the repo tree is local, not a
    missing third-party dependency.
    """
    names = {p.stem for p in _python_files()}
    archive_dir = REPO_ROOT / "archive"
    if archive_dir.is_dir():
        names.update(p.stem for p in archive_dir.rglob("*.py"))
    return names


def _top_level_imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _declared_distributions() -> set[str]:
    declared: set[str] = set()
    for req in sorted(REPO_ROOT.glob("requirements*.txt")):
        for raw in req.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            name = re.split(r"[<>=!\[;\s]", line, maxsplit=1)[0]
            if name:
                declared.add(name.strip().lower().replace("_", "-"))
    return declared


def test_requirements_files_exist() -> None:
    assert sorted(p.name for p in REPO_ROOT.glob("requirements*.txt")), (
        "no requirements file found at the repository root"
    )


def test_every_third_party_import_is_declared() -> None:
    declared = _declared_distributions()
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    repo_modules = _repo_module_names()
    undeclared: dict[str, str] = {}

    for path in _python_files():
        for module in _top_level_imports(path):
            if module in stdlib or module in LOCAL_PACKAGES or module in repo_modules:
                continue
            distribution = MODULE_TO_DISTRIBUTION.get(module, module)
            if distribution.lower().replace("_", "-") in declared:
                continue
            undeclared.setdefault(
                distribution, str(path.relative_to(REPO_ROOT))
            )

    assert not undeclared, "undeclared third-party dependencies: " + ", ".join(
        f"{dist} (e.g. {where})" for dist, where in sorted(undeclared.items())
    )
