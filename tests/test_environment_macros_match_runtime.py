"""The manuscript's RDKit version must match the one that builds the splits.

paper/jmir/numbers.tex states the pinned software environment, and one entry in
it is load-bearing rather than decorative: Murcko scaffold perception changes
between RDKit releases, so a clone running a different RDKit reproduces a
different scaffold partition than the one every scaffold number in the paper
was measured on. The other versions are reported for provenance and are only
checked for presence, because a reader's PyTorch build does not move a metric.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
BUILDER = ROOT / "paper" / "jmir" / "build_jmir_docx.py"

PROVENANCE_MACROS = (
    "envPython", "envTorchLocal", "envTorchGpu", "envOnnxRuntime", "envNumpy",
    "envSklearn", "envScipy", "envXgboost", "envCpu", "envCores",
    "envTorchThreads", "envOs", "envH2hWallSec",
)


def _macro(name: str) -> str:
    match = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", NUMBERS.read_text(encoding="utf-8"))
    assert match, f"\\{name} is missing from {NUMBERS.relative_to(ROOT)}"
    return match.group(1)


def test_the_stated_rdkit_version_is_the_installed_one():
    rdkit = pytest.importorskip("rdkit", reason="RDKit absent; nothing to compare the manuscript against")
    assert _macro("envRdkit") == rdkit.__version__, (
        f"paper/jmir/numbers.tex states RDKit {_macro('envRdkit')} but this environment runs "
        f"{rdkit.__version__}; Murcko scaffold perception differs between releases, so either "
        "the splits were rebuilt under a new RDKit and every scaffold number needs rescoring, "
        "or the manuscript macro is stale."
    )


@pytest.mark.parametrize("macro", PROVENANCE_MACROS)
def test_every_environment_macro_is_populated(macro):
    assert _macro(macro).strip(), f"\\{macro} is empty"


def test_the_environment_paragraph_consumes_the_macros():
    """A macro nobody prints is provenance that never reaches a reader."""
    source = BUILDER.read_text(encoding="utf-8")
    for macro in PROVENANCE_MACROS + ("envRdkit",):
        assert f"N['{macro}']" in source, f"{macro} is defined but never printed by the manuscript builder"
