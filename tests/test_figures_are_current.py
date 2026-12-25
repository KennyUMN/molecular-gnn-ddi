"""The shipped JMIR figures must still be the ones the artifacts imply.

scripts/generate_scientific_reports_figures.py reads every performance number
from the runs_* JSON artifacts and renders byte-reproducible PNGs directly into
paper/jmir/, so a figure that no longer matches a fresh render is a figure
quoting superseded numbers. That happened on Dec 20, 2026: after the 2xT4
parity rerun, fig2 shipped five-seed bars under a hardcoded "n=3" legend, and
nothing caught it because no test had ever rendered the figures.

Rendering all four panels costs about 3 s, so this guard renders instead of
comparing mtimes - the question is whether the pixels agree, not whether a
timestamp moved.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "generate_scientific_reports_figures.py"
SOURCE_DIR = ROOT / "paper" / "jmir"
FIGURES = (
    "fig1_dataset_shortcut_and_splits.png",
    "fig2_head_to_head_and_complementarity.png",
    "fig3_xai_dissociation_and_edge.png",
    "fig4_external_gates_and_mimic_audit.png",
)
REGENERATE = ".venv/bin/python scripts/generate_scientific_reports_figures.py"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_script():
    """The generator itself, so the figure list is never duplicated here."""
    spec = importlib.util.spec_from_file_location("generate_sr_figures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    """Render every panel into a temp directory and leave the tree untouched."""
    pytest.importorskip("matplotlib")
    module = _load_script()
    out = tmp_path_factory.mktemp("figures")
    module.OUT_DIR = out
    for render in (module.make_fig1, module.make_fig2,
                   module.make_fig3, module.make_fig4):
        try:
            render()
        except FileNotFoundError as missing:
            pytest.skip(f"{missing.filename} absent in this clone, so the "
                        f"figures cannot be re-rendered here")
    return {"dir": out}


@pytest.mark.parametrize("name", FIGURES)
def test_every_shipped_panel_matches_a_fresh_render(fresh, name):
    shipped = SOURCE_DIR / name
    assert shipped.is_file(), f"{shipped.relative_to(ROOT)} is missing; run {REGENERATE!r}"
    expected = (fresh["dir"] / name).read_bytes()
    actual = shipped.read_bytes()
    assert _digest(actual) == _digest(expected), (
        f"{shipped.relative_to(ROOT)} differs from a fresh render "
        f"({_digest(actual)[:12]} vs {_digest(expected)[:12]}): it was drawn from "
        f"older artifacts, so it quotes numbers the JMIR manuscript no longer "
        f"claims. Regenerate with {REGENERATE!r} and rebuild `make submission`."
    )


def test_the_guard_sees_a_single_changed_pixel(fresh, tmp_path):
    """Vacuity check: byte equality must actually be the thing being tested."""
    pil = pytest.importorskip("PIL.Image", reason="pillow renders the tampered copy")
    source = fresh["dir"] / FIGURES[1]
    image = pil.open(source).convert("RGB")
    image.putpixel((0, 0), (255, 0, 255))
    tampered = tmp_path / FIGURES[1]
    image.save(tampered)
    assert _digest(tampered.read_bytes()) != _digest(source.read_bytes())
