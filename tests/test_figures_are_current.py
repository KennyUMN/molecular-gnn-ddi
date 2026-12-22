"""The shipped figures must still be the ones the artifacts imply.

scripts/generate_scientific_reports_figures.py reads every performance number
from the runs_* JSON artifacts and renders byte-reproducible PNGs, so a figure
that no longer matches a fresh render is a figure quoting superseded numbers.
That happened on Dec 20, 2026: after the 2xT4 parity rerun, fig2 shipped
five-seed bars under a hardcoded "n=3" legend, and nothing caught it because no
test had ever rendered the figures.

The manuscripts in paper/jmir and paper/csbj do not render their own copies,
they ship duplicates of paper/scientific_reports, which is the second way a
figure goes stale: regenerate the source and forget to copy.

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
SOURCE_DIR = ROOT / "paper" / "scientific_reports"
# make_fig1 also refreshes this one, outside OUT_DIR.
SUMMARY_FIGURE = ROOT / "paper" / "split_generalization_comparison.png"
FIGURES = (
    "fig1_dataset_shortcut_and_splits.png",
    "fig2_head_to_head_and_complementarity.png",
    "fig3_xai_dissociation_and_edge.png",
    "fig4_external_gates_and_mimic_audit.png",
)
# Manuscript directories that ship copies rather than rendering their own.
COPY_DIRS = (ROOT / "paper" / "jmir", ROOT / "paper" / "csbj")
REGENERATE = ".venv/bin/python scripts/generate_scientific_reports_figures.py"

COPIES = [(d, name) for d in COPY_DIRS for name in FIGURES if (d / name).is_file()]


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
    """Render every panel into a temp directory and leave the tree untouched.

    make_fig1 writes paper/split_generalization_comparison.png through ROOT
    rather than OUT_DIR, so its bytes are snapshotted and put back: a guard
    that repairs the artifact it is checking would never fail twice.
    """
    pytest.importorskip("matplotlib")
    module = _load_script()
    out = tmp_path_factory.mktemp("figures")
    module.OUT_DIR = out
    before = SUMMARY_FIGURE.read_bytes() if SUMMARY_FIGURE.is_file() else None
    rendered_summary = None
    try:
        for render in (module.make_fig1, module.make_fig2,
                       module.make_fig3, module.make_fig4):
            try:
                render()
            except FileNotFoundError as missing:
                pytest.skip(f"{missing.filename} absent in this clone, so the "
                            f"figures cannot be re-rendered here")
        if SUMMARY_FIGURE.is_file():
            rendered_summary = SUMMARY_FIGURE.read_bytes()
    finally:
        if before is not None:
            SUMMARY_FIGURE.write_bytes(before)
    return {"dir": out, "summary_shipped": before, "summary_fresh": rendered_summary}


@pytest.mark.parametrize("name", FIGURES)
def test_every_shipped_panel_matches_a_fresh_render(fresh, name):
    shipped = SOURCE_DIR / name
    assert shipped.is_file(), f"{shipped.relative_to(ROOT)} is missing; run {REGENERATE!r}"
    expected = (fresh["dir"] / name).read_bytes()
    actual = shipped.read_bytes()
    assert _digest(actual) == _digest(expected), (
        f"{shipped.relative_to(ROOT)} differs from a fresh render "
        f"({_digest(actual)[:12]} vs {_digest(expected)[:12]}): it was drawn from "
        f"older artifacts, so it quotes numbers the manuscripts no longer claim. "
        f"Regenerate with {REGENERATE!r} and copy the result into "
        f"paper/jmir and paper/csbj."
    )


def test_the_summary_figure_matches_a_fresh_render(fresh):
    if fresh["summary_fresh"] is None:
        pytest.skip(f"{SUMMARY_FIGURE.relative_to(ROOT)} was not rendered")
    assert _digest(fresh["summary_shipped"]) == _digest(fresh["summary_fresh"]), (
        f"{SUMMARY_FIGURE.relative_to(ROOT)} differs from a fresh render; it is "
        f"written by make_fig1, so regenerate with {REGENERATE!r}"
    )


@pytest.mark.parametrize("directory,name", COPIES,
                         ids=[f"{d.name}/{n}" for d, n in COPIES])
def test_manuscript_copies_match_the_rendered_source(fresh, directory, name):
    copy = directory / name
    expected = (fresh["dir"] / name).read_bytes()
    assert _digest(copy.read_bytes()) == _digest(expected), (
        f"{copy.relative_to(ROOT)} is not the current render; the {directory.name} "
        f"manuscript therefore embeds an older version of the panel. Run "
        f"{REGENERATE!r} and copy paper/scientific_reports/{name} over it."
    )


def test_the_copy_list_is_not_empty():
    """A glob that silently matches nothing turns this guard into a no-op."""
    assert len(COPIES) >= len(FIGURES), (
        "fewer manuscript figure copies found than there are panels; if the "
        "copies moved, update COPY_DIRS instead of leaving the guard vacuous"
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
