"""Pin the layout defects a JMIR reviewer actually hit, so they cannot come back.

The hosted demo is the only part of this repository a reviewer touches without
reading a line of code, and for a while it was visibly broken: long SMILES
strings tore out of their cards and pushed the whole page into a horizontal
scroll, every SHA-256 digest in the provenance modal was clipped, and the
molecule drawings were squashed by 17% horizontally.

Three of those came from one mistake repeated in different disguises: a CSS rule
written against a class that nothing ever puts on the element it is meant to
style. Such a rule is silent. Nothing throws, nothing logs, and the page merely
looks wrong, which is why the defects survived until someone opened the page and
squinted at it.

These checks are static string pins on `api/mock_mobile_client.html`. They are
deliberately literal: each one names the single declaration that fixed a defect
measured on the live site, so deleting that declaration fails here rather than in
front of a reviewer. The matching runtime sweep, which measures real geometry in
a browser, lives in `tests/test_demo_layout_is_sound.py` and is opt-in.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "api" / "mock_mobile_client.html"


@pytest.fixture(scope="module")
def source() -> str:
    return CLIENT.read_text(encoding="utf-8")


def _rule(source: str, selector: str) -> str:
    """Return the declaration block of the rule whose selector list *starts* with
    `selector`. Anchoring to the start of a line matters: several shared rules end
    with the same class, and matching those would test the wrong declarations."""
    pattern = re.compile(r"^" + re.escape(selector) + r" ?[,{]", re.MULTILINE)
    match = pattern.search(source)
    assert match, f"no rule found starting with {selector!r} in {CLIENT.name}"
    end = source.index("}", match.start())
    return source[match.start() : end]


def _media_blocks(source: str, query: str) -> list[str]:
    """Every block introduced by `query`; the stylesheet declares more than one."""
    blocks = []
    for match in re.finditer(re.escape(query), source):
        blocks.append(source[match.start() : source.index("\n}", match.start())])
    assert blocks, f"no {query!r} block in {CLIENT.name}"
    return blocks


def test_the_smiles_node_carries_the_class_its_wrapping_rule_targets(source: str) -> None:
    """The SMILES `<code>` was built with a null class while the wrap rule wanted `.mono`.

    `overflow-wrap: anywhere` therefore never applied, and an unbreakable SMILES
    string set the card's minimum width. Measured on the live site, this pushed
    `body` 158 px wide of the viewport at 1280 px on Simvastatin + Amiodarone.
    """
    assert 'el("code", "mono", m.smiles)' in source, (
        "the SMILES node must carry the class that .mol-smiles-row .mono styles; "
        'building it as el("code", null, ...) silently disables wrapping'
    )
    assert 'el("code", null,' not in source


def test_the_molecule_card_can_shrink_below_its_content(source: str) -> None:
    """A grid item defaults to `min-width: auto`, which refuses to go under min-content."""
    assert "min-width: 0" in _rule(source, ".mol-card")


def test_the_checksum_columns_are_allowed_to_wrap(source: str) -> None:
    """`white-space: nowrap` on every cell silently overrode `overflow-wrap: anywhere`.

    A 64-character digest cannot wrap under `nowrap`, so the provenance table ran
    1003 px wide inside an 858 px modal at every desktop width.
    """
    assert "white-space: normal" in _rule(source, ".bench-table .path-col")


def test_the_regimen_button_rule_is_compound_not_descendant(source: str) -> None:
    """Both classes sit on one element, so the descendant form matched nothing."""
    assert ".btn-ghost.regimen-run {" in source
    assert ".regimen-run .btn-ghost {" not in source


def test_the_theme_icon_follows_the_chosen_scheme_not_the_operating_system(source: str) -> None:
    """`prefers-color-scheme` cannot see an in-page override, so the label never changed."""
    assert 'document.documentElement.dataset.colorScheme' in source
    assert ':root[data-color-scheme="dark"] .theme-state-to-light' in source


def test_the_molecule_stage_is_a_containing_block_for_its_skeleton(source: str) -> None:
    """The loading skeleton is `position: absolute; inset: 0`, which needs a positioned
    ancestor; without one it escaped to the top of `<body>` as a full-width bar."""
    assert "position: relative" in _rule(source, ".mol-stage")


def test_the_molecule_image_keeps_its_aspect_ratio(source: str) -> None:
    """The image carries width=400 height=300 attributes while the rule capped only
    height, rendering 400x256 — a 17% horizontal stretch of real chemistry."""
    rule = _rule(source, ".mol-stage img")
    assert "width: auto" in rule and "object-fit: contain" in rule


def test_the_bar_caption_separates_its_label_from_its_percentage(source: str) -> None:
    """Two bare spans in a block container rendered "Conditional P(type | DDI)93.5%"."""
    assert "display: flex" in _rule(source, ".bar-caption")


def test_the_scenario_chip_is_a_flex_container_so_its_severity_dot_shows(source: str) -> None:
    """`.dot` is sized 6x6 with `flex: none`, which collapses to 0 px wide in an
    inline, non-flex parent — all five scenario buttons lost their colour coding."""
    assert "display: inline-flex" in _rule(source, ".scenario-chip")


@pytest.mark.parametrize("selector", [".field-input, .input-field", ".regimen-chip button"])
def test_coarse_pointers_get_the_full_hit_target(source: str, selector: str) -> None:
    """The stylesheet sets `--hit: 44px` and raises eleven controls to it on touch,
    but skipped the text inputs (36 px) and the chip remove button (20 px)."""
    blocks = _media_blocks(source, "@media (pointer: coarse)")
    assert any(selector in block for block in blocks), (
        f"{selector} must reach var(--hit) under a coarse pointer"
    )


def test_every_declared_media_query_breakpoint_adjusts_the_scroll_offset(source: str) -> None:
    """The topbar wraps to two rows under 40rem, but `scroll-padding-top` stayed at
    5rem, so in-page anchors landed 16 px behind the sticky header."""
    blocks = _media_blocks(source, "@media (max-width: 40rem)")
    assert any("scroll-padding-top" in block for block in blocks), (
        "the topbar wraps to two rows under 40rem, so the narrow block must restate "
        "scroll-padding-top or in-page anchors land behind the sticky header"
    )


def test_no_rule_targets_a_class_the_markup_never_applies(source: str) -> None:
    """A cheap backstop for the mistake class above: every class named in a selector
    must be applied somewhere, either in the markup or by the client's `el()` calls.

    This cannot prove a descendant rule matches — that needs a live DOM, and is
    checked in the opt-in runtime sweep — but it does catch a selector naming a
    class that simply does not exist.
    """
    styles = source[source.index("<style>") : source.index("</style>")]
    selector_classes = set(re.findall(r"\.([a-zA-Z][\w-]*)", styles))
    applied: set[str] = set()
    for attr in re.findall(r'class="([^"]+)"', source):
        applied.update(attr.split())
    # Classes also arrive from JavaScript, and through idioms no static pass can
    # follow: object property values (dot: "dot-high"), helper arguments
    # (addLeg("swatch-mask", ...)), and plain variables assigned a name that is
    # used as a class pages later (vCls = "flat"). Harvesting only the obvious
    # carriers — el()'s second argument, className, classList — reported 8 live
    # classes as dead, so this takes every string literal instead.
    #
    # The cost is a false negative: a class whose name also appears somewhere in
    # the page's English prose reads as applied. That is why this is a backstop
    # and not the real check. The precise one needs a rendered DOM and lives in
    # tests/test_demo_layout_is_sound.py.
    for literal in re.findall(r'"([\w -]+)"', source):
        applied.update(literal.split())
    # Three rules were already dead when this guard was written. They are pinned
    # rather than deleted, so the set can only shrink: a new name appearing here
    # means a fresh rule that will never paint anything.
    KNOWN_DEAD = {"figure", "score-label", "slot-tag"}
    missing = sorted(selector_classes - applied - KNOWN_DEAD)
    assert not missing, (
        "these classes are styled but never applied to any element: "
        + ", ".join(missing)
    )
    revived = sorted(KNOWN_DEAD & applied)
    assert not revived, (
        "these classes are no longer dead; drop them from KNOWN_DEAD: "
        + ", ".join(revived)
    )
