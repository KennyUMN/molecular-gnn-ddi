"""Drive the built demo in a real browser and measure what a reviewer would see.

The static pins in `tests/test_demo_layout_regressions.py` name individual
declarations. They cannot tell whether the page actually lays out, because CSS
only misbehaves against a real box tree: a rule can be present and still lose to
a later one, and a selector can be well formed and match nothing at all.

Two measurements catch the defects this demo has actually shipped:

* **Nothing overflows horizontally.** An unbreakable string inside a grid item
  used to push `body` 158 px past the viewport at 1280 px, so the whole page
  scrolled sideways on a reviewer's laptop. The sweep below walks every scenario
  at 390, 768 and 1280 px and fails on any element wider than its own box.
* **Every descendant rule matches something.** `.mol-smiles-row .mono` and
  `.regimen-run .btn-ghost` were both silently inert — the first because the
  element was built without the class, the second because both classes sit on one
  element. A rule that never matches is always a mistake, and it is invisible in
  source review.

Running a browser is not hermetic, so this is opt-in:

    PHARMAGNN_CHECK_DEMO_LAYOUT=1 .venv/bin/python -m pytest -q tests/test_demo_layout_is_sound.py

or `make check-layout`. It needs the `cra` CLI and a built `web/public/index.html`,
and skips rather than fails when either is missing.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "web" / "public" / "index.html"
SERVER = ROOT / "tools" / "serve_web_demo.py"
CLIENT = ROOT / "api" / "mock_mobile_client.html"

SCENARIOS = [
    "Warfarin + Aspirin",
    "Simvastatin + Amiodarone",
    "Paracetamol + Ibuprofen",
    "Omeprazole + Paracetamol",
]
WIDTHS = [390, 768, 1280]
SESSION = f"pharmagnn-layout-test-{os.getpid()}"

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("PHARMAGNN_CHECK_DEMO_LAYOUT") != "1",
        reason="opt-in browser check; set PHARMAGNN_CHECK_DEMO_LAYOUT=1 or run make check-layout",
    ),
    pytest.mark.skipif(shutil.which("cra") is None, reason="needs the cra CLI on PATH"),
    pytest.mark.skipif(not BUNDLE.is_file(), reason="needs a built web/public/index.html"),
]

OVERFLOW_PROBE = """(() => {
  const vw = document.documentElement.clientWidth, bad = [];
  document.querySelectorAll('*').forEach(el => {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const cls = String(el.className || '').trim().split(/\\s+/).filter(Boolean).join('.');
    const sel = el.tagName.toLowerCase() + (cls ? '.' + cls : '');
    if (el.clientWidth > 0 && el.scrollWidth - el.clientWidth > 1)
      bad.push(sel + ' clipped by ' + (el.scrollWidth - el.clientWidth) + 'px');
    if (r.right > vw + 1)
      bad.push(sel + ' sits ' + Math.round(r.right - vw) + 'px past the viewport');
  });
  return [...new Set(bad)].slice(0, 10);
})()"""


def _cra(tool: str, **args):
    proc = subprocess.run(
        ["cra", "--session", SESSION, "--keep", "600", tool, "-"],
        input=json.dumps(args), capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        pytest.fail(f"cra {tool} failed: {proc.stderr.strip()[:400]}")
    out = proc.stdout.strip()
    return json.loads(out) if out.startswith(("{", "[")) else out


def _evaluate(tab: str, expression: str):
    result = _cra("page_evaluate", tabId=tab, expression=expression)["result"]
    return result.get("value") if isinstance(result, dict) else result


def _click(tab: str, name: str) -> bool:
    """Click by accessible name, re-snapshotting because the page redraws under us."""
    for _ in range(3):
        snapshot = _cra("page_snapshot", tabId=tab, interactive=True, compact=True)
        ref = next((e[2] for e in snapshot["elements"] if e[1] == name), None)
        if ref is None:
            return False
        proc = subprocess.run(
            ["cra", "--session", SESSION, "--keep", "600", "page_click", "-"],
            input=json.dumps({"tabId": tab, "ref": ref}),
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode == 0:
            return True
        time.sleep(1.5)
    return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def tab():
    port = _free_port()
    server = subprocess.Popen(
        [sys.executable, str(SERVER), "--port", str(port)],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    opened = None
    try:
        for _ in range(30):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.skip(f"{SERVER.name} never came up on port {port}")
        opened = _cra("tab_open", url=f"http://127.0.0.1:{port}", windowless=True, clean=True)["tabId"]
        _cra("page_viewport", tabId=opened, width=1280, height=900, deviceScaleFactor=1)
        time.sleep(2)
        yield opened
    finally:
        if opened:
            subprocess.run(["cra", "close", SESSION], capture_output=True, text=True, timeout=60)
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # Raising here would hold the port open and bury whatever really failed.
            server.kill()
            server.wait(timeout=10)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_no_scenario_overflows_at_any_reviewer_width(tab, scenario) -> None:
    """A SMILES string is one unbreakable token, and the four scenarios differ in how
    long theirs are: three of them used to tear their cards open, and the longest
    pushed the horizontal scroll all the way up to `body`."""
    _cra("page_viewport", tabId=tab, width=1280, height=900, deviceScaleFactor=1)
    assert _click(tab, scenario), (
        f"scenario button {scenario!r} is missing from the built bundle; a renamed "
        "chip silently retires this whole sweep, so it fails rather than skips"
    )
    time.sleep(4)
    for width in WIDTHS:
        _cra("page_viewport", tabId=tab, width=width, height=900, deviceScaleFactor=1)
        time.sleep(1)
        defects = _evaluate(tab, OVERFLOW_PROBE)
        assert not defects, (
            f"{scenario} overflows horizontally at {width}px: " + "; ".join(defects)
        )


def test_every_descendant_rule_matches_at_least_one_element(tab) -> None:
    """A descendant selector that matches nothing is dead styling the page still
    pays for, and it reads as correct in review. Both inert rules this demo
    shipped were of exactly this shape."""
    source = CLIENT.read_text(encoding="utf-8")
    styles = source[source.index("<style>") : source.index("</style>")]
    selectors = sorted(set(re.findall(r"^(\.[\w-]+ \.[\w-]+)\s*[,{]", styles, re.MULTILINE)))
    assert selectors, "expected the stylesheet to declare descendant rules"
    probe = f"""(() => {json.dumps(selectors)}.filter(
        s => document.querySelectorAll(s).length > 0))()"""
    _cra("page_viewport", tabId=tab, width=1280, height=900, deviceScaleFactor=1)

    # Some rules only ever paint in one arm — the per-feature attribution rows
    # exist solely under the fusion head — so walk both arms and take the union.
    matched: set[str] = set()
    _click(tab, SCENARIOS[0])
    time.sleep(4)
    matched.update(_evaluate(tab, probe))
    # The pair has to be chosen before the arm is switched: the scenario chips are
    # the only way to populate both drug slots, and they are gone once the fusion
    # form takes over the rail.
    if _click(tab, "With patient context"):
        _click(tab, "Elderly High-Risk")
        _evaluate(tab, """(() => {
            const run = document.getElementById('runBtn');
            if (run && !run.disabled) run.click();
        })()""")
        time.sleep(6)
        matched.update(_evaluate(tab, probe))

    unmatched = sorted(set(selectors) - matched)
    assert not unmatched, (
        "these rules match no element in either prediction arm, so they never apply: "
        + ", ".join(unmatched)
    )
