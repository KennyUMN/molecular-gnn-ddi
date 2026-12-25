"""Pin the live reviewer demo to this checkout, so a stale deploy cannot sit
there quoting numbers the repository has since retracted.

JMIR reviewers are pointed at the hosted URL, not at a local checkout, and
nothing about the Vercel project fails when a deploy is simply forgotten: the
previous build keeps serving, with its own fixtures and its own claim numbers.
This guard asks the deployment what commit it was built from and what test count
it advertises, and compares the commit against HEAD and the count against this
suite. It says nothing about uncommitted edits: a deploy built from HEAD passes
while the working tree has moved on, so run it after committing, not before.

It reaches the public internet, so it is opt-in rather than part of `make check`:

    PHARMAGNN_CHECK_LIVE_DEMO=1 .venv/bin/python -m pytest -q tests/test_live_demo_matches_repo.py

or `make check-live`. Run it after every deploy, and before telling a reviewer
to open the URL.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
SUBMISSION_BUILDER = ROOT / "paper" / "jmir" / "build_jmir_submission.py"

pytestmark = pytest.mark.skipif(
    os.environ.get("PHARMAGNN_CHECK_LIVE_DEMO") != "1",
    reason="opt-in network check; set PHARMAGNN_CHECK_LIVE_DEMO=1 or run make check-live",
)

TIMEOUT_SECONDS = 30


def _demo_url() -> str:
    """The URL the submission package sends reviewers to, read from its one source."""
    match = re.search(
        r'^DEMO_URL\s*=\s*"([^"]+)"', SUBMISSION_BUILDER.read_text(encoding="utf-8"), re.M
    )
    assert match, "DEMO_URL not found in build_jmir_submission.py"
    return match.group(1).rstrip("/")


def _fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "pharmagnn-deploy-check"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        # HTTPError subclasses URLError, so catching only the latter turned a
        # broken deploy — a 404 from a bad rewrite, a 500 from the function — into
        # a skip. The deployment answered; it answered wrongly, and that is a fail.
        pytest.fail(f"{url} answered HTTP {exc.code}: {exc.reason}")
    except (urllib.error.URLError, TimeoutError) as exc:
        pytest.skip(f"{url} unreachable: {exc}")


@pytest.fixture(scope="module")
def capabilities() -> dict:
    return json.loads(_fetch(_demo_url() + "/api/capabilities"))


def test_the_live_demo_was_built_from_this_commit(capabilities: dict) -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    served = capabilities["provenance"]["git_commit"]
    assert served == head, (
        f"{_demo_url()} was built from {served[:12]} but HEAD is {head[:12]}; "
        "redeploy with: cd web && npx vercel deploy --prod"
    )


def test_the_live_page_advertises_this_suites_test_count() -> None:
    """The count is the quickest tell that a deploy is stale, because every
    claim sync rewrites it alongside the numbers it guards."""
    expected = re.search(
        r"\\newcommand\{\\testSuiteCount\}\{(\d+)\}", NUMBERS.read_text(encoding="utf-8")
    )
    assert expected, "testSuiteCount macro not found in numbers.tex"
    served = re.findall(r"(\d[\d,]*) automated tests", _fetch(_demo_url() + "/"))
    assert served, "the live page no longer states an automated test count"
    assert set(served) == {expected.group(1)}, (
        f"{_demo_url()} advertises {sorted(set(served))} automated tests, "
        f"but this checkout has {expected.group(1)}; the deploy is stale"
    )
