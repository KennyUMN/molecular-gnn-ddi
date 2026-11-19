"""No file in this tree may carry a credential as a literal.

HYG-01 found a Telegram bot token hardcoded in two helper scripts. Those scripts
were untracked and gitignored, so neither git history scanning nor a review of
tracked files would ever have found them — the sweep here therefore walks the
working tree, not the index, and that is the point of it.

The token is gone (both scripts read `TELEGRAM_BOT_TOKEN` from the environment),
but the shape of that mistake is easy to repeat in the next throwaway dispatch
script. The patterns below are the ones the audit scanned history for, plus the
Telegram form that actually occurred.

On a match the test prints the file, the line and the pattern name, never the
matched text: a test failure should not be the thing that leaks the secret.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRECTORIES = {".venv", ".git", ".pytest_cache", "__pycache__", "htmlcov",
                    "node_modules", ".serena", ".impeccable", ".archify",
                    "kaggle_artifacts"}
SWEPT_SUFFIXES = {".py", ".md", ".json", ".sh", ".yml", ".yaml", ".txt", ".html",
                  ".ipynb", ".cfg", ".ini", ".toml", ".env"}
MAX_BYTES = 4 * 1024 * 1024

SECRET_PATTERNS = {
    # 8-10 digit bot id, colon, 35-char secret. The HYG-01 shape.
    "telegram_bot_token": re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
    "github_pat": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "private_key_block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}

# A pattern name quoted in prose, or a test's own regex, is not a secret. Only
# files whose business is describing the patterns may mention them.
ALLOWED_FILES = {
    "tests/test_no_hardcoded_secrets.py",
    "AUDIT_REPORT.md",
}


def _swept_files():
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SWEPT_SUFFIXES:
            continue
        if any(part in SKIP_DIRECTORIES for part in path.relative_to(ROOT).parts):
            continue
        if path.stat().st_size > MAX_BYTES:
            continue
        yield path


@pytest.fixture(scope="module")
def findings():
    hits = []
    for path in _swept_files():
        name = str(path.relative_to(ROOT))
        if name in ALLOWED_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                hits.append(f"{name}:{line} matches {label}")
    return hits


def test_no_file_in_the_tree_holds_a_credential_literal(findings):
    assert not findings, (
        "these files hold something shaped like a credential. Move it to an "
        "environment variable and revoke the exposed value:\n  "
        + "\n  ".join(findings)
    )


def test_the_sweep_actually_reaches_untracked_files():
    """The HYG-01 scripts are gitignored; a sweep of the index would miss them."""
    swept = {str(p.relative_to(ROOT)) for p in _swept_files()}
    for name in ("dispatch_telegram.py", "dispatch_presentation_telegram.py"):
        if (ROOT / name).exists():
            assert name in swept, (
                f"{name} exists but the sweep skipped it; the one file HYG-01 "
                "was about would go unchecked")


def test_the_telegram_pattern_still_matches_the_shape_it_was_written_for():
    """A guard that matches nothing is decoration; this proves it still bites."""
    sample = "TOKEN = \"1234567890:" + "A" * 35 + "\""
    assert SECRET_PATTERNS["telegram_bot_token"].search(sample)
    assert not SECRET_PATTERNS["telegram_bot_token"].search(
        'TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")')


def test_the_dispatch_scripts_read_the_token_from_the_environment():
    """The fix itself, not only the absence of the old literal."""
    for name in ("dispatch_telegram.py", "dispatch_presentation_telegram.py"):
        path = ROOT / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        assert 'os.environ.get("TELEGRAM_BOT_TOKEN")' in text, (
            f"{name} no longer reads the token from the environment")
        assert "TELEGRAM_BOT_TOKEN is not set" in text, (
            f"{name} must fail with the variable's name, not with a 401 from "
            "Telegram")
