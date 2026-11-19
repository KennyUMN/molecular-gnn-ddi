"""Rewrite every advertised suite size to the count the suite actually has.

The guard (tests/test_advertised_test_count.py) sweeps the whole tree for
suite-size claims. The fixer used to be a pair of throwaway scripts carrying
hand-written lists of files, which is the failure the guard exists to catch,
one level up: a site the list forgot stayed stale until someone noticed by eye,
and the lists lived in a scratchpad that a restart wipes.

This tool reads the guard's own ADVERTISED map, COUNT_CLAIM pattern, sweep
settings and quotation markers, so the set of places it fixes is by
construction the set of places the guard checks. Adding a claim to a new file
needs no change here.

Usage:
    .venv/bin/python tools/sync_advertised_test_count.py            # to the real count
    .venv/bin/python tools/sync_advertised_test_count.py 536        # to a stated count
    .venv/bin/python tools/sync_advertised_test_count.py --dry-run
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import test_advertised_test_count as guard  # noqa: E402


def _retracted_or_quoted(text, match):
    """True when the claim's own line neighbourhood names the number on purpose.

    Delegated to the guard so the two cannot disagree about which claims are
    exempt — a fixer that rewrote a deliberately quoted number would destroy a
    retraction, and one that skipped a live claim would leave it stale.
    """
    return guard._quotation_window(text, match)


def _rewrite_group(text, match, group_index, count):
    """Replace one capture group's span, leaving the rest of the match alone."""
    begin, end = match.span(group_index)
    return text[:begin] + str(count) + text[end:]


def _first_stale_group(text, count):
    """The next capture group holding a number that is not `count`.

    A single claim can carry the number twice — contoh usang: "538/538 Unit
    Tests" — so every group of a match is inspected, not just the first one
    that matched.
    """
    for match in guard.COUNT_CLAIM.finditer(text):
        if _retracted_or_quoted(text, match):
            continue
        for group_index, group in enumerate(match.groups(), start=1):
            if group is None or group in guard.IGNORED_NUMBERS:
                continue
            if int(group) != count:
                return match, group_index
    return None


def _sync_swept_claims(count, dry_run):
    """Every suite-size claim the guard's tree sweep would flag."""
    changed = []
    for path in sorted(guard._swept_files()):
        text = path.read_text(encoding="utf-8", errors="replace")
        original = text
        # Re-scan after each edit: a substitution shifts every later offset,
        # and one line can carry two claims (a deck's headline states the number twice).
        while True:
            edit = _first_stale_group(text, count)
            if edit is None:
                break
            match, group_index = edit
            changed.append(f"{path.relative_to(ROOT)} "
                           f"{match.group(0).strip()!r} -> {count}")
            text = _rewrite_group(text, match, group_index, count)
        if text != original and not dry_run:
            path.write_text(text, encoding="utf-8")
    return changed


def _sync_advertised_map(count, dry_run):
    """The explicit map, which holds patterns the broad sweep does not match."""
    changed = []
    for relative, pattern in guard.ADVERTISED.items():
        path = ROOT / relative
        if not path.exists():
            changed.append(f"MISSING {relative}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        original = text
        while True:
            match = pattern.search(text)
            if not match or int(match.group(1)) == count:
                break
            changed.append(f"{relative} {match.group(0).strip()!r} -> {count}")
            text = _rewrite_group(text, match, 1, count)
        if text != original and not dry_run:
            path.write_text(text, encoding="utf-8")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", nargs="?", type=int,
                        help="suite size to advertise (default: collect it)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change, write nothing")
    arguments = parser.parse_args()

    count = arguments.count or guard._collected_test_count()
    print(f"target count: {count}")

    changed = (_sync_advertised_map(count, arguments.dry_run)
               + _sync_swept_claims(count, arguments.dry_run))
    for line in changed:
        print(("would update " if arguments.dry_run else "updated ") + line)
    print(f"{len(changed)} claim(s) "
          f"{'to update' if arguments.dry_run else 'updated'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
