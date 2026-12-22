"""Build the deployable web/ bundle for the hosted PharmaGNN reviewer demo.

1. Copies api/mock_mobile_client.html verbatim to web/public/index.html so the
   local API client stays the single source of truth.
2. Runs tools/export_demo_fixtures.py to freeze all 380 ordered catalog pairs,
   20-drug catalog, molecule PNG renders, and provenance manifest under
   web/public/demo/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLIENT_SRC = PROJECT_ROOT / "api" / "mock_mobile_client.html"
WEB_DIR = PROJECT_ROOT / "web"
PUBLIC_INDEX = WEB_DIR / "public" / "index.html"
DEMO_DIR = WEB_DIR / "public" / "demo"


def sync_client_html(src: Path = CLIENT_SRC, dst: Path = PUBLIC_INDEX) -> str:
    """Copy api/mock_mobile_client.html verbatim to web/public/index.html."""
    if not src.is_file():
        raise FileNotFoundError(f"Missing client HTML source: {src}")
    data = src.read_bytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=".index.html.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return hashlib.sha256(data).hexdigest()


def measure_dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build_web_demo(copy_html_only: bool = False, generated_at: str | None = None) -> dict:
    html_sha256 = sync_client_html()
    manifest = None
    if not copy_html_only:
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from export_demo_fixtures import export_demo_fixtures

        manifest = export_demo_fixtures(output_dir=DEMO_DIR, generated_at=generated_at)
    total_bytes = measure_dir_bytes(WEB_DIR)
    return {
        "client_html_sha256": html_sha256,
        "manifest": manifest,
        "web_total_bytes": total_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copy-html-only",
        action="store_true",
        help="Only copy api/mock_mobile_client.html to web/public/index.html.",
    )
    parser.add_argument(
        "--generated-at",
        type=str,
        default=None,
        help="Optional UTC ISO timestamp override forwarded to fixture export.",
    )
    args = parser.parse_args(argv)
    summary = build_web_demo(
        copy_html_only=args.copy_html_only,
        generated_at=args.generated_at,
    )
    mb = summary["web_total_bytes"] / (1024 * 1024)
    print(f"Synced {PUBLIC_INDEX.relative_to(PROJECT_ROOT)} (sha256={summary['client_html_sha256'][:12]})")
    if summary["manifest"] is not None:
        m = summary["manifest"]
        print(
            f"Exported {m['pair_count']} pairs, {m['render_count']} renders "
            f"(backends={m['stage1_backends']}, runtimes={m['stage1_runtimes']})"
        )
    print(f"Bundle size for web/: {mb:.2f} MB ({summary['web_total_bytes']:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
