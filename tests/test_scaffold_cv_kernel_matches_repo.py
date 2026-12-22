"""The Kaggle scaffold-CV kernel must embed the current repo files.

The kernel runs on 2x Tesla T4 with the splitting, model and metric code pasted
into it, so a drifted copy would silently cross-validate a different model than
the one the manuscript describes.
"""
from __future__ import annotations

import ast
import base64
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "scaffold_cv" / "pharmagnn-scaffold-cv-2xt4.py"
BUILDER = ROOT / "scripts" / "build_scaffold_cv_kernel.py"
METADATA = ROOT / "kaggle" / "scaffold_cv" / "kernel-metadata.json"


def _embedded() -> dict[str, tuple[str, bytes]]:
    tree = ast.parse(KERNEL.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FILES":
            table = ast.literal_eval(node.value)
            return {rel: (digest, base64.b64decode(payload)) for rel, (digest, payload) in table.items()}
    raise AssertionError("FILES table not found in the generated kernel")


@pytest.mark.skipif(not KERNEL.is_file(), reason="kernel not generated yet")
def test_embedded_files_match_the_repo_byte_for_byte() -> None:
    embedded = _embedded()
    expected = ast.literal_eval(
        [
            node.value
            for node in ast.parse(BUILDER.read_text(encoding="utf-8")).body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMBED"
        ][0]
    )
    assert sorted(embedded) == sorted(expected)
    for rel, (digest, blob) in embedded.items():
        repo_bytes = (ROOT / rel).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == digest, f"{rel}: embedded digest does not match its payload"
        assert blob == repo_bytes, (
            f"{rel} drifted from the kernel copy; rerun python scripts/build_scaffold_cv_kernel.py"
        )


@pytest.mark.skipif(not KERNEL.is_file(), reason="kernel not generated yet")
def test_kernel_requests_gpu_internet_and_the_structure_keyed_dataset() -> None:
    import json

    meta = json.loads(METADATA.read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    # Internet is required to pin rdkit==2023.09.6, which decides the Murcko folds.
    assert meta["enable_internet"] is True
    assert "kennyvws/pharmagnn-structkeyed-ddi" in meta["dataset_sources"]
    assert "rdkit==" in KERNEL.read_text(encoding="utf-8")
