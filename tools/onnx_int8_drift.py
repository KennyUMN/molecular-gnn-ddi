"""Measure what INT8 quantization actually costs the shipped ONNX graphs.

The manuscripts claim a test AUROC drift below 2e-4 for the 502.7 KiB INT8
exports, but that figure only ever existed as hand-typed prose in
AUDIT_REPORT.md and a comment in src/export_onnx.py: every
runs_kaggle/{split}/summary.json records onnx_int8_ok = false, so no artifact
backed it, and the one live INT8 JSON (runs_kaggle/shipped_onnx_real_scores.json)
measures a different file on 400-pair samples of the served random checkpoint.

This rescales that probe to the claim: each split's own FP32 and INT8 export,
scored pair by pair on that split's own full test fold, batch size 1 because the
exported graph pools by the batch vector.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import smiles_to_graph, split_dataset  # noqa: E402
from src.onnx_serving import onnx_probability, open_session  # noqa: E402

DATASET = ROOT / "data" / "tdc_drugbank_ddi.csv"
SPLITS = ("random", "cold_start", "scaffold")
BANDS = (0.4, 0.5, 0.7)
OUTPUT = ROOT / "runs_local" / "onnx_int8_drift.json"


def kib(path: Path) -> float:
    return round(path.stat().st_size / 1024.0, 1)


def score_split(split: str, frame: pd.DataFrame) -> dict:
    fp32_path = ROOT / "runs_kaggle" / split / "molecular_gnn_ddi.onnx"
    int8_path = ROOT / "runs_kaggle" / split / "molecular_gnn_ddi_int8.onnx"
    for path in (fp32_path, int8_path):
        if not path.is_file():
            sys.exit(f"missing {path.relative_to(ROOT)}")
    fp32 = open_session(str(fp32_path))
    int8 = open_session(str(int8_path))

    _, _, test = split_dataset(frame, split_type=split, seed=42)
    cache: dict[str, dict] = {}

    def graph(smiles: str):
        if smiles not in cache:
            cache[smiles] = smiles_to_graph(smiles)
        return cache[smiles]

    labels, p_fp32, p_int8 = [], [], []
    skipped = 0
    started = time.time()
    for row in test.itertuples(index=False):
        try:
            g1, g2 = graph(row.drug1_smiles), graph(row.drug2_smiles)
        except Exception:
            skipped += 1
            continue
        if g1 is None or g2 is None:
            skipped += 1
            continue
        labels.append(int(row.interaction))
        p_fp32.append(onnx_probability(fp32, g1, g2))
        p_int8.append(onnx_probability(int8, g1, g2))
    elapsed = round(time.time() - started, 1)

    y = np.asarray(labels)
    a = np.asarray(p_fp32)
    b = np.asarray(p_int8)
    delta = np.abs(b - a)
    auroc_fp32 = float(roc_auc_score(y, a))
    auroc_int8 = float(roc_auc_score(y, b))
    flips = {str(cut): float(np.mean((a >= cut) != (b >= cut))) for cut in BANDS}
    print(
        f"{split}: n={len(y)} skipped={skipped} "
        f"auroc fp32 {auroc_fp32:.5f} int8 {auroc_int8:.5f} "
        f"|drift| {abs(auroc_int8 - auroc_fp32):.6f} "
        f"max|dp| {float(delta.max()):.4f} ({elapsed}s)",
        flush=True,
    )
    return {
        "test_pairs_scored": int(len(y)),
        "test_pairs_skipped": int(skipped),
        "fp32_artifact": str(fp32_path.relative_to(ROOT)),
        "int8_artifact": str(int8_path.relative_to(ROOT)),
        "fp32_size_kib": kib(fp32_path),
        "int8_size_kib": kib(int8_path),
        "size_reduction_pct": round(100.0 * (1.0 - int8_path.stat().st_size / fp32_path.stat().st_size), 1),
        "auroc_fp32": round(auroc_fp32, 6),
        "auroc_int8": round(auroc_int8, 6),
        "auroc_abs_drift": round(abs(auroc_int8 - auroc_fp32), 6),
        "max_abs_prob_delta": round(float(delta.max()), 6),
        "mean_abs_prob_delta": round(float(delta.mean()), 6),
        "band_flip_rate": flips,
        "seconds": elapsed,
    }


def main() -> None:
    frame = pd.read_csv(DATASET)
    splits = {split: score_split(split, frame) for split in SPLITS}
    worst = max(block["auroc_abs_drift"] for block in splits.values())
    payload = {
        "why": __doc__.strip(),
        "dataset": str(DATASET.relative_to(ROOT)),
        "seed": 42,
        "batch_size": 1,
        "band_cuts": list(BANDS),
        "max_auroc_abs_drift": worst,
        "splits": splits,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)} | worst AUROC drift {worst}")


if __name__ == "__main__":
    main()
