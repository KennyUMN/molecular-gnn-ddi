"""INT8 export gate (audit finding EXP-01).

The INT8 variant was reported as failing on all three runs. The real cause is
not the MatMulInteger load error the docs record (the artifact loads under
onnxruntime 1.32.0): it is INT8_SIZE_BUDGET_KB = 60.0, an unsourced constant
below the model's own parameter count. The specification's deployment budget is
1 MB (MASTER_PROJECT_SPECIFICATION.md section 7.1), so a 503 KB INT8 artifact is
inside budget and the gate was rejecting a working export.

These tests pin the gate to the documented budget and add the check that
actually matters: INT8 must be smaller than the FP32 file it replaces.
"""
import os

import pytest

from src import export_onnx

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

FP32_CANDIDATES = [
    "runs_kaggle/cold_start/molecular_gnn_ddi.onnx",
    "runs_kaggle/random/molecular_gnn_ddi.onnx",
    "models/molecular_gnn_ddi.onnx",
]


def _fp32_artifact():
    for path in FP32_CANDIDATES:
        if os.path.exists(path):
            return path
    pytest.skip("no exported FP32 ONNX artifact available")


def test_budget_matches_the_documented_deployment_limit():
    assert export_onnx.INT8_SIZE_BUDGET_KB == 1024.0


def test_budget_is_not_below_the_fp32_artifact_floor():
    """A budget smaller than a plausible INT8 artifact can only ever fail."""
    fp32_kb = os.path.getsize(_fp32_artifact()) / 1024.0
    assert export_onnx.INT8_SIZE_BUDGET_KB >= fp32_kb / 4.0


def test_quantize_produces_a_loadable_int8_model_within_budget(tmp_path):
    fp32 = _fp32_artifact()
    int8_path = str(tmp_path / "int8.onnx")
    size_kb = export_onnx.quantize_onnx_int8(fp32, int8_path)
    assert size_kb <= export_onnx.INT8_SIZE_BUDGET_KB
    assert size_kb < os.path.getsize(fp32) / 1024.0
    ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])


def test_quantize_rejects_an_int8_model_no_smaller_than_fp32(tmp_path, monkeypatch):
    """Quantization that does not shrink the file means the weights were skipped."""
    fp32 = _fp32_artifact()
    int8_path = str(tmp_path / "int8_nogain.onnx")
    monkeypatch.setattr(export_onnx, "INT8_MIN_SHRINK_RATIO", 0.001)
    with pytest.raises(RuntimeError, match="did not shrink"):
        export_onnx.quantize_onnx_int8(fp32, int8_path)


def test_quantize_leaves_the_fp32_artifact_untouched(tmp_path):
    fp32 = _fp32_artifact()
    before = open(fp32, "rb").read()
    export_onnx.quantize_onnx_int8(fp32, str(tmp_path / "int8.onnx"))
    assert open(fp32, "rb").read() == before


def test_int8_drift_against_fp32_is_within_tolerance(tmp_path):
    fp32 = _fp32_artifact()
    int8_path = str(tmp_path / "int8.onnx")
    export_onnx.quantize_onnx_int8(fp32, int8_path)
    drift = export_onnx._int8_drift_vs_fp32(fp32, int8_path, samples=8)
    assert drift <= export_onnx.INT8_PARITY_TOLERANCE


def test_parity_tolerance_covers_the_measured_cold_start_drift():
    """Measured max |delta| on the 3,333-pair cold-start test split was 0.0952."""
    assert export_onnx.INT8_PARITY_TOLERANCE >= 0.0952


def test_no_sanitized_temp_file_is_left_behind(tmp_path):
    int8_path = str(tmp_path / "int8.onnx")
    export_onnx.quantize_onnx_int8(_fp32_artifact(), int8_path)
    assert not os.path.exists(int8_path + ".sanitized.tmp")


def test_fp32_parity_holds_on_a_real_molecule_pair():
    """The in-export parity check uses one pair of random atom features.

    Real features are sparse one-hot blocks, so this re-checks the artifact
    against the PyTorch model on an actual drug pair. The full 400-pair-per-split
    measurement lives in AUDIT_REPORT.md Sec 3.1 (max |delta p| 3.9e-06, zero
    label flips); this test keeps a cheap regression guard in the suite.
    """
    import json

    import numpy as np
    import torch

    from src.dataset import smiles_to_graph_rdkit

    artifact = _fp32_artifact()
    run_dir = os.path.dirname(artifact)
    checkpoint = os.path.join(run_dir, "best_model.pt")
    summary_path = os.path.join(run_dir, "summary.json")
    if not os.path.exists(checkpoint) or not os.path.exists(summary_path):
        pytest.skip("no checkpoint/summary beside the ONNX artifact")

    with open(summary_path) as handle:
        summary = json.load(handle)
    model = export_onnx.load_trained_model(checkpoint, hidden_dim=summary["hidden_dim"])
    model.eval()
    session = ort.InferenceSession(artifact, providers=["CPUExecutionProvider"])

    aspirin = smiles_to_graph_rdkit("CC(=O)Oc1ccccc1C(=O)O")
    warfarin = smiles_to_graph_rdkit("CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O")
    batch1 = torch.zeros(aspirin["x"].shape[0], dtype=torch.long)
    batch2 = torch.zeros(warfarin["x"].shape[0], dtype=torch.long)

    with torch.no_grad():
        torch_prob = float(model(
            {"x": aspirin["x"], "edge_index": aspirin["edge_index"], "batch": batch1},
            {"x": warfarin["x"], "edge_index": warfarin["edge_index"], "batch": batch2},
        )["prob"].ravel()[0])

    onnx_prob = float(np.asarray(session.run(None, {
        "x1": aspirin["x"].numpy().astype(np.float32),
        "edge_index1": aspirin["edge_index"].numpy().astype(np.int64),
        "batch1": batch1.numpy().astype(np.int64),
        "x2": warfarin["x"].numpy().astype(np.float32),
        "edge_index2": warfarin["edge_index"].numpy().astype(np.int64),
        "batch2": batch2.numpy().astype(np.int64),
    })[0]).ravel()[0])

    assert abs(torch_prob - onnx_prob) < 1e-4


def test_the_published_latency_pair_is_smaller_than_the_median_dataset_pair():
    """Pins the scope of the "~0.21 ms per pair" claim (AUDIT Sec 3.2).

    bench_onnx_latency.py times aspirin + warfarin = 36 atoms. The dataset's
    median pair is 48 atoms and its largest is 260, which costs 3.9x more. The
    claim is still inside the <15 ms budget, but it must not be restated as a
    worst case, so this test fails if the benchmark pair silently becomes the
    documented reference for a size it does not represent.
    """
    from src.dataset import smiles_to_graph_rdkit

    aspirin = smiles_to_graph_rdkit("CC(=O)OC1=CC=CC=C1C(=O)O")
    warfarin = smiles_to_graph_rdkit("CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O")
    atoms = aspirin["x"].shape[0] + warfarin["x"].shape[0]
    assert atoms == 36
    assert atoms < 48, "benchmark pair must still be documented as below median"
