"""The API must serve the ONNX file whose latency and size the papers report.

bench_onnx_latency.py times runs_kaggle/random/molecular_gnn_ddi.onnx and the
manuscripts quote its 815.4 KiB and ~0.21 ms. Before this change the API
answered from the PyTorch checkpoint, so the published deployment numbers
described an artifact nothing served. These tests pin the served path to the
benchmarked path, check that the served probability is that file's output,
and check that an ONNX file exported from other weights is refused.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from _artifacts import CHECKPOINT_HINT, skip_unless_model_backend  # noqa: E402

import api.app as app  # noqa: E402

# Simvastatin + Digoxin: both in the served training scope, no curated rule,
# so the GNN probability is what the response serves.
UNCURATED_PAIR = ("simvastatin", "digoxin")


def _uncurated_smiles():
    db = {k.lower(): v for k, v in app.DRUG_DB.items()}
    if not all(name in db for name in UNCURATED_PAIR):
        pytest.skip("drug database lacks the uncurated test pair")
    return db[UNCURATED_PAIR[0]], db[UNCURATED_PAIR[1]]


def _need_onnx_artifacts():
    if not (Path(app.MODEL_CHECKPOINT).exists() and Path(app.STAGE1_ONNX).exists()):
        pytest.skip(CHECKPOINT_HINT)


@pytest.fixture
def fresh_caches(monkeypatch):
    monkeypatch.setattr(app, "_ONNX_CACHE", {})
    yield


class TestServedPathIsTheBenchmarkedPath:
    def test_default_onnx_is_the_file_the_latency_benchmark_times(self, monkeypatch):
        import bench_onnx_latency

        monkeypatch.delenv("DDI_ONNX_MODEL", raising=False)
        benchmarked = (ROOT / bench_onnx_latency.MODELS["random"]).resolve()
        assert Path(app._ONNX_CANDIDATES[-1]).resolve() == benchmarked, (
            "the default served ONNX must be the file runs_kaggle/onnx_latency.json measured"
        )

    def test_default_onnx_sits_beside_the_served_checkpoint(self):
        assert Path(app._ONNX_CANDIDATES[-1]).parent == Path(app.MODEL_CHECKPOINT).parent

    def test_onnx_is_the_default_runtime(self):
        import os

        if "DDI_STAGE1_RUNTIME" in os.environ:
            pytest.skip("runtime overridden by DDI_STAGE1_RUNTIME in this environment")
        assert app.STAGE1_RUNTIME == "onnx"


class TestServedProbabilityComesFromOnnx:
    def test_response_reports_the_onnx_runtime(self, fresh_caches):
        _need_onnx_artifacts()
        result = app.build_prediction(*_uncurated_smiles())
        skip_unless_model_backend(result)
        assert result["stage1_runtime"] == "onnxruntime"

    def test_served_probability_equals_the_onnx_output(self, fresh_caches):
        _need_onnx_artifacts()
        from src.dataset import smiles_to_graph
        from src.onnx_serving import onnx_probability, open_session

        s1, s2 = _uncurated_smiles()
        result = app.build_prediction(s1, s2)
        skip_unless_model_backend(result)
        expected = onnx_probability(open_session(app.STAGE1_ONNX),
                                    smiles_to_graph(s1), smiles_to_graph(s2))
        assert result["raw_in_silico_gnn_prob"] == pytest.approx(expected, abs=1e-4)

    def test_torch_runtime_switch_serves_pytorch(self, fresh_caches, monkeypatch):
        _need_onnx_artifacts()
        monkeypatch.setattr(app, "STAGE1_RUNTIME", "torch")
        result = app.build_prediction(*_uncurated_smiles())
        skip_unless_model_backend(result)
        assert result["stage1_runtime"] == "pytorch"


class TestMismatchedOnnxIsRefused:
    def test_onnx_from_other_weights_is_not_served(self, fresh_caches, monkeypatch, tmp_path):
        """Audit 8.9: models/*.onnx once descended from an unmeasured checkpoint."""
        _need_onnx_artifacts()
        import torch

        from src.export_onnx import export_model_to_onnx
        from src.model import MolecularGNN_DDI

        torch.manual_seed(0)
        stranger = tmp_path / "stranger.pt"
        torch.save(MolecularGNN_DDI(in_atom_features=24, hidden_dim=64,
                                    num_gnn_layers=3).state_dict(), stranger)
        onnx_path = tmp_path / "stranger.onnx"
        export_model_to_onnx(str(stranger), str(onnx_path), quantize_int8=False)
        monkeypatch.setattr(app, "STAGE1_ONNX", str(onnx_path))

        assert app.load_stage1_onnx() is None
        result = app.build_prediction(*_uncurated_smiles())
        skip_unless_model_backend(result)
        assert result["stage1_runtime"] == "pytorch"

    def test_curated_rule_has_no_stage1_runtime_when_gnn_absent(self, fresh_caches, monkeypatch):
        monkeypatch.setattr(app, "_STAGE1_CACHE", {"model": None})
        monkeypatch.setattr(app, "_ENSEMBLE_CACHE", {"members": []})
        result = app.build_prediction(app.DRUG_DB["Warfarin"], app.DRUG_DB["Aspirin"])
        assert result["stage1_backend"] == "curated_fallback"
        assert result["stage1_runtime"] is None
