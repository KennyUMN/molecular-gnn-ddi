"""The last-resort checkpoint was a near-chance model nobody had measured.

`models/molecular_gnn_ddi.onnx` and `models/molecular_gnn_ddi_int8.onnx` are the
artifacts the specification calls deployable. Matching their initializers
against every checkpoint in the repo (33/33 tensors, atol 1e-6) shows both
descend from `models/best_model.pt` and from **no** `runs_kaggle` run at all, so
no report measures the weights that were shipped. Scoring that file directly
(`runs_kaggle/orphan_served_onnx_checkpoint.json`) gives AUROC 0.5728 random /
0.5443 cold_start / 0.5854 scaffold — against 0.9493 / 0.7590 / 0.6605 for the
measured runs. It is barely better than a coin toss.

That file used to sit in `_CKPT_CANDIDATES` as the silent last resort, so on any
machine where `runs_kaggle/random/best_model.pt` was missing the API would have
answered from it while every document promised 0.9493. Both paths are gitignored
and untracked, so which one exists is a property of the individual machine, not
of the repository.

The fix keeps the file usable when someone names it deliberately through
`DDI_CHECKPOINT`, and removes it as an automatic fallback. These tests pin that
asymmetry plus the measurement that justifies it.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import api.app as app  # noqa: E402

ORPHAN_METRICS = ROOT / "runs_kaggle/orphan_served_onnx_checkpoint.json"
UNMEASURED_RELATIVE_PATH = "models/best_model.pt"
MEASURED_AUROC = {"random": 0.9493, "cold_start": 0.7590, "scaffold": 0.6605}
NEAR_CHANCE_CEILING = 0.60


@pytest.fixture(scope="module")
def orphan():
    return json.loads(ORPHAN_METRICS.read_text())


class TestTheMeasurement:
    def test_the_orphan_metrics_artifact_exists(self, orphan):
        assert orphan["checkpoint"] == UNMEASURED_RELATIVE_PATH
        assert set(orphan["splits"]) == {"random", "cold_start", "scaffold"}

    @pytest.mark.parametrize("split", ["random", "cold_start", "scaffold"])
    def test_the_unmeasured_checkpoint_is_near_chance(self, split, orphan):
        auroc = orphan["splits"][split]["auroc"]
        assert auroc < NEAR_CHANCE_CEILING, (
            f"{split} AUROC {auroc} is no longer near chance; if this "
            "checkpoint was retrained the whole finding needs rewriting"
        )

    @pytest.mark.parametrize("split", ["random", "cold_start", "scaffold"])
    def test_it_is_far_below_the_measured_run_on_every_split(
            self, split, orphan):
        gap = MEASURED_AUROC[split] - orphan["splits"][split]["auroc"]
        assert gap > 0.05, (
            f"{split}: the shipped-ONNX checkpoint must be measurably worse "
            f"than the published run, gap was {gap}"
        )

    def test_the_artifact_records_why_it_was_measured(self, orphan):
        why = orphan["why"].lower()
        assert "onnx" in why and "no report" in why


class TestItIsNoLongerASilentFallback:
    def test_it_is_absent_from_the_automatic_candidates(self):
        automatic = [str(path) for path in app._CKPT_CANDIDATES[1:] if path]
        assert not any(path.endswith(UNMEASURED_RELATIVE_PATH)
                       for path in automatic), (
            "a checkpoint scoring 0.54-0.59 AUROC must never be reached by "
            "falling through; see runs_kaggle/orphan_served_onnx_checkpoint.json"
        )

    def test_a_measured_run_is_still_the_automatic_choice(self):
        automatic = [str(path) for path in app._CKPT_CANDIDATES[1:] if path]
        assert any("runs_kaggle" in path for path in automatic)

    def test_the_environment_override_is_still_first(self):
        assert app._CKPT_CANDIDATES[0] is None or isinstance(
            app._CKPT_CANDIDATES[0], str), (
            "slot 0 must stay the DDI_CHECKPOINT override so an operator can "
            "still name this file deliberately"
        )

    def test_the_code_names_the_measurement(self):
        source = (ROOT / "api/app.py").read_text()
        assert "0.5728" in source or "orphan_served_onnx_checkpoint" in source, (
            "the next reader must be able to find out why the fallback was "
            "removed without reading the audit report"
        )

    def test_the_resolved_checkpoint_is_not_the_unmeasured_one(self):
        if app.MODEL_CHECKPOINT is None:
            pytest.skip("no checkpoint resolvable on this machine")
        resolved = str(app.MODEL_CHECKPOINT)
        if resolved == (ROOT / UNMEASURED_RELATIVE_PATH).as_posix():
            assert False, "the API resolved to the near-chance checkpoint"


MEASURED_CHECKPOINT = ROOT / "runs_kaggle/random/best_model.pt"
SHIPPED_ONNX = ROOT / "models/molecular_gnn_ddi.onnx"
SHIPPED_INT8 = ROOT / "models/molecular_gnn_ddi_int8.onnx"
REEXPORT_REPORT = ROOT / "runs_kaggle/served_onnx_reexport.json"


class TestTheShippedOnnxDescendsFromTheMeasuredCheckpoint:
    """Provenance, not just loadability.

    Matching initializers against checkpoints is what caught the problem in the
    first place, so it is also what has to keep it caught. A re-export from the
    wrong checkpoint would still load and still pass a parity check against
    itself; only the weight match says which run it came from.
    """

    def test_the_reexport_is_recorded(self):
        payload = json.loads(REEXPORT_REPORT.read_text())
        assert payload["source_checkpoint"] == "runs_kaggle/random/best_model.pt"
        for label in ("fp32", "int8"):
            assert payload["artifacts"][label]["ort_loads"] is True

    @pytest.mark.parametrize("artifact", [SHIPPED_ONNX, SHIPPED_INT8])
    def test_both_artifacts_load_in_onnxruntime(self, artifact):
        ort = pytest.importorskip("onnxruntime")
        if not artifact.exists():
            pytest.skip(f"{artifact.name} is untracked and absent here")
        ort.InferenceSession(str(artifact),
                             providers=["CPUExecutionProvider"])

    def test_the_fp32_graph_carries_the_measured_weights(self):
        onnx = pytest.importorskip("onnx")
        torch = pytest.importorskip("torch")
        numpy = pytest.importorskip("numpy")
        from onnx import numpy_helper

        if not (SHIPPED_ONNX.exists() and MEASURED_CHECKPOINT.exists()):
            pytest.skip("untracked artifacts absent on this machine")

        graph = onnx.load(str(SHIPPED_ONNX)).graph
        initializers = [numpy_helper.to_array(item)
                        for item in graph.initializer]
        state = torch.load(MEASURED_CHECKPOINT, map_location="cpu")
        tensors = [value.detach().cpu().numpy()
                   for value in state.values() if hasattr(value, "detach")]

        matched = sum(
            any(candidate.shape == tensor.shape
                and numpy.allclose(candidate, tensor, atol=1e-6)
                for candidate in initializers)
            for tensor in tensors
        )
        assert matched == len(tensors), (
            f"only {matched}/{len(tensors)} tensors of the measured checkpoint "
            "appear in the shipped FP32 graph; the artifact was exported from "
            "some other run, which is exactly the 8.9 defect returning"
        )

    def test_the_orphan_checkpoint_is_no_longer_the_source(self):
        onnx = pytest.importorskip("onnx")
        torch = pytest.importorskip("torch")
        numpy = pytest.importorskip("numpy")
        from onnx import numpy_helper

        orphan_path = ROOT / UNMEASURED_RELATIVE_PATH
        if not (SHIPPED_ONNX.exists() and orphan_path.exists()):
            pytest.skip("untracked artifacts absent on this machine")

        graph = onnx.load(str(SHIPPED_ONNX)).graph
        initializers = [numpy_helper.to_array(item)
                        for item in graph.initializer]
        state = torch.load(orphan_path, map_location="cpu")
        tensors = [value.detach().cpu().numpy()
                   for value in state.values() if hasattr(value, "detach")]

        matched = sum(
            any(candidate.shape == tensor.shape
                and numpy.allclose(candidate, tensor, atol=1e-6)
                for candidate in initializers)
            for tensor in tensors
        )
        assert matched == 0, (
            f"{matched} tensors of the near-chance checkpoint are still in the "
            "shipped graph"
        )
