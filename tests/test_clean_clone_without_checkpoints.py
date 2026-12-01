"""A clone without the gitignored checkpoints must degrade honestly, not crash.

`models/best_model.pt`, `runs_kaggle/*/best_model.pt`,
`runs_kaggle_multiclass/*/best_model.pt` and `runs_multimodal/best_hybrid_model.pt`
are all gitignored, so the first thing a reviewer who clones this repository runs
is the API with no weights at all. Each of the four loaders has a fallback path,
but nothing proved they hold together. Two failures would be read as the
published numbers being unreproducible: a traceback, or a 200 response still
advertising a head that never loaded. These tests pin the contract that is
actually served -- a curated pair keeps its checked-in clinical score, an
uncurated pair is refused with an explicit 503, and no absent head claims to be
enabled either way.
"""
from __future__ import annotations

import json

import pytest

from api import app

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
AMIODARONE = "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1"

PATIENT = {"age": 78, "creatinine": 1.9, "alt": 60.0, "ast": 55.0, "bilirubin": 1.4}

# Every module-level cache a loader writes its result into. Replacing each with
# an empty dict is what lets one test see a tree with no weights in it.
_CACHES = ("_STAGE1_CACHE", "_HYBRID_CACHE", "_MULTICLASS_CACHE", "_TYPE_DESC_CACHE")


@pytest.fixture
def clean_clone(monkeypatch, tmp_path):
    """Point every checkpoint path at an empty directory and drop cached loads."""
    missing = str(tmp_path / "absent.pt")
    monkeypatch.setattr(app, "MODEL_CHECKPOINT", missing, raising=False)
    monkeypatch.setattr(app, "HYBRID_CHECKPOINT", missing, raising=False)
    monkeypatch.setattr(app, "MULTICLASS_CHECKPOINTS",
                        {"random": missing, "cold_start": missing}, raising=False)
    for name in _CACHES:
        if isinstance(getattr(app, name, None), dict):
            monkeypatch.setattr(app, name, {}, raising=False)
    # monkeypatch restores the populated caches afterwards, so the rest of the
    # suite keeps serving from the real checkpoints.


def test_curated_pair_still_answers_from_the_checked_in_clinical_table(clean_clone):
    """The curated table is tracked in git, so curated pairs stay answerable."""
    result = app.build_prediction(ASPIRIN, WARFARIN, patient_profile=PATIENT)
    assert isinstance(result, dict)
    assert result["clinical_curation_applied"] is True
    assert result["curation_source"]
    assert result["risk_level"] in {"Safe", "Medium", "High"}


def test_uncurated_pair_is_refused_rather_than_scored_by_a_missing_model(clean_clone):
    """No weights and no curated rule must yield a refusal, never a fabricated score."""
    assert app.find_clinical_rule("d1", "d2", WARFARIN, AMIODARONE) is None, (
        "this pair must stay outside the curated table for the refusal to be the "
        "path under test"
    )
    assert app.build_prediction(WARFARIN, AMIODARONE, patient_profile=PATIENT) is None


def test_the_refusal_reaches_the_client_as_an_explicit_503(clean_clone):
    """A null body behind HTTP 200 would read as `no interaction`; it must be 503."""
    sent = {}

    class _Recorder(app.DDIRequestHandler):
        def __init__(self):  # bypass BaseHTTPRequestHandler's socket setup
            pass

        def _send_json(self, payload, status=200):
            sent["payload"] = payload
            sent["status"] = status

    _Recorder()._send_prediction(WARFARIN, AMIODARONE, patient_profile=PATIENT)

    assert sent["status"] == 503
    assert "error" in sent["payload"]
    assert "GNN unavailable" in sent["payload"]["error"]
    # The body must not carry a score the server could not compute.
    assert "interaction_probability" not in sent["payload"]
    json.dumps(sent["payload"])  # the refusal must still be serializable


def test_no_absent_head_claims_to_be_enabled(clean_clone):
    """Every head that failed to load must report its absence, never `enabled: True`."""
    result = app.build_prediction(ASPIRIN, WARFARIN, patient_profile=PATIENT)

    assert result["prediction_mode"] == "unimodal"
    assert result["multimodal"]["enabled"] is False
    assert result["multimodal"]["clinical_ade_probability"] is None
    assert result["clinical_ade_probability"] is None
    assert result["stage1_backend"] != "gnn_fp32"

    # The 86-class head reports absence as a null block rather than a dict; what
    # matters is that it never advertises a mechanism it could not compute.
    type_block = result["interaction_type_prediction"]
    assert type_block is None or type_block.get("enabled") is False
    if type_block is None:
        assert result["predicted_interaction_type"] is None


def test_the_loaders_report_absence_instead_of_raising(clean_clone):
    """Each loader returns None on an empty tree; a raise would reach the client as 500."""
    assert app.load_stage1_model() is None
    assert app.load_hybrid_model() is None
    assert app.load_multiclass_model("random") is None
    assert app.load_multiclass_model("cold_start") is None
