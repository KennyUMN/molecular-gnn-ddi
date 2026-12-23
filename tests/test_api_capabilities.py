"""The capability report the client reads before it offers any control.

The hosted preview (`web/api/index.py`) has no PyTorch and replays frozen
predictions, a fresh clone has no checkpoints at all, and a full checkout
answers everything. Before `/api/capabilities` existed, the client offered the
same controls in all three cases and a reviewer found out which ones this
deployment could not serve by watching a request fail. These tests pin the
report to the artifacts on disk, and pin the feature names the client gates on
to the names the server publishes, so neither side can drift alone.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest

import api.app as app

ROOT = Path(__file__).resolve().parent.parent
CLIENT = ROOT / "api" / "mock_mobile_client.html"


@pytest.fixture(scope="module")
def server_address():
    server = HTTPServer(("127.0.0.1", 0), app.DDIRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address
    server.shutdown()
    server.server_close()


def _get_json(address, path):
    conn = http.client.HTTPConnection(*address, timeout=10)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        body = response.read()
        return response.status, json.loads(body)
    finally:
        conn.close()


def test_capabilities_reports_a_local_deployment(server_address):
    status, payload = _get_json(server_address, "/api/capabilities")
    assert status == 200
    assert payload["deployment"] == "local"
    assert payload["notice"] is None, (
        "the client prints notice verbatim in the deployment strip; a local "
        "checkout has no restriction to announce"
    )


def test_features_follow_the_artifacts_on_disk(server_address):
    _, payload = _get_json(server_address, "/api/capabilities")
    features = payload["features"]
    assert features["patient_context"] is Path(app.HYBRID_CHECKPOINT).exists()
    assert features["atom_attribution"] is Path(app.MODEL_CHECKPOINT).exists()
    assert features["mechanism_head"] is any(
        Path(p).exists() for p in app.MULTICLASS_CHECKPOINTS.values())
    assert features["custom_smiles"] is True, (
        "the local API featurises SMILES with RDKit at request time")


def test_catalog_count_matches_the_catalog_endpoint(server_address):
    """The header badge is drawn from one of these and the drawer from the other."""
    _, capabilities = _get_json(server_address, "/api/capabilities")
    _, drugs = _get_json(server_address, "/api/drugs")
    assert capabilities["catalog"]["drugs"] == drugs["count"]
    assert capabilities["catalog"]["curated"] == len(app.DRUG_DB)


def test_provenance_hashes_match_the_served_artifacts(server_address):
    _, payload = _get_json(server_address, "/api/capabilities")
    provenance = payload["provenance"]
    checkpoint = Path(app.MODEL_CHECKPOINT)
    if not checkpoint.exists():
        pytest.skip(f"{checkpoint.name} is gitignored; nothing to hash here")
    assert provenance["checkpoint_md5"] == hashlib.md5(
        checkpoint.read_bytes()).hexdigest(), (
        "the strip and the copied citation line name this hash; a stale value "
        "would attribute a reviewer's numbers to the wrong checkpoint")
    assert provenance["stage1_runtime"] == app.STAGE1_RUNTIME


def test_client_gates_only_on_published_feature_names(server_address):
    """A flag the client checks but the server never sends reads as 'on'."""
    _, payload = _get_json(server_address, "/api/capabilities")
    published = set(payload["features"])
    html = CLIENT.read_text(encoding="utf-8")
    gated = set(re.findall(r'can\("([a-z_]+)"\)', html))
    required = {name for group in re.findall(r"requires:\s*\[([^\]]*)\]", html)
                for name in re.findall(r'"([a-z_]+)"', group)}
    unknown = (gated | required) - published
    assert not unknown, (
        f"api/mock_mobile_client.html gates on {sorted(unknown)}, which "
        "build_capabilities() does not publish")


def test_walkthrough_reads_fields_a_prediction_actually_has():
    """Every number the reviewer walkthrough prints comes from these keys."""
    checkpoint = Path(app.MODEL_CHECKPOINT)
    if not checkpoint.exists() and not Path(app.STAGE1_ONNX).exists():
        pytest.skip("stage 1 artifacts are gitignored; no live prediction to read")
    result = app.build_prediction(
        app.DRUG_DB["Warfarin"], app.DRUG_DB["Aspirin"],
        drug1="Warfarin", drug2="Aspirin")
    assert result is not None
    for field in ("molecular_ddi_probability", "raw_in_silico_gnn_prob",
                  "clinical_curation_applied", "curation_source", "severity",
                  "stage1_backend", "regime"):
        assert field in result, f"the walkthrough prints {field}"
    for field in ("regime", "unseen_drugs", "expected_auroc"):
        assert field in result["regime"], f"the walkthrough prints regime.{field}"
