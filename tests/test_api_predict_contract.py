"""The response contract `api/mock_mobile_client.html` actually depends on.

Every other API test either mocks `build_prediction` (request hardening) or calls
it in-process (Stage 2 behaviour). Nobody exercised the happy path over HTTP, so
the field names the shipped client reads were pinned by nothing: renaming
`personalized_risk_score` would leave 279 tests green and a blank screen on the
phone. These tests boot the real handler, POST the exact body the client builds
(`api/mock_mobile_client.html:514`), and pin the field names, types and ranges —
plus GET/POST agreement, since the same payload is served by two code paths.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import HTTPServer
from urllib.parse import urlencode

import pytest

import api.app as app

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"

# Read off api/mock_mobile_client.html: every `d.<field>` the renderer touches
# on a successful prediction.
CLIENT_FIELDS = {
    "atom_attributions": dict,
    "clinical_curation_applied": bool,
    "clinical_mechanism": (str, type(None)),
    "drug1_smiles": str,
    "drug2_smiles": str,
    "heuristic_penalties_applied": bool,
    "inference_latency_ms": (int, float),
    "matched_cyp_substructures": dict,
    "molecular_ddi_probability": (int, float),
    "multimodal": dict,
    "outcome_source": str,
    "personalized_risk_score": (int, float),
    "prediction_mode": str,
    "raw_in_silico_gnn_prob": (int, float),
    "risk_deltas": dict,
    "risk_level": str,
    "severity": str,
    "stage1_backend": str,
    "tier_applied": (str, int),
}

PROBABILITY_FIELDS = (
    "molecular_ddi_probability",
    "personalized_risk_score",
    "raw_in_silico_gnn_prob",
    "interaction_probability",
)


@pytest.fixture(scope="module")
def server_address():
    server = HTTPServer(("127.0.0.1", 0), app.DDIRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address
    server.shutdown()
    server.server_close()


def _post(address, payload):
    conn = http.client.HTTPConnection(*address, timeout=60)
    try:
        body = json.dumps(payload)
        conn.request("POST", "/api/predict", body=body,
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def _get(address, params):
    conn = http.client.HTTPConnection(*address, timeout=60)
    try:
        conn.request("GET", "/api/predict?" + urlencode(params))
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


@pytest.fixture(scope="module")
def pair_payload():
    return {
        "drug1": "Warfarin",
        "drug2": "Aspirin",
        "drug1_smiles": WARFARIN,
        "drug2_smiles": ASPIRIN,
    }


@pytest.fixture(scope="module")
def prediction(server_address, pair_payload):
    status, body = _post(server_address, pair_payload)
    assert status == 200, body
    return body


def test_response_carries_no_error_key(prediction) -> None:
    """The client treats any `error` key as a failed prediction."""
    assert "error" not in prediction


@pytest.mark.parametrize("field, expected_type", sorted(CLIENT_FIELDS.items()))
def test_client_field_is_present_and_typed(prediction, field, expected_type) -> None:
    assert field in prediction, f"{field} is read by the shipped client"
    assert isinstance(prediction[field], expected_type)


@pytest.mark.parametrize("field", PROBABILITY_FIELDS)
def test_probabilities_are_in_unit_range(prediction, field) -> None:
    assert 0.0 <= float(prediction[field]) <= 1.0


def test_latency_is_a_positive_number(prediction) -> None:
    assert prediction["inference_latency_ms"] > 0


def test_risk_level_is_one_of_the_three_bands(prediction) -> None:
    assert prediction["risk_level"] in {"Safe", "Medium", "High"}


def test_get_and_post_agree_on_the_same_pair(server_address, pair_payload,
                                             prediction) -> None:
    """Two code paths serve this payload; they must not drift apart."""
    status, via_get = _get(server_address, pair_payload)
    assert status == 200, via_get
    volatile = {"inference_latency_ms"}
    assert {k: v for k, v in via_get.items() if k not in volatile} == \
           {k: v for k, v in prediction.items() if k not in volatile}


def test_get_honours_an_explicit_structure_over_the_name_lookup(
        server_address) -> None:
    """A caller who passes a structure means it, even for a known drug name.

    `DRUG_DB["Aspirin"]` holds the Kekule form. Passing a deliberately different
    molecule under the same name must predict on the molecule, not on the name:
    the earlier `DRUG_DB.get(name, supplied)` order silently discarded it.
    """
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    assert app.DRUG_DB["Aspirin"] != caffeine
    status, body = _get(server_address, {
        "drug1": "Warfarin", "drug2": "Aspirin",
        "drug1_smiles": WARFARIN, "drug2_smiles": caffeine,
    })
    assert status == 200, body
    assert body["drug2_smiles"] == caffeine


def test_prediction_is_commutative_over_http(server_address, pair_payload,
                                             prediction) -> None:
    """f(A,B) == f(B,A) holds in src/model.py; it must survive the API layer."""
    swapped = {
        "drug1": pair_payload["drug2"],
        "drug2": pair_payload["drug1"],
        "drug1_smiles": pair_payload["drug2_smiles"],
        "drug2_smiles": pair_payload["drug1_smiles"],
    }
    status, body = _post(server_address, swapped)
    assert status == 200, body
    assert body["raw_in_silico_gnn_prob"] == \
        pytest.approx(prediction["raw_in_silico_gnn_prob"], abs=1e-6)


def test_hybrid_routes_unimodal_vs_multimodal_without_heuristic_penalties(
    server_address, pair_payload
) -> None:
    """Drugs-only -> unimodal (TDC DrugBank); drugs + patient -> multimodal (MIMIC-IV ADE), zero heuristic deltas."""
    status, plain = _post(server_address, pair_payload)
    assert status == 200, plain
    assert plain["prediction_mode"] == "unimodal"
    assert plain["outcome_source"] == "tdc_drugbank"
    assert plain["heuristic_penalties_applied"] is False
    assert plain["risk_deltas"] == {}
    assert plain["clinical_ade_probability"] is None
    assert plain["personalized_risk_score"] == pytest.approx(plain["molecular_ddi_probability"], abs=1e-6)

    with_profile = dict(pair_payload, patient_profile={"age": 78, "egfr": 35.0, "inr": 2.9})
    status, mm = _post(server_address, with_profile)
    assert status == 200, mm
    assert mm["heuristic_penalties_applied"] is False
    assert mm["risk_deltas"] == {}
    assert mm["molecular_ddi_probability"] == pytest.approx(plain["molecular_ddi_probability"], abs=1e-6)
    if app.load_hybrid_model() is not None:
        assert mm["prediction_mode"] == "multimodal"
        assert mm["outcome_source"] == "mimic_iv_proven_ade"
        assert mm["clinical_ade_probability"] is not None
        assert 0.0 <= float(mm["clinical_ade_probability"]) <= 1.0
        assert mm["personalized_risk_score"] == pytest.approx(mm["clinical_ade_probability"], abs=1e-6)
        assert set(["age", "egfr", "inr"]).issubset(set(mm["patient_factors_used"]["observed_features"]))
