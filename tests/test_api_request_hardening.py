"""HTTP boundary checks for the demo API: malformed requests get a clean 4xx
and server-side failures never echo internal details to the client."""
import http.client
import json
import threading
from http.server import HTTPServer
from unittest import mock

import pytest

import api.app as app

ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"
PARACETAMOL = "CC(=O)NC1=CC=C(O)C=C1"
INTERNAL_DETAIL = "/srv/private/checkpoint.pt"


@pytest.fixture(scope="module")
def server_address():
    server = HTTPServer(("127.0.0.1", 0), app.DDIRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address
    server.shutdown()
    server.server_close()


def _request(address, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection(*address, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    finally:
        conn.close()


def _post_json(address, payload):
    return _request(address, "POST", "/api/predict", body=json.dumps(payload),
                    headers={"Content-Type": "application/json"})


@pytest.mark.parametrize("payload", [[1, 2], "text", 7, None])
def test_non_object_json_body_is_a_client_error(server_address, payload):
    status, body = _post_json(server_address, payload)
    assert status == 400
    assert "error" in body


def test_non_object_patient_profile_is_a_client_error(server_address):
    status, body = _post_json(server_address, {"drug1_smiles": ASPIRIN, "drug2_smiles": PARACETAMOL,
                                               "patient_profile": "elderly"})
    assert status == 400
    assert "patient_profile" in body["error"]


def test_oversized_body_is_rejected_before_it_is_read(server_address):
    conn = http.client.HTTPConnection(*server_address, timeout=10)
    try:
        conn.putrequest("POST", "/api/predict")
        conn.putheader("Content-Length", str(app.MAX_REQUEST_BODY_BYTES + 1))
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 413
    finally:
        conn.close()


@pytest.mark.parametrize("length", ["-5", "abc"])
def test_invalid_content_length_is_a_client_error(server_address, length):
    conn = http.client.HTTPConnection(*server_address, timeout=10)
    try:
        conn.putrequest("POST", "/api/predict")
        conn.putheader("Content-Length", length)
        conn.endheaders()
        assert conn.getresponse().status == 400
    finally:
        conn.close()


def test_post_internal_error_does_not_leak_details(server_address):
    with mock.patch.object(app, "build_prediction", side_effect=RuntimeError(INTERNAL_DETAIL)):
        status, body = _post_json(server_address, {"drug1_smiles": ASPIRIN, "drug2_smiles": PARACETAMOL})
    assert status == 500
    assert INTERNAL_DETAIL not in json.dumps(body)


def test_get_internal_error_returns_json_without_details(server_address):
    path = f"/api/predict?drug1=x&drug2=y&drug1_smiles={ASPIRIN}&drug2_smiles={PARACETAMOL}"
    with mock.patch.object(app, "build_prediction", side_effect=RuntimeError(INTERNAL_DETAIL)):
        status, body = _request(server_address, "GET", path)
    assert status == 500
    assert INTERNAL_DETAIL not in json.dumps(body)


def test_nan_patient_number_is_a_client_error(server_address):
    raw = json.dumps({"drug1_smiles": ASPIRIN, "drug2_smiles": PARACETAMOL,
                      "patient_profile": {"egfr": float("nan")}})
    status, body = _request(server_address, "POST", "/api/predict", body=raw,
                            headers={"Content-Type": "application/json"})
    assert status in (400, 422)
    assert "egfr" in body["error"]
