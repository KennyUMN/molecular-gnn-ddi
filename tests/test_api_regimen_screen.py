"""POST /api/screen scores every pair of a 2-5 drug regimen.

The screen is pairwise by construction, so each cell must be the exact score
/api/predict serves for that pair; otherwise the matrix and the detail panel
would disagree about the same two drugs.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import HTTPServer

import pytest

import api.app as app

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"

REGIMEN = [
    {"name": "Warfarin", "smiles": WARFARIN},
    {"name": "Aspirin", "smiles": ASPIRIN},
    {"name": "Ibuprofen", "smiles": IBUPROFEN},
    {"name": "Paracetamol", "smiles": PARACETAMOL},
]


@pytest.fixture(scope="module")
def server_address():
    server = HTTPServer(("127.0.0.1", 0), app.DDIRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address
    server.shutdown()
    server.server_close()


def _post(address, path, payload):
    conn = http.client.HTTPConnection(*address, timeout=120)
    try:
        conn.request("POST", path, body=json.dumps(payload),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


@pytest.fixture(scope="module")
def screen(server_address):
    status, body = _post(server_address, "/api/screen", {"drugs": REGIMEN})
    assert status == 200, body
    return body


def test_screen_scores_every_pair_once(screen) -> None:
    assert screen["pair_count"] == 6
    keys = {(p["i"], p["j"]) for p in screen["pairs"]}
    assert keys == {(i, j) for i in range(4) for j in range(i + 1, 4)}


def test_screen_ranks_highest_risk_first(screen) -> None:
    scores = [p["personalized_risk_score"] for p in screen["pairs"] if p["available"]]
    assert scores == sorted(scores, reverse=True)


def test_screen_declares_itself_pairwise(screen) -> None:
    assert screen["method"] == "pairwise"
    assert "not a higher-order" in screen["note"]


def test_screen_cell_matches_single_pair_prediction(server_address, screen) -> None:
    top = screen["pairs"][0]
    names = {d["name"]: d["smiles"] for d in REGIMEN}
    status, single = _post(server_address, "/api/predict", {
        "drug1": top["drug1"], "drug2": top["drug2"],
        "drug1_smiles": names[top["drug1"]], "drug2_smiles": names[top["drug2"]],
    })
    assert status == 200, single
    assert top["personalized_risk_score"] == single["personalized_risk_score"]
    assert top["risk_level"] == single["risk_level"]
    assert top["regime"] == single["regime"]["regime"]


@pytest.mark.parametrize("drugs", [
    REGIMEN[:1],
    REGIMEN + [{"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
               {"name": "Ethanol", "smiles": "CCO"}],
    "Warfarin,Aspirin",
    [REGIMEN[0], REGIMEN[0]],
    [REGIMEN[0], {"name": "Blank", "smiles": ""}],
    [REGIMEN[0], {"name": "Junk", "smiles": "not-a-smiles"}],
])
def test_screen_rejects_bad_regimens(server_address, drugs) -> None:
    status, body = _post(server_address, "/api/screen", {"drugs": drugs})
    assert status == 422
    assert "error" in body


def test_screen_rejects_non_object_patient_profile(server_address) -> None:
    status, body = _post(server_address, "/api/screen",
                         {"drugs": REGIMEN[:2], "patient_profile": [70]})
    assert status == 400
    assert "error" in body
