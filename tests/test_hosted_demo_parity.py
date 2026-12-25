"""Parity, provenance, and contract tests for the hosted PharmaGNN reviewer demo.

Verifies that:
  1. web/api/index.py imports only the Python standard library.
  2. web/vercel.json routes /api/(.*) to the single serverless function.
  3. web/public/index.html is byte-identical to api/mock_mobile_client.html.
  4. Frozen fixtures and hosted HTTP responses match api/app.py field-for-field
     (excluding inference_latency_ms) across 26 pairs spanning all 20 drugs and
     across 3 multi-drug regimens.
  5. Unknown SMILES and out-of-catalog inputs return HTTP 422 with the local
     API hint rather than fabricating scores.
  6. Without multimodal weights, a hosted request carrying patient_profile
     returns the unimodal prediction with multimodal.reason ==
     "hosted_preview_without_torch".

Fixtures under web/demo/ and web/public/index.html are local build
outputs and not committed to git, so fixture-dependent tests skip cleanly on a
fresh clone without checkpoints or build outputs.
"""

from __future__ import annotations

import ast
import hashlib
import http.client
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
from http.server import HTTPServer
from urllib.parse import urlencode

import pytest

from tests._artifacts import (
    SERVED_CHECKPOINT,
    need_checkpoints,
    requires_served_checkpoint,
    skip_unless_model_backend,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
HANDLER_PATH = WEB_DIR / "api" / "index.py"
VERCEL_CONFIG = WEB_DIR / "vercel.json"
PUBLIC_INDEX = WEB_DIR / "public" / "index.html"
CLIENT_SOURCE = REPO_ROOT / "api" / "mock_mobile_client.html"
DEMO_DIR = WEB_DIR / "demo"
DRUGS_DB_PATH = REPO_ROOT / "data" / "drugs_database.json"
RANDOM_ONNX = REPO_ROOT / "runs_kaggle" / "random" / "molecular_gnn_ddi.onnx"

DEMO_HINT = (
    "web/demo/ not built; generate it with "
    "`.venv/bin/python tools/build_web_demo.py`"
)
INDEX_HINT = (
    "web/public/index.html not built; generate it with "
    "`.venv/bin/python tools/build_web_demo.py`"
)

requires_demo_fixtures = pytest.mark.skipif(not (DEMO_DIR / "manifest.json").is_file(), reason=DEMO_HINT)
requires_public_index = pytest.mark.skipif(not PUBLIC_INDEX.is_file(), reason=INDEX_HINT)

# 26 ordered pairs touching every one of the 20 catalog drugs, covering:
# curated high-risk, curated safe, uncurated transductive, Lisinopril 3-seed
# cold-start bag (partially_inductive), and explicit (A,B) / (B,A) swap pairs.
PARITY_PAIRS = [
    ("Warfarin", "Aspirin"),
    ("Aspirin", "Warfarin"),
    ("Warfarin", "Ibuprofen"),
    ("Warfarin", "Paracetamol"),
    ("Simvastatin", "Amiodarone"),
    ("Amiodarone", "Simvastatin"),
    ("Sildenafil", "Nitroglycerin"),
    ("Nitroglycerin", "Sildenafil"),
    ("Simvastatin", "Fluconazole"),
    ("Methotrexate", "Aspirin"),
    ("Clopidogrel", "Omeprazole"),
    ("Digoxin", "Amiodarone"),
    ("Paracetamol", "Ibuprofen"),
    ("Simvastatin", "Metformin"),
    ("Omeprazole", "Paracetamol"),
    ("Warfarin", "Amiodarone"),
    ("Diazepam", "Tramadol"),
    ("Ciprofloxacin", "Warfarin"),
    ("Diltiazem", "Simvastatin"),
    ("Furosemide", "Digoxin"),
    ("Lisinopril", "Aspirin"),
    ("Aspirin", "Lisinopril"),
    ("Lisinopril", "Furosemide"),
    ("Lisinopril", "Metformin"),
    ("Tramadol", "Fluconazole"),
    ("Diltiazem", "Ciprofloxacin"),
]

SCREEN_REGIMENS = [
    ["Warfarin", "Aspirin", "Ibuprofen", "Paracetamol"],
    ["Lisinopril", "Amiodarone", "Simvastatin"],
    ["Digoxin", "Amiodarone", "Clopidogrel", "Omeprazole", "Metformin"],
]


def _load_hosted_module():
    spec = importlib.util.spec_from_file_location("hosted_demo_api_index", HANDLER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _catalog_map() -> dict[str, str]:
    return json.loads(DRUGS_DB_PATH.read_text(encoding="utf-8"))


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_volatile(payload: dict) -> dict:
    return {
        k: v
        for k, v in payload.items()
        if k != "inference_latency_ms" and not k.startswith("_")
    }


@pytest.fixture(scope="module")
def hosted_module():
    return _load_hosted_module()


@pytest.fixture(scope="module")
def hosted_server(hosted_module):
    if not DEMO_DIR.is_dir():
        pytest.skip(DEMO_HINT)
    store = hosted_module.HostedDemoStore(DEMO_DIR)

    class _BoundHandler(hosted_module.handler):
        pass

    _BoundHandler.store = store
    server = HTTPServer(("127.0.0.1", 0), _BoundHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address
    server.shutdown()
    server.server_close()


def _http_request(address, method: str, path: str, payload=None):
    conn = http.client.HTTPConnection(*address, timeout=30)
    try:
        headers = {}
        body = None
        if payload is not None:
            body = json.dumps(payload)
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, raw, dict(response.getheaders())
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Always-on structural guards (run even on a fresh clone without fixtures)
# ---------------------------------------------------------------------------


def test_hosted_handler_imports_only_python_stdlib() -> None:
    """Vercel's 250 MB budget forbids torch, rdkit, onnxruntime, numpy, and frameworks."""
    tree = ast.parse(HANDLER_PATH.read_text(encoding="utf-8"), filename=str(HANDLER_PATH))
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "hosted handler must not use relative imports"
            assert node.module is not None
            imported.add(node.module.split(".")[0])

    non_stdlib = sorted(imported - stdlib)
    assert not non_stdlib, (
        f"web/api/index.py imports non-stdlib module(s): {', '.join(non_stdlib)}"
    )


def test_vercel_config_routes_api_to_single_function() -> None:
    cfg = json.loads(VERCEL_CONFIG.read_text(encoding="utf-8"))
    assert cfg.get("outputDirectory") == "public"
    rewrites = cfg.get("rewrites") or []
    assert any(
        r.get("source") == "/api/(.*)" and str(r.get("destination", "")).startswith("/api/index")
        for r in rewrites
    ), f"missing /api/(.*) -> /api/index rewrite in {VERCEL_CONFIG}"
    fn_cfg = (cfg.get("functions") or {}).get("api/index.py") or {}
    assert "demo/**" in str(fn_cfg.get("includeFiles", "")), (
        "api/index.py must include demo/** so frozen fixtures ship in the serverless bundle"
    )


def test_parity_pair_grid_covers_all_twenty_catalog_drugs() -> None:
    catalog_names = set(_catalog_map().keys())
    covered = {name for pair in PARITY_PAIRS for name in pair}
    assert len(PARITY_PAIRS) >= 24
    assert covered == catalog_names, f"uncovered catalog drugs: {sorted(catalog_names - covered)}"


# ---------------------------------------------------------------------------
# Client HTML freshness guard (skips on fresh clone before build_web_demo.py)
# ---------------------------------------------------------------------------


@requires_public_index
def test_web_public_index_is_byte_identical_to_api_client() -> None:
    """Single source of truth is api/mock_mobile_client.html; never drift."""
    assert PUBLIC_INDEX.read_bytes() == CLIENT_SOURCE.read_bytes(), (
        "web/public/index.html drifted from api/mock_mobile_client.html; "
        "rebuild with `.venv/bin/python tools/build_web_demo.py`"
    )


# ---------------------------------------------------------------------------
# Frozen fixture contract & HTTP surface tests
# ---------------------------------------------------------------------------


@requires_demo_fixtures
def test_hosted_drugs_endpoint_serves_only_twenty_catalog_drugs(hosted_server) -> None:
    expected = _catalog_map()
    status, raw, _ = _http_request(hosted_server, "GET", "/api/drugs")
    assert status == 200
    body = json.loads(raw)
    assert body["count"] == len(expected) == 20
    assert len(body["drugs"]) == 20
    assert {d["name"]: d["smiles"] for d in body["drugs"]} == expected


@requires_demo_fixtures
def test_hosted_capabilities_contract_and_manifest_provenance(hosted_server) -> None:
    import api.app as app

    status, raw, _ = _http_request(hosted_server, "GET", "/api/capabilities")
    assert status == 200
    caps = json.loads(raw)
    manifest = json.loads((DEMO_DIR / "manifest.json").read_text(encoding="utf-8"))

    assert caps["deployment"] == "hosted_preview"
    assert caps["features"]["custom_smiles"] is False
    assert caps["features"]["atom_attribution"] is True
    assert caps["features"]["mechanism_head"] is True
    assert caps["features"]["regimen_screen"] is True
    assert caps["features"]["molecule_render"] is True
    assert caps["catalog"] == {
        "drugs": 20,
        "pairs": 380,
        "source": "data/drugs_database.json",
        "local_catalog_drugs": app.catalog_counts()["drugs"],
    }
    assert caps["provenance"] == manifest
    assert isinstance(caps["notice"], str) and len(caps["notice"]) > 20

    assert manifest["pair_count"] == 380
    assert manifest["catalog_drugs"] == 20
    assert manifest["generated_at"].endswith("Z")
    assert manifest["git_commit"]
    assert manifest["rdkit_version"]
    assert manifest["torch_version"]
    assert manifest["python_version"]
    assert sum(manifest["stage1_backends"].values()) == 380
    assert sum(manifest["stage1_runtimes"].values()) == 380

    if SERVED_CHECKPOINT.is_file():
        assert manifest["checkpoint_md5"] == _file_md5(SERVED_CHECKPOINT)
    if RANDOM_ONNX.is_file():
        assert manifest["stage1_onnx_md5"] == _file_md5(RANDOM_ONNX)

    # Every feature flag the shipped client gates on must exist in hosted capabilities.
    import re

    html = CLIENT_SOURCE.read_text(encoding="utf-8")
    gated = set(re.findall(r'can\("([a-z_]+)"\)', html))
    required = {
        name
        for group in re.findall(r"requires:\s*\[([^\]]*)\]", html)
        for name in re.findall(r'"([a-z_]+)"', group)
    }
    missing_flags = (gated | required) - set(caps["features"])
    assert not missing_flags, f"hosted /api/capabilities missing client flags: {sorted(missing_flags)}"


@requires_demo_fixtures
def test_vercel_rewrite_query_route_serves_all_endpoints(hosted_server) -> None:
    db = _catalog_map()
    status, raw, _ = _http_request(hosted_server, "GET", "/api/index?__route=drugs")
    assert status == 200
    assert json.loads(raw)["count"] == 20

    status, raw, _ = _http_request(hosted_server, "GET", "/api/index?__route=capabilities")
    assert status == 200
    assert json.loads(raw)["deployment"] == "hosted_preview"

    q = urlencode({"__route": "render", "smiles": db["Aspirin"], "atoms": ""})
    status, raw, headers = _http_request(hosted_server, "GET", f"/api/index?{q}")
    assert status == 200
    assert headers["Content-Type"] == "image/png"
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")


@requires_demo_fixtures
@pytest.mark.parametrize(
    "payload",
    [
        {"drug1": "Custom", "drug2": "Aspirin", "drug1_smiles": "CCO", "drug2_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
        {"drug1": "Aspirin", "drug2": "Aspirin", "drug1_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "drug2_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
        {"drug1": "Bad", "drug2": "Bad2", "drug1_smiles": "not-a-smiles", "drug2_smiles": "CCO"},
    ],
)
def test_unknown_pair_or_custom_smiles_returns_422_with_local_hint(hosted_server, payload) -> None:
    status, raw, _ = _http_request(hosted_server, "POST", "/api/predict", payload)
    assert status == 422
    body = json.loads(raw)
    assert "error" in body
    assert body["hint"] == (
        "Hosted preview serves the 20-drug catalog. "
        "Custom SMILES needs the local API: python api/app.py"
    )
    assert "interaction_probability" not in body


def _http_post_raw(address, path: str, body: bytes):
    """POST a body the json module built for us, bypassing json.dumps on the way out."""
    conn = http.client.HTTPConnection(*address, timeout=30)
    try:
        conn.request(
            "POST", path, body=body, headers={"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


@requires_demo_fixtures
@pytest.mark.parametrize("path", ["/api/predict", "/api/screen"])
def test_deeply_nested_json_is_rejected_not_crashed(hosted_server, path) -> None:
    """20k nested arrays fit under the 64 KiB cap but blow json.loads' C stack."""
    depth = 20_000
    body = b'{"drug1_smiles":' + b"[" * depth + b"1" + b"]" * depth + b"}"
    assert len(body) < 65536
    status, raw = _http_post_raw(hosted_server, path, body)
    assert status == 400, raw[:200]
    assert "nested too deeply" in json.loads(raw)["error"]


@requires_demo_fixtures
@pytest.mark.parametrize("path", ["/api/predict", "/api/screen"])
@pytest.mark.parametrize("field", ["age", "egfr", "alt", "is_female"])
def test_oversized_integer_in_patient_profile_is_rejected_not_crashed(
    hosted_server, path, field
) -> None:
    """A JSON integer wider than float64 must not reach math.isfinite unguarded."""
    payload = {
        "drug1_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "drug2_smiles": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O",
        "drugs": [
            {"name": "Aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
            {"name": "Warfarin", "smiles": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O"},
        ],
        "patient_profile": {field: int("9" * 400)},
    }
    status, raw = _http_post_raw(
        hosted_server, path, json.dumps(payload).encode("utf-8")
    )
    assert status == 422, raw[:200]
    assert "finite number" in json.loads(raw)["error"]


@requires_demo_fixtures
def test_hosted_request_with_patient_profile_stays_unimodal_without_multimodal_head(
    hosted_module, tmp_path
) -> None:
    """Without multimodal weights, patient_profile must not fabricate or alter scores."""
    db = _catalog_map()
    # Copy only M1 fixture files (omitting any multimodal head weights) so this
    # guarantee stays pinned even if M2 multimodal weights exist in DEMO_DIR.
    m1_dir = tmp_path / "demo_m1"
    (m1_dir / "pairs").mkdir(parents=True)
    (m1_dir / "render").mkdir(parents=True)
    for name in ("drugs.json", "manifest.json"):
        (m1_dir / name).write_bytes((DEMO_DIR / name).read_bytes())
    (m1_dir / "render" / "index.json").write_bytes(
        (DEMO_DIR / "render" / "index.json").read_bytes()
    )
    slug = hosted_module.pair_slug("Warfarin", "Aspirin")
    (m1_dir / "pairs" / f"{slug}.json").write_bytes(
        (DEMO_DIR / "pairs" / f"{slug}.json").read_bytes()
    )

    store = hosted_module.HostedDemoStore(m1_dir)
    assert store.build_capabilities()["features"]["patient_context"] is False

    st_plain, plain = store.predict_pair(db["Warfarin"], db["Aspirin"], patient_profile=None)
    st_pat, with_pat = store.predict_pair(
        db["Warfarin"],
        db["Aspirin"],
        patient_profile={"age": 78, "egfr": 24, "inr": 3.1, "hepatic_impairment": True},
    )
    assert st_plain == 200 and st_pat == 200
    assert with_pat["prediction_mode"] == "unimodal"
    assert with_pat["outcome_source"] == "tdc_drugbank"
    assert with_pat["clinical_ade_probability"] is None
    assert with_pat["personalized_risk_score"] == plain["personalized_risk_score"]
    assert with_pat["molecular_ddi_probability"] == plain["molecular_ddi_probability"]
    assert with_pat["multimodal"]["enabled"] is False
    assert with_pat["multimodal"]["reason"] == "hosted_preview_without_torch"

    st_scr, scr = store.screen_regimen(
        [
            {"name": "Warfarin", "smiles": db["Warfarin"]},
            {"name": "Aspirin", "smiles": db["Aspirin"]},
        ],
        patient_profile={"age": 78, "egfr": 24},
    )
    assert st_scr == 200
    assert scr["patient_profile_applied"] is False


# ---------------------------------------------------------------------------
# Live-pipeline parity tests (skip on fresh clone without checkpoints)
# ---------------------------------------------------------------------------


@requires_demo_fixtures
@requires_served_checkpoint
def test_twenty_six_frozen_pairs_match_live_build_prediction_field_for_field(
    hosted_server, hosted_module
) -> None:
    need_checkpoints(SERVED_CHECKPOINT, RANDOM_ONNX)
    from api import app

    db = _catalog_map()
    for drug1, drug2 in PARITY_PAIRS:
        smiles1, smiles2 = db[drug1], db[drug2]
        live = app.build_prediction(
            smiles1, smiles2, patient_profile=None, drug1=drug1, drug2=drug2
        )
        skip_unless_model_backend(live)

        # 1. Check frozen fixture on disk directly.
        fixture_path = DEMO_DIR / "pairs" / f"{hosted_module.pair_slug(drug1, drug2)}.json"
        assert fixture_path.is_file(), f"missing fixture for {drug1} + {drug2}"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        assert _strip_volatile(fixture) == _strip_volatile(live), (
            f"fixture drift vs live build_prediction for {drug1} + {drug2}"
        )

        # 2. Check live HTTP response from the stdlib Vercel handler.
        status, raw, _ = _http_request(
            hosted_server,
            "POST",
            "/api/predict",
            {
                "drug1": drug1,
                "drug2": drug2,
                "drug1_smiles": smiles1,
                "drug2_smiles": smiles2,
            },
        )
        assert status == 200, raw
        served = json.loads(raw)
        assert served["inference_latency_ms"] > 0
        assert _strip_volatile(served) == _strip_volatile(live), (
            f"hosted HTTP /api/predict drift vs api/app.py for {drug1} + {drug2}"
        )


@requires_demo_fixtures
@requires_served_checkpoint
@pytest.mark.parametrize("drug_names", SCREEN_REGIMENS)
def test_hosted_screen_matches_api_build_regimen_screen_exactly(
    hosted_server, drug_names
) -> None:
    need_checkpoints(SERVED_CHECKPOINT, RANDOM_ONNX)
    from api import app

    db = _catalog_map()
    drugs = [{"name": name, "smiles": db[name]} for name in drug_names]
    live = app.build_regimen_screen(drugs, patient_profile=None)

    status, raw, _ = _http_request(hosted_server, "POST", "/api/screen", {"drugs": drugs})
    assert status == 200, raw
    served = json.loads(raw)
    assert served["inference_latency_ms"] > 0
    assert _strip_volatile(served) == _strip_volatile(live), (
        f"hosted /api/screen drifted from api.app.build_regimen_screen for {drug_names}"
    )


@requires_demo_fixtures
@requires_served_checkpoint
def test_hosted_render_matches_live_draw_highlighted_molecule(hosted_server) -> None:
    from src.explain import draw_highlighted_molecule

    db = _catalog_map()
    status, raw, _ = _http_request(
        hosted_server,
        "POST",
        "/api/predict",
        {
            "drug1": "Warfarin",
            "drug2": "Aspirin",
            "drug1_smiles": db["Warfarin"],
            "drug2_smiles": db["Aspirin"],
        },
    )
    assert status == 200
    pred = json.loads(raw)
    top_atoms = pred["atom_attributions"]["drug1_top_atoms"]

    for atoms in (top_atoms, []):
        q = urlencode({"smiles": db["Warfarin"], "atoms": ",".join(str(a) for a in atoms)})
        st, png, headers = _http_request(hosted_server, "GET", f"/api/render?{q}")
        assert st == 200
        assert headers["Content-Type"] == "image/png"
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            assert draw_highlighted_molecule(db["Warfarin"], sorted(set(atoms)), tmp.name)
            expected_png = Path(tmp.name).read_bytes()
        assert png == expected_png


@requires_demo_fixtures
@pytest.mark.parametrize("path", ["/api/predict", "/api/screen"])
@pytest.mark.parametrize("bad", [[82], {"years": 82}])
def test_container_in_patient_profile_is_rejected_not_silently_dropped(
    hosted_server, path, bad
) -> None:
    """No parser can read a list or an object, so accepting one would answer from
    the unimodal branch while the caller believes patient context was applied."""
    payload = {
        "drug1_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "drug2_smiles": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O",
        "drugs": [
            {"name": "Aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
            {"name": "Warfarin", "smiles": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O"},
        ],
        "patient_profile": {"age": bad},
    }
    status, raw = _http_post_raw(hosted_server, path, json.dumps(payload).encode("utf-8"))
    assert status == 422, raw[:200]
    assert "patient_profile.age" in json.loads(raw)["error"]


@requires_demo_fixtures
def test_head_answers_like_get_with_no_body(hosted_server) -> None:
    """A reviewer checking the API with curl -I, or any uptime monitor, sends HEAD.
    dispatch_request knows only OPTIONS, GET and POST, so routing HEAD verbatim
    answered 405 where GET answers 200 — and wrote the error body onto a HEAD
    response, which desynchronises a keep-alive connection."""
    conn = http.client.HTTPConnection(*hosted_server, timeout=10)
    try:
        conn.request("HEAD", "/api/capabilities")
        resp = conn.getresponse()
        body = resp.read()
        status, length = resp.status, resp.getheader("Content-Length")
    finally:
        conn.close()
    assert status == 200, body[:200]
    assert body == b"", f"HEAD must not carry a body, got {body[:80]!r}"
    assert length and int(length) > 0, (
        "HEAD must report the Content-Length a GET would, not zero"
    )


@requires_demo_fixtures
@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH"])
def test_unsupported_methods_answer_405_json_not_501_html(hosted_server, method) -> None:
    """The handler used to define only GET/POST/OPTIONS, so BaseHTTPRequestHandler
    answered 501 in HTML and the dispatcher's 405 branch was unreachable."""
    conn = http.client.HTTPConnection(*hosted_server, timeout=10)
    try:
        conn.request(method, "/api/predict", body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read()
    finally:
        conn.close()
    assert resp.status == 405, body[:200]
    assert resp.getheader("Content-Type") == "application/json", body[:200]


@requires_demo_fixtures
def test_malformed_request_target_is_rejected_not_crashed() -> None:
    """urlparse raises ValueError on an unclosed IPv6 bracket in an absolute-URI
    request-target, which used to escape dispatch_request and kill the connection."""
    status, _, body, _ = _load_hosted_module().dispatch_request(
        "POST", "http://[::1/api/predict", body_bytes=b"{}", headers={}
    )
    assert status == 400, body[:200]
    assert "Malformed request target" in json.loads(body)["error"]
