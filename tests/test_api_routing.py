"""Routing surface of the demo API.

`do_GET` ends with an explicit 404 instead of delegating to
`SimpleHTTPRequestHandler`, because delegating would serve the whole repository
over the network: source, checkpoints and 42 MB data files. That invariant had
no test, so a future refactor could restore the fallthrough silently. These
tests pin it, together with the validation on `/api/render` and the path
allow-lists for the static routes.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import HTTPServer

import pytest

import api.app as app


@pytest.fixture(scope="module")
def server_address():
    server = HTTPServer(("127.0.0.1", 0), app.DDIRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address
    server.shutdown()
    server.server_close()


def _get(address, path):
    conn = http.client.HTTPConnection(*address, timeout=10)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read(), dict(response.getheaders())
    finally:
        conn.close()


class TestNoRepositoryFallthrough:
    """Nothing outside the declared routes may be served."""

    @pytest.mark.parametrize(
        "path",
        [
            "/src/model.py",
            "/api/app.py",
            "/requirements.txt",
            "/data/tdc_drugbank_ddi.csv",
            "/models/best_model.pt",
            "/.git/config",
            "/../../etc/passwd",
            "/%2e%2e/%2e%2e/etc/passwd",
            "/paper/../api/app.py",
            "/some/path/that/does/not/exist",
        ],
    )
    def test_source_and_data_paths_are_not_served(self, server_address, path) -> None:
        status, body, _ = _get(server_address, path)
        assert status == 404, f"{path} returned {status}"
        assert json.loads(body) == {"error": "not found"}

    def test_directory_listing_is_not_served(self, server_address) -> None:
        status, body, _ = _get(server_address, "/tests/")
        assert status == 404
        assert b"Directory listing" not in body


class TestRenderEndpoint:
    def test_missing_smiles_is_rejected(self, server_address) -> None:
        status, body, _ = _get(server_address, "/api/render")
        assert status == 400
        assert json.loads(body) == {"error": "smiles required"}

    def test_blank_smiles_is_rejected(self, server_address) -> None:
        status, _, _ = _get(server_address, "/api/render?smiles=%20%20")
        assert status == 400

    def test_unparsable_smiles_gets_422_not_500(self, server_address) -> None:
        status, body, _ = _get(server_address, "/api/render?smiles=not_a_molecule")
        assert status == 422
        assert "parse" in json.loads(body)["error"]

    def test_non_numeric_atom_indices_do_not_crash(self, server_address) -> None:
        """A bad `atoms` list falls back to no highlight rather than a 500."""
        status, _, headers = _get(
            server_address, "/api/render?smiles=CCO&atoms=a,b,c"
        )
        assert status == 200
        assert headers["Content-Type"] == "image/png"

    def test_valid_request_returns_a_png(self, server_address) -> None:
        status, body, headers = _get(server_address, "/api/render?smiles=CCO&atoms=0,1")
        assert status == 200
        assert headers["Content-Type"] == "image/png"
        assert body.startswith(b"\x89PNG\r\n\x1a\n")
        assert int(headers["Content-Length"]) == len(body)


class TestUnknownDrugNames:
    def test_names_outside_the_database_get_400_naming_them(self, server_address) -> None:
        status, body, _ = _get(
            server_address, "/predict?drug1=not_a_drug_xyz&drug2=aspirin"
        )
        assert status == 400
        error = json.loads(body)["error"]
        assert "not_a_drug_xyz" in error
        assert "drug1_smiles" in error


class TestStaticRoutes:
    @pytest.mark.parametrize("path", ["/", "/index.html", "/mobile"])
    def test_mobile_client_is_served_as_html(self, server_address, path) -> None:
        status, body, headers = _get(server_address, path)
        assert status == 200
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        assert b"<html" in body.lower()

    def test_drug_list_is_served_as_json(self, server_address) -> None:
        status, body, _ = _get(server_address, "/api/drugs")
        assert status == 200
        payload = json.loads(body)
        assert isinstance(payload, (dict, list))

    def test_there_is_no_health_endpoint(self, server_address) -> None:
        """Documents a gap: nothing to probe for liveness behind a load balancer."""
        status, _, _ = _get(server_address, "/health")
        assert status == 404
