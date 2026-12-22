"""Serve the hosted reviewer bundle locally, the way Vercel serves it.

Static files come from web/public/ and every /api/* request goes through the same
web/api/index.py handler the deployment runs, so the fixtures under web/demo/ stay
reachable only through the API. Build the bundle first:

    .venv/bin/python tools/build_web_demo.py
    .venv/bin/python tools/serve_web_demo.py        # http://127.0.0.1:8081
"""
import argparse
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "web" / "public"

sys.path.insert(0, str(PROJECT_ROOT / "web" / "api"))
import index as hosted  # noqa: E402


class PreviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC_DIR), **kwargs)

    def _dispatch(self, method, body=b""):
        headers = {key: value for key, value in self.headers.items()}
        status, content_type, payload, extra = hosted.dispatch_request(
            method, self.path, body_bytes=body, headers=headers
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for key, value in extra.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if payload:
            self.wfile.write(payload)

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self._dispatch("GET")
        return super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        return self._dispatch("POST", self.rfile.read(length) if length else b"")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    index = PUBLIC_DIR / "index.html"
    if not index.is_file():
        raise SystemExit(
            f"{index} is missing; build it with .venv/bin/python tools/build_web_demo.py"
        )

    server = ThreadingHTTPServer((args.host, args.port), PreviewHandler)
    print(f"Hosted reviewer preview on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
