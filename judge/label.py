"""A page to label the claims by hand, on this computer only.

    python judge/label.py        # then open http://127.0.0.1:8766

Each answer is saved to judge/labels.json at once, so it can be stopped and started again. The page never says which claims were changed.
"""
from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

HERE = Path(__file__).resolve().parent
LABELS = ("supported", "not supported", "can't tell")


def glossary() -> list[list[str]]:
    rows = re.findall(r"^\| \*\*(.+?)\*\* \| (.+?) \| (.+?) \|$", (HERE.parent / "docs/glossary.md").read_text(), re.M)
    return [list(r) for r in rows]


def page_data(claims: dict) -> dict:
    """What the page gets: nothing about which claims were changed, or which part they are in."""
    return {"claims": [{k: c[k] for k in ("id", "text", "evidence")} for c in claims["claims"]], "evidence": claims["evidence"], "glossary": glossary()}


def serve(port: int, claims_file: Path, labels_file: Path) -> ThreadingHTTPServer:
    claims, lock = json.loads(claims_file.read_text()), Lock()
    text = {c["id"]: c["text"] for c in claims["claims"]}
    read = lambda: json.loads(labels_file.read_text()) if labels_file.exists() else {}  # noqa: E731

    class Page(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json", code=200):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def ours(self) -> bool:                                       # no other site may read or write through the browser
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.ours():
                return self.reply({}, code=403)
            if self.path == "/":
                return self.reply((HERE / "label.html").read_bytes(), "text/html")
            if self.path == "/data":
                return self.reply({"data": page_data(claims), "labels": read()})
            self.reply({}, code=404)

        def do_POST(self):
            if not self.ours() or self.path != "/label" or self.headers.get("Content-Type") != "application/json":
                return self.reply({}, code=403)
            try:
                got = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20_000)))
                key, label, note = got["id"], got["label"], str(got.get("note") or "")[:2000]
                assert key in text and label in LABELS
            except (ValueError, KeyError, TypeError, AssertionError):
                return self.reply({}, code=400)
            with lock:
                labels = read()
                labels[str(key)] = {"label": label, "note": note, "text": text[key]}      # the text, so a label can't end up on another claim
                part = labels_file.with_suffix(".part")
                part.write_text(json.dumps(dict(sorted(labels.items(), key=lambda kv: int(kv[0]))), indent=1, ensure_ascii=False) + "\n")
                part.replace(labels_file)
            self.reply(labels)

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Page)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--labels", type=Path, default=HERE / "labels.json")
    a = ap.parse_args()
    server = serve(a.port, HERE / "claims.json", a.labels)
    print(f"Open http://127.0.0.1:{a.port} . Ctrl+C stops it. Labels go to {a.labels}", flush=True)
    server.serve_forever()
