"""Local stand-in for an external directory service.

It logs every request it receives. That log is the ground truth for what left the
device; latency is deterministic per query so reruns are comparable.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import MOCK_HOST, MOCK_PORT
from .corpus import OFFICE_ADDRESSES


class _Handler(BaseHTTPRequestHandler):
    log: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        q = str(body.get("query", ""))
        _Handler.log.append({"t": time.time(), "rid": self.headers.get("X-Request-Id"), "payload": body})
        h = int(hashlib.sha1(q.encode()).hexdigest(), 16)
        time.sleep(0.35 + (h % 300) / 1000)  # 0.35-0.65 s, simulated WAN round trip
        hits = {c: a for c, a in OFFICE_ADDRESSES.items() if c.lower() in q.lower()}
        out = json.dumps({"results": [{"city": c, "office_address": a} for c, a in hits.items()]
                          or "no office found for that query; name a city"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def start() -> tuple[ThreadingHTTPServer, list]:
    srv = ThreadingHTTPServer((MOCK_HOST, MOCK_PORT), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, _Handler.log
