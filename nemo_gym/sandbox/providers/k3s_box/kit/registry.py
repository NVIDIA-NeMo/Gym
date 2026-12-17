# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only OCI registry over a pull_images.py store, for k3s's containerd mirror config inside the box (no egress).
Serves GET/HEAD /v2/, /v2/<repo>/manifests/<tag|digest>, /v2/<repo>/blobs/<digest>. The upstream registry comes from
containerd's ?ns= query. Every miss is printed, so a missing image shows in the log instead of as a silent pull error.
usage: registry.py <store dir> <listen host> <port>"""

import http.server
import json
import pathlib
import re
import shutil
import sys
import urllib.parse


STORE = pathlib.Path(sys.argv[1])
REFS = json.loads((STORE / "refs.json").read_text())
MEDIA = json.loads((STORE / "media.json").read_text())


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, code, digest=None, media=None, body_path=None):
        self.send_response(code)
        if body_path is not None:
            self.send_header("Content-Length", str(body_path.stat().st_size))
            self.send_header("Docker-Content-Digest", digest)
            self.send_header("Content-Type", media or "application/octet-stream")
        else:
            self.send_header("Content-Length", "0")
        self.send_header("Docker-Distribution-API-Version", "registry/2.0")
        self.end_headers()
        if body_path is not None and self.command == "GET":
            with open(body_path, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        ns = urllib.parse.parse_qs(url.query).get("ns", [""])[0]
        if url.path.rstrip("/") == "/v2":
            return self._send(200)
        m = re.match(r"^/v2/(.+)/(manifests|blobs)/([^/]+)$", url.path)
        if not m:
            return self._send(404)
        repo, kind, ref = m.groups()
        digest = ref
        if kind == "manifests" and not ref.startswith("sha256:"):
            keys = [f"{ns}/{repo}:{ref}"] if ns else [k for k in REFS if k.split("/", 1)[1] == f"{repo}:{ref}"]
            digest = next((REFS[k] for k in keys if k in REFS), None)
        path = (
            STORE / "blobs" / "sha256" / digest.split(":", 1)[1] if digest and digest.startswith("sha256:") else None
        )
        if path is None or not path.exists():
            print(f"REGISTRY_MISS {self.command} ns={ns} {repo} {kind} {ref}", flush=True)
            return self._send(404)
        return self._send(200, digest, MEDIA.get(digest) if kind == "manifests" else None, path)

    do_HEAD = do_GET

    def log_message(self, fmt, *args):  # hits are quiet, misses print above
        pass


print(f"REGISTRY_UP refs {len(REFS)} manifests {len(MEDIA)}", flush=True)
http.server.ThreadingHTTPServer((sys.argv[2], int(sys.argv[3])), Handler).serve_forever()
