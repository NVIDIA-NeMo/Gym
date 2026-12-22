# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the ClawEval task-local media MCP server and HTTP dispatcher."""

from __future__ import annotations

import base64
import io
import json
import subprocess
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen

import pytest

from benchmarks.claweval import mcp_http, mcp_server


def test_mcp_http_dispatch_initialize_and_tools_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    (ws / ".claw_tools").mkdir(parents=True)
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws.resolve())
    monkeypatch.setattr(mcp_server, "STATE_DIR", (ws / ".claw_tools").resolve())

    server = mcp_server.MediaServer()
    init = mcp_http.dispatch(
        server, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
    )
    assert init is not None
    assert init["result"]["protocolVersion"] == "2025-03-26"

    listed = mcp_http.dispatch(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert listed is not None
    tools = {t["name"]: t for t in listed["result"]["tools"]}
    assert set(tools) == {"ReadMedia", "BrowserScreenshot"}
    assert f"{mcp_server.MAX_MEDIA_FRAMES} frames per call" in tools["ReadMedia"]["description"]
    assert f"{mcp_server.MAX_EPISODE_FRAMES}-frame episode budget" in tools["ReadMedia"]["description"]

    # Path traversal outside /workspace is refused before any image decoding.
    escape = server.call({"name": "ReadMedia", "arguments": {"path": "../outside.png", "media_type": "image"}})
    assert escape["isError"] is True


def test_read_media_image_reencodes_as_bounded_jpeg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    ws = tmp_path / "workspace"
    (ws / "fixtures").mkdir(parents=True)
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws.resolve())
    monkeypatch.setattr(mcp_server, "STATE_DIR", (ws / ".claw_tools").resolve())

    # Oversized RGBA PNG is resized to longest side <= 1280 and re-encoded as JPEG.
    img_path = ws / "fixtures" / "big.png"
    pil_image.new("RGBA", (2560, 1280), (10, 20, 30, 128)).save(img_path, format="PNG")

    server = mcp_server.MediaServer()
    res = server.call({"name": "ReadMedia", "arguments": {"path": "fixtures/big.png", "media_type": "image"}})
    assert res["isError"] is False
    img_part = res["content"][1]
    assert img_part["type"] == "image"
    assert img_part["mimeType"] == "image/jpeg"
    with pil_image.open(io.BytesIO(base64.b64decode(img_part["data"]))) as decoded:
        assert max(decoded.size) <= mcp_server.EVAL_IMAGE_MAX_DIMENSION
    assert (ws / ".claw_tools" / "metrics.json").is_file()


def test_read_media_video_no_stream_and_atomic_cache_on_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = tmp_path / "workspace"
    (ws / "fixtures").mkdir(parents=True)
    video = ws / "fixtures" / "clip.mp4"
    video.write_bytes(b"fake-mp4")
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws.resolve())
    monkeypatch.setattr(mcp_server, "STATE_DIR", (ws / ".claw_tools").resolve())

    server = mcp_server.MediaServer()

    # Audio-only / streamless container returns a clean tool error instead of uncaught IndexError.
    def fake_probe_empty(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0], 0, stdout=json.dumps({"streams": [], "format": {"duration": "5.0"}})
        )

    monkeypatch.setattr(mcp_server.subprocess, "run", fake_probe_empty)
    res = server.call({"name": "ReadMedia", "arguments": {"path": "fixtures/clip.mp4", "media_type": "video"}})
    assert res["isError"] is True
    assert "no video stream" in res["content"][0]["text"].lower()

    # A timed-out ffmpeg decode after writing a partial frame must NOT poison the cache directory.
    calls = {"ffmpeg": 0}

    def fake_run_timeout_then_ok(cmd, *args, **kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"streams": [{"width": 640, "height": 480}], "format": {"duration": "5.0"}})
            )
        calls["ffmpeg"] += 1
        out_dir = Path(cmd[-1]).parent
        if calls["ffmpeg"] == 1:
            (out_dir / "001.png").write_bytes(b"partial-frame")
            raise subprocess.TimeoutExpired(cmd, 180)
        (out_dir / "001.png").write_bytes(b"complete-1")
        (out_dir / "002.png").write_bytes(b"complete-2")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mcp_server.subprocess, "run", fake_run_timeout_then_ok)
    monkeypatch.setattr(mcp_server, "_image", lambda p: {"type": "image", "mimeType": "image/jpeg", "data": p.name})

    first = server.call(
        {"name": "ReadMedia", "arguments": {"path": "fixtures/clip.mp4", "media_type": "video", "max_frames": 2}}
    )
    assert first["isError"] is True
    assert not list((ws / ".claw_tools" / "frames").glob("*/001.png"))

    second = server.call(
        {"name": "ReadMedia", "arguments": {"path": "fixtures/clip.mp4", "media_type": "video", "max_frames": 2}}
    )
    assert second["isError"] is False
    assert calls["ffmpeg"] == 2
    assert len(second["content"]) == 3  # text + 2 frames


def test_browser_screenshot_caps_frame_count_at_8_and_enforces_episode_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True)
    monkeypatch.setattr(mcp_server, "WORKSPACE", ws.resolve())
    monkeypatch.setattr(mcp_server, "STATE_DIR", (ws / ".claw_tools").resolve())

    server = mcp_server.MediaServer()
    too_many = server.call(
        {"name": "BrowserScreenshot", "arguments": {"url": "https://example.com", "frame_count": 9}}
    )
    assert too_many["isError"] is True
    assert "1 to 8" in too_many["content"][0]["text"]

    # Episode frame budget refuses requests exceeding remaining frames.
    server.frames = mcp_server.MAX_EPISODE_FRAMES - 2
    over_budget = server.call(
        {"name": "BrowserScreenshot", "arguments": {"url": "https://example.com", "frame_count": 3}}
    )
    assert over_budget["isError"] is True
    assert "remaining episode media budget" in over_budget["content"][0]["text"]


def test_mcp_http_handler_returns_jsonrpc_error_on_unexpected_dispatch_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("unexpected internal crash")

    monkeypatch.setattr(mcp_http, "dispatch", boom)
    httpd = HTTPServer(("127.0.0.1", 0), mcp_http.make_handler(mcp_server.MediaServer(), "test-instance"))
    port = httpd.server_address[1]
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {}}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode())
        assert body["id"] == 7
        assert body["error"]["code"] == -32603
        assert "unexpected internal crash" in body["error"]["message"]
    finally:
        httpd.shutdown()
        httpd.server_close()
