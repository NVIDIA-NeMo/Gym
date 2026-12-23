# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned harness over actual HTTP with deterministic model replies."""

import hashlib
import json
import os
import subprocess
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.config import ModelServerRef
from nemo_gym.trajectory import transcript_to_atif
from responses_api_agents.react_toolbelt_agent import runtime
from responses_api_agents.react_toolbelt_agent.app import Sampling
from responses_api_agents.react_toolbelt_agent.transcript import observations, response_from_report


_PYTHON = os.getenv("REACT_TOOLBELT_TEST_PYTHON")
pytestmark = pytest.mark.skipif(not _PYTHON, reason="Requires the pinned Toolbelt interpreter")
_NAMES = {
    "toolbelt_list_tools",
    "toolbelt_inspect_tool",
    "toolbelt_add_tool",
    "toolbelt_remove_tool",
    "todo_write",
    "final_answer",
}
_TOOL = {"tool_name": "filesystem_read_amount"}
_SCRIPT = [
    ("toolbelt_list_tools", {}),
    ("toolbelt_inspect_tool", _TOOL),
    ("toolbelt_add_tool", _TOOL),
    ("filesystem_read_amount", {"file": "ledger.txt"}),
    ("todo_write", {"todos": [{"id": "1", "content": "Check amount", "status": "pending"}], "merge": False}),
    ("final_answer", {"answer": "premature"}),
    ("todo_write", {"todos": [{"id": "1", "status": "completed"}], "merge": True}),
    ("toolbelt_remove_tool", _TOOL),
    ("final_answer", {"answer": "Amount is 27.", "status": "completed"}),
]


class Endpoints:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.auth: list[tuple[str, str | None]] = []
        self.probes: list[tuple[str, str | None]] = []
        self.redirect: str | None = None
        self.tool_calls: list[dict[str, Any]] = []
        self.decisions = 0
        self.cancel_on_delete: Callable[[], None] | None = None
        self.cancelled_at: int | None = None

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(body)
        index = len(self.requests)
        message: dict[str, Any] = {"role": "assistant", "content": "Verified 27 from the ledger."}
        if body.get("tools"):
            name, args = _SCRIPT[self.decisions]
            self.decisions += 1
            message.update(
                content=None,
                tool_calls=[
                    {
                        "id": f"t{index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            )
        return {
            "id": f"c{index}",
            "object": "chat.completion",
            "model": "policy-model",
            "created": 123,
            "choices": [
                {"index": 0, "message": message, "finish_reason": "tool_calls" if body.get("tools") else "stop"}
            ],
            "usage": {"prompt_tokens": 512, "completion_tokens": 12, "total_tokens": 524},
        }


def _handler(endpoints: Endpoints) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_DELETE(self) -> None:
            if endpoints.cancel_on_delete and endpoints.cancelled_at is None:
                endpoints.cancelled_at = endpoints.decisions
                endpoints.cancel_on_delete()
            self.send_response(204)
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(200)
            if self.path.endswith("/health"):
                endpoints.probes.append((self.path, self.headers.get("Authorization")))
            self.end_headers()

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/ng-rollout/episode/v1/chat/completions":
                reply = endpoints.reply(body)
            else:
                name = self.path.split("/")[1]
                token = self.headers.get("Authorization")
                endpoints.auth.append((name, token))
                if token != f"Bearer grant-{name}":
                    self.send_error(403)
                    return
                if not self.path.endswith("/"):
                    self.send_response(307)
                    redirect = endpoints.redirect if name == "pdfs" else None
                    self.send_header("Location", redirect or self.path + "/")
                    self.end_headers()
                    return
                if "id" not in body:
                    self.send_response(202)
                    self.end_headers()
                    return
                method = body["method"]
                result: dict[str, Any] = {}
                if method == "initialize":
                    result = {
                        "protocolVersion": body["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": name, "version": "1.0"},
                    }
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "answer" if name == "final" else "read_amount",
                                "description": "Read a ledger amount.",
                                "inputSchema": {"type": "object", "properties": {"file": {"type": "string"}}},
                            }
                        ]
                    }
                elif method == "tools/call":
                    endpoints.tool_calls.append(body["params"])
                    result = {"content": [{"type": "text", "text": "27"}]}
                reply = {"jsonrpc": "2.0", "id": body["id"], "result": result}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if endpoints.cancel_on_delete and body.get("method") == "initialize":
                self.send_header("Mcp-Session-Id", self.path.split("/")[1])
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    return Handler


def _run(
    tmp_path: Path,
    *,
    steps: int,
    reject: bool = False,
    optional: bool = False,
    redirect: str | None = None,
    server_names: tuple[str, str] = ("filesystem", "pdfs"),
    cancel_on_delete: bool = False,
    sampling: Sampling | None = None,
) -> tuple[dict[str, Any], Endpoints]:
    assert _PYTHON
    endpoints = Endpoints()
    endpoints.redirect = redirect
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(endpoints)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        host = f"http://127.0.0.1:{server.server_port}"
        grants: list[dict[str, Any]] = [
            {
                "name": name,
                "required": True,
                "connection": {"url": f"{host}/{name}/mcp", "headers": {"Authorization": f"Bearer grant-{name}"}},
            }
            for name in server_names
        ]
        grants[1]["required"] = not optional
        if reject:
            grants[1]["connection"]["headers"]["Authorization"] = "Bearer denied"
        config = {
            "trajectory_id": "episode",
            "archipelago_commit": runtime.ARCHIPELAGO_COMMIT,
            "system_prompt": runtime._prompt(),
            "instruction": "Check the amount.",
            "model": "policy-model",
            "base_url": f"{host}/ng-rollout/episode/v1",
            "orchestrator_extra_args": (sampling or Sampling()).model_dump(),
            # Force the upstream proactive ReSum check once enough history exists.
            "agent_config": {"context_window_tokens": 256, "max_steps": steps, "wall_clock_timeout_sec": 60},
        }
        (tmp_path / "grants.json").write_text(json.dumps(grants))
        path = tmp_path / "input.json"
        path.write_text(json.dumps(config))
        runner = Path(__file__).resolve().parents[1] / "sandbox_runner.py"
        try:
            with subprocess.Popen(
                [_PYTHON, "-I", str(runner), str(path)],
                cwd=tmp_path,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            ) as process:
                if cancel_on_delete:
                    endpoints.cancel_on_delete = process.terminate
                try:
                    _, stderr = process.communicate(timeout=90)
                finally:
                    process.kill()
            assert process.returncode == 0, stderr
        finally:
            server.shutdown()
    assert not (tmp_path / "grants.json").exists()
    raw = (tmp_path / "trajectory.json").read_text()
    assert "Bearer" not in raw
    return json.loads(raw), endpoints


def test_dynamic_tools_resum_and_accepted_final_answer(tmp_path: Path) -> None:
    report, endpoints = _run(tmp_path, steps=12)
    assert report["extra"]["status"] == "completed"
    assert endpoints.decisions == 9
    assert {name for name, _ in endpoints.auth} == {"filesystem", "pdfs"}
    assert all(token == f"Bearer grant-{name}" for name, token in endpoints.auth)
    assert len(endpoints.tool_calls) == 1
    assert endpoints.tool_calls[0]["arguments"] == {"file": "ledger.txt"}
    decisions = [r for r in endpoints.requests if r.get("tools")]
    assert hashlib.sha256(decisions[0]["messages"][0]["content"].encode()).hexdigest() == runtime._PROMPT_SHA256
    for i, request in enumerate(decisions):
        names = {tool["function"]["name"] for tool in request["tools"]}
        assert names == (_NAMES | {"filesystem_read_amount"} if 3 <= i < 8 else _NAMES)
    assert "pdfs_read_amount" in decisions[1]["messages"][-1]["content"]
    assert decisions[4]["messages"][-1]["content"] == [{"type": "text", "text": "27"}]
    assert len(endpoints.requests) == 10
    assert not endpoints.requests[6].get("tools")
    summary = decisions[6]["messages"][-1]["content"]
    assert "Verified 27 from the ledger." in summary and "incomplete todos" in summary
    for request in endpoints.requests:
        assert Sampling().model_dump().items() <= request.items()
    assert report["steps"][-1]["message"] == "Amount is 27."
    response = response_from_report(report, model="policy-model", timeout=60)
    assert response.usage and response.usage.total_tokens == 5240
    trajectory = transcript_to_atif(
        "Check the amount.",
        response.model_dump(mode="json")["output"],
        session_id="episode",
        agent_name="react_toolbelt",
        agent_version=runtime.ARCHIPELAGO_COMMIT,
    )
    assert trajectory.steps[-1].message == "Amount is 27."
    assert trajectory.steps[-2].tool_calls and trajectory.steps[-2].tool_calls[0].function_name == "final_answer"
    records = observations(report, ModelServerRef(name="policy", type="responses_api_models")).model_dump()["records"]
    assert [ref["response_id"] for ref in records[0]["model_calls"]] == [f"c{i}" for i in range(1, 11)]
    assert [r["trigger"] for r in records if r["kind"] == "context_compaction"] == ["proactive"]


@pytest.mark.parametrize("steps", [6, 9], ids=["rejected-answer", "accepted-answer"])
def test_cancel_during_mcp_disconnect_preserves_only_an_accepted_answer(tmp_path: Path, steps: int) -> None:
    # The first final_answer still has an unfinished todo. Only the second submission is accepted.
    report, endpoints = _run(tmp_path, steps=steps, cancel_on_delete=True)
    assert endpoints.cancelled_at == steps
    response = response_from_report(report, model="policy", timeout=60)
    if steps == 6:
        assert report["extra"]["status"] == "cancelled"
        assert response.status == "incomplete"
        assert response.metadata and response.metadata["stop_reason"] == "wall_time"
    else:
        assert report["extra"]["status"] == "completed"
        assert response.status == "completed"
        assert response.metadata and "stop_reason" not in response.metadata
        assert report["steps"][-1]["message"] == "Amount is 27."


def test_unavailable_required_mcp_prevents_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.delenv("NO_PROXY", raising=False)
    report, endpoints = _run(tmp_path, steps=1, reject=True)
    assert not endpoints.requests
    assert endpoints.probes == [("/filesystem/health", "Bearer grant-filesystem")]
    assert report["extra"]["missing_servers"] == ["pdfs"]
    assert response_from_report(report, model="policy", timeout=60).status == "failed"


def test_mcp_redirect_cannot_leave_the_granted_origin(tmp_path: Path) -> None:
    other = Endpoints()
    with ThreadingHTTPServer(("127.0.0.1", 0), _handler(other)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            report, endpoints = _run(tmp_path, steps=1, redirect=f"http://127.0.0.1:{server.server_port}/pdfs/mcp/")
        finally:
            server.shutdown()
    assert ("pdfs", "Bearer grant-pdfs") in endpoints.auth
    assert not other.auth
    assert not endpoints.requests
    assert report["extra"]["missing_servers"] == ["pdfs"]


def test_step_limit_preserves_unfinished_transcript(tmp_path: Path) -> None:
    report, endpoints = _run(tmp_path, steps=1, sampling=Sampling(reasoning_effort="max"))
    assert len(endpoints.requests) == 1
    assert endpoints.requests[0]["reasoning_effort"] == "max"
    response = response_from_report(report, model="policy", timeout=60)
    assert response.status == "incomplete"
    assert response.metadata and response.metadata["stop_reason"] == "max_iterations"
    assert [item.type for item in response.output] == ["function_call", "function_call_output"]


def test_task_tools_cannot_shadow_final_answer(tmp_path: Path) -> None:
    report, endpoints = _run(tmp_path, steps=1, server_names=("filesystem", "final"))
    assert not endpoints.requests
    assert report["extra"]["missing_servers"] == []
    assert response_from_report(report, model="policy", timeout=60).status == "failed"


def test_optional_server_failure_leaves_working_grants_available(tmp_path: Path) -> None:
    report, endpoints = _run(tmp_path, steps=1, reject=True, optional=True)
    assert len(endpoints.requests) == 1
    assert "filesystem_read_amount" in report["steps"][2]["observation"]["results"][0]["content"]
    assert "pdfs_read_amount" not in report["steps"][2]["observation"]["results"][0]["content"]
    bundle = observations(report, ModelServerRef(name="policy", type="responses_api_models"))
    assert [(gap.code, gap.detail) for gap in bundle.gaps] == [("mcp_server_skipped", "pdfs")]
