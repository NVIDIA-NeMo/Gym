# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The in-sandbox runner against a stub model server and a resources app served over HTTP."""

import ast
import asyncio
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import AsyncExitStack, closing
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import stirrup.core.agent as stirrup_agent
from mcp import types
from stirrup.clients.utils import to_openai_tools

from responses_api_agents.stirrup_agent import mcp_tools, sandbox_runner
from responses_api_agents.stirrup_agent import nemo_agent as runner_agent
from responses_api_agents.stirrup_agent.nemo_agent import NeMoAgent
from responses_api_agents.stirrup_agent.sandbox import HARNESS_FILES, _stopped_without_output
from responses_api_agents.stirrup_agent.sandbox_runner import (
    InvocationStatus,
    LocalShell,
    Observer,
    main,
    remote_tool,
    run,
)
from responses_api_agents.stirrup_agent.tests.fakes import (
    _TOOLS,
    _call,
    _exa_app,
    _malformed_exa_app,
    _ModelServer,
    _Resources,
    _resources_app,
)
from responses_api_agents.stirrup_agent.web_tools import WebToolsSettings


@pytest.fixture(autouse=True)
def restore_run_tool(monkeypatch):
    """The runner replaces ``run_tool`` on Stirrup's agent classes for its process; undo that after each test."""
    for cls in (stirrup_agent.Agent, NeMoAgent):
        monkeypatch.setattr(cls, "run_tool", cls.run_tool)


@pytest.fixture
def calls() -> list:
    return []


@pytest.fixture
def resources(calls):
    server = _Resources(_resources_app(calls))
    yield server
    server.close()


def _payload(model_url: str, resources_url: str, workdir: Path) -> dict:
    return {
        "input": [{"role": "user", "content": "Write the report."}],
        "instructions": None,
        "tools": _TOOLS,
        "finish_tool_names": ["finish", "abandon_task_finish"],
        "code_exec": True,
        "tool_access": {"base_url": resources_url, "cookies": {"session": "seeded"}, "headers": {}},
        "workdir": str(workdir),
        "max_turns": 10,
        "min_compaction_summary_words": 1,
        "client": {"model": "policy", "base_url": model_url, "max_tokens": 32768, "temperature": 0.0},
    }


def test_a_conversation_runs_shell_commands_locally_and_task_tools_on_the_resources_server(tmp_path, calls, resources):
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo draft > report.txt && pwd"})),
            _call("web_search", json.dumps({"query": "gdp"})),
            _call("web_search", json.dumps({"q": "gdp"})),
            _call("finish", json.dumps({"reason": "done", "paths": ["missing.txt"]})),
            _call("finish", json.dumps({"reason": "done", "paths": ["report.txt"]})),
        ]
    )
    try:
        output = asyncio.run(run(_payload(model.base_url, resources.base_url, workdir), tmp_path, Observer()))
    finally:
        model.close()

    assert (workdir / "report.txt").read_text() == "draft\n"
    results = [item["output"] for item in output["output_items"] if item["type"] == "function_call_output"]
    assert f"<stdout>{workdir}\n</stdout>" in results[0]
    assert results[1] == "results for gdp"
    assert results[2] == (
        "Tool arguments are not valid: query: Field required (type=missing). "
        'Submitted arguments (first 500 chars): \'{"q": "gdp"}\''
    )
    assert results[3] == "ERROR: Files do not exist: ['missing.txt']"
    assert [name for name, *_ in calls] == ["web_search", "finish", "finish"]
    assert calls[0][2] == {"session": "seeded"}
    assert calls[1][2] == {"session": "after-search"}
    assert output["resources_cookies"] == {"session": "after-search"}
    assert len(model.requests) == 5


def test_the_run_reports_its_model_calls_and_tool_executions(tmp_path, resources):
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "true"})),
            _call("code_exec", json.dumps({"cmd": "exit 7"})),
            _call("web_search", json.dumps({"q": "gdp"})),
            _call("finish", json.dumps({"reason": "done"})),
        ]
    )
    try:
        output = asyncio.run(run(_payload(model.base_url, resources.base_url, workdir), tmp_path, Observer()))
    finally:
        model.close()

    observations = output["observations"]
    assert observations["status"] == "completed"
    assert observations["model_response_ids"] == ["chatcmpl-1", "chatcmpl-2", "chatcmpl-3", "chatcmpl-4"]
    assert model.session_ids == ["root"] * 4
    tools = observations["tool_calls"]
    assert [(t["tool_name"], t["status"]) for t in tools] == [
        ("code_exec", "completed"),
        ("code_exec", "failed"),
        ("web_search", "failed"),
        ("finish", "completed"),
    ]
    outputs = [item["call_id"] for item in output["output_items"] if item["type"] == "function_call_output"]
    assert [t["tool_call_id"] for t in tools] == outputs
    assert all(t["completed_at"] >= t["started_at"] > 1e9 and t["duration_ms"] >= 0 for t in tools)
    counts = [(u["prompt_tokens"], u["completion_tokens"], u["total_tokens"]) for u in output["usages"]]
    assert counts == [(10, 5, 15)] * 4


@pytest.mark.parametrize("cutoff", [0.7, None])
def test_the_summarization_cutoff_reaches_stirrup(tmp_path, resources, monkeypatch, cutoff):
    """Training keeps one unbroken history: a cutoff of None never summarizes."""
    seen = {}
    init = NeMoAgent.__init__

    def record(self, **kwargs):
        seen.update(kwargs)
        init(self, **kwargs)

    monkeypatch.setattr(NeMoAgent, "__init__", record)
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("finish", json.dumps({"reason": "done", "paths": []}))])
    payload = _payload(model.base_url, resources.base_url, workdir)
    payload["context_summarization_cutoff"] = cutoff
    try:
        asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()

    assert seen["context_summarization_cutoff"] == (math.inf if cutoff is None else cutoff)


@pytest.mark.parametrize("strip", [True, False])
def test_an_assistant_turn_goes_back_to_the_model_as_written_unless_stripping_is_on(tmp_path, resources, strip):
    """Training on recorded tokens needs each call to continue the previous one as the model wrote it; by default an
    unparsed tool-call block is removed from the history sent back."""
    workdir = tmp_path / "root"
    workdir.mkdir()
    reply = 'Checking first.\n<tool_call>{"name": "code_exec", "arguments": {"cmd": "true"}}</tool_call>'
    model = _ModelServer(
        [{"role": "assistant", "content": reply}, _call("finish", json.dumps({"reason": "done", "paths": []}))]
    )
    payload = _payload(model.base_url, resources.base_url, workdir)
    payload["client"]["strip_unparsed_tool_blocks"] = strip
    try:
        asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()
    assert len(model.requests) == 2
    (assistant,) = [m for m in model.requests[1]["messages"] if m["role"] == "assistant"]
    content = assistant["content"]
    text = content if isinstance(content, str) else "".join(part["text"] for part in content)
    assert ("<tool_call>" in text) is (not strip)


async def _cancelled_after_the_model_hangs(payload: dict, tmp_path: Path, model: _ModelServer) -> dict:
    task = asyncio.ensure_future(run(payload, tmp_path, Observer()))
    assert await asyncio.to_thread(model.blocked.wait, 30), "the model was never called"
    task.cancel()
    return await task


@pytest.mark.parametrize(("marker_exists", "stop_reason"), [(False, "wall_time"), (True, "cancelled")])
def test_a_cancelled_run_reports_the_turns_it_completed(tmp_path, resources, marker_exists, stop_reason):
    workdir = tmp_path / "root"
    workdir.mkdir()
    marker = tmp_path / "stop-requested"
    if marker_exists:
        marker.touch()
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})), None])
    payload = {**_payload(model.base_url, resources.base_url, workdir), "stop_request_path": str(marker)}
    try:
        output = asyncio.run(_cancelled_after_the_model_hangs(payload, tmp_path, model))
    finally:
        model.close()

    assert output["stop_reason"] == stop_reason
    assert output["observations"]["status"] == "incomplete"
    assert [item["type"] for item in output["output_items"]].count("function_call") == 1
    assert [t["tool_name"] for t in output["observations"]["tool_calls"]] == ["code_exec"]
    assert (workdir / "report.txt").read_text() == "draft\n"


@pytest.mark.parametrize("cancel", [True, False], ids=["supervisor-stop", "disconnect-timeout"])
async def test_completed_finish_survives_slow_mcp_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    disconnecting = asyncio.Event()
    closed: list[tuple[str, bool]] = []

    async def discover(
        stack: AsyncExitStack, connection: dict, *, timeout: float, limit_delete: object
    ) -> tuple[AsyncMock, list[types.Tool]]:
        owner = asyncio.current_task()

        async def disconnect() -> None:
            disconnecting.set()
            try:
                await asyncio.sleep(1)
                pytest.fail("MCP disconnect was not bounded by the cleanup budget")
            finally:
                closed.append((connection["url"], asyncio.current_task() is owner))

        stack.push_async_callback(disconnect)
        return AsyncMock(), [types.Tool(name="list", input_schema={"type": "object"})]

    monkeypatch.setattr(mcp_tools, "_discover", discover)
    monkeypatch.setattr(mcp_tools, "_DISCONNECT_TIMEOUT_S", 0.1)
    with closing(_ModelServer([_call("finish", '{"reason":"Ready.","paths":[]}')])) as model:
        payload = {
            **_payload(model.base_url, "", tmp_path),
            "tools": [],
            "code_exec": False,
            "finish_tool_names": None,
            "finish_reason_as_answer": True,
            "mcp_accesses": [
                {"name": name, "required": True, "connection": {"url": name, "headers": {}}}
                for name in ("files", "docs")
            ],
        }
        async with asyncio.timeout(5):
            task = asyncio.create_task(run(payload, tmp_path, Observer()))
            await disconnecting.wait()
            if cancel:
                task.cancel()
            output = await task

    assert closed == [("docs", True), ("files", True)]
    assert not task.cancelling()
    assert output["stop_reason"] is None and not output["finish_accepted"]
    assert output["observations"]["status"] == "completed"
    assert output["observations"]["model_response_ids"] == ["chatcmpl-1"]
    assert output["usages"][0]["total_tokens"] == 15
    call, result, answer = output["output_items"]
    assert call["name"] == "finish" and call["call_id"] == result["call_id"]
    assert result["type"] == "function_call_output"
    assert answer["role"] == "assistant" and answer["content"][0]["text"] == "Ready."


async def _cancelled_while_a_tool_call_runs(payload: dict, tmp_path: Path, started: Path) -> dict:
    task = asyncio.ensure_future(run(payload, tmp_path, Observer()))
    deadline = time.monotonic() + 30
    while not started.exists():
        assert time.monotonic() < deadline, "the second tool call never started"
        await asyncio.sleep(0.05)
    task.cancel()
    return await task


@pytest.mark.parametrize(("marker_exists", "stop_reason"), [(False, "wall_time"), (True, "cancelled")])
def test_a_stopped_run_ends_with_the_turn_whose_tool_call_was_running(tmp_path, resources, marker_exists, stop_reason):
    """The supervisor ends the run while a turn's tool call waits for its answer, as the call that ended the task
    waits until the run is over: the run ends with that turn's reply, whose call has no answer."""
    workdir = tmp_path / "root"
    workdir.mkdir()
    marker = tmp_path / "stop-requested"
    if marker_exists:
        marker.touch()
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})),
            _call("code_exec", json.dumps({"cmd": "touch started && sleep 10"})),
            None,
        ]
    )
    payload = {**_payload(model.base_url, resources.base_url, workdir), "stop_request_path": str(marker)}
    try:
        output = asyncio.run(_cancelled_while_a_tool_call_runs(payload, tmp_path, workdir / "started"))
    finally:
        model.close()

    calls = [item for item in output["output_items"] if item["type"] == "function_call"]
    answers = [item for item in output["output_items"] if item["type"] == "function_call_output"]
    assert output["stop_reason"] == stop_reason
    assert output["observations"]["status"] == "incomplete"
    assert output["observations"]["model_response_ids"] == ["chatcmpl-1", "chatcmpl-2"]
    assert len(answers) == 1
    assert len(calls) == 2
    assert "sleep 10" in calls[-1]["arguments"]
    assert output["output_items"][-1]["type"] == "function_call"
    assert [t["tool_name"] for t in output["observations"]["tool_calls"]] == ["code_exec"]


@pytest.mark.parametrize(
    "after_turn",
    [
        [{**_call("code_exec", json.dumps({"cmd": "echo from-the-summary"})), "content": "Wrote report.txt."}, None],
        [_call("code_exec", json.dumps({"cmd": "echo from-the-summary"})), None],
        [None],
    ],
    ids=["after-the-summary", "second-summary-attempt", "first-summary-attempt"],
)
def test_a_run_stopped_around_a_compaction_ends_with_its_completed_turn(tmp_path, resources, after_turn):
    """A summary is not a turn: a run stopped during or after a compaction ends with the turn that ran, answered."""
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})), *after_turn])
    payload = {**_payload(model.base_url, resources.base_url, workdir), "context_summarization_cutoff": 1e-6}
    try:
        output = asyncio.run(_cancelled_after_the_model_hangs(payload, tmp_path, model))
    finally:
        model.close()

    assert [item["type"] for item in output["output_items"]] == ["function_call", "function_call_output"]


def test_the_report_of_a_run_stopped_without_output_has_the_runners_shape(tmp_path, resources):
    """The agent server reads the report it makes for a run that a stop ended before any output as it reads the
    runner's."""
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("finish", json.dumps({"reason": "done", "paths": []}))])
    try:
        output = asyncio.run(run(_payload(model.base_url, resources.base_url, workdir), tmp_path, Observer()))
    finally:
        model.close()

    report = _stopped_without_output({"session": "seeded"})
    assert set(report) == set(output)
    assert {key: report[key] for key in ("observations", "usages")} == Observer().report(InvocationStatus.INCOMPLETE)
    assert (report["stop_reason"], report["resources_cookies"]) == ("wall_time", {"session": "seeded"})


def test_a_stop_after_an_accepted_finish_reports_that_the_answer_was_lost(tmp_path, calls, resources):
    # The finishing response also runs a slow command; the stop lands after the finish tool accepted the answer.
    workdir = tmp_path / "root"
    workdir.mkdir()
    finish = _call("finish", json.dumps({"reason": "done", "paths": []}))["tool_calls"][0]
    slow = _call("code_exec", json.dumps({"cmd": "sleep 600"}))["tool_calls"][0]
    model = _ModelServer([{"role": "assistant", "content": None, "tool_calls": [finish, slow]}])

    async def stopped_after_the_finish() -> dict:
        task = asyncio.ensure_future(run(_payload(model.base_url, resources.base_url, workdir), tmp_path, Observer()))
        for _ in range(600):
            if any(name == "finish" for name, *_ in calls):
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("the finish tool was never called")
        await asyncio.sleep(0.5)
        task.cancel()
        return await task

    try:
        output = asyncio.run(stopped_after_the_finish())
    finally:
        model.close()

    assert output["stop_reason"] == "wall_time" and output["finish_accepted"] is True
    # The reported history ends with the finishing turn's reply, but not with the finish tool's answer, so the output
    # holds no acknowledged finish.
    (finish_call,) = [item for item in output["output_items"] if item.get("name") == "finish"]
    answered = {item["call_id"] for item in output["output_items"] if item["type"] == "function_call_output"}
    assert finish_call["call_id"] not in answered


def test_a_stop_without_an_accepted_finish_reports_none(tmp_path, resources):
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})), None])
    try:
        output = asyncio.run(
            _cancelled_after_the_model_hangs(_payload(model.base_url, resources.base_url, workdir), tmp_path, model)
        )
    finally:
        model.close()

    assert output["stop_reason"] == "wall_time" and output["finish_accepted"] is False


def test_sigterm_makes_the_runner_write_its_partial_report(tmp_path, resources):
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})), None])
    input_path, output_path = tmp_path / "input.json", tmp_path / "output.json"
    input_path.write_text(json.dumps(_payload(model.base_url, resources.base_url, workdir)))
    repo = Path(__file__).resolve().parents[3]
    runner = repo / "responses_api_agents/stirrup_agent/sandbox_runner.py"
    process = subprocess.Popen(
        [sys.executable, str(runner), str(input_path), str(output_path)],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )
    try:
        assert model.blocked.wait(60), "the model was never called"
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == 0
    finally:
        process.kill()
        model.close()

    output = json.loads(output_path.read_text())
    assert (output["stop_reason"], output["observations"]["status"]) == ("wall_time", "incomplete")
    assert any(item["type"] == "function_call" for item in output["output_items"])
    assert (workdir / "report.txt").read_text() == "draft\n"


def _run_main(tmp_path: Path, payload: dict) -> dict:
    input_path, output_path = tmp_path / "input.json", tmp_path / "output.json"
    input_path.write_text(json.dumps(payload))
    main(str(input_path), str(output_path))
    return json.loads(output_path.read_text())


def test_teardown_failure_cannot_replace_a_saved_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = []

    def fail_on_close() -> None:
        saved.append(json.loads((tmp_path / "output.json").read_text()))
        raise ConnectionError("disconnected")

    async def connect(stack: AsyncExitStack, *args: object, **kwargs: object) -> tuple[list, list]:
        stack.callback(fail_on_close)
        return [], []

    monkeypatch.setattr(mcp_tools, "connect_mcp_tools", connect)
    with closing(_ModelServer([_call("finish", '{"reason":"Ready.","paths":[]}')])) as model:
        payload = _payload(model.base_url, "", tmp_path)
        payload.update(tools=[], finish_tool_names=None, finish_reason_as_answer=True, mcp_accesses=[{}])
        output = _run_main(tmp_path, payload)

    assert saved == [output]
    assert output["observations"]["status"] == "completed"
    assert output["output_items"][-1]["content"][0]["text"] == "Ready."


def test_web_tools_are_answered_by_the_runner_and_not_the_resources_server(tmp_path, calls, resources):
    seen = []
    exa = _Resources(_exa_app(seen))
    model = _ModelServer(
        [
            _call("web_search", json.dumps({"query": "gdp"})),
            _call("fetch_web_page", json.dumps({"url": "https://stats.test/gdp"})),
            _call("web_search", json.dumps({"q": "gdp"})),
            _call("finish", json.dumps({"reason": "done", "paths": []})),
        ]
    )
    payload = _payload(model.base_url, resources.base_url, tmp_path)
    payload["web_tools"] = WebToolsSettings(base_url=exa.base_url).model_dump()
    try:
        output = asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()
        exa.close()

    results = [item["output"] for item in output["output_items"] if item["type"] == "function_call_output"]
    assert results[0] == (
        "<results>\n<result>\n<title>GDP</title>\n<url>https://stats.test/gdp</url>\n<content>GDP grew.</content>"
        "\n</result>\n</results>"
    )
    assert results[1] == "<web_fetch><url>https://stats.test/gdp</url><body>GDP grew.</body></web_fetch>"
    # A call the tool's arguments reject reaches the model as the resources server's 422 would.
    assert results[2] == (
        "Tool arguments are not valid: query: Field required (type=missing). "
        'Submitted arguments (first 500 chars): \'{"q": "gdp"}\''
    )
    # Only the finish call reaches the resources server, and the API gets neither its cookies nor a key.
    assert [name for name, *_ in calls] == ["finish"]
    assert seen == [("/search", None, None), ("/contents", None, None)]


def test_the_model_continues_after_a_malformed_web_reply(tmp_path, calls, resources):
    exa = _Resources(_malformed_exa_app())
    model = _ModelServer(
        [
            _call("web_search", json.dumps({"query": "gdp"})),
            _call("finish", json.dumps({"reason": "done", "paths": []})),
        ]
    )
    payload = _payload(model.base_url, resources.base_url, tmp_path)
    payload["web_tools"] = WebToolsSettings(base_url=exa.base_url).model_dump()
    try:
        output = asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()
        exa.close()

    results = [item["output"] for item in output["output_items"] if item["type"] == "function_call_output"]
    assert results[0] == "<error>search failed: a reply whose results are not a list</error>"
    assert len(model.requests) == 2
    assert [name for name, *_ in calls] == ["finish"]


def test_the_model_sees_the_web_tools_description_from_the_settings(tmp_path, resources):
    model = _ModelServer([_call("finish", json.dumps({"reason": "done"}))])
    payload = _payload(model.base_url, resources.base_url, tmp_path)
    payload["web_tools"] = WebToolsSettings(
        base_url="http://search.test", search_description="Look things up."
    ).model_dump()
    try:
        asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()

    tools = {t["function"]["name"]: t["function"] for t in model.requests[0]["tools"]}
    rows = {t["name"]: t for t in _TOOLS}
    assert tools["web_search"]["description"] == "Look things up."
    assert tools["fetch_web_page"]["description"] == WebToolsSettings(base_url="").fetch_description
    assert tools["web_search"]["parameters"] == rows["web_search"]["parameters"]
    assert tools["finish"]["description"] == rows["finish"]["description"]


def test_task_tool_calls_retry_the_connection_before_the_request_is_sent(tmp_path, resources, monkeypatch):
    transports = []
    real_transport = httpx.AsyncHTTPTransport

    def recording_transport(**kwargs):
        transports.append(kwargs)
        return real_transport(**kwargs)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", recording_transport)
    model = _ModelServer([_call("finish", json.dumps({"reason": "done", "paths": []}))])
    try:
        asyncio.run(run(_payload(model.base_url, resources.base_url, tmp_path), tmp_path, Observer()))
    finally:
        model.close()

    assert transports == [{"retries": 3}]


def test_a_failed_run_still_reports_what_it_observed(tmp_path, resources):
    model = _ModelServer(
        [_call("code_exec", json.dumps({"cmd": "true"})), _call("fetch_web_page", json.dumps({"url": "x"}))]
    )
    try:
        output = _run_main(tmp_path, _payload(model.base_url, resources.base_url, tmp_path))
    finally:
        model.close()

    assert "500" in output["error"]
    assert "Traceback" in output["traceback"]
    observations = output["observations"]
    assert observations["status"] == "failed"
    assert observations["model_response_ids"] == ["chatcmpl-1", "chatcmpl-2"]
    assert [t["tool_name"] for t in observations["tool_calls"]] == ["code_exec"]


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_request_the_model_server_rejects_ends_the_run_as_failed_with_the_turns_so_far(tmp_path, resources, status):
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "true"})), status])
    try:
        output = asyncio.run(run(_payload(model.base_url, resources.base_url, tmp_path), tmp_path, Observer()))
    finally:
        model.close()

    assert output["stop_reason"] == "model_error"
    assert str(status) in output["model_error"]
    assert output["model_error_status"] == status
    observations = output["observations"]
    assert observations["status"] == "failed"
    assert observations["model_response_ids"] == ["chatcmpl-1"]
    assert [t["tool_name"] for t in observations["tool_calls"]] == ["code_exec"]
    assert [item["type"] for item in output["output_items"]] == ["function_call", "function_call_output"]
    assert [u["total_tokens"] for u in output["usages"]] == [15]


def test_a_run_whose_compaction_summaries_are_unusable_ends_as_failed_with_the_turns_so_far(
    tmp_path, resources, monkeypatch
):
    init = runner_agent.NeMoAgent.__init__

    def compact_after_every_turn(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._context_summarization_cutoff = 0.0

    async def unusable_summary(self, messages, metadata):
        raise runner_agent.CompactionSummaryError("no usable text after 3 attempts", messages)

    monkeypatch.setattr(runner_agent.NeMoAgent, "__init__", compact_after_every_turn)
    monkeypatch.setattr(runner_agent.NeMoAgent, "summarize_messages", unusable_summary)
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "true"}))] * 3)
    try:
        output = _run_main(tmp_path, _payload(model.base_url, resources.base_url, workdir))
    finally:
        model.close()

    assert "error" not in output
    assert output["stop_reason"] == "compaction_failed"
    assert "no usable text" in output["invalid_output"]
    assert output["model_error"] is None
    assert output["observations"]["status"] == "failed"
    assert output["observations"]["model_response_ids"] == ["chatcmpl-1"]
    assert [item["type"] for item in output["output_items"]] == ["function_call", "function_call_output"]


@pytest.mark.parametrize("earlier_compaction", [False, True])
def test_summary_exhaustion_preserves_the_just_completed_turn_and_model_observations(
    tmp_path, resources, earlier_compaction
):
    earlier = (
        [
            _call("code_exec", json.dumps({"cmd": "echo first"})),
            {"role": "assistant", "content": "The first command completed."},
        ]
        if earlier_compaction
        else []
    )
    model = _ModelServer(
        [
            *earlier,
            _call("code_exec", json.dumps({"cmd": "true"})),
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "<think>unfinished reasoning"},
            {"role": "assistant", "content": "<think>reasoning only</think>"},
        ]
    )
    payload = _payload(model.base_url, resources.base_url, tmp_path)
    payload["client"]["max_tokens"] = 10
    try:
        output = _run_main(tmp_path, payload)
    finally:
        model.close()

    assert "error" not in output
    assert output["stop_reason"] == "compaction_failed"
    assert "no usable text" in output["invalid_output"]
    assert output["model_error"] is None
    assert output["model_error_status"] is None
    assert output["observations"]["status"] == "failed"
    completed_tools = 2 if earlier_compaction else 1
    request_count = 6 if earlier_compaction else 4
    assert output["observations"]["model_response_ids"] == [f"chatcmpl-{i}" for i in range(1, request_count + 1)]
    assert [item["type"] for item in output["output_items"] if item["type"] != "message"] == [
        "function_call",
        "function_call_output",
    ] * completed_tools
    assert [(t["tool_name"], t["status"]) for t in output["observations"]["tool_calls"]] == [
        ("code_exec", "completed")
    ] * completed_tools
    assert [usage["total_tokens"] for usage in output["usages"]] == [15] * request_count
    assert len(model.requests) == request_count


@pytest.mark.parametrize("status", [400, 413])
@pytest.mark.parametrize("completed_turn", [False, True])
def test_unrecoverable_context_overflow_is_a_model_rejection_with_partial_history(
    tmp_path, resources, completed_turn, status
):
    answers = [_call("code_exec", json.dumps({"cmd": "true"}))] if completed_turn else []
    model = _ModelServer([*answers, status], error_code="context_length_exceeded")
    payload = _payload(model.base_url, resources.base_url, tmp_path)
    payload["client"]["context_overflow_recovery"] = True
    try:
        output = _run_main(tmp_path, payload)
    finally:
        model.close()

    assert "error" not in output
    assert output["stop_reason"] == "model_error"
    # The Model Server's own message and status, as for a rejected request without recovery.
    assert str(status) in output["model_error"]
    assert "context_length_exceeded" in output["model_error"]
    assert output["model_error_status"] == status
    assert output["observations"]["status"] == "failed"
    assert output["observations"]["model_response_ids"] == (["chatcmpl-1"] if completed_turn else [])
    assert [tool["tool_name"] for tool in output["observations"]["tool_calls"]] == (
        ["code_exec"] if completed_turn else []
    )
    assert [item["type"] for item in output["output_items"]] == (
        ["function_call", "function_call_output"] if completed_turn else []
    )
    assert [usage["total_tokens"] for usage in output["usages"]] == ([15] if completed_turn else [])
    assert len(model.requests) == (2 if completed_turn else 1)


def test_a_context_overflow_with_recovery_on_drops_the_latest_turn_and_the_run_continues(tmp_path, resources):
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo kept"})),
            _call("code_exec", json.dumps({"cmd": "echo dropped"})),
            400,
            _call("finish", json.dumps({"reason": "done"})),
        ],
        error_code="context_length_exceeded",
    )
    payload = _payload(model.base_url, resources.base_url, tmp_path)
    payload["client"]["context_overflow_recovery"] = True
    try:
        output = _run_main(tmp_path, payload)
    finally:
        model.close()

    assert "error" not in output
    assert (output["observations"]["status"], output["stop_reason"]) == ("completed", None)
    function_calls = [item for item in output["output_items"] if item["type"] == "function_call"]
    assert [(call["name"], json.loads(call["arguments"])) for call in function_calls] == [
        ("code_exec", {"cmd": "echo kept"}),
        ("finish", {"reason": "done"}),
    ]
    # The rejected request held the second turn; the request sent again does not. Its model call stays in the evidence.
    rejected, sent_again = (json.dumps(request["messages"]) for request in model.requests[2:])
    assert "echo dropped" in rejected and "echo dropped" not in sent_again
    assert output["observations"]["model_response_ids"] == ["chatcmpl-1", "chatcmpl-2", "chatcmpl-4"]
    assert [usage["total_tokens"] for usage in output["usages"]] == [15] * 3
    # The dropped turn's command ran, so its execution stays in the observations; no output item refers to it.
    assert [t["tool_name"] for t in output["observations"]["tool_calls"]] == ["code_exec", "code_exec", "finish"]
    assert len(model.requests) == 4


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_model_server_error_that_is_not_a_rejected_request_still_fails_the_run(tmp_path, resources, status):
    model = _ModelServer([status])
    try:
        output = _run_main(tmp_path, _payload(model.base_url, resources.base_url, tmp_path))
    finally:
        model.close()

    assert str(status) in output["error"]
    assert output["observations"]["status"] == "failed"
    assert "model_error" not in output


def test_a_timed_out_command_is_a_timeout_observation_and_the_model_sees_the_failure(tmp_path, resources, monkeypatch):
    init = LocalShell.__init__

    def short_timeout(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._shell_timeout = 1

    monkeypatch.setattr(sandbox_runner.LocalShell, "__init__", short_timeout)
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "sleep 30"})),
            _call("code_exec", json.dumps({"cmd": "true"})),
            _call("finish", json.dumps({"reason": "done"})),
        ]
    )
    try:
        output = asyncio.run(run(_payload(model.base_url, resources.base_url, workdir), tmp_path, Observer()))
    finally:
        model.close()

    tools = output["observations"]["tool_calls"]
    assert [(t["tool_name"], t["status"]) for t in tools] == [
        ("code_exec", "timeout"),
        ("code_exec", "completed"),
        ("finish", "completed"),
    ]
    result = [item["output"] for item in output["output_items"] if item["type"] == "function_call_output"][0]
    assert "<exit_code>1</exit_code>" in result
    assert "Command timed out after 1 seconds" in result


def test_a_run_that_uses_all_its_turns_without_finishing_is_incomplete(tmp_path, resources):
    workdir = tmp_path / "root"
    workdir.mkdir()
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "true"}))] * 2)
    payload = {**_payload(model.base_url, resources.base_url, workdir), "max_turns": 2}
    try:
        output = asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()

    assert (output["observations"]["status"], output["stop_reason"]) == ("incomplete", "max_turns")
    assert len(model.requests) == 2


def test_the_model_sees_the_certified_tool_definitions(tmp_path, resources):
    model = _ModelServer([_call("finish", json.dumps({"reason": "done"}))])
    try:
        asyncio.run(run(_payload(model.base_url, resources.base_url, tmp_path), tmp_path, Observer()))
    finally:
        model.close()

    tools = model.requests[0]["tools"]
    # The certified order: finish tools, then each provider's tools in turn.
    assert [t["function"]["name"] for t in tools] == [
        "finish",
        "abandon_task_finish",
        "code_exec",
        "web_search",
        "fetch_web_page",
    ]
    certified = {
        t["name"]: {"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}}
        for t in _TOOLS
    }
    assert [t for t in tools if t["function"]["name"] != "code_exec"] == [
        certified[name] for name in ("finish", "abandon_task_finish", "web_search", "fetch_web_page")
    ]


def test_without_code_exec_the_model_sees_only_the_request_tools(tmp_path, resources):
    model = _ModelServer([_call("finish", json.dumps({"reason": "done"}))])
    payload = {**_payload(model.base_url, resources.base_url, tmp_path), "code_exec": False}
    try:
        output = asyncio.run(run(payload, tmp_path, Observer()))
    finally:
        model.close()

    assert output["observations"]["status"] == "completed"
    assert [t["function"]["name"] for t in model.requests[0]["tools"]] == [
        "finish",
        "abandon_task_finish",
        "web_search",
        "fetch_web_page",
    ]


def test_remote_tool_schema_is_the_rows_schema():
    spec = next(t for t in _TOOLS if t["name"] == "finish")

    tool = remote_tool(spec, client=None)

    assert to_openai_tools({tool.name: tool})[0]["function"]["parameters"] == spec["parameters"]


@pytest.mark.parametrize("body", [{"found": True, "ids": [1, 2]}, [{"id": 1}], 7, None, "plain text"])
def test_a_route_reply_that_is_not_a_string_reaches_the_model_as_json(body):
    result = _call_remote_tool(lambda request: httpx.Response(200, content=json.dumps(body)))

    assert result.success is True
    assert result.content == (body if isinstance(body, str) else json.dumps(body))


@pytest.mark.parametrize("detail", [{"error": "no such file"}, ["a", "b"], "ERROR: Files do not exist"])
def test_a_refusal_detail_that_is_not_a_string_reaches_the_model_as_json(detail):
    result = _call_remote_tool(lambda request: httpx.Response(400, json={"detail": detail}))

    assert result.success is False
    assert result.content == (detail if isinstance(detail, str) else json.dumps(detail))


@pytest.mark.parametrize(
    "response", [httpx.Response(200, content=b""), httpx.Response(400, content=b"<html>bad gateway</html>")]
)
def test_a_route_reply_that_is_not_json_fails_the_run(response):
    with pytest.raises(json.JSONDecodeError):
        _call_remote_tool(lambda request: response)


def test_a_422_whose_detail_is_not_a_validation_error_list_reaches_the_model(tmp_path, resources):
    model = _ModelServer(
        [_call("finish", json.dumps({"reason": "unprocessable"})), _call("finish", '{"reason": "ok"}')]
    )
    try:
        output = asyncio.run(run(_payload(model.base_url, resources.base_url, tmp_path), tmp_path, Observer()))
    finally:
        model.close()

    results = [item["output"] for item in output["output_items"] if item["type"] == "function_call_output"]
    assert "reason is not accepted" in results[0]


def _call_remote_tool(handler):
    async def call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://resources") as client:
            tool = remote_tool({"name": "lookup", "parameters": {"type": "object", "properties": {}}}, client)
            return await tool.executor(tool.parameters())

    return asyncio.run(call())


class TestLocalShell:
    @pytest.fixture
    def shell(self, tmp_path) -> LocalShell:
        (tmp_path / "root").mkdir()
        return LocalShell(str(tmp_path / "root"), tmp_path)

    def _run(self, shell: LocalShell, cmd: str, **kwargs):
        return asyncio.run(shell.run_command(cmd, **kwargs))

    def test_no_shell_state_carries_over(self, shell, tmp_path):
        self._run(shell, "cd /tmp; export X=1")

        result = self._run(shell, 'pwd; echo "${X:-unset}"')

        assert result.stdout == f"{tmp_path / 'root'}\nunset\n"

    def test_output_keeps_streams_apart_and_ends_in_a_newline(self, shell):
        result = self._run(shell, "printf out; echo err >&2; exit 3")

        assert (result.exit_code, result.stdout, result.stderr) == (3, "out\n", "err\n")

    def test_a_timeout_is_reported_after_stderr(self, shell):
        result = self._run(shell, "echo partial >&2; sleep 30", timeout=1)

        assert (result.exit_code, result.stderr) == (1, "partial\n\nCommand timed out after 1 seconds")

    def test_a_background_process_does_not_hold_the_call(self, shell):
        started = time.monotonic()

        result = self._run(shell, "sleep 20 & echo started")

        assert result.stdout == "started\n"
        assert time.monotonic() - started < 10

    def test_a_command_longer_than_one_argument_runs(self, shell):
        """Linux caps one argument at 128 KiB; a heredoc that writes a large file must still run."""
        body = "x" * 300_000

        result = self._run(shell, f"cat > big.txt <<'EOF'\n{body}\nEOF\nwc -c < big.txt")

        assert (result.exit_code, result.stdout.strip()) == (0, str(len(body) + 1))

    def test_a_command_ending_in_a_line_continuation_runs_as_with_bash_c(self, shell):
        result = self._run(shell, "printf '%s\\n' artifact \\\n")

        assert (result.exit_code, result.stdout) == (0, "artifact\n")

    def test_a_command_that_cannot_be_read_fails_without_running(self, shell, tmp_path, monkeypatch):
        tools = tmp_path / "tools"
        tools.mkdir()
        (tools / "cat").write_text("#!/bin/sh\nexit 1\n")
        (tools / "cat").chmod(0o755)
        monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")

        result = self._run(shell, "touch ran")

        assert (result.exit_code, result.stderr) == (126, "bash: could not read the command\n")
        assert not (tmp_path / "root" / "ran").exists()

    def test_the_command_sees_what_bash_c_would_show(self, shell):
        result = self._run(shell, 'echo "$0 $#"; ls /proc/self/fd/3 2>/dev/null; foo_not_a_cmd')

        assert (result.exit_code, result.stdout) == (127, "bash 0\n")
        assert result.stderr.startswith("bash: ")
        assert "foo_not_a_cmd: command not found" in result.stderr


def test_the_staged_files_have_no_broken_imports():
    """Tests run with the whole repo importable, so a module missing from the sandbox would go unnoticed."""
    package = Path(__file__).resolve().parents[1]
    for name in HARNESS_FILES:
        tree = ast.parse((package / name).read_text())
        type_checking_only = {
            id(node)
            for block in ast.walk(tree)
            if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
            for node in ast.walk(block)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom | ast.Import) or id(node) in type_checking_only:
                continue
            for module in [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]:
                assert not module.startswith(("nemo_gym", "resources_servers")), f"{name} imports {module}"
                if module.startswith("responses_api_agents"):
                    assert f"{module.rsplit('.', 1)[-1]}.py" in HARNESS_FILES, f"{name} imports {module}"


@pytest.mark.parametrize("failed", [False, True])
async def test_compaction_observer_retains_all_summary_attempts_without_policy_calls(failed):
    from types import SimpleNamespace

    observer = Observer()
    observer.response_ids.append("policy-before")
    logged = []
    agent = SimpleNamespace(_logger=SimpleNamespace(context_summarization_complete=lambda *args: logged.append(args)))

    async def summarize(*args):
        observer.response_ids.extend(["summary-rejected", "summary-accepted"])
        if failed:
            raise RuntimeError("unusable summary")
        agent._logger.context_summarization_complete("Retain the changes.", "bridge")
        return [], ["bridge"]

    agent.summarize_messages = summarize
    observer.watch_compaction(agent)
    if failed:
        with pytest.raises(RuntimeError, match="unusable summary"):
            await agent.summarize_messages([], {})
    else:
        assert await agent.summarize_messages([], {}) == ([], ["bridge"])
    observer.response_ids.append("policy-after")
    event = observer.compactions[0]
    assert [ref["response_id"] for ref in event["model_calls"]] == ["summary-rejected", "summary-accepted"]
    assert event["outcome"] == ("failed" if failed else "completed")
    assert event["summary"] == (None if failed else "Retain the changes.")
    assert event["trigger"] == "automatic"
