# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The in-sandbox runner: how a run ends, the supervisor's stop, and task MCP servers.

The runner needs only the standard library to start; mini-SWE itself is imported from the sandbox runtime. Tests that
run real mini-SWE 3.1.0 need that runtime's interpreter in ``MINI_SWE_RUNTIME_PYTHON``, a venv built from
``runtime/requirements.in`` with ``-c runtime/requirements.txt --override runtime/overrides.txt``; conftest.py builds
one when ``uv`` is on PATH.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nemo_gym.config import ModelServerRef
from nemo_gym.trajectory import AgentInvocation, ContextCompactionObservation
from responses_api_agents.mini_swe_agent import sandbox_runner
from responses_api_agents.mini_swe_agent.trajectory import observation_records, project


RUNNER = Path(sandbox_runner.__file__)
RUNTIME_PYTHON = os.environ.get("MINI_SWE_RUNTIME_PYTHON")
needs_runtime = pytest.mark.skipif(
    not RUNTIME_PYTHON, reason="set MINI_SWE_RUNTIME_PYTHON to a mini-SWE 3.1.0 runtime"
)
HARNESS_VARIABLES = (
    "MSWEA_GLOBAL_CONFIG_DIR",
    "MSWEA_CONFIGURED",
    "MSWEA_SILENT_STARTUP",
    "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT",
    "LITELLM_LOCAL_MODEL_COST_MAP",
)


@pytest.fixture(autouse=True)
def restore_process_state(monkeypatch):
    """The runner owns its process: it sets mini-SWE's variables and ignores SIGTERM on the way out."""
    for name in HARNESS_VARIABLES:
        # Recorded before removal, so what the runner sets is removed again after the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    handler = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, handler)


class FakeAgent:
    def __init__(self, run):
        self._run = run
        self.tasks = []

    def run(self, task):
        self.tasks.append(task)
        return self._run()


def payload(session_dir: Path, **overrides) -> dict:
    return {
        "task": "Fix it.",
        "skills_dir": None,
        "config": {},
        "trajectory_path": str(session_dir / "trajectory.json"),
        "mcp": None,
        "stop_request_path": str(session_dir / "stop.request"),
        **overrides,
    }


def test_a_finished_loop_exits_zero_and_records_how_it_ended(tmp_path, monkeypatch) -> None:
    agent = FakeAgent(lambda: {"exit_status": "LimitsExceeded"})
    monkeypatch.setattr(sandbox_runner, "build_agent", lambda payload, attribute_calls: agent)

    code = sandbox_runner.run(payload(tmp_path, skills_dir="/skills"), tmp_path, tmp_path / "output.json")

    assert code == 0
    output = json.loads((tmp_path / "output.json").read_text())
    assert output["exit_status"] == "LimitsExceeded" and output["error"] is None
    assert output["runtime"]["pid"] == os.getpid()
    assert agent.tasks == ["Fix it.\nTask skills are in /skills. Read the relevant SKILL.md files.\n"]
    # mini-SWE's own configuration stays in the session directory, never in the task's HOME.
    assert os.environ["MSWEA_GLOBAL_CONFIG_DIR"] == str(tmp_path / "config")
    assert os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] == "1"


def test_an_exception_from_the_loop_exits_one_with_its_traceback(tmp_path, monkeypatch) -> None:
    def fail():
        raise ValueError("bad config")

    monkeypatch.setattr(sandbox_runner, "build_agent", lambda payload, attribute_calls: FakeAgent(fail))

    assert sandbox_runner.run(payload(tmp_path), tmp_path, tmp_path / "output.json") == 1
    error = json.loads((tmp_path / "output.json").read_text())["error"]
    assert (error["type"], error["message"]) == ("ValueError", "bad config")
    assert "Traceback" in error["traceback"]


@pytest.mark.parametrize(("stop_requested", "reason"), [(False, "wall_time"), (True, "cancelled")])
def test_the_supervisors_sigterm_stops_the_loop_and_says_why(tmp_path, monkeypatch, stop_requested, reason) -> None:
    def interrupted():
        if stop_requested:
            (tmp_path / "stop.request").write_text("")
        # Without the runner's handler, this signal would stop pytest itself.
        assert signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        raise AssertionError("SIGTERM did not stop the loop")

    monkeypatch.setattr(sandbox_runner, "build_agent", lambda payload, attribute_calls: FakeAgent(interrupted))

    assert sandbox_runner.run(payload(tmp_path), tmp_path, tmp_path / "output.json") == 143
    output = json.loads((tmp_path / "output.json").read_text())
    assert output["stop_reason"] == reason and output["error"] is None


def test_terminated_is_not_an_exception_a_harness_can_swallow() -> None:
    # mini-SWE turns any Exception from a step into a model or format error; a stop must not become one.
    assert not issubclass(sandbox_runner.Terminated, Exception)


FAKE_CLI = """
import json, os, sys, time
from pathlib import Path
here = Path(__file__).parent
if sys.argv[1] == "serve":
    (here / "served.json").write_text(json.dumps({"pid": os.getpid(), "servers": json.loads((here / "mcp_servers.json").read_text())}))
    (here / "mcp.sock").write_text("")
    time.sleep(60)
elif sys.argv[1] == "list":
    print((here / "listing.json").read_text())
"""


def stage_fake_mcp(session_dir: Path, listing: dict) -> None:
    (session_dir / "mcp_cli.py").write_text(FAKE_CLI)
    (session_dir / "mcp_servers.json").write_text(json.dumps([{"name": n, "headers": {"A": "t"}} for n in listing]))
    (session_dir / "listing.json").write_text(json.dumps(listing))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); it no longer runs.
    stat = Path(f"/proc/{pid}/stat")
    return not (stat.exists() and stat.read_text().split(")")[-1].split()[0] == "Z")


def test_mcp_tools_reach_the_task_and_the_server_stops_with_the_run(tmp_path, monkeypatch) -> None:
    stage_fake_mcp(
        tmp_path,
        {"task_tools": {"tools": [{"name": "get_weather", "inputSchema": {}}]}, "extra": {"error": "ConnectError"}},
    )
    agent = FakeAgent(lambda: {"exit_status": "Submitted"})
    attributed = []

    def build(payload, attribute_calls):
        attributed.append(attribute_calls)
        return agent

    monkeypatch.setattr(sandbox_runner, "build_agent", build)
    mcp = {"servers": ["task_tools", "extra"], "required": ["task_tools"]}

    assert sandbox_runner.run(payload(tmp_path, mcp=mcp), tmp_path, tmp_path / "output.json") == 0

    served = json.loads((tmp_path / "served.json").read_text())
    assert served["servers"][0]["headers"] == {"A": "t"}
    # The grant headers were read by the server and are no longer on disk for the model's shell.
    assert not (tmp_path / "mcp_servers.json").exists()
    assert not alive(served["pid"])
    task = agent.tasks[0]
    assert '"get_weather"' in task and "extra" not in task
    assert f"{sys.executable} -E -s {tmp_path / 'mcp_cli.py'} call SERVER TOOL 'JSON_ARGUMENTS'" in task
    assert attributed == [True]
    output = json.loads((tmp_path / "output.json").read_text())
    assert output["mcp"] == {"servers": ["task_tools"], "unavailable": [{"server": "extra", "error": "ConnectError"}]}


def test_a_required_mcp_server_that_did_not_connect_stops_the_run_before_any_model_call(tmp_path, monkeypatch) -> None:
    stage_fake_mcp(tmp_path, {"task_tools": {"error": "ConnectError: refused"}})
    built = []
    monkeypatch.setattr(sandbox_runner, "build_agent", lambda payload, attribute_calls: built.append(1))
    mcp = {"servers": ["task_tools"], "required": ["task_tools"]}

    assert sandbox_runner.run(payload(tmp_path, mcp=mcp), tmp_path, tmp_path / "output.json") == 3
    assert built == []
    error = json.loads((tmp_path / "output.json").read_text())["error"]
    # The reason each required server did not connect stays in the failure.
    assert error == {
        "type": "mcp_unavailable",
        "message": "Required MCP servers did not connect: task_tools (ConnectError: refused)",
    }


def test_an_mcp_server_process_that_exits_before_it_is_ready_stops_the_run(tmp_path, monkeypatch) -> None:
    # A byte that is not UTF-8 in the server's output still leaves a readable reason.
    (tmp_path / "mcp_cli.py").write_text(
        "import sys; sys.stderr.buffer.write(b'\\xff no servers file\\n'); sys.exit(4)\n"
    )
    monkeypatch.setattr(sandbox_runner, "build_agent", lambda payload, attribute_calls: pytest.fail("ran"))
    mcp = {"servers": ["task_tools"], "required": ["task_tools"]}

    assert sandbox_runner.run(payload(tmp_path, mcp=mcp), tmp_path, tmp_path / "output.json") == 3
    message = json.loads((tmp_path / "output.json").read_text())["error"]["message"]
    assert "exited with 4" in message and "no servers file" in message


def test_main_removes_the_staged_input_before_the_run(tmp_path, monkeypatch) -> None:
    (tmp_path / "input.json").write_text(json.dumps(payload(tmp_path)))
    seen = []
    monkeypatch.setattr(
        sandbox_runner,
        "run",
        lambda payload, directory, output: seen.append(directory.joinpath("input.json").exists()),
    )
    monkeypatch.setattr(sys, "argv", ["sandbox_runner.py", str(tmp_path / "input.json"), str(tmp_path / "out.json")])

    sandbox_runner.main()

    assert seen == [False]


# -- real mini-SWE 3.1.0 ---------------------------------------------------------------------------------------------


class ScriptedModel(ThreadingHTTPServer):
    """A Responses API endpoint that answers with scripted bash calls and records each request.

    ``overrides`` replaces fields of the response at an index; an ``error`` is sent as an HTTP 400 instead.
    """

    def __init__(
        self,
        commands: list[str],
        *,
        hang_after: int | None = None,
        token_capture: bool = False,
        overrides: dict[int, dict] | None = None,
    ):
        self.commands = list(commands)
        self.overrides = overrides or {}
        self.requests: list[dict] = []
        self.hang_after = hang_after
        self.token_capture = token_capture
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)

    @property
    def base_url(self) -> str:
        capture = "/training-token-capture" if self.token_capture else ""
        return f"http://127.0.0.1:{self.server_address[1]}/ng-rollout/rollout-7{capture}/v1"


class _ScriptedHandler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        server: ScriptedModel = self.server
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        server.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        index = len(server.requests) - 1
        if server.hang_after is not None and index >= server.hang_after:
            time.sleep(60)
        command = server.commands[min(index, len(server.commands) - 1)]
        response = {
            "id": f"resp_{index}",
            "object": "response",
            "created_at": 1,
            "model": body.get("model", "m"),
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": f"fc_{index}",
                    "call_id": f"call_{index}",
                    "name": "bash",
                    "arguments": json.dumps({"command": command}),
                    "status": "completed",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 3,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 2,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 5,
            },
        }
        if body.get("tool_choice") == "none":
            response["output"] = [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": f"msg_{index}",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": command, "annotations": []}],
                }
            ]
        overrides = server.overrides.get(index, {})
        refused = overrides.get("error") is not None
        data = json.dumps(overrides if refused else response | overrides).encode()
        self.send_response(400 if refused else 200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def scripted_model():
    servers = []

    def start(commands, **kwargs):
        server = ScriptedModel(commands, **kwargs)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()


def stage_run(
    tmp_path: Path, model: ScriptedModel, *, command_timeout: int = 30, context_window: int = 8192
) -> tuple[Path, Path, Path]:
    session_dir, workdir, home = tmp_path / "session", tmp_path / "task", tmp_path / "home"
    for directory in (session_dir, workdir, home):
        directory.mkdir()
    shutil.copy(RUNNER, session_dir / "sandbox_runner.py")
    staged = payload(
        session_dir,
        config={
            "agent": {"step_limit": 5, "cost_limit": 0},
            "environment": {"cwd": str(workdir), "timeout": command_timeout},
            "model": {
                "model_class": "litellm_response",
                "model_name": "openai/served-model",
                "context_window": context_window,
                "cost_tracking": "ignore_errors",
                "model_kwargs": {
                    "api_base": model.base_url,
                    "api_key": "gym",
                    "timeout": 60,
                    "max_retries": 0,
                    "temperature": 0.3,
                    "tool_choice": "required",
                    "extra_headers": {"x-session-id": "rollout-7"},
                    "extra_body": {"max_output_tokens": 8},
                },
            },
        },
    )
    (session_dir / "input.json").write_text(json.dumps(staged))
    return session_dir, workdir, home


def launch(session_dir: Path, workdir: Path, home: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            RUNTIME_PYTHON,
            "-E",
            "-s",
            str(session_dir / "sandbox_runner.py"),
            str(session_dir / "input.json"),
            str(session_dir / "output.json"),
        ],
        cwd=workdir,
        env={"PATH": os.environ["PATH"], "HOME": str(home)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


@needs_runtime
def test_real_mini_swe_runs_the_task_through_the_rollout_url_and_submits(tmp_path, scripted_model) -> None:
    model = scripted_model(["echo done > marker.txt && echo $HOME", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
    session_dir, workdir, home = stage_run(tmp_path, model)

    process = launch(session_dir, workdir, home)
    log, _ = process.communicate(timeout=120)

    assert process.returncode == 0, log.decode()
    assert (workdir / "marker.txt").read_text() == "done\n"
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == "Submitted"
    # mini-SWE saves no observation for the submission; the exit message keeps its output for the record.
    assert trajectory["messages"][-1]["extra"]["output"].startswith("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    output = json.loads((session_dir / "output.json").read_text())
    assert output["exit_status"] == "Submitted" and output["error"] is None
    # Every call carries the rollout path, its owner, mini-SWE's bash tool, and the request's sampling.
    assert len(model.requests) == 2
    assert [request["body"]["max_output_tokens"] for request in model.requests] == [8, 8]
    first = model.requests[0]
    assert first["path"] == "/ng-rollout/rollout-7/v1/responses"
    assert first["headers"]["x-session-id"] == "rollout-7"
    assert [tool["name"] for tool in first["body"]["tools"]] == ["bash"]
    assert first["body"]["tools"][0]["strict"] is False
    assert (first["body"]["temperature"], first["body"]["max_output_tokens"]) == (0.3, 8)
    # The tool shell kept the task's HOME, and mini-SWE wrote nothing there.
    observation = next(m for m in trajectory["messages"] if m.get("type") == "function_call_output")
    assert str(home) in observation["output"] and observation["extra"]["duration_ms"] >= 0
    assert list(home.iterdir()) == []
    assert not (session_dir / "input.json").exists()
    # The trajectory stays where the model's commands can read it, so it keeps no rollout URL, capture key or API key.
    saved = (session_dir / "trajectory.json").read_text()
    assert model.base_url not in saved and "rollout-7" not in saved
    assert {"api_base", "api_key", "extra_headers"}.isdisjoint(trajectory["info"]["config"]["model"]["model_kwargs"])


@needs_runtime
def test_real_mini_swe_runs_commands_in_the_root_directory(tmp_path, scripted_model) -> None:
    model = scripted_model(["pwd", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
    session_dir, workdir, home = stage_run(tmp_path, model)
    staged = json.loads((session_dir / "input.json").read_text())
    staged["config"]["environment"]["cwd"] = "/"
    (session_dir / "input.json").write_text(json.dumps(staged))

    process = launch(session_dir, workdir, home)
    log, _ = process.communicate(timeout=120)

    assert process.returncode == 0, log.decode()
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == "Submitted"
    observation = next(m for m in trajectory["messages"] if m.get("type") == "function_call_output")
    assert observation["extra"]["raw_output"] == "/\n"


@needs_runtime
@pytest.mark.parametrize("text", ["progress so far", ""])
def test_compaction_routes_and_accounts_for_the_summary(tmp_path, scripted_model, text: str) -> None:
    model = scripted_model(
        ["printf '%03600d' 1", text, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"], token_capture=True
    )
    # The command observation adds about 900 estimated tokens to the reported five.
    session_dir, workdir, home = stage_run(tmp_path, model, context_window=1000)

    process = launch(session_dir, workdir, home)
    log, _ = process.communicate(timeout=120)
    assert process.returncode == 0, log.decode(errors="replace")
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory["info"]["mini_version"] == "3.1.0"
    assert trajectory["info"]["context"]["n_compactions"] == int(bool(text))
    assert trajectory["info"]["exit_status"] == "Submitted"
    assert all(r["path"] == "/ng-rollout/rollout-7/training-token-capture/v1/responses" for r in model.requests)
    assert all(r["headers"]["x-session-id"] == "rollout-7" for r in model.requests)
    first, summary, resumed = [r["body"] for r in model.requests]
    assert [r["tool_choice"] for r in (first, summary, resumed)] == ["required", "none", "required"]
    assert all("context_window" not in r and r["max_output_tokens"] == 8 for r in (first, summary, resumed))
    assert summary["input"][-2]["call_id"] == "call_0"
    assert resumed["input"][:2] == first["input"]
    if text:
        assert len(resumed["input"]) == 3 and text in resumed["input"][-1]["content"]
    else:
        assert resumed["input"] == summary["input"][:-1]

    projection = project(trajectory, [])
    assert projection.usage.total_tokens == 15
    assert [entry["input"] for entry in projection.history] == [r["body"]["input"] for r in model.requests]
    assert [item.call_id for item in projection.output()] == ["call_0", "call_0", "call_2", "call_2"]
    invocation = AgentInvocation(invocation_id="rollout-7")
    records, gaps = observation_records(
        projection,
        invocation=invocation,
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        sandbox_id="task",
        stopped=None,
    )
    assert not gaps
    assert [ref.response_id for ref in invocation.model_calls] == ["resp_0", "resp_1", "resp_2"]
    [event] = [r for r in records if isinstance(r, ContextCompactionObservation)]
    assert (event.trigger, event.outcome, event.summary) == (
        "automatic",
        "completed" if text else "failed",
        text or None,
    )
    assert event.before_model_call == invocation.model_calls[0]
    assert event.model_calls == [invocation.model_calls[1]]
    assert event.after_model_call == invocation.model_calls[2]
    tools = [r for r in records if r.kind == "tool_call"]
    assert [tool.tool_call_id for tool in tools] == ["call_0", "call_2"]
    assert [tool.model_call_ref for tool in tools] == invocation.model_calls[::2]
    assert [item.call_id for item in invocation.conversation if item.type == "function_call_output"] == [
        "call_0",
        "call_2",
    ]


def reported(input_tokens: int, output_tokens: int, *, cut: bool = False) -> dict:
    """The response fields of a call that used this many tokens; ``cut`` when it stopped at the token limit."""
    usage = {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens + output_tokens,
    }
    if not cut:
        return {"usage": usage}
    return {"usage": usage, "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}


def run_near_the_window(tmp_path, scripted_model, calls: list[tuple[str, dict]]):
    """Run mini-SWE with a 262,144-token window, so it compacts at 235,929, on calls of this text and token use."""
    model = scripted_model(
        [*(text for text, _ in calls), "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"],
        overrides={index: fields for index, (_, fields) in enumerate(calls)},
    )
    session_dir, workdir, home = stage_run(tmp_path, model, context_window=262144)
    staged = json.loads((session_dir / "input.json").read_text())
    staged["config"]["agent"]["step_limit"] = 0
    (session_dir / "input.json").write_text(json.dumps(staged))
    process = launch(session_dir, workdir, home)
    log, _ = process.communicate(timeout=120)
    assert process.returncode == 0, log.decode(errors="replace")
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == "Submitted"

    projection = project(trajectory, [])
    requests = [request["body"]["input"] for request in model.requests]
    # The record holds every answered call, the discarded summaries included, with the input it was sent.
    answered = [i for i in range(len(requests)) if "error" not in model.overrides.get(i, {})]
    assert [entry["input"] for entry in projection.history] == [requests[i] for i in answered]
    assert [response.id for response in projection.responses] == [f"resp_{i}" for i in answered]
    # A refused request used no tokens, so the total stays known.
    assert projection.usage is not None
    records, _ = observation_records(
        projection,
        invocation=AgentInvocation(invocation_id="rollout-7"),
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        sandbox_id="task",
        stopped=None,
    )
    events = [
        (record.outcome, record.summary, [call.response_id for call in record.model_calls])
        for record in records
        if isinstance(record, ContextCompactionObservation)
    ]
    return requests, trajectory["info"]["context"]["n_compactions"], events


FIRST = ("echo first", reported(230000, 1000))
CUT = ("The task is", reported(260500, 1644, cut=True))
# The Model Server's answer to a prompt over the window when it propagates vLLM's refusal.
REFUSED = (
    "",
    {
        "error": {
            "message": "This model's maximum context length is 262144 tokens. However, you requested 262500 tokens.",
            "type": "invalid_request_error",
            "param": "input",
            "code": "context_length_exceeded",
        }
    },
)


@needs_runtime
@pytest.mark.parametrize(
    ("steps", "first_summary", "kept"),
    [
        pytest.param([FIRST, ("echo second", reported(235000, 25000))], CUT, 1, id="long-reply"),
        pytest.param(
            [FIRST, ("printf '%09000d' 1", reported(235000, 500))], ("", reported(0, 0)), 1, id="long-tool-output"
        ),
        pytest.param([FIRST, ("printf '%09000d' 1", reported(235000, 500))], REFUSED, 1, id="refused-request"),
        # The output took more tokens than mini-SWE estimated, so the third prompt was already over the limit.
        pytest.param(
            [FIRST, ("printf '%09000d' 1", reported(231500, 500)), ("echo third", reported(240000, 20000))],
            CUT,
            2,
            id="prompt-over-the-limit",
        ),
    ],
)
def test_an_incomplete_summary_is_requested_again_for_a_shorter_history(
    tmp_path, scripted_model, steps: list, first_summary: tuple[str, dict], kept: int
) -> None:
    requests, compactions, events = run_near_the_window(
        tmp_path, scripted_model, [*steps, first_summary, ("progress so far", reported(235500, 6000))]
    )

    first_request, second_request, resumed = requests[-3:]
    # The second request is the last prompt the model answered below the limit, plus the summary instruction.
    answered = requests[len(steps) - kept]
    assert second_request == [*answered, first_request[-1]]
    # Every later step stays with its output, followed by the complete summary.
    assert resumed[:-1] == [*answered[:2], *first_request[len(answered) : -1]]
    assert len(resumed) == 2 + 2 * kept + 1
    assert "progress so far" in resumed[-1]["content"]
    assert compactions == 1
    assert events == [
        # A refused request has no response to join.
        ("failed", None, [] if first_summary is REFUSED else [f"resp_{len(steps)}"]),
        ("completed", "progress so far", [f"resp_{len(steps) + 1}"]),
    ]


@needs_runtime
@pytest.mark.parametrize(
    ("first_summary", "second_summary", "calls"),
    [
        (CUT, ("", reported(235500, 26644, cut=True)), [["resp_2"], ["resp_3"]]),
        (REFUSED, REFUSED, [[], []]),
    ],
    ids=["cut-without-text", "refused"],
)
def test_two_requests_without_a_summary_leave_the_history_unchanged(
    tmp_path, scripted_model, first_summary: tuple[str, dict], second_summary: tuple[str, dict], calls: list
) -> None:
    requests, compactions, events = run_near_the_window(
        tmp_path, scripted_model, [FIRST, ("echo second", reported(235000, 25000)), first_summary, second_summary]
    )

    assert requests[-1] == requests[2][:-1]
    assert compactions == 0
    assert events == [("failed", None, joined) for joined in calls]


@needs_runtime
def test_a_second_summary_that_is_cut_is_used(tmp_path, scripted_model) -> None:
    requests, compactions, events = run_near_the_window(
        tmp_path,
        scripted_model,
        [FIRST, ("echo second", reported(235000, 25000)), CUT, ("most of it", reported(235500, 26644, cut=True))],
    )

    # The kept step and its output, then the summary.
    assert requests[-1][:-1] == [*requests[0], *requests[2][4:-1]]
    assert "most of it" in requests[-1][-1]["content"]
    assert compactions == 1
    assert events == [("failed", None, ["resp_2"]), ("completed", "most of it", ["resp_3"])]


@needs_runtime
def test_a_format_error_after_a_repeated_request_does_not_compact_again(tmp_path, scripted_model) -> None:
    requests, compactions, _ = run_near_the_window(
        tmp_path,
        scripted_model,
        [
            FIRST,
            ("echo second", reported(235000, 25000)),
            CUT,
            ("progress so far", reported(235500, 6000)),
            # A reply without a tool call: mini-SWE adds only a user message about the format.
            ("", {"output": [], **reported(34000, 500)}),
        ],
    )

    assert requests[5][:-1] == requests[4]
    assert compactions == 1


@needs_runtime
def test_each_refused_summary_request_of_a_run_is_repeated(tmp_path, scripted_model) -> None:
    requests, compactions, events = run_near_the_window(
        tmp_path,
        scripted_model,
        [
            FIRST,
            ("echo second", reported(235000, 25000)),
            REFUSED,
            ("progress so far", reported(235500, 6000)),
            ("echo third", reported(34000, 500)),
            ("echo fourth", reported(235000, 25000)),
            REFUSED,
            ("all of it", reported(235500, 6000)),
        ],
    )

    # The second repeat starts from the first summary and leaves out only the latest step.
    assert requests[7] == [*requests[5], requests[6][-1]]
    assert "all of it" in requests[-1][-1]["content"] and "progress so far" not in str(requests[-1])
    assert compactions == 2
    assert events == [
        ("failed", None, []),
        ("completed", "progress so far", ["resp_3"]),
        ("failed", None, []),
        ("completed", "all of it", ["resp_7"]),
    ]


@needs_runtime
def test_a_summary_request_refused_for_another_reason_ends_the_run(tmp_path, scripted_model) -> None:
    invalid = {"error": {"message": "Unknown parameter", "type": "invalid_request_error", "code": None}}
    model = scripted_model(
        ["echo first", "", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"],
        overrides={0: reported(240000, 500), 1: invalid},
    )
    session_dir, workdir, home = stage_run(tmp_path, model, context_window=262144)
    process = launch(session_dir, workdir, home)
    process.communicate(timeout=120)

    assert process.returncode == 1
    assert len(model.requests) == 2
    assert json.loads((session_dir / "trajectory.json").read_text())["info"]["exit_status"] == "BadRequestError"


@needs_runtime
def test_a_kept_step_over_the_limit_is_compacted_with_the_next_step(tmp_path, scripted_model) -> None:
    requests, compactions, events = run_near_the_window(
        tmp_path,
        scripted_model,
        [
            FIRST,
            ("echo second", reported(235000, 25000)),
            CUT,
            ("progress so far", reported(235500, 6000)),
            # The kept step alone is over the limit, so no shorter history is left to ask for.
            ("echo third", reported(250000, 500)),
            ("", reported(0, 0)),
            ("echo fourth", reported(251000, 500)),
            ("all of it", reported(252000, 6000)),
        ],
    )

    assert requests[6] == requests[5][:-1]
    assert len(requests[-1]) == 3 and "all of it" in requests[-1][-1]["content"]
    assert compactions == 2
    assert [outcome for outcome, _, _ in events] == ["failed", "completed", "failed", "completed"]


@needs_runtime
def test_real_mini_swe_saves_its_steps_when_the_supervisor_stops_it(tmp_path, scripted_model) -> None:
    model = scripted_model(["echo step one"], hang_after=1)
    session_dir, workdir, home = stage_run(tmp_path, model)

    process = launch(session_dir, workdir, home)
    deadline = time.monotonic() + 60
    while len(model.requests) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
    process.send_signal(signal.SIGTERM)
    log, _ = process.communicate(timeout=30)

    assert process.returncode == 143, log.decode()
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    # The first step was saved; the model call in flight at the stop is absent, and no exit status was recorded.
    assert trajectory["info"]["exit_status"] == ""
    assert [m.get("type") for m in trajectory["messages"] if m.get("type")] == ["function_call_output"]
    assert json.loads((session_dir / "output.json").read_text())["stop_reason"] == "wall_time"
    # mini-SWE counted the interrupted call, so the first call's usage is not reported as the run's.
    assert trajectory["info"]["model_stats"]["api_calls"] == 2
    assert project(trajectory, []).usage is None


@needs_runtime
def test_real_mini_swe_keeps_the_model_call_of_a_step_whose_command_killed_it(tmp_path, scripted_model) -> None:
    # The command kills the runner (its parent) before mini-SWE's end-of-step save.
    model = scripted_model(["kill -9 $PPID"])
    session_dir, workdir, home = stage_run(tmp_path, model)

    process = launch(session_dir, workdir, home)
    log, _ = process.communicate(timeout=120)

    assert process.returncode == -signal.SIGKILL, log.decode()
    assert not (session_dir / "output.json").exists()
    # The runner saved the trajectory before the command ran: the model's call is there, with no exit status.
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == ""
    projection = project(trajectory, [])
    assert [response.id for response in projection.responses] == ["resp_0"]
    assert [(tool.tool_call_id, tool.output) for tool in projection.tools] == [("call_0", None)]


@needs_runtime
def test_a_background_process_holding_stdout_open_does_not_hang_the_run(tmp_path, scripted_model) -> None:
    model = scripted_model(
        ["sh -c 'echo $$ > bg.pid; exec sleep 300' &", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
    )
    session_dir, workdir, home = stage_run(tmp_path, model, command_timeout=3)

    process = launch(session_dir, workdir, home)
    try:
        log, _ = process.communicate(timeout=120)
    finally:
        background = workdir / "bg.pid"
        if background.exists():
            try:
                os.kill(int(background.read_text()), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass

    assert process.returncode == 0, log.decode()
    trajectory = json.loads((session_dir / "trajectory.json").read_text())
    assert trajectory["info"]["exit_status"] == "Submitted"
    first = next(m for m in trajectory["messages"] if m.get("type") == "function_call_output")
    # mini-SWE kills the command's process group at the command timeout, background job included.
    assert first["extra"]["exception_type"] == "TimeoutExpired"


def test_a_model_failure_records_the_http_status_of_its_answer(tmp_path, monkeypatch) -> None:
    class APIError(Exception):
        # LiteLLM 1.106.0 raises APIError for a 402, 403, 409, 413 or 425 answer, with the status on the exception.
        status_code = 403

    def fail():
        raise APIError("forbidden")

    monkeypatch.setattr(sandbox_runner, "build_agent", lambda payload, attribute_calls: FakeAgent(fail))

    assert sandbox_runner.run(payload(tmp_path), tmp_path, tmp_path / "output.json") == 1
    error = json.loads((tmp_path / "output.json").read_text())["error"]
    assert (error["type"], error["status_code"]) == ("APIError", 403)


def test_an_mcp_cli_that_fails_to_start_is_stopped(tmp_path, monkeypatch) -> None:
    stage_fake_mcp(tmp_path, {"task_tools": {"error": "ConnectError: refused"}})
    started = []
    popen = subprocess.Popen

    def recorded(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(sandbox_runner.subprocess, "Popen", recorded)

    with pytest.raises(sandbox_runner.MCPUnavailable):
        sandbox_runner.start_mcp(tmp_path / "mcp_cli.py", required=["task_tools"], log=tmp_path / "mcp.log")

    # The run gets no process to stop, so the CLI and its stdio servers must not outlive it.
    [process] = [process for process in started if "serve" in process.args]
    assert process.poll() is not None
