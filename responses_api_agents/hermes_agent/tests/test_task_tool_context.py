# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A task's own MCP servers and skills directory in a Hermes session."""

import json
import os
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient

from environment_servers.harbor.session import HarborSessionMixin
from nemo_gym.agents import AgentSeedRejectedError, AgentSeedSessionRequest
from nemo_gym.core import (
    EpisodeId,
    FailureBoundary,
    FailureHeader,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
    TaskId,
    failure_report_for,
)
from nemo_gym.data.tasks.harbor import HarborMCPServer
from nemo_gym.sandbox import DirectSandboxConnection, SandboxAccess, SandboxExecResult
from nemo_gym.server_runtime import MCPToolAccess
from responses_api_agents.hermes_agent import app as hermes_app
from responses_api_agents.hermes_agent import task_context as hermes_task_context
from responses_api_agents.hermes_agent.runtime import host_python
from responses_api_agents.hermes_agent.task_context import (
    READ_TASK_CONTEXT_OPERATION,
    TASK_CONTEXT_FILE,
    read_task_context,
    task_mcp_servers,
    task_skills_dir,
)
from responses_api_agents.hermes_agent.tests.test_sandbox import agent  # noqa: F401


# Declarations as Harbor's own model validates them: the default transport, the `http` spelling, and stdio.
SERVERS = [
    HarborMCPServer(name="playwright", url="http://playwright-mcp:3080/sse"),
    HarborMCPServer(name="docs", transport="http", url="http://docs:8080/mcp"),
    HarborMCPServer(name="search", transport="streamable-http", url="http://search:8080/mcp"),
    HarborMCPServer(name="files", transport="stdio", command="npx", args=["-y", "8080"]),
]
CONTEXT = {
    "mcp_servers": [server.model_dump(mode="json") for server in SERVERS],
    "skills_dir": "/app/site/.agents/skills",
}
OFF = {"resources": False, "prompts": False}
HERMES_SERVERS = {
    "playwright": {"url": "http://playwright-mcp:3080/sse", "transport": "sse", "tools": OFF},
    "docs": {"url": "http://docs:8080/mcp", "tools": OFF},
    "search": {"url": "http://search:8080/mcp", "tools": OFF},
    "files": {"command": "npx", "args": ["-y", "8080"], "tools": OFF},
}


def grant(name: str, *, required: bool) -> MCPToolAccess:
    return MCPToolAccess.model_validate(
        {"kind": "mcp", "name": name, "required": required, "connection": {"url": f"http://resources:8000/{name}/mcp"}}
    )


def sandbox_answering(stdout: str = "", *, return_code: int = 0, error_type: str | None = None):
    result = SimpleNamespace(return_code=return_code, stdout=stdout, stderr="", error_type=error_type)
    return SimpleNamespace(exec=AsyncMock(return_value=result))


class ShellSandbox:
    """Runs a command with the local POSIX shell, as a sandbox's exec would."""

    async def exec(self, command: str, *, cwd: str | None = None, timeout_s: float | None = None):
        done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, errors="replace", timeout=30)
        return SandboxExecResult(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)


async def harbor_written_context(servers: list[HarborMCPServer], skills_dir: str | None, workdir: str) -> str:
    """The text Harbor's environment server writes to the task context file for these declarations."""
    commands: list[str] = []

    async def exec(command: str, **_kwargs):
        commands.append(command)
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    task = SimpleNamespace(config=SimpleNamespace(environment=SimpleNamespace(skills_dir=skills_dir)))
    writer = SimpleNamespace(_task_mcp_servers=lambda _task: servers)
    await HarborSessionMixin._write_task_context(writer, SimpleNamespace(exec=exec), task, workdir)
    [command] = commands
    words = shlex.split(command)
    return words[words.index("%s") + 1]


def test_task_servers_become_hermes_mcp_servers():
    assert task_mcp_servers(CONTEXT) == HERMES_SERVERS
    assert task_mcp_servers({}) == {}
    assert task_skills_dir(CONTEXT) == "/app/site/.agents/skills"
    assert task_skills_dir({"skills_dir": None}) is None


def test_a_number_among_stdio_args_is_passed_as_text():
    """Harbor's model holds text args; a hand-written file with a number still starts the same command."""
    server = {"name": "files", "transport": "stdio", "command": "npx", "args": ["-y", 8080]}
    assert task_mcp_servers({"mcp_servers": [server]})["files"]["args"] == ["-y", "8080"]


def test_the_fields_this_adapter_reads_are_the_ones_harbor_declares():
    """A renamed field or a new transport in Harbor's model must fail here, not run a task without its tools."""
    assert {"name", "transport", "url", "command", "args"} <= set(HarborMCPServer.model_fields)
    transports = set(HarborMCPServer.model_json_schema()["properties"]["transport"]["enum"])
    assert transports == {"stdio", "sse", "streamable-http"}
    assert HarborMCPServer(name="default", url="http://a:1/sse").transport == "sse"
    assert HarborMCPServer(name="http", transport="http", url="http://a:1/mcp").transport == "streamable-http"


async def test_the_file_harbor_writes_is_the_configuration_hermes_gets(tmp_path, monkeypatch):
    """Harbor's writer to Hermes' configuration: every transport, and a relative skills directory made absolute."""
    written = await harbor_written_context(SERVERS, ".agents/skills", "/app/site")
    path = tmp_path / "task.json"
    path.write_text(written)
    monkeypatch.setattr(hermes_task_context, "TASK_CONTEXT_FILE", str(path))

    context = await read_task_context(ShellSandbox())

    assert task_mcp_servers(context) == HERMES_SERVERS
    assert task_skills_dir(context) == "/app/site/.agents/skills"


@pytest.mark.parametrize(
    "context, reason",
    [
        ({"mcp_servers": {"name": "playwright"}}, "mcp_servers is not a list"),
        ({"mcp_servers": [{"transport": "sse", "url": "http://sidecar:1/sse"}]}, "without a name"),
        ({"mcp_servers": [{"name": "playwright", "transport": "sse"}]}, "needs a url"),
        ({"mcp_servers": [{"name": "files", "transport": "stdio"}]}, "needs a command"),
        (
            {"mcp_servers": [{"name": "a", "url": "http://a:1/mcp"}, {"name": "a", "url": "http://b:1/mcp"}]},
            "more than once",
        ),
    ],
)
def test_a_declaration_hermes_cannot_be_given_is_refused(context, reason):
    with pytest.raises(AgentSeedRejectedError, match=reason):
        task_mcp_servers(context)


@pytest.mark.parametrize("skills_dir", ["skills", "/app/../etc", 7])
def test_a_skills_directory_must_be_an_absolute_sandbox_path(skills_dir):
    with pytest.raises(AgentSeedRejectedError, match="skills_dir must be an absolute"):
        task_skills_dir({"skills_dir": skills_dir})


async def test_the_task_context_is_read_from_the_borrowed_sandbox():
    sandbox = sandbox_answering("present\n" + json.dumps(CONTEXT))
    assert await read_task_context(sandbox) == CONTEXT
    assert TASK_CONTEXT_FILE in sandbox.exec.await_args.args[0]
    assert await read_task_context(sandbox_answering("")) == {}
    with pytest.raises(AgentSeedRejectedError, match="is not JSON"):
        await read_task_context(sandbox_answering("present\n{not json"))
    with pytest.raises(AgentSeedRejectedError, match="is not a JSON object"):
        await read_task_context(sandbox_answering('present\n["playwright"]'))
    with pytest.raises(RuntimeError, match="unexpected answer"):
        await read_task_context(sandbox_answering(json.dumps(CONTEXT)))


@pytest.fixture
def context_path(tmp_path, monkeypatch):
    """A path the reader takes for the task context file, inside a folder a test can fill and lock."""
    path = tmp_path / "context" / "task.json"
    monkeypatch.setattr(hermes_task_context, "TASK_CONTEXT_FILE", str(path))
    yield path
    for folder in (tmp_path / "context", tmp_path):
        if folder.exists():
            folder.chmod(0o700)


async def test_only_a_file_that_is_confirmed_absent_reads_as_no_task_context(context_path):
    """The command the sandbox runs, on real files: a missing folder, a missing file, a file, an empty file."""
    assert await read_task_context(ShellSandbox()) == {}
    context_path.parent.mkdir()
    assert await read_task_context(ShellSandbox()) == {}
    context_path.write_text(json.dumps(CONTEXT))
    assert await read_task_context(ShellSandbox()) == CONTEXT
    for empty in ("", " \n"):
        context_path.write_text(empty)
        with pytest.raises(AgentSeedRejectedError, match="is not JSON"):
            await read_task_context(ShellSandbox())


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and searches everything, so no path is hidden from it")
@pytest.mark.parametrize("hidden", ["file", "folder"])
async def test_a_task_context_the_user_cannot_reach_fails_instead_of_passing_for_none(context_path, hidden):
    """A file without read permission, or one inside a folder without search permission, is not an absent file."""
    context_path.parent.mkdir()
    context_path.write_text(json.dumps(CONTEXT))
    (context_path if hidden == "file" else context_path.parent).chmod(0)

    with pytest.raises(RuntimeError, match="could not read .*: exit [13]: .*(Permission denied|cannot search)"):
        await read_task_context(ShellSandbox())


async def test_a_read_that_exits_with_an_error_fails_instead_of_passing_for_none():
    """Running the task without the tools it declares would score a silent zero."""
    with pytest.raises(RuntimeError, match="could not read .*: exit 1") as raised:
        await read_task_context(sandbox_answering("", return_code=1))
    # An ordinary exit is not provider evidence: no typed failure names it.
    assert failure_report_for(raised.value).failure_id is None


@pytest.mark.parametrize(
    "error_type, failure_kind",
    [("timeout", "provider_command_timeout"), ("sandbox", "provider_command_outcome_unknown")],
)
async def test_a_read_the_sandbox_did_not_finish_is_a_typed_seed_failure(error_type, failure_kind):
    """The provider's timeout result carries a sentinel exit code and no process exit: the failure says so."""
    with pytest.raises(NgFailureEvent) as raised:
        await read_task_context(sandbox_answering("", return_code=124, error_type=error_type))

    record = raised.value.to_record()
    assert record["failure_id"] == raised.value.event_id
    assert record["failure_events"][raised.value.event_id] == {
        "event_id": raised.value.event_id,
        "boundary": FailureBoundary.HARNESS.value,
        "failure_reason": f"The sandbox did not finish reading {TASK_CONTEXT_FILE}: {error_type}",
        "failure_kind": failure_kind,
        "operation": READ_TASK_CONTEXT_OPERATION,
        "stage": "seed",
    }


def test_a_seed_whose_task_context_read_timed_out_reports_that_read_as_its_cause(agent, monkeypatch):  # noqa: F811
    """Over HTTP the seed still fails as a server error, and its failure report names the read the sandbox did not
    finish as the cause of the route's failure."""
    sandbox = AsyncMock()

    async def exec(command: str, **_kwargs) -> SandboxExecResult:
        if TASK_CONTEXT_FILE in command:
            return SandboxExecResult(stdout=None, stderr="timed out", return_code=124, error_type="timeout")
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    sandbox.exec.side_effect = exec
    monkeypatch.setattr(hermes_app, "get_global_config_dict", lambda: {"runtime": {}})
    monkeypatch.setattr(hermes_app, "resolve_provider_config", MagicMock(return_value={"opensandbox": {}}))
    monkeypatch.setattr(hermes_app, "create_provider", lambda config: AsyncMock())
    monkeypatch.setattr(hermes_app.AsyncSandbox, "connect", AsyncMock(return_value=sandbox))
    seed = AgentSeedSessionRequest(
        agent_session_id="session",
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="test", task_id="task"),
        sandbox_access=SandboxAccess(
            connection=DirectSandboxConnection(provider_config_ref="runtime", descriptor={"sandbox_id": "sandbox"}),
            workdir="/app",
        ),
    )
    app = agent.setup_webserver()
    agent.setup_exception_middleware(app)

    response = TestClient(app, raise_server_exceptions=False).post(
        "/v1/agent_sessions", json=seed.model_dump(mode="json")
    )

    assert response.status_code == 500
    report = FailureHeader.decode(response.headers)
    route_failure = report.events[report.failure_id]
    assert (route_failure.boundary, route_failure.operation) == (FailureBoundary.AGENT, "agent.seed_session")
    cause = report.events[route_failure.cause_id]
    assert (cause.boundary, cause.failure_kind, cause.operation, cause.stage) == (
        FailureBoundary.HARNESS,
        "provider_command_timeout",
        READ_TASK_CONTEXT_OPERATION,
        "seed",
    )


async def test_a_failure_the_provider_raised_reading_the_task_context_is_kept():
    provider_failure = NgFailureEvent(
        boundary=FailureBoundary.SANDBOX, failure_kind="provider_unavailable", failure_reason="sandbox is gone"
    )
    sandbox = SimpleNamespace(exec=AsyncMock(side_effect=provider_failure))

    with pytest.raises(NgFailureEvent) as raised:
        await read_task_context(sandbox)

    assert raised.value is provider_failure


def test_the_config_carries_the_task_servers_and_skills(agent):  # noqa: F811
    assert agent.supports_task_tool_context()
    config = yaml.safe_load(agent._build_config([grant("docs", required=False)], CONTEXT))
    # A server that a grant already names keeps the grant's connection.
    assert config["mcp_servers"]["docs"]["url"] == "http://resources:8000/docs/mcp"
    assert config["mcp_servers"]["playwright"] == {
        "url": "http://playwright-mcp:3080/sse",
        "transport": "sse",
        "tools": OFF,
    }
    assert config["mcp_servers"]["files"] == HERMES_SERVERS["files"]
    assert config["skills"] == {"external_dirs": ["/app/site/.agents/skills"]}
    plain = yaml.safe_load(agent._build_config())
    assert "mcp_servers" not in plain and "skills" not in plain


def test_the_worker_checks_the_task_servers_and_keeps_their_tools_enabled(agent):  # noqa: F811
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    payload = agent._worker_payload(
        body,
        agent_session_id="session",
        rollout_id="episode-a1",
        mcp_accesses=[grant("docs", required=False), grant("search", required=True)],
        task_context=CONTEXT,
    )
    assert payload["mcp_servers"] == ["docs", "search", "playwright", "files"]
    # The task's own servers are required, also the ones a grant names.
    assert payload["required_mcp_servers"] == ["search", "playwright", "docs", "files"]
    # The fixture restricts the toolsets to the terminal; the task's tools and skills stay reachable.
    assert payload["enabled_toolsets"] == ["terminal", "docs", "search", "playwright", "files", "skills"]
    plain = agent._worker_payload(body, agent_session_id="session", rollout_id="episode-a1", mcp_accesses=[])
    assert plain["mcp_servers"] == [] and plain["required_mcp_servers"] == []
    assert plain["enabled_toolsets"] == ["terminal"]


async def test_a_task_server_named_like_a_hermes_toolset_refuses_the_seed(agent, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hermes_app, "builtin_toolsets", lambda: {"terminal", "skills"})
    body = SimpleNamespace(tool_accesses=[])
    monkeypatch.setattr(agent.__class__, "effective_tool_accesses", lambda self, request: [])
    await agent._check_task_tools(body, CONTEXT)
    with pytest.raises(AgentSeedRejectedError, match="collide with Hermes toolsets: terminal"):
        await agent._check_task_tools(body, {"mcp_servers": [{"name": "terminal", "url": "http://sidecar:1/mcp"}]})


def url_server(name: str) -> dict:
    return HarborMCPServer(name=name, transport="streamable-http", url=f"http://{name}:1/mcp").model_dump(mode="json")


@pytest.mark.parametrize(
    "granted, declared, refused",
    [
        ([], ["all"], "all"),
        ([], ["*"], r"\*"),
        ([], ["sample", "mcp-sample"], "mcp-sample"),
        (["sample"], ["mcp-sample"], "mcp-sample"),
        (["mcp-sample"], ["sample"], "mcp-sample"),
    ],
)
async def test_task_toolset_aliases_must_select_their_own_server(  # noqa: F811
    agent, monkeypatch, granted, declared, refused
):
    monkeypatch.setattr(hermes_app, "builtin_toolsets", lambda: {"terminal", "skills"})
    accesses = [grant(name, required=True) for name in granted]
    monkeypatch.setattr(agent.__class__, "effective_tool_accesses", lambda self, request: accesses)
    servers = [
        HarborMCPServer(name=name, transport="stdio", command="sidecar").model_dump(mode="json") for name in declared
    ]
    with pytest.raises(AgentSeedRejectedError, match=f"collide with Hermes toolsets: {refused}$"):
        await agent._check_task_tools(SimpleNamespace(), {"mcp_servers": servers})


@pytest.mark.parametrize(
    "granted, declared, refused",
    [
        ([], ["foo-bar", "foo_bar"], "foo-bar and foo_bar"),
        (["foo-bar"], ["foo_bar"], "foo-bar and foo_bar"),
        (["a.b"], ["a b", "docs"], "a b and a.b"),
        (["store"], ["store--sales"], "store and store--sales"),
    ],
    ids=["task-task", "grant-task", "grant-task-other-characters", "delimiter-in-name"],
)
async def test_servers_hermes_names_with_one_prefix_refuse_the_seed(agent, monkeypatch, granted, declared, refused):  # noqa: F811
    """Hermes writes `foo-bar` and `foo_bar` as `mcp__foo_bar__`, so a call could be saved under the wrong server."""
    monkeypatch.setattr(hermes_app, "builtin_toolsets", lambda: {"terminal", "skills"})
    accesses = [grant(name, required=True) for name in granted]
    monkeypatch.setattr(agent.__class__, "effective_tool_accesses", lambda self, request: accesses)

    with pytest.raises(AgentSeedRejectedError, match=f"same name prefix: {refused}$"):
        await agent._check_task_tools(SimpleNamespace(), {"mcp_servers": [url_server(name) for name in declared]})


async def test_one_name_for_a_grant_and_a_task_server_is_one_server(agent, monkeypatch):  # noqa: F811
    """A grant and a task server of the same name stay accepted, the grant keeps its connection, and a call to a
    hyphenated server is saved under that server's own name."""
    monkeypatch.setattr(hermes_app, "builtin_toolsets", lambda: {"terminal", "skills"})
    accesses = [grant("foo-bar", required=False)]
    monkeypatch.setattr(agent.__class__, "effective_tool_accesses", lambda self, request: accesses)
    context = {"mcp_servers": [url_server("foo-bar"), url_server("docs-v2"), url_server("mcp-sample")]}

    await agent._check_task_tools(SimpleNamespace(), context)

    config = yaml.safe_load(agent._build_config(accesses, context))
    assert config["mcp_servers"]["foo-bar"]["url"] == "http://resources:8000/foo-bar/mcp"
    payload = agent._worker_payload(
        NeMoGymResponseCreateParamsNonStreaming(input="task"),
        agent_session_id="session",
        rollout_id="episode-a1",
        mcp_accesses=accesses,
        task_context=context,
    )
    assert payload["mcp_servers"] == ["foo-bar", "docs-v2", "mcp-sample"]
    assert hermes_app._gym_mcp_tool_name("mcp__foo_bar__read", payload["mcp_servers"]) == "mcp__foo-bar__read"
    assert hermes_app._gym_mcp_tool_name("mcp__docs_v2__read", payload["mcp_servers"]) == "mcp__docs-v2__read"


@pytest.mark.parametrize(
    "disabled, context, withheld",
    [
        (["skills"], {"skills_dir": "/app/skills"}, "skills"),
        (["skills_tools"], {"skills_dir": "/app/skills"}, "skills_tools"),
        (["skills_tools"], {"mcp_servers": [url_server("skills_tools")]}, "skills_tools"),
        (["docs", "web"], {"mcp_servers": [url_server("docs")]}, "docs"),
        (["mcp-docs", "web"], {"mcp_servers": [url_server("docs")]}, "mcp-docs"),
        (["skills", "docs"], {"mcp_servers": [url_server("docs")], "skills_dir": "/app/skills"}, "docs, skills"),
        (["*"], {"skills_dir": "/app/skills"}, r"\*"),
        (["all"], {"mcp_servers": [url_server("docs")]}, "all"),
    ],
    ids=["skills", "skills-older-name", "server-named-skills_tools", "server", "canonical", "both", "wildcard", "all"],
)
async def test_a_task_whose_tools_the_configuration_disables_refuses_the_seed(  # noqa: F811
    agent, monkeypatch, disabled, context, withheld
):
    """Hermes subtracts disabled_toolsets after the toolsets the worker enables, so the task would run, and be
    graded, without the tools it declares."""
    monkeypatch.setattr(hermes_app, "builtin_toolsets", lambda: {"terminal", "skills", "web"})
    monkeypatch.setattr(agent.__class__, "effective_tool_accesses", lambda self, request: [])
    agent.config.disabled_toolsets = disabled

    with pytest.raises(AgentSeedRejectedError, match=f"withholds toolsets the task declares: {withheld}$"):
        await agent._check_task_tools(SimpleNamespace(), context)

    # The same configuration serves a task that declares none of them.
    await agent._check_task_tools(SimpleNamespace(), {})
    # Another server's toolset, under either of its names, and another built-in toolset hide nothing of this task.
    agent.config.disabled_toolsets = ["web", "search", "mcp-search"]
    await agent._check_task_tools(SimpleNamespace(), context)


def test_the_entries_that_hide_task_tools_are_the_ones_hermes_resolves_that_way():
    """The pinned Hermes itself says which ``disabled_toolsets`` entries take the skill tools or an MCP server's
    tools away: each toolset it knows, its older toolset names, both wildcards and both names of the server."""
    probe = """
import json
import model_tools
from tools.registry import registry
from toolsets import TOOLSETS

# As Hermes registers a connected MCP server: its tools under mcp-<server>, with the bare name as an alias.
schema = {"name": "mcp__sample__value", "description": "", "parameters": {"type": "object", "properties": {}}}
registry.register(name="mcp__sample__value", toolset="mcp-sample", schema=schema, handler=lambda *a, **k: "")
registry.register_toolset_alias("sample", "mcp-sample")
every = model_tools._select_tool_names(None, None, True)
removed = {}
for entry in sorted({*TOOLSETS, *model_tools._LEGACY_TOOLSET_MAP, "all", "*", "sample", "mcp-sample"}):
    removed[entry] = sorted(every - model_tools._select_tool_names(None, [entry], True))

# A server alias takes precedence over Hermes' older name for skills.
name = "mcp__skills_tools__value"
registry.register(name=name, toolset="mcp-skills_tools", schema={**schema, "name": name}, handler=lambda *a, **k: "")
registry.register_toolset_alias("skills_tools", "mcp-skills_tools")
assert name in model_tools._select_tool_names(["skills_tools"], None, True)
assert name not in model_tools._select_tool_names(["skills_tools"], ["skills_tools"], True)
print(json.dumps({"every": sorted(every), "removed": removed}))
"""
    with tempfile.TemporaryDirectory() as hermes_home:
        answer = subprocess.check_output(
            [str(host_python()), "-I", "-c", probe], text=True, env={**os.environ, "HERMES_HOME": hermes_home}
        )
    tools = json.loads(answer.strip().splitlines()[-1])
    skill_tools = {"skills_list", "skill_view", "skill_manage"}
    assert skill_tools | {"mcp__sample__value"} <= set(tools["every"])
    assert len(tools["removed"]) > 50

    for entry, removed in tools["removed"].items():
        hides_skills = bool(skill_tools & set(removed))
        hides_server = "mcp__sample__value" in removed
        assert bool(hermes_app._withheld_task_toolsets([entry], server_names=[], has_skills=True)) == hides_skills, (
            entry
        )
        assert (
            bool(hermes_app._withheld_task_toolsets([entry], server_names=["sample"], has_skills=False))
            == hides_server
        ), entry
    hiding = {
        entry for entry, removed in tools["removed"].items() if (skill_tools | {"mcp__sample__value"}) & set(removed)
    }
    assert hiding == {"all", "*", "skills", "skills_tools", "sample", "mcp-sample"}
