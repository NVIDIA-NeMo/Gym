# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Running a chosen NOOA commit, and an agent from a second repository, in the sandbox."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from nooa_bench.gym import GymEpisode
from packaging.requirements import Requirement
from pydantic import ValidationError

from nemo_gym.config import ModelServerRef
from nemo_gym.sandbox.python_runtime import _source_built
from responses_api_agents.nooa_agent import app as app_module
from responses_api_agents.nooa_agent.app import (
    AgentSource,
    NOOAAgent,
    NOOAAgentConfig,
    NOOASource,
    checkout,
    nooa_runtime,
    read_episode,
    read_task_context,
    source_requirements,
    stage_import_paths,
    task_tool_context,
    worker_argv,
)


NOOA_COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40
AGENT_REPOSITORY = "https://example.invalid/team/agents"


def _config(**options) -> NOOAAgentConfig:
    declared = {
        "context_window": 262144,
        "max_output_tokens": 8192,
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning_effort": "none",
        "media_inputs": (),
        "host": "127.0.0.1",
        "port": 1,
        "entrypoint": "app.py",
        "name": "nooa_agent",
        "model_server": ModelServerRef(type="responses_api_models", name="policy_model"),
    }
    return NOOAAgentConfig(**{**declared, **options})


def test_a_nooa_commit_installs_every_nooa_package_from_that_commit():
    requirements = source_requirements(NOOASource(commit=NOOA_COMMIT), ())
    base = f"git+https://github.com/NVIDIA-NeMo/labs-OO-Agents@{NOOA_COMMIT}"
    assert requirements == (
        f"nooa @ {base}",
        f"nooa-cli @ {base}#subdirectory=packages/nooa-cli",
        f"nooa-bench @ {base}#subdirectory=packages/nooa-bench",
        f"nooa-atom @ {base}#subdirectory=packages/nooa-atom",
    )


def test_an_agent_repository_is_installed_next_to_nooa_at_its_own_commit():
    agents = (
        AgentSource(
            repository=AGENT_REPOSITORY, commit=OTHER_COMMIT, packages={"my-agents": "", "extra-tools": "tools/extra"}
        ),
    )
    requirements = source_requirements(NOOASource(commit=NOOA_COMMIT), agents)
    assert requirements[-2:] == (
        f"my-agents @ git+{AGENT_REPOSITORY}@{OTHER_COMMIT}",
        f"extra-tools @ git+{AGENT_REPOSITORY}@{OTHER_COMMIT}#subdirectory=tools/extra",
    )
    # The runtime builder reads every requirement as a named one; a bare Git reference is not one.
    assert [Requirement(requirement).name for requirement in requirements[-2:]] == ["my-agents", "extra-tools"]
    assert _source_built(requirements[-2:]) == ["my-agents", "extra-tools"]
    # Without a NOOA commit the NOOA packages are this server's own, and the agent's still follow.
    assert source_requirements(None, agents)[-2:] == requirements[-2:]
    assert not any(NOOA_COMMIT in requirement for requirement in source_requirements(None, agents))


def test_a_chosen_commit_gets_a_runtime_of_its_own_that_does_not_take_this_servers_versions():
    default = nooa_runtime(_config())
    assert default is nooa_runtime() and default.constraints is None

    chosen = nooa_runtime(_config(nooa_source={"commit": NOOA_COMMIT}))
    assert chosen.constraints == ()  # resolved at build time, not held to this server's environment
    assert chosen.directory != default.directory
    assert chosen is nooa_runtime(_config(nooa_source={"commit": NOOA_COMMIT}))
    assert chosen.directory != nooa_runtime(_config(nooa_source={"commit": OTHER_COMMIT})).directory

    locked = nooa_runtime(_config(nooa_source={"commit": NOOA_COMMIT}, runtime_constraints=("mcp==2.3.0",)))
    assert locked.constraints == ("mcp==2.3.0",) and locked.directory != chosen.directory

    # Loose files change nothing that is installed: the runtime is the default one.
    files = _config(agent_sources=[{"repository": AGENT_REPOSITORY, "commit": OTHER_COMMIT, "import_paths": [""]}])
    assert nooa_runtime(files) is default


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"media_inputs": ("audio",)}, "media_inputs"),
        ({"nooa_source": {"commit": "main"}}, "commit"),
        ({"nooa_source": {"commit": NOOA_COMMIT[:12]}}, "commit"),
        ({"nooa_source": {"commit": NOOA_COMMIT}, "execution_mode": "embedded"}, "embedded mode runs"),
        ({"nooa_source": {"commit": NOOA_COMMIT}, "runtime_python": "/opt/python"}, "one or the other"),
        ({"agent_sources": [{"repository": AGENT_REPOSITORY, "commit": OTHER_COMMIT}]}, "names `packages`"),
        (
            {"agent_sources": [{"repository": AGENT_REPOSITORY, "commit": OTHER_COMMIT, "import_paths": ["../x"]}]},
            "inside the repository",
        ),
        (
            {"agent_sources": [{"repository": AGENT_REPOSITORY, "commit": OTHER_COMMIT, "packages": {"x": "/etc"}}]},
            "inside the repository",
        ),
        (
            {
                "agent_sources": [
                    {"repository": AGENT_REPOSITORY, "commit": OTHER_COMMIT, "packages": {"not a name": ""}}
                ]
            },
            "distribution name",
        ),
    ],
)
def test_a_source_that_cannot_run_as_asked_is_refused_when_the_config_loads(options, message):
    with pytest.raises(ValidationError, match=message):
        _config(**options)


def _git(directory: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


LOOSE_AGENT = """
from nooa_bench.gym import ShellAgent


class LooseAgent(ShellAgent):
    async def answer(self, task: str) -> str:
        return f"loose agent got: {task}"
"""


@pytest.fixture
def agent_repository(tmp_path, monkeypatch):
    """A Git repository with an agent in a loose file, at two commits."""
    monkeypatch.setenv("NEMO_GYM_NOOA_SOURCE_CACHE", str(tmp_path / "cache"))
    repository = tmp_path / "agents"
    (repository / "src").mkdir(parents=True)
    _git(repository, "init", "--quiet")
    (repository / "src" / "loose_agent.py").write_text("OLD = True\n")
    _git(repository, "add", "-A")
    _git(repository, "commit", "--quiet", "-m", "first")
    first = _git(repository, "rev-parse", "HEAD")
    (repository / "src" / "loose_agent.py").write_text(LOOSE_AGENT)
    _git(repository, "add", "-A")
    _git(repository, "commit", "--quiet", "-m", "second")
    return repository, first, _git(repository, "rev-parse", "HEAD")


async def test_a_repository_is_fetched_at_the_named_commit_once(agent_repository, monkeypatch):
    repository, first, second = agent_repository
    old = await checkout(AgentSource(repository=str(repository), commit=first, import_paths=("src",)))
    new = await checkout(AgentSource(repository=str(repository), commit=second, import_paths=("src",)))
    # An earlier commit is not a branch tip: it is still the one that is checked out.
    assert (old / "src" / "loose_agent.py").read_text() == "OLD = True\n"
    assert (new / "src" / "loose_agent.py").read_text() == LOOSE_AGENT
    assert old != new

    def refetch(*args):
        raise AssertionError("the checkout was fetched a second time")

    monkeypatch.setattr(app_module, "_fetch_checkout", refetch)
    assert await checkout(AgentSource(repository=str(repository), commit=second, import_paths=("src",))) == new


class _LocalSandbox:
    """A sandbox that is this host: `upload` copies a file, `exec` runs the command."""

    async def upload(self, local_path, remote_path) -> None:
        shutil.copyfile(local_path, remote_path)

    async def exec(self, command, *, cwd, timeout_s):
        done = subprocess.run(["bash", "-c", command], cwd=cwd, capture_output=True, text=True, timeout=timeout_s)
        return SimpleNamespace(return_code=done.returncode, error_type=None, stdout=done.stdout, stderr=done.stderr)


async def test_import_paths_are_copied_into_the_sandbox_without_the_repositorys_history(agent_repository, tmp_path):
    repository, _, second = agent_repository
    sources = (
        AgentSource(repository=str(repository), commit=second, packages={"loose-agent": ""}),  # installed, not copied
        AgentSource(repository=str(repository), commit=second, import_paths=("src", "")),
    )
    directory = tmp_path / "session" / "sources"
    staged = await stage_import_paths(_LocalSandbox(), sources, str(directory))
    assert staged == [f"{directory}/1-0", f"{directory}/1-1"]
    assert sorted(path.name for path in Path(staged[0]).iterdir()) == ["loose_agent.py"]
    # The repository root is copied without its .git folder, and the archive is not left behind.
    assert sorted(path.name for path in Path(staged[1]).iterdir()) == ["src"]
    assert sorted(path.name for path in directory.iterdir()) == ["1-0", "1-1"]

    missing = (AgentSource(repository=str(repository), commit=second, import_paths=("nowhere",)),)
    with pytest.raises(HTTPException) as refused:
        await stage_import_paths(_LocalSandbox(), missing, str(directory))
    assert refused.value.status_code == 422 and "nowhere" in refused.value.detail


async def test_an_import_folder_that_links_outside_the_repository_is_refused(tmp_path):
    """A repository cannot make this server copy its own files into the task sandbox."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not for the sandbox")
    repository = tmp_path / "linking"
    repository.mkdir()
    _git(repository, "init", "-q")
    (repository / "src").symlink_to(outside, target_is_directory=True)
    _git(repository, "add", "src")
    _git(repository, "commit", "-q", "-m", "a folder that is a link")
    source = AgentSource(
        repository=str(repository), commit=_git(repository, "rev-parse", "HEAD"), import_paths=("src",)
    )
    directory = tmp_path / "session" / "sources"

    with pytest.raises(HTTPException) as refused:
        await stage_import_paths(_LocalSandbox(), (source,), str(directory))

    assert refused.value.status_code == 422 and "outside the repository" in refused.value.detail
    assert not directory.exists() or not list(directory.rglob("secret.txt"))


def test_the_worker_is_started_as_before_when_no_folder_is_added():
    assert worker_argv("/py", [], "/in.json", "/out.json") == [
        "/py",
        "-I",
        "-m",
        "nooa_bench.gym_worker",
        "/in.json",
        "/out.json",
    ]


async def test_the_worker_imports_the_agent_from_an_added_folder(tmp_path):
    """The real worker, started the way the sandbox starts it: isolated, with the folder added."""
    folder = tmp_path / "loose"
    folder.mkdir()
    (folder / "loose_agent.py").write_text(LOOSE_AGENT)
    inputs, result = tmp_path / "input.json", tmp_path / "result.json"
    inputs.write_text(
        json.dumps(
            {
                "payload_version": 1,
                "task": "hello",
                "agent": "loose_agent:LooseAgent",
                "turn_method": "answer",
                "model_url": "http://127.0.0.1:1/v1",
                "workdir": str(tmp_path),
            }
        )
    )
    # A stray module of the same name in the working directory must not be the one that is imported.
    (tmp_path / "loose_agent.py").write_text("raise RuntimeError('the task shadowed the agent')\n")
    # A module in the added folder never replaces one of Python's own or of NOOA's.
    (folder / "json.py").write_text("raise RuntimeError('the agent folder shadowed the standard library')\n")
    (folder / "nooa_bench.py").write_text("raise RuntimeError('the agent folder shadowed NOOA')\n")
    process = await asyncio.create_subprocess_exec(
        *worker_argv(sys.executable, [str(folder)], str(inputs), str(result)),
        cwd=tmp_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    output, _ = await asyncio.wait_for(process.communicate(), timeout=120)
    assert process.returncode == 0, output.decode(errors="replace")[-2000:]
    episode = GymEpisode.from_json(result.read_text())
    assert episode.stop_reason == "completed", episode.error
    assert episode.return_value == "loose agent got: hello"


def _episode_json(**extra) -> str:
    episode = GymEpisode(
        output_items=[],
        conversation=[],
        model_calls=[],
        tool_calls=[],
        return_value="done",
        stop_reason="completed",
    )
    return json.dumps({**json.loads(episode.to_json()), **extra})


def test_a_result_from_a_newer_nooa_is_read_without_the_fields_this_server_does_not_know():
    call = {
        "invocation_id": "root",
        "request": {},
        "response": {"id": "r"},
        "status_code": 200,
        "a_field_from_the_future": 1,
    }
    episode = read_episode(_episode_json(model_calls=[call], another_new_field={"x": 1}))
    assert episode.return_value == "done" and episode.model_calls[0].response == {"id": "r"}
    assert not hasattr(episode, "another_new_field")


def test_a_result_this_server_cannot_read_says_the_versions_do_not_fit():
    incomplete = json.loads(_episode_json())
    del incomplete["stop_reason"]
    with pytest.raises(ValueError, match="too old or too new"):
        read_episode(json.dumps(incomplete))
    with pytest.raises(ValueError, match="not a JSON object"):
        read_episode("[]")


def test_session_records_are_kept_with_the_artifacts_when_asked(tmp_path):
    kept = NOOAAgent.model_construct(
        config=_config(
            artifacts_dir=tmp_path,
            artifact_sessions=True,
            agent="nooa_atom.gym:AtomHarness",
            agent_kwargs={"turn_method": "handle_batch"},
        )
    )
    settings = kept._artifact_settings("/tmp/session/artifacts")
    # The agent's own kwargs stay, and the session records go where the artifacts are copied from.
    assert settings["agent_kwargs"] == {
        "turn_method": "handle_batch",
        "sessions_dir": "/tmp/session/artifacts/sessions",
    }
    assert settings["artifacts_dir"] == "/tmp/session/artifacts" and settings["trace_jsonl"] is True

    plain = NOOAAgent.model_construct(config=_config(artifacts_dir=tmp_path))
    assert "agent_kwargs" not in plain._artifact_settings("/tmp/session/artifacts")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"artifact_sessions": True, "artifacts_dir": None}, "set artifacts_dir"),
        ({"artifact_sessions": True, "artifacts_dir": "/tmp/a", "execution_mode": "embedded"}, "sandboxed mode"),
        (
            {"artifact_sessions": True, "artifacts_dir": "/tmp/a", "agent_kwargs": {"sessions_dir": "/x"}},
            "remove sessions_dir",
        ),
    ],
)
def test_session_records_without_a_place_to_go_are_refused(options, message):
    with pytest.raises(ValidationError, match=message):
        _config(**options)


# -- a Harbor task's own MCP servers and skills folder ---------------------------------------------------


class _ContextSandbox:
    """A sandbox whose task context file holds ``text`` (None: no such file)."""

    def __init__(self, text: str | None, *, return_code: int = 0, error_type: str | None = None):
        self.text, self.return_code, self.error_type = text, return_code, error_type
        self.commands: list[str] = []

    async def exec(self, command, *, cwd, timeout_s):
        self.commands.append(command)
        return SimpleNamespace(
            return_code=self.return_code, error_type=self.error_type, stdout=self.text or "", stderr=""
        )


async def test_a_tasks_tool_declarations_are_read_from_the_sandbox():
    declared = {
        "mcp_servers": [{"name": "docs", "transport": "sse", "url": "http://docs:8000/sse"}],
        "skills_dir": "/app/skills",
    }
    sandbox = _ContextSandbox(json.dumps(declared))
    assert await read_task_context(sandbox) == declared
    assert app_module.TASK_CONTEXT_FILE in sandbox.commands[0]
    # No file is no declarations; a read that fails is an error, never "nothing declared".
    assert await read_task_context(_ContextSandbox(None)) == {}
    with pytest.raises(RuntimeError, match="could not read"):
        await read_task_context(_ContextSandbox(None, return_code=1))
    with pytest.raises(RuntimeError, match="could not read"):
        await read_task_context(_ContextSandbox(None, error_type="timeout"))
    for broken in ("not json", "[1, 2]"):
        with pytest.raises(HTTPException) as refused:
            await read_task_context(_ContextSandbox(broken))
        assert refused.value.status_code == 422


def test_a_tasks_servers_join_the_grants_in_the_workers_format():
    granted = {
        "issue-tracker": {"url": "http://gym/mcp", "transport": "streamable-http", "headers": {}, "required": False}
    }
    context = {
        "mcp_servers": [
            {"name": "docs", "transport": "sse", "url": "http://docs:8000/sse"},
            {"name": "playwright", "transport": "stdio", "command": "npx", "args": ["@playwright/mcp", "--headless"]},
            {"name": "search", "transport": "streamable-http", "url": "https://search.internal/mcp"},
            # The environment server granted this one too: the grant stays, and it is required now.
            {"name": "issue-tracker", "transport": "streamable-http", "url": "http://elsewhere/mcp"},
        ],
        "skills_dir": "/app/skills",
    }
    servers = task_tool_context(granted, context)
    assert servers == {
        "issue-tracker": {"url": "http://gym/mcp", "transport": "streamable-http", "headers": {}, "required": True},
        "docs": {"url": "http://docs:8000/sse", "transport": "sse", "required": True},
        "playwright": {"command": "npx", "args": ["@playwright/mcp", "--headless"], "required": True},
        "search": {"url": "https://search.internal/mcp", "transport": "streamable-http", "required": True},
    }
    # The grants a caller passed in are not changed in place.
    assert granted["issue-tracker"]["required"] is False
    # Nothing declared changes nothing.
    assert task_tool_context(granted, {}) == granted


@pytest.mark.parametrize(
    ("context", "message"),
    [
        ({"mcp_servers": [{"transport": "sse", "url": "http://x/sse"}]}, "without a name"),
        ({"mcp_servers": ["docs"]}, "without a name"),
        ({"mcp_servers": [{"name": "my server", "url": "http://x/sse"}]}, "cannot be an attribute"),
        ({"mcp_servers": [{"name": "class", "url": "http://x/sse"}]}, "cannot be an attribute"),
        (
            {"mcp_servers": [{"name": "a-b", "url": "http://x/sse"}, {"name": "a_b", "url": "http://y/sse"}]},
            "would both be self.a_b",
        ),
        ({"mcp_servers": [{"name": "docs", "transport": "stdio"}]}, "names no command"),
        ({"mcp_servers": [{"name": "docs", "transport": "stdio", "command": "x", "args": "--y"}]}, "'args'"),
        ({"mcp_servers": [{"name": "docs", "transport": "sse"}]}, "names no http"),
        ({"mcp_servers": [{"name": "docs", "transport": "sse", "url": "file:///etc/passwd"}]}, "names no http"),
        ({"mcp_servers": [{"name": "docs", "transport": "carrier-pigeon", "url": "http://x"}]}, "unknown transport"),
    ],
)
def test_a_declaration_nooa_cannot_be_given_refuses_the_seed(context, message):
    with pytest.raises(HTTPException, match=message) as refused:
        task_tool_context({}, context)
    assert refused.value.status_code == 422  # terminal for an environment server: not retried


_TASK_SERVERS = {
    "streamable-http": {"name": "search", "transport": "streamable-http", "url": "https://search.internal/mcp"},
    "sse": {"name": "docs", "transport": "sse", "url": "http://docs:8000/sse"},
    "stdio": {"name": "playwright", "transport": "stdio", "command": "npx", "args": ["@playwright/mcp"]},
}


@pytest.mark.parametrize("transport", ["sse", "stdio"])
def test_a_transport_the_worker_is_not_declared_to_accept_refuses_the_seed(transport):
    """A run on a NOOA that takes streamable-http only says so, and such a task is refused before it starts."""
    with pytest.raises(HTTPException, match=f"uses the {transport} transport") as refused:
        task_tool_context({}, {"mcp_servers": [_TASK_SERVERS[transport]]}, transports=("streamable-http",))
    assert refused.value.status_code == 422
    # A run that declares the transport is not refused.
    servers = task_tool_context({}, {"mcp_servers": [_TASK_SERVERS[transport]]}, transports=(transport,))
    assert list(servers) == [_TASK_SERVERS[transport]["name"]]


@pytest.mark.parametrize("transport", ["streamable-http", "sse", "stdio"])
def test_the_default_transports_are_the_ones_the_installed_worker_accepts(transport):
    """What this agent hands the worker by default, the worker takes.

    The declaration goes through the installed Atom harness's own check, which refuses a transport it does
    not know before the first model request. A default that lists a transport the pinned NOOA lacks fails here.
    """
    atom = pytest.importorskip("nooa_atom.gym")
    default = NOOAAgentConfig.model_fields["task_mcp_transports"].default
    assert default == ("streamable-http", "sse", "stdio")
    servers = task_tool_context({}, {"mcp_servers": [_TASK_SERVERS[transport]]}, transports=default)
    assert list(atom._parse_mcp_grants(servers)) == [_TASK_SERVERS[transport]["name"]]


def test_task_information_goes_to_the_worker_whole_and_unread():
    """What the environment server left about the task, and the task row's metadata, reach NOOA's worker as
    they are. This agent reads the MCP servers only, to merge them with Gym's grants; a field it does not
    know, or a value it would not understand, is not its to judge, so a new task field needs no change here."""
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from responses_api_agents.nooa_agent.app import NOOASession
    from responses_api_agents.nooa_agent.tests.test_app import _seed_request

    context = {"skills_dir": "relative/skills", "mcp_servers": [], "a_field_of_tomorrow": {"depth": [1, 2]}}
    assert task_tool_context({}, context) == {}  # nothing in it refuses the seed
    agent = NOOAAgent.model_construct(config=_config())
    state = NOOASession(request=_seed_request(), workdir="/work", task_context=context)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Fix the bug.", metadata={"difficulty": "hard"})
    payload = agent._payload(state, "Fix the bug.", "http://h:1/v1", body)
    assert payload["task_context"] == context
    assert payload["task_metadata"] == {"difficulty": "hard"}
    assert payload["task"] == "Fix the bug."  # nothing about the task's skills is written into the text
    # A task that brings neither sends neither.
    bare = agent._payload(
        NOOASession(request=_seed_request(), workdir="/work"),
        "t",
        "http://h:1/v1",
        NeMoGymResponseCreateParamsNonStreaming(input="t"),
    )
    assert bare["task_context"] is None and bare["task_metadata"] is None


def test_only_the_sandboxed_mode_takes_a_tasks_own_tools():
    assert NOOAAgent.model_construct(config=_config()).supports_task_tool_context() is True
    embedded = NOOAAgent.model_construct(config=_config(execution_mode="embedded"))
    assert embedded.supports_task_tool_context() is False
