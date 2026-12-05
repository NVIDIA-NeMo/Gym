# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A task's own MCP servers and skills directory in a sandboxed NOOA session."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from nooa import Agent
from nooa.agentdoc import doc
from nooa_bench.bench_agent import BenchAgent

from nemo_gym.core import (
    FailureHeader,
    NeMoGymFunctionCallOutput,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
)
from nemo_gym.sandbox import SandboxExecResult
from responses_api_agents.nooa_agent import sandbox_entrypoint as entrypoint
from responses_api_agents.nooa_agent.app import NOOAAgent
from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error
from responses_api_agents.nooa_agent.runner import NOOARunRequest
from responses_api_agents.nooa_agent.sandbox_entrypoint import RunnerError, SandboxInput
from responses_api_agents.nooa_agent.task_context import TASK_CONTEXT_FILE, task_mcp_servers
from responses_api_agents.nooa_agent.task_tools import (
    HeldMCPClient,
    TaskMCPServer,
    TaskToolSetupError,
    agent_class_with_task_tools,
    open_task_tools,
)
from responses_api_agents.nooa_agent.tests.test_app import request, seed
from responses_api_agents.nooa_agent.tests.test_app import result as run_result
from responses_api_agents.nooa_agent.tests.test_config import ExampleAgent, agent_config, invocation_config
from responses_api_agents.nooa_agent.tests.test_gym_llm import FakeHTTPResponse, model_response
from responses_api_agents.nooa_agent.tests.test_runner import ResourceUsingAgent, policy_runner
from responses_api_agents.nooa_agent.tests.test_sandbox_entrypoint import payload
from responses_api_agents.nooa_agent.tests.test_sandbox_runner import artifact, cleanup_receipt
from responses_api_agents.nooa_agent.tests.test_sandbox_sessions import access, close, setup  # noqa: F401


# An MCP server that counts the calls one process has answered: a new session starts a new process at zero.
COUNTER_SERVER = """
from mcp.server import MCPServer

server = MCPServer("counter")
calls = 0


@server.tool()
def count() -> str:
    \"\"\"Count the calls this server process has answered.\"\"\"
    global calls
    calls += 1
    return str(calls)


server.run()
"""


def declare(sandbox, context, *, return_code=0, error_type=None) -> None:
    """Make the sandbox answer the read of the task context file with ``context`` (text as written, or JSON)."""
    stdout = context if isinstance(context, str) else json.dumps(context)

    async def with_task_context(command, **kwargs):
        if TASK_CONTEXT_FILE in command:
            return SandboxExecResult(stdout=stdout, stderr="", return_code=return_code, error_type=error_type)
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    sandbox.exec = AsyncMock(side_effect=with_task_context)


async def test_task_mcp_servers_and_skills_reach_the_worker(setup):  # noqa: F811
    instance, sandbox, _, _ = setup
    declare(
        sandbox,
        {
            "mcp_servers": [
                {"name": "playwright", "transport": "sse", "url": "http://playwright-mcp:3080/sse", "args": []},
                {"name": "file-tools", "transport": "stdio", "command": "npx", "args": ["-y", 1]},
                {"name": "search", "url": "http://search:1/mcp"},
            ],
            "skills_dir": "/app/site/.agents/skills",
        },
    )
    seeded = await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    assert seeded.supports_task_tool_context is True
    state = instance._require_agent_session("session")
    servers = [
        TaskMCPServer(
            name="playwright", attribute="playwright", transport="sse", url="http://playwright-mcp:3080/sse"
        ),
        TaskMCPServer(name="file-tools", attribute="file_tools", transport="stdio", command="npx", args=["-y", "1"]),
        TaskMCPServer(name="search", attribute="search", transport="streamable-http", url="http://search:1/mcp"),
    ]
    assert state.task_mcp_servers == servers
    assert state.task_skills_dir == "/app/site/.agents/skills"

    state.runner.run = AsyncMock(return_value=run_result())
    await instance.responses(
        request(session_id="session", rollout_id="rollout-a2"), NeMoGymResponseCreateParamsNonStreaming(input="task")
    )
    sent: NOOARunRequest = state.runner.run.await_args.args[0]
    assert sent.task_mcp_servers == servers
    assert sent.task_skills_dir == "/app/site/.agents/skills"
    # The declarations cross into the sandbox in the worker's input file.
    await state.runner._stage_activation(sent)
    staged = SandboxInput.model_validate_json(sandbox.files[f"{state.runner.directory}/input.json"])
    assert staged.request.task_mcp_servers == servers
    assert staged.request.task_skills_dir == "/app/site/.agents/skills"
    await close(instance)


async def test_a_task_without_declarations_sends_none(setup):  # noqa: F811
    instance, _, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    state = instance._require_agent_session("session")
    assert state.task_mcp_servers == []
    assert state.task_skills_dir is None
    await close(instance)


@pytest.mark.parametrize(
    "context, reason",
    [
        ("{not json", "is not JSON"),
        (["playwright"], "is not a JSON object"),
        ({"mcp_servers": {"name": "playwright"}}, "mcp_servers is not a list"),
        ({"mcp_servers": [{"transport": "sse", "url": "http://sidecar:1/sse"}]}, "without a name"),
        ({"mcp_servers": [{"name": "playwright", "transport": "sse"}]}, "needs a url"),
        ({"mcp_servers": [{"name": "files", "transport": "stdio"}]}, "needs a command"),
        (
            {
                "mcp_servers": [
                    {"name": "a-b", "url": "http://sidecar:1/sse"},
                    {"name": "a_b", "url": "http://b:1/sse"},
                ]
            },
            "more than once",
        ),
        ({"mcp_servers": [{"name": "9lives", "url": "http://sidecar:1/sse"}]}, "cannot name an agent attribute"),
        ({"mcp_servers": [{"name": "context", "url": "http://sidecar:1/sse"}]}, "collides with ExampleAgent.context"),
        ({"skills_dir": "skills"}, "skills_dir must be an absolute"),
    ],
)
async def test_a_declaration_nooa_cannot_be_given_refuses_the_seed(setup, context, reason):  # noqa: F811
    instance, sandbox, _, _ = setup
    declare(sandbox, context)
    with pytest.raises(HTTPException) as refused:
        await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    assert refused.value.status_code == 422
    assert reason in refused.value.detail
    await close(instance)
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("failure", [{"return_code": 1}, {"error_type": "sandbox"}])
async def test_an_unreadable_task_context_fails_the_seed_without_running(setup, failure):  # noqa: F811
    """Running the task without the tools it declares would score a silent zero, so the seed fails instead."""
    instance, sandbox, _, _ = setup
    declare(sandbox, "", **failure)
    with pytest.raises(RuntimeError, match=f"could not read {TASK_CONTEXT_FILE}"):
        await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    with pytest.raises(HTTPException, match="closing"):
        instance._require_agent_session("session")
    await close(instance)


def test_embedded_nooa_does_not_declare_task_tool_context(setup):  # noqa: F811
    instance, _, _, _ = setup
    assert instance.supports_task_tool_context()
    embedded = NOOAAgent(config=agent_config(nooa=invocation_config()), server_client=instance.server_client)
    assert not embedded.supports_task_tool_context()


def test_a_server_name_becomes_an_agent_attribute():
    servers = task_mcp_servers({"mcp_servers": [{"name": "my-tools", "url": "http://sidecar:1/mcp"}]}, ExampleAgent)
    assert [(server.name, server.attribute) for server in servers] == [("my-tools", "my_tools")]
    assert task_mcp_servers({}, ExampleAgent) == []


def counter(tmp_path) -> TaskMCPServer:
    script = tmp_path / "counter_server.py"
    script.write_text(COUNTER_SERVER)
    return TaskMCPServer(
        name="call-counter", attribute="call_counter", transport="stdio", command=sys.executable, args=[str(script)]
    )


async def test_the_model_calls_a_task_server_through_one_held_session(tmp_path):
    runner, _ = policy_runner(ResourceUsingAgent)
    model_requests = []
    arguments = json.dumps({"code": "print(await self.call_counter.count(), await self.call_counter.count())"})

    async def post(*, json: Any, **_: Any) -> FakeHTTPResponse:
        model_requests.append(json)
        first = len(model_requests) == 1
        output = NeMoGymResponseFunctionToolCall(
            id=f"fc-{len(model_requests)}",
            call_id=f"call-{len(model_requests)}",
            name="execute_python" if first else "return_result",
            arguments=arguments if first else '{"result":"done"}',
        )
        return FakeHTTPResponse(model_response(output, response_id=f"response-{len(model_requests)}"))

    runner._server_client.post = AsyncMock(side_effect=post)
    result = await runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="question"),
            model_url_path="/v1/responses",
            task_mcp_servers=[counter(tmp_path)],
            task_skills_dir="/app/site/.agents/skills",
        )
    )
    assert result.return_value == "done"
    prompt = model_requests[0].model_dump_json()
    # The server is on the agent as a typed tool object, and the skills directory is named.
    assert "call_counter: CallCounterTool" in prompt
    assert "Task skills are in /app/site/.agents/skills. Read the relevant SKILL.md files." in prompt
    executed = next(tool for tool in result.trajectory.tool_calls if tool.tool_call_id == "call-1")
    # Two calls answered by one server process: the session was held, not opened for each call.
    assert "1 2" in executed.output
    # Each call the cell made to the task's server is in the saved rollout, in order, under the cell's invocation.
    counted = [tool for tool in result.trajectory.tool_calls if tool.tool_name == "call_counter.count"]
    assert [(tool.status, tool.output, tool.invocation_id) for tool in counted] == [
        ("completed", "1", executed.invocation_id),
        ("completed", "2", executed.invocation_id),
    ]
    first, second = (tool.tool_call_id for tool in counted)
    assert first != second
    output = result.episode.response.output
    calls = [item for item in output if isinstance(item, NeMoGymResponseFunctionToolCall)]
    assert [(item.call_id, item.name) for item in calls if item.call_id in (first, second)] == [
        (first, "call_counter.count"),
        (second, "call_counter.count"),
    ]
    results = {item.call_id: item for item in output if isinstance(item, NeMoGymFunctionCallOutput)}
    assert [(results[call].output, results[call].status) for call in (first, second)] == [
        ("1", "completed"),
        ("2", "completed"),
    ]


async def test_the_benchmark_agent_documents_the_tools_of_a_task_server(tmp_path):
    tools, _ = await open_task_tools([counter(tmp_path)])
    # The expression BenchAgent renders itself with in its prompt.
    rendered = doc(agent_class_with_task_tools(BenchAgent, tools), concise=True)
    assert "call_counter: CallCounterTool" in rendered
    assert "async def count(self) -> Any:" in rendered
    assert "Count the calls this server process has answered." in rendered
    assert agent_class_with_task_tools(BenchAgent, {}) is BenchAgent


async def test_a_task_server_that_does_not_connect_fails_the_run_as_an_outage():
    runner, calls = policy_runner(ResourceUsingAgent)
    absent = TaskMCPServer(
        name="absent",
        attribute="absent",
        transport="stdio",
        command=sys.executable,
        args=["-c", "raise SystemExit(1)"],
    )
    with pytest.raises(ConnectionError, match="The task's MCP server 'absent' did not connect") as failed:
        await runner.run(
            NOOARunRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="question"),
                model_url_path="/v1/responses",
                task_mcp_servers=[absent],
            )
        )
    assert is_transient_infrastructure_error(failed.value)
    assert not calls


async def test_a_command_the_sandbox_lacks_refuses_the_run_instead_of_failing_it_as_an_outage():
    runner, calls = policy_runner(ResourceUsingAgent)
    missing = TaskMCPServer(
        name="absent", attribute="absent", transport="stdio", command="nemo-gym-test-absent-command", args=[]
    )
    request_ = NOOARunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="question"),
        model_url_path="/v1/responses",
        task_mcp_servers=[missing],
    )
    with pytest.raises(TaskToolSetupError, match="'absent' cannot start in this sandbox") as refused:
        await runner.run(request_)
    # The cause is the missing program, and no later attempt can find it: not a dependency outage.
    assert isinstance(refused.value.__cause__.__cause__, FileNotFoundError)
    assert not is_transient_infrastructure_error(refused.value)
    assert not calls
    # The worker publishes the refusal as its own kind of error, with no response.
    published = await entrypoint.execute(
        payload().model_copy(update={"request": request_, "invocation": runner._invocation})
    )
    assert published.response is None
    assert published.error.kind == "setup"
    assert "nemo-gym-test-absent-command" in published.error.message


@pytest.mark.parametrize("kind, status", [("setup", 422), ("transient", 503)])
async def test_a_refused_task_server_is_not_retried_and_an_unreachable_one_is(setup, kind, status):  # noqa: F811
    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    detail = "The task's MCP server 'absent' cannot start in this sandbox: FileNotFoundError: absent"
    published = artifact(RunnerError(kind=kind, message=detail)).model_copy(update={"response": None})
    sandbox.files[runner.directory + "/result.json"] = published.model_dump_json()
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt())
    with pytest.raises(HTTPException) as failed:
        await instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    # An environment server repeats an episode after a 5xx and fails it once after a 422.
    assert failed.value.status_code == status
    report = FailureHeader.decode(failed.value.headers)
    if kind == "setup":
        assert failed.value.detail == detail
        event = report.events[report.failure_id]
        assert (event.boundary, event.stage, event.operation, event.failure_kind, event.failure_reason) == (
            "harness",
            "agent",
            "harness.setup",
            "agent_run_error",
            detail,
        )
    else:
        assert report is None
    await close(instance)


class GatedClient:
    """A transport that connects only when its gate opens, and counts its connections."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.connections = 0
        self.session = object()

    @asynccontextmanager
    async def connect_to_server(self):
        self.connections += 1
        await self.gate.wait()
        yield self.session


async def test_a_caller_that_gives_up_while_the_session_opens_does_not_cancel_it_for_the_others():
    client = GatedClient()
    held = HeldMCPClient(client, "slow")

    async def use() -> object:
        async with held.connect_to_server() as session:
            return session

    impatient = asyncio.create_task(asyncio.wait_for(use(), timeout=0.01))
    patient = asyncio.create_task(use())
    with pytest.raises(TimeoutError):
        await impatient
    assert not patient.done()
    client.gate.set()
    # The other caller gets the session, and a later call uses the same one.
    assert await asyncio.wait_for(patient, timeout=1) is client.session
    assert await use() is client.session
    assert client.connections == 1
    await held.close()
    assert held._holder.done() and held._holder.exception() is None
    await held.close()


class LabelledAgent(Agent):
    """An agent whose constructor assigns a field the class does not declare."""

    def __init__(self, *, llm: Any) -> None:
        super().__init__(llm=llm)
        self.call_counter = "the agent's own value"

    async def analyze(self, text: str) -> str:
        """Answer the question."""
        ...


@pytest.mark.parametrize("attribute, collides", [("call_counter", True), ("other_counter", False)])
async def test_a_field_the_constructor_assigns_cannot_hide_a_task_server(tmp_path, attribute, collides):
    runner, calls = policy_runner(ResourceUsingAgent)
    runner._agent_class = LabelledAgent
    # The seed checks the class, which declares neither name.
    server = counter(tmp_path).model_copy(update={"attribute": attribute})
    assert task_mcp_servers({"mcp_servers": [{"name": attribute, "url": "http://sidecar:1/mcp"}]}, LabelledAgent)
    run = runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="question"),
            model_url_path="/v1/responses",
            task_mcp_servers=[server],
        )
    )
    if collides:
        # No later attempt meets another agent: a setup refusal, like a command the sandbox lacks.
        with pytest.raises(TaskToolSetupError, match="'call_counter' conflicts with the task's MCP server") as refused:
            await run
        assert not is_transient_infrastructure_error(refused.value)
        assert not calls
    else:
        assert (await run).return_value == "done"
        assert calls


@pytest.mark.parametrize("timed_out", [False, True])
async def test_a_field_that_hides_a_task_server_refuses_the_request_under_either_receipt(
    setup,  # noqa: F811
    tmp_path,
    monkeypatch,
    timed_out,
):
    """What the worker publishes for the collision reaches the caller as one refusal, deadline or not."""
    from responses_api_agents.nooa_agent.config import NOOAInvocationConfig
    from responses_api_agents.nooa_agent.tests import test_runner

    model_request = AsyncMock(side_effect=AssertionError("the model must not be called"))
    monkeypatch.setattr(entrypoint, "request", model_request)
    # The worker itself, with the agent whose constructor assigns `call_counter` and the stdio counter server.
    published = await entrypoint.execute(
        payload().model_copy(
            update={
                "request": NOOARunRequest(
                    responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="question"),
                    model_url_path="/v1/responses",
                    task_mcp_servers=[counter(tmp_path)],
                ),
                "invocation": NOOAInvocationConfig(
                    agent_class=f"{__name__}:LabelledAgent",
                    invocation_adapter=f"{test_runner.__name__}:invoke_policy",
                ),
            }
        )
    )
    model_request.assert_not_awaited()
    assert published.response is None
    assert published.error.kind == "setup"
    assert "'call_counter' conflicts with the task's MCP server" in published.error.message

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    sandbox.files[runner.directory + "/result.json"] = published.model_dump_json()
    # Closing can run into the deadline after the worker published the refusal.
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(timed_out=timed_out))
    with pytest.raises(HTTPException) as refused:
        await instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    # Not a 5xx the environment would repeat, and not a failed response its outcome policy could verify.
    assert refused.value.status_code == 422
    assert refused.value.detail == published.error.message
    report = FailureHeader.decode(refused.value.headers)
    event = report.events[report.failure_id]
    assert (event.boundary, event.stage, event.operation, event.failure_kind) == (
        "harness",
        "agent",
        "harness.setup",
        "agent_run_error",
    )
    assert "agent instance field 'call_counter'" in event.failure_reason
    assert instance._require_agent_session("session").worker_failure_event is None
    await close(instance)
