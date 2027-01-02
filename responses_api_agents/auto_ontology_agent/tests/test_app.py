# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Auto Ontology Agent Server's session contract, with a fake sandbox."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from fastapi import HTTPException, Response

from nemo_gym.agents import (
    AGENT_OWNED_SANDBOX_ID_HEADER,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    NothingCapturedError,
    OutcomeAction,
    agent_outcome_policy,
    check_agent_seed_rejected,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import EpisodeId, NeMoGymResponseCreateParamsNonStreaming, TaskId
from nemo_gym.sandbox import (
    DirectSandboxConnection,
    SandboxAccess,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    get_provider_class,
)
from responses_api_agents.auto_ontology_agent import app as agent_app
from responses_api_agents.auto_ontology_agent.app import (
    SANDBOX_RUNNER,
    AutoOntologyAgent,
    AutoOntologyAgentConfig,
    AutoOntologySessionState,
    answer_message,
)
from responses_api_agents.auto_ontology_agent.episode_runner import (
    MODEL_SERVER_API_KEY,
    episode_environment,
    model_failure,
)


MODEL_URL = "http://10.0.0.1:9000/ng-rollout/rollout/v1"
TASK = {
    "question": "How many schools?",
    "database": "california_schools",
    "evidence": "school = row",
}
# The sandbox an Environment Server lends the session.
LENT = SandboxAccess(
    connection=DirectSandboxConnection(provider_config_ref="auto_ontology_sandbox", descriptor={"sandbox_id": "s"}),
    workdir="/tmp/nemo-gym-auto-ontology",
)


def _agent(**kwargs: Any) -> AutoOntologyAgent:
    settings = {
        "sandbox_provider": "auto_ontology_sandbox",
        "sandbox_config": {"image": "nemo-gym/bird-catalog:dev", "metadata": {"run": "explicit"}},
        "environment": {"DEFAULT_MODELS_API_KEY": "embed-key"},
        **kwargs,
    }
    config = AutoOntologyAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="auto_ontology_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        **settings,
    )
    return AutoOntologyAgent(config=config, server_client=MagicMock(spec=ServerClient))


def _seed(**kwargs: Any) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest(
        agent_session_id="session",
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="auto_ontology_react", task_id="bird-1"),
        **{"agent_context": {"values": TASK}, **kwargs},
    )


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The sandbox the agent starts: its catalog starts, and nothing else runs in it."""
    sandbox = AsyncMock()
    sandbox.exec.return_value = SandboxExecResult(stdout="", stderr="", return_code=0)
    monkeypatch.setattr(AutoOntologyAgent, "resolve_model_base_url", lambda *args, **kwargs: MODEL_URL)
    monkeypatch.setattr(
        agent_app,
        "get_global_config_dict",
        lambda: {"auto_ontology_sandbox": {"docker": {}, "default_metadata": {"team": "gym", "run": "default"}}},
    )
    monkeypatch.setattr(agent_app, "resolve_provider_config", lambda ref, config: {"docker": config[ref]["docker"]})
    monkeypatch.setattr(agent_app, "create_provider", lambda config: AsyncMock())
    monkeypatch.setattr(agent_app, "AsyncSandbox", MagicMock(return_value=sandbox))
    return sandbox


@pytest.mark.parametrize(
    "settings, lends, refusal",
    [
        ({"network_access": "model_only"}, True, "network_access applies only to a sandbox this server starts"),
        ({"sandbox_provider": None}, False, "needs a lent sandbox or a configured sandbox_provider"),
    ],
    ids=["a network rule for a lent sandbox", "no sandbox to run in"],
)
def test_a_seed_the_agent_cannot_place_is_refused(settings: dict[str, Any], lends: bool, refusal: str) -> None:
    seed = _seed(sandbox_access=LENT if lends else None)
    assert refusal in check_agent_seed_rejected(_agent(**settings).setup_webserver(), seed)


async def test_a_lent_sandbox_runs_the_episode_and_its_owner_stops_it(
    sandbox: AsyncMock, staged: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    borrowed: list[SandboxAccess] = []

    async def borrow(access: SandboxAccess) -> AsyncMock:
        borrowed.append(access)
        return sandbox

    monkeypatch.setattr(agent_app, "borrow", borrow)
    create_provider = MagicMock()
    monkeypatch.setattr(agent_app, "create_provider", create_provider)
    agent = _agent()

    state = await agent._seed_agent_session_state(_seed(sandbox_access=LENT))

    # The agent starts no sandbox of its own: it delivers the runner to the lent one and starts the catalog there.
    assert borrowed == [LENT]
    create_provider.assert_not_called()
    sandbox.start.assert_not_awaited()
    assert "run_episode(" in staged[SANDBOX_RUNNER]
    [start] = sandbox.exec.await_args_list
    assert start.args == ("/opt/bird-catalog/start-catalog",)
    assert state.catalog_port == int(start.kwargs["env"]["POSTGRES_PORT"])
    assert not state.session.owns_sandbox

    closed = await agent._close_agent_session_state(state)

    # The close releases the client; the Environment Server stops the sandbox.
    sandbox.stop.assert_not_awaited()
    sandbox.disconnect.assert_awaited_once()
    assert closed.cleanup_confirmed is True


async def test_the_seed_names_a_sandbox_the_agent_started(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Environment Server that requires an isolated sandbox for the agent's tools reads its ID from the seed."""
    monkeypatch.setattr("nemo_gym.sandbox.providers.docker.provider._require_docker", lambda: "docker")
    provider = get_provider_class("docker")()
    handle = SandboxHandle(provider_name="docker", sandbox_id="catalog-1", raw=None)
    monkeypatch.setattr(provider, "create", AsyncMock(return_value=handle))
    monkeypatch.setattr(provider, "upload_file", AsyncMock())
    monkeypatch.setattr(
        provider, "exec", AsyncMock(return_value=SandboxExecResult(stdout="", stderr="", return_code=0))
    )
    monkeypatch.setattr(AutoOntologyAgent, "resolve_model_base_url", lambda *args, **kwargs: MODEL_URL)
    monkeypatch.setattr(agent_app, "get_global_config_dict", lambda: {"auto_ontology_sandbox": {"docker": {}}})
    monkeypatch.setattr(agent_app, "resolve_provider_config", lambda ref, config: config[ref])
    monkeypatch.setattr(agent_app, "create_provider", lambda config: provider)
    response = Response()

    await _agent().seed_agent_session(MagicMock(session={}), _seed(), response)

    assert response.headers[AGENT_OWNED_SANDBOX_ID_HEADER] == "catalog-1"


def test_a_seed_without_the_task_is_refused() -> None:
    seed = _seed(agent_context=None)
    assert "question: Field required" in check_agent_seed_rejected(_agent().setup_webserver(), seed)


def test_a_seed_with_an_unknown_task_key_is_refused() -> None:
    seed = _seed(agent_context={"values": {**TASK, "schema": "CREATE TABLE t"}})
    assert "schema" in check_agent_seed_rejected(_agent().setup_webserver(), seed)


async def test_seed_starts_the_image_and_its_catalog_and_close_stops_it(
    sandbox: AsyncMock,
) -> None:
    agent = _agent()

    state = await agent._seed_agent_session_state(_seed())

    assert state.task.database == "california_schools"
    [spec] = sandbox.start.await_args.args
    assert isinstance(spec, SandboxSpec)
    assert spec.image == "nemo-gym/bird-catalog:dev"
    # The provider's default labels, under the agent's own.
    assert spec.metadata == {"team": "gym", "run": "explicit"}
    assert "def run_episode" not in spec.files[SANDBOX_RUNNER] and "run_episode(" in spec.files[SANDBOX_RUNNER]
    # Long enough for setup, the episode and its close.
    assert spec.ttl_s == 300 + 1800 + 2 * 60
    [start] = sandbox.exec.await_args_list
    assert start.args == ("/opt/bird-catalog/start-catalog",)
    assert start.kwargs["timeout_s"] == 300
    assert 20000 <= int(start.kwargs["env"]["POSTGRES_PORT"]) < 60000
    assert state.catalog_port == int(start.kwargs["env"]["POSTGRES_PORT"])
    assert state.session.owns_sandbox

    closed = await agent._close_agent_session_state(state)

    sandbox.stop.assert_awaited_once()
    assert closed.cleanup_confirmed is True
    # No episode ran, so nothing was captured.
    assert "observation_capture_failed" in {gap.code for gap in closed.agent_observations.gaps}


async def test_a_catalog_that_does_not_start_fails_the_seed_and_stops_the_sandbox(
    sandbox: AsyncMock,
) -> None:
    sandbox.exec.return_value = SandboxExecResult(stdout="", stderr="no PGDATA", return_code=1)

    with pytest.raises(RuntimeError, match="no PGDATA"):
        await _agent()._seed_agent_session_state(_seed())

    # Each attempt takes another port before the seed gives up.
    starts = [c for c in sandbox.exec.await_args_list if c.args == ("/opt/bird-catalog/start-catalog",)]
    assert len(starts) == 3
    sandbox.stop.assert_awaited_once()


async def test_a_failed_setup_whose_cleanup_fails_keeps_the_sandbox_for_close(sandbox: AsyncMock) -> None:
    sandbox.exec.return_value = SandboxExecResult(stdout="", stderr="no PGDATA", return_code=1)
    sandbox.stop.side_effect = [RuntimeError("stop timed out"), None]
    agent = _agent()

    with pytest.raises(AgentSessionSetupError) as failed:
        await agent._seed_agent_session_state(_seed())

    # The seed's error is the catalog's, and the state keeps the sandbox that did not stop.
    assert "no PGDATA" in str(failed.value.error)
    closed = await agent._close_agent_session_state(failed.value.state)
    assert sandbox.stop.await_count == 2
    assert closed.cleanup_confirmed is True


async def test_a_sandbox_that_start_could_not_stop_is_kept_for_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """start() created the sandbox, failed to deliver the runner, and its own stop timed out, as did the seed's."""
    provider = AsyncMock()
    provider.upload_file.side_effect = RuntimeError("upload failed")
    provider.close.side_effect = [TimeoutError("stop timed out"), TimeoutError("stop timed out"), None]
    monkeypatch.setattr(AutoOntologyAgent, "resolve_model_base_url", lambda *args, **kwargs: MODEL_URL)
    monkeypatch.setattr(agent_app, "get_global_config_dict", lambda: {"auto_ontology_sandbox": {"docker": {}}})
    monkeypatch.setattr(agent_app, "resolve_provider_config", lambda ref, config: config[ref])
    monkeypatch.setattr(agent_app, "create_provider", lambda config: provider)
    agent = _agent()

    with pytest.raises(AgentSessionSetupError) as failed:
        await agent._seed_agent_session_state(_seed())

    # The runner never arrived, so the catalog did not start. The provider's client stays open for the session's
    # close, which stops the sandbox and then releases it.
    provider.upload_file.assert_awaited_once()
    assert not [c for c in provider.exec.await_args_list if "/opt/bird-catalog/start-catalog" in c.args]
    provider.aclose.assert_not_awaited()
    closed = await agent._close_agent_session_state(failed.value.state)
    assert provider.close.await_count == 3
    provider.aclose.assert_awaited_once()
    assert closed.cleanup_confirmed is True


async def test_a_taken_port_is_retried_on_another(sandbox: AsyncMock) -> None:
    sandbox.exec.side_effect = [
        SandboxExecResult(stdout="", stderr="could not bind: address in use", return_code=1),
        SandboxExecResult(stdout="", stderr="", return_code=0),
    ]

    state = await _agent()._seed_agent_session_state(_seed())

    ports = [int(c.kwargs["env"]["POSTGRES_PORT"]) for c in sandbox.exec.await_args_list]
    assert len(ports) == 2
    assert state.catalog_port == ports[1]


class _FakeSession:
    """A sandbox session that stages the activation, then collects ``result`` as the runner would write it.

    With no ``result`` the runner wrote none, and ``cleanup`` is the supervisor's receipt.
    """

    def __init__(self, result: dict[str, Any] | None, cleanup: dict[str, Any] | None = None) -> None:
        self.session_dir = "/tmp/auto-ontology-sessions/s1"
        self.sandbox = AsyncMock()
        # `test -f` on the result file.
        self.sandbox.exec.return_value = SandboxExecResult(stdout="", stderr="", return_code=0 if result else 1)
        self.cleanup = cleanup
        self.result = result
        self.uploads: dict[str, str] = {}
        self.argv: list[str] = []
        self.runs = 0

    async def execute(self, *, stage_activation, collect, timeout, close_timeout):  # noqa: ANN001
        self.runs += 1
        self.argv = (await stage_activation()).argv
        return await collect()

    async def read_output_log(self) -> str:
        return ""


@pytest.fixture
def staged(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    files: dict[str, str] = {}

    async def upload_text(sandbox: object, *, path: str, text: str) -> None:
        files[path] = text

    async def read_text(sandbox: object, *, path: str) -> str:
        return files[path]

    monkeypatch.setattr(agent_app, "upload_text", upload_text)
    monkeypatch.setattr(agent_app, "read_text", read_text)
    return files


@pytest.fixture
def activate(monkeypatch: pytest.MonkeyPatch, staged: dict[str, str]):  # noqa: ANN201
    """Seat ``session`` in the agent's one seeded session, as the seed would have."""

    def seat(agent: AutoOntologyAgent, session: _FakeSession) -> AutoOntologySessionState:
        seed = _seed()
        state = AutoOntologySessionState(
            request=seed,
            task=agent.parse_agent_context(seed),
            session=session,  # type: ignore[arg-type]
            catalog_port=34567,
        )
        monkeypatch.setattr(
            AutoOntologyAgent,
            "resolve_model_base_url",
            lambda *args, **kwargs: MODEL_URL,
        )
        monkeypatch.setattr(AutoOntologyAgent, "_require_agent_session", lambda self, session_id: state)
        monkeypatch.setattr(
            AutoOntologyAgent,
            "_agent_session_id_from_request",
            lambda self, request: "session",
        )
        if session.result is not None:
            staged[f"{session.session_dir}/result.json"] = json.dumps(session.result)
        return state

    return seat


def _request(rollout_id: str = "rollout") -> SimpleNamespace:
    return SimpleNamespace(path_params={"rollout_id": rollout_id})


async def test_the_activation_runs_one_episode_and_answers_with_its_query(activate, staged: dict[str, str]) -> None:  # noqa: ANN001
    agent = _agent()
    session = _FakeSession({"sql": "SELECT COUNT(*) FROM schools ", "reason": "submitted", "tool_calls": 5})
    activate(agent, session)
    body = NeMoGymResponseCreateParamsNonStreaming(input="ignored: the agent writes its own prompts")

    reply = await agent.responses(_request(), body)
    again = await agent.responses(_request(), body)

    assert session.runs == 1
    assert reply.output_text == "```sql\nSELECT COUNT(*) FROM schools\n```"
    assert again.output_text == reply.output_text
    assert reply.metadata["auto_ontology_end_reason"] == "submitted"
    task_path = f"{session.session_dir}/task.json"
    assert session.argv == [
        "/opt/auto-ontology/.venv/bin/python",
        SANDBOX_RUNNER,
        task_path,
        f"{session.session_dir}/result.json",
    ]
    task = json.loads(staged[task_path])
    assert task == {
        **TASK,
        "model": "openai/policy",
        "model_base_url": MODEL_URL,
        "env_file": "/opt/bird-catalog/.env",
        "environment": {
            "DEFAULT_MODELS_API_KEY": "embed-key",
            "POSTGRES_PORT": "34567",
        },
    }


async def test_a_different_second_activation_is_refused(activate) -> None:  # noqa: ANN001
    agent = _agent()
    activate(agent, _FakeSession({"sql": "SELECT 1", "reason": "submitted"}))
    await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="first"))

    with pytest.raises(AgentSessionConflictError) as refused:
        await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="second"))
    assert refused.value.status_code == 409


@pytest.mark.parametrize(
    "fields",
    [{"max_output_tokens": 1}, {"temperature": 0.2}, {"tool_choice": "none"}, {"instructions": "Be brief."}],
)
async def test_an_activation_with_a_control_the_episode_does_not_honor_is_refused(activate, fields: dict) -> None:  # noqa: ANN001
    agent = _agent()
    session = _FakeSession({"sql": "SELECT 1", "reason": "submitted"})
    activate(agent, session)

    with pytest.raises(HTTPException) as refused:
        await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="x", **fields))
    assert refused.value.status_code == 422
    assert list(fields)[0] in refused.value.detail
    assert session.runs == 0
    # The default request, with the configured model and the stream flags off, runs.
    body = NeMoGymResponseCreateParamsNonStreaming(input="x", model="openai/policy", stream=False, metadata={"k": "v"})
    await agent.responses(_request(), body)
    assert session.runs == 1


async def test_an_activation_on_another_rollout_is_refused(activate) -> None:  # noqa: ANN001
    agent = _agent()
    session = _FakeSession({"sql": "SELECT 1", "reason": "submitted"})
    activate(agent, session)

    with pytest.raises(AgentSessionConflictError) as refused:
        await agent.responses(_request("other"), NeMoGymResponseCreateParamsNonStreaming(input="x"))
    assert refused.value.status_code == 409
    assert session.runs == 0


async def test_close_cancels_a_running_episode(sandbox: AsyncMock) -> None:
    agent = _agent()
    state = await agent._seed_agent_session_state(_seed())
    state.activation = asyncio.create_task(asyncio.sleep(3600))

    await agent._close_agent_session_state(state)
    await asyncio.sleep(0)

    assert state.activation.cancelled()
    sandbox.stop.assert_awaited_once()


@pytest.mark.parametrize(
    ("failure", "action"),
    [
        ({"status_code": 503, "no_reply": False, "error": "InternalServerError: 503"}, OutcomeAction.RETRY),
        ({"status_code": 400, "no_reply": False, "error": "BadRequestError: 400"}, OutcomeAction.VERIFY),
        ({"status_code": None, "no_reply": True, "error": "APIConnectionError: refused"}, OutcomeAction.RETRY),
    ],
    ids=["unavailable", "bad request", "no reply"],
)
async def test_a_model_call_the_loop_gave_up_on_fails_the_activation_for_the_outcome_policy(
    activate,  # noqa: ANN001
    failure: dict[str, Any],
    action: OutcomeAction,
) -> None:
    agent = _agent()
    activate(agent, _FakeSession({"sql": None, "reason": "model_error", "model_failure": failure}))

    reply = await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="question"))

    assert reply.status == "failed"
    assert reply.error.message == failure["error"]
    assert agent_outcome_policy(reply) == action


async def test_an_episode_that_submitted_nothing_is_graded(activate) -> None:  # noqa: ANN001
    agent = _agent()
    activate(agent, _FakeSession({"sql": None, "reason": "budget_exhausted", "model_failure": None}))

    reply = await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="question"))

    assert reply.status != "failed"
    assert agent_outcome_policy(reply) == OutcomeAction.VERIFY


async def test_an_episode_stopped_at_its_time_limit_is_graded_as_incomplete(activate) -> None:  # noqa: ANN001
    agent = _agent()
    activate(agent, _FakeSession(None, cleanup={"timed_out": True, "cleanup_confirmed": True}))

    reply = await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="question"))

    assert reply.status == "incomplete"
    assert reply.output_text == "Auto Ontology submitted no query (episode_timeout)."
    assert agent_outcome_policy(reply) == OutcomeAction.VERIFY


@pytest.mark.parametrize(
    "cleanup",
    [None, {"timed_out": False, "cleanup_confirmed": True}, {"timed_out": True, "cleanup_confirmed": False}],
    ids=["no receipt", "the runner crashed", "the stop is not confirmed"],
)
async def test_an_episode_with_no_result_otherwise_fails_the_activation(activate, cleanup) -> None:  # noqa: ANN001
    agent = _agent()
    activate(agent, _FakeSession(None, cleanup=cleanup))

    with pytest.raises(NothingCapturedError):
        await agent.responses(_request(), NeMoGymResponseCreateParamsNonStreaming(input="question"))


def test_the_runner_reports_the_model_server_s_status_or_no_reply() -> None:
    request = httpx.Request("POST", MODEL_URL)
    unavailable = openai.InternalServerError("unavailable", response=httpx.Response(503, request=request), body=None)
    assert model_failure(unavailable)["status_code"] == 503
    assert model_failure(unavailable)["no_reply"] is False
    for no_reply in (openai.APIConnectionError(request=request), openai.APITimeoutError(request=request)):
        assert model_failure(no_reply) == {
            "status_code": None,
            "no_reply": True,
            "error": f"{type(no_reply).__name__}: {no_reply}",
        }


def test_an_episode_without_a_query_says_why() -> None:
    message = answer_message({"sql": None, "reason": "budget_exhausted"})
    assert message.content[0].text == "Auto Ontology submitted no query (budget_exhausted)."


def test_the_episode_runs_on_the_policy_whatever_the_settings_say(tmp_path) -> None:
    """The image's settings, then the agent's, reach Auto Ontology, but never replace its model with another."""
    env_file = tmp_path / ".env"
    env_file.write_text("CONNECTION_STRINGS=sqlite:////db.sqlite\nEMBED_MODEL=embed-a\nREASONING_MODEL=from-image\n")

    environment = episode_environment(
        {
            "model_base_url": MODEL_URL,
            "model": "openai/policy",
            "env_file": str(env_file),
            "environment": {"REASONING_MODEL": "azure/other", "EMBED_MODEL": "embed-b", "DEFAULT_MODELS_API_KEY": "k"},
        }
    )

    assert environment == {
        "CONNECTION_STRINGS": "sqlite:////db.sqlite",
        "EMBED_MODEL": "embed-b",
        "DEFAULT_MODELS_API_KEY": "k",
        "REASONING_ENDPOINT": MODEL_URL,
        "REASONING_MODEL": "openai/policy",
        "REASONING_API_KEY": MODEL_SERVER_API_KEY,
    }
