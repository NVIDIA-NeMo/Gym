# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Apex agent in an agent session, as single_agent_turn_legacy drives it: seed, one activation, close."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcome
from nemo_gym.core import EpisodeId, NeMoGymResponse, TaskId
from responses_api_agents.apex_agent import app as app_module
from responses_api_agents.apex_agent.app import (
    AGENT_INCOMPLETE,
    ApexAgent,
    ApexAgentRunRequest,
    _CompletedRun,
    _SessionResourcesLink,
)
from responses_api_agents.apex_agent.tests.test_app import _agent


WORLD_ID = "world_9797d81fa71c4dbfb192e89a0f2ac811"
EPISODE = EpisodeId(rollout_id="rollout", attempt=0)
GRANT = {
    "kind": "direct_http",
    "name": "apex_agents.direct_http",
    "required": True,
    "base_url": "http://resources.test:9000/ng-rollout/rollout",
    "cookies": {"session": "resources-cookie"},
    "headers": {"x-test": "1"},
}
CONTEXT = {
    "task_id": "task_a",
    "world_id": WORLD_ID,
    "task_input_files": "snap_0123456789abcdef0123456789abcdef",
    "domain": "Finance",
    "foundry_services": [],
}
ACTIVATION = {"input": [{"role": "user", "content": "Do the work"}]}


def _seed(**overrides: Any) -> dict[str, Any]:
    seed = {
        "agent_session_id": "agent-session-1",
        "episode_id": EPISODE.model_dump(mode="json"),
        "task_id": TaskId(taskset="apex_agents:tests", task_id="task_a").model_dump(mode="json"),
        "tool_accesses": [GRANT],
        "agent_context": {"values": CONTEXT},
    }
    return seed | overrides


def _close() -> dict[str, Any]:
    return {"agent_session_id": "agent-session-1", "episode_id": EPISODE.model_dump(mode="json")}


def _response(text: str = "Done") -> NeMoGymResponse:
    return ApexAgent._response_from_result({"final_answer": text, "trajectory": [{"turn": 1}]}, "policy")


class _Resources:
    """The Resources session's routes, as the agent reaches them through its grant."""

    def __init__(self, fail_submission: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_submission = fail_submission

    async def __call__(self, *, method: str, url: str, **kwargs: Any) -> MagicMock:
        self.calls.append({"method": method, "url": url, **kwargs})
        if self.fail_submission and url.endswith("/submission"):
            raise ConnectionError("resources server unreachable")
        response = MagicMock(ok=True, status=200)
        response.read = AsyncMock(return_value=b"zip bytes")
        return response

    @property
    def submissions(self) -> list[dict[str, Any]]:
        return [call["json"] for call in self.calls if call["url"].endswith("/submission")]


@pytest.fixture
def resources(monkeypatch) -> _Resources:
    fake = _Resources()
    monkeypatch.setattr(app_module, "http_request", fake)
    monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
    return fake


def _client(agent: ApexAgent) -> TestClient:
    return TestClient(agent.setup_webserver())


def _activate(client: TestClient, body: dict[str, Any] = ACTIVATION):
    return client.post(f"/ng-rollout/{EPISODE.capture_key}/v1/responses", json=body)


def _executing(agent: ApexAgent, outcome: Any) -> list[tuple[ApexAgentRunRequest, Path | None]]:
    calls: list[tuple[ApexAgentRunRequest, Path | None]] = []

    async def execute(body, resume_dir, link, *, rollout_id=None):
        calls.append((body, resume_dir))
        return outcome(body) if callable(outcome) else outcome

    agent._execute = execute
    return calls


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"sandbox_access": {"connection": {"kind": "direct", "provider_config_ref": "x", "descriptor": {}}}}, ""),
        ({"tool_accesses": []}, "direct_http"),
        ({"tool_accesses": [GRANT, GRANT | {"name": "other.direct_http"}]}, "direct_http"),
        (
            {
                "tool_accesses": [
                    GRANT,
                    {"kind": "mcp", "name": "search", "required": True, "connection": {"url": "http://mcp.test/mcp"}},
                ]
            },
            "own tools",
        ),
        ({"agent_context": None}, "agent_context"),
        ({"agent_context": {"values": CONTEXT | {"rubric": "held out"}}}, "rubric"),
        ({"agent_context": {"values": CONTEXT | {"world_id": "../../grader"}}}, "world_id"),
    ],
)
def test_a_seed_the_agent_cannot_serve_is_refused(resources, change: dict[str, Any], reason: str) -> None:
    response = _client(_agent()).post("/v1/agent_sessions", json=_seed(**change))

    assert response.status_code == 422
    assert reason in response.text


def test_a_completed_run_is_handed_to_the_resources_session_and_answered(resources) -> None:
    agent = _agent()
    completed = _CompletedRun(
        response=_response("final answer"),
        result={"completed": True},
        grading_inputs={
            "initial_artifact_snapshot_b64": "aW5pdGlhbA==",
            "artifact_snapshot_b64": "ZmluYWw=",
            "artifact_manifest": ["filesystem/out.xlsx"],
            "apex_trajectory": [{"turn": 1}],
        },
    )
    calls = _executing(agent, completed)
    client = _client(agent)
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200

    reply = _activate(client)

    assert reply.status_code == 200, reply.text
    assert reply.json()["status"] == "completed"
    assert reply.json()["output"][0]["content"][0]["text"] == "final answer"
    # The rollout ran from the session's context and the activation's input, with no mid-rollout resume.
    ((body, resume_dir),) = calls
    assert (body.task_id, body.world_id, body.task_input_files) == ("task_a", WORLD_ID, CONTEXT["task_input_files"])
    assert body.responses_create_params.input[0].content == "Do the work"
    assert resume_dir is None
    # The grading inputs went to the Resources session through the grant, with its cookies and headers.
    (submission,) = [call for call in resources.calls if call["url"].endswith("/submission")]
    assert submission["url"] == "http://resources.test:9000/ng-rollout/rollout/submission"
    assert submission["cookies"] == {"session": "resources-cookie"} and submission["headers"] == {"x-test": "1"}
    assert submission["json"] == completed.grading_inputs

    assert client.post("/v1/agent_sessions/close", json=_close()).status_code == 200


def test_the_activation_runs_once(resources) -> None:
    agent = _agent()
    calls = _executing(agent, _CompletedRun(response=_response(), result={}, grading_inputs={}))
    client = _client(agent)
    client.post("/v1/agent_sessions", json=_seed())

    first, again = _activate(client), _activate(client)
    different = _activate(client, {"input": [{"role": "user", "content": "Something else"}]})

    assert first.json()["id"] == again.json()["id"]
    assert len(calls) == 1 and len(resources.submissions) == 1
    assert different.status_code == 409


def test_an_activation_needs_a_session_on_its_own_rollout_route(resources) -> None:
    agent = _agent()
    _executing(agent, _CompletedRun(response=_response(), result={}, grading_inputs={}))
    client = _client(agent)

    assert client.post("/v1/responses", json=ACTIVATION).status_code == 409
    client.post("/v1/agent_sessions", json=_seed())
    assert client.post("/ng-rollout/another-rollout/v1/responses", json=ACTIVATION).status_code == 409


@pytest.mark.parametrize("failure_kind", ["agent_timeout", "model_context_limit", AGENT_INCOMPLETE])
def test_an_ending_the_policy_caused_is_handed_over_as_the_same_zero(resources, failure_kind: str) -> None:
    agent = _agent()

    def outcome(body: ApexAgentRunRequest):
        row = agent._model_outcome(
            body,
            "sandbox Stirrup rollout exited",
            failure_kind,
            124,
            partial_result={"final_answer": "partial", "trajectory": [{"turn": 1}], "completion_status": "running"},
        )
        if failure_kind == AGENT_INCOMPLETE:
            row.artifact_output_dir = "/saved/task_a/run"
            row.initial_snapshot_path = "/saved/task_a/run/initial_snapshot.zip"
            row.final_snapshot_path = "/saved/task_a/run/final_snapshot.zip"
        return row

    _executing(agent, outcome)
    client = _client(agent)
    client.post("/v1/agent_sessions", json=_seed())

    reply = _activate(client).json()

    # Verified like a timeout, and the Resources session returns /run's zero row at verify.
    assert reply["status"] == "incomplete"
    assert AGENT_OUTCOME_METADATA_KEY not in (reply.get("metadata") or {})
    (submission,) = resources.submissions
    expected = {
        "failure_kind": failure_kind,
        "apex_error": "sandbox Stirrup rollout exited",
        "container_exit_code": 124,
        "apex_trajectory": [{"turn": 1}],
        "apex_completion_status": "running",
    }
    if failure_kind == AGENT_INCOMPLETE:
        expected |= {
            "artifact_output_dir": "/saved/task_a/run",
            "initial_snapshot_path": "/saved/task_a/run/initial_snapshot.zip",
            "final_snapshot_path": "/saved/task_a/run/final_snapshot.zip",
        }
    assert submission == {"outcome": expected}


@pytest.mark.parametrize(("terminal", "failure_kind"), [(False, "unknown"), (True, "agent_run_error")])
def test_an_environment_fault_is_a_failed_reply_and_nothing_is_graded(
    resources, terminal: bool, failure_kind: str
) -> None:
    agent = _agent()
    _executing(
        agent,
        lambda body: agent._failure(
            body, "sandbox exploded", failure_class="sandbox_error", failure_terminal=terminal
        ),
    )
    client = _client(agent)
    client.post("/v1/agent_sessions", json=_seed())

    reply = _activate(client).json()

    assert reply["status"] == "failed"
    assert reply["error"]["code"] == "server_error"
    assert reply["error"]["message"] == "apex_agents:sandbox_error: sandbox exploded"
    # Retried by the Environment Server unless terminal, as /run's failure rows were.
    assert AgentOutcome.model_validate_json(reply["metadata"][AGENT_OUTCOME_METADATA_KEY]).failure_kind == failure_kind
    assert resources.submissions == []


def test_a_hand_over_that_fails_is_a_retried_fault(monkeypatch) -> None:
    resources = _Resources(fail_submission=True)
    monkeypatch.setattr(app_module, "http_request", resources)
    monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
    agent = _agent()
    _executing(agent, _CompletedRun(response=_response(), result={}, grading_inputs={"artifact_manifest": []}))
    client = _client(agent)
    client.post("/v1/agent_sessions", json=_seed())

    reply = _activate(client).json()

    assert reply["status"] == "failed"
    assert "could not hand the run to the Apex resources server" in reply["error"]["message"]
    assert AgentOutcome.model_validate_json(reply["metadata"][AGENT_OUTCOME_METADATA_KEY]).failure_kind == "unknown"


async def test_close_stops_a_running_rollout() -> None:
    agent = _agent()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def execute(body, resume_dir, link, *, rollout_id=None):
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    agent._execute = execute
    seed = app_module.AgentSeedSessionRequest.model_validate(_seed())
    state = await agent._seed_agent_session_state(seed)
    state.activation = asyncio.create_task(agent._activate(state, ACTIVATION_PARAMS()))
    await asyncio.wait_for(started.wait(), 5)

    closed = await asyncio.wait_for(agent._close_agent_session_state(state), 5)

    assert closed.agent_session_id == "agent-session-1"
    assert cancelled.is_set() and state.activation.cancelled()


def ACTIVATION_PARAMS():
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming

    return NeMoGymResponseCreateParamsNonStreaming.model_validate(ACTIVATION)


async def test_the_session_link_downloads_through_the_grant_within_the_size_limit(resources, tmp_path: Path) -> None:
    agent = _agent()
    seed = app_module.AgentSeedSessionRequest.model_validate(_seed())
    state = await agent._seed_agent_session_state(seed)
    link = _SessionResourcesLink(agent, state.resources)

    await link.download_world(tmp_path / "world.zip")
    await link.download_task_files(tmp_path / "task_files.zip")

    assert [(call["method"], call["url"]) for call in resources.calls] == [
        ("GET", "http://resources.test:9000/ng-rollout/rollout/world"),
        ("GET", "http://resources.test:9000/ng-rollout/rollout/task_files"),
    ]
    assert (tmp_path / "world.zip").read_bytes() == b"zip bytes"
    agent.config.max_world_bytes = 3
    with pytest.raises(RuntimeError, match="world archive is 9 bytes; limit is 3"):
        await link.download_world(tmp_path / "world.zip")


async def test_the_session_path_runs_the_real_rollout_without_seeding(resources, monkeypatch, tmp_path: Path) -> None:
    """_execute on a session never seeds or calls /verify itself: it downloads through the grant and stops."""
    agent = _agent()
    agent.server_client.post = AsyncMock(side_effect=AssertionError("the session path must not seed or verify"))
    seed = app_module.AgentSeedSessionRequest.model_validate(
        _seed(agent_context={"values": CONTEXT | {"task_input_files": None}})
    )
    state = await agent._seed_agent_session_state(seed)
    agent._ensure_runtime_setup = AsyncMock(return_value=tmp_path / "stirrup-runtime.tar.gz")
    monkeypatch.setattr(agent, "_policy_model", lambda: "policy")

    class FakeSandbox:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def start(self) -> None:
            return None

        async def upload(self, *_args) -> None:
            return None

        async def exec(self, *_args, **_kwargs):
            return MagicMock(return_code=0)

        async def download(self, source: str, destination: Path) -> None:
            if source.endswith("result.json"):
                destination.write_text(json.dumps({"completed": True, "final_answer": "ok", "trajectory": []}))
            else:
                destination.write_bytes(b"snapshot")

    monkeypatch.setattr(app_module, "AsyncSandbox", MagicMock(return_value=FakeSandbox()))
    body = ApexAgentRunRequest(responses_create_params=ACTIVATION, **state.context.model_dump())

    outcome = await agent._execute(body, None, _SessionResourcesLink(agent, state.resources))

    assert isinstance(outcome, _CompletedRun)
    assert outcome.grading_inputs["artifact_snapshot_b64"] == "c25hcHNob3Q="
    assert [call["url"].rsplit("/", 1)[-1] for call in resources.calls] == ["world"]


def test_session_activation_preserves_rollout_prefix_in_model_base_url(resources, monkeypatch, tmp_path: Path) -> None:
    """Activating an agent session via its rollout-prefixed URL preserves that rollout prefix on policy calls."""
    from omegaconf import OmegaConf

    from nemo_gym.client import ServerClient

    episode = EpisodeId(rollout_id="7-2", attempt=0)
    template = _agent()
    global_config = OmegaConf.create(
        {
            "policy_model_name": "example-org/example-model",
            "policy": {
                "responses_api_models": {
                    "openai_model": {
                        "host": "127.0.0.1",
                        "port": 9100,
                        "entrypoint": "app.py",
                    }
                }
            },
        }
    )
    server_client = ServerClient(
        head_server_config={"host": "127.0.0.1", "port": 11000},
        global_config_dict=global_config,
    )
    agent = ApexAgent(config=template.config, server_client=server_client)
    agent._ensure_runtime_setup = AsyncMock(return_value=tmp_path / "stirrup-runtime.tar.gz")

    captured_specs: list[Any] = []

    class CapturingSandbox:
        def __init__(self, _provider: Any, spec: Any) -> None:
            captured_specs.append(spec)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def start(self) -> None:
            return None

        async def upload(self, *_args) -> None:
            return None

        async def exec(self, *_args, **_kwargs):
            return MagicMock(return_code=0)

        async def download(self, source: str, destination: Path) -> None:
            if source.endswith("result.json"):
                destination.write_text(json.dumps({"completed": True, "final_answer": "ok", "trajectory": []}))
            else:
                destination.write_bytes(b"snapshot")

    monkeypatch.setattr(app_module, "AsyncSandbox", CapturingSandbox)
    client = _client(agent)

    seeded = client.post(
        "/v1/agent_sessions",
        json=_seed(
            episode_id=episode.model_dump(mode="json"),
            agent_context={"values": CONTEXT | {"task_input_files": None}},
        ),
    )
    assert seeded.status_code == 200
    response = client.post(f"/ng-rollout/{episode.capture_key}/v1/responses", json=ACTIVATION)

    assert response.status_code == 200
    assert len(captured_specs) == 1
    runner_cfg = json.loads(captured_specs[0].files["/app/apex-gym/runner_config.json"])
    assert runner_cfg["model_base_url"] == f"http://127.0.0.1:9100/ng-rollout/{episode.capture_key}/v1"
