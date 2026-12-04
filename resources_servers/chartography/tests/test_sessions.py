# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sessions: the state hooks in both settings, and the lent sandbox of the OpenCode setting, run on the local
sandbox provider in a temporary directory."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import EpisodeId, NeMoGymChatCompletionCreateParamsNonStreaming, TaskId
from nemo_gym.sandbox import AsyncSandbox
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from resources_servers.chartography.app import ChartographyConfig, ChartographyResourcesServer
from resources_servers.chartography.tests.test_app import (
    GOLDEN,
    JUDGE_PROMPT_FPATH,
    QUESTION,
    _assistant_msg,
    _judge_content,
    _mock_judge,
    _request,
)


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "workspace"


@pytest.fixture
def stopped(monkeypatch) -> list[AsyncSandbox]:
    stopped: list[AsyncSandbox] = []
    real_stop = AsyncSandbox.stop

    async def stop(self: AsyncSandbox, **kwargs: object) -> None:
        stopped.append(self)
        await real_stop(self, **kwargs)

    monkeypatch.setattr(AsyncSandbox, "stop", stop)
    return stopped


def _config(**fields: Any) -> ChartographyConfig:
    return ChartographyConfig(
        name="chartography",
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
        judge_chat_create_params=NeMoGymChatCompletionCreateParamsNonStreaming(messages=[]),
        judge_prompt_template_fpath=str(JUDGE_PROMPT_FPATH),
        **fields,
    )


def _server(root: Path, **fields: Any) -> ChartographyResourcesServer:
    config = _config(
        workspace_enabled=True,
        **fields,
    )
    return ChartographyResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _plain_server() -> ChartographyResourcesServer:
    return ChartographyResourcesServer(config=_config(), server_client=MagicMock(spec=ServerClient))


def _seed(session_id: str = "session") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=f"rollout-{session_id}"),
        task_id=TaskId(taskset="chartography_opencode:benchmark", task_id="t-1"),
        task_data={"verifier_metadata": {"task_id": "t-1", "prompt": QUESTION, "golden_answer": GOLDEN}},
    )


def _close(session_id: str = "session") -> dict:
    return ResourcesCloseSessionRequest(
        resources_session_id=session_id, episode_id=_seed(session_id).episode_id
    ).model_dump(mode="json")


def _verify_body() -> dict:
    return _request([_assistant_msg("Head: 34.8 m")]).model_dump(mode="json")


# ---------------------------------------------------------------------------
# The OpenCode setting: a sandbox lent per episode
# ---------------------------------------------------------------------------


def test_typed_seed_requests_an_environment_workspace_and_close_only_fences_the_session(root, stopped):
    server = _server(root)
    with TestClient(server.setup_webserver()) as client:
        body = _seed().model_dump(mode="json")
        reply = client.post("/seed_session", json=body)
        assert reply.status_code == 200, reply.text
        assert reply.json()["sandbox_access"] is None
        assert reply.json()["sandbox_group"] is not None
        assert client.post("/seed_session", json=body).json() == reply.json()
        close = {"resources_session_id": "session", "episode_id": body["episode_id"]}
        assert client.post("/close_session", json=close).status_code == 200
        assert client.post("/close_session", json=close).status_code == 200
        assert client.post("/seed_session", json=body).status_code == 409
        assert stopped == []


def test_lent_sandbox_follows_the_session_contract(root, stopped) -> None:
    server = _server(root)
    check_resources_session_contract(
        server.setup_webserver(),
        _seed("contract"),
        keeps_state=True,
        holds_state=lambda session_id: server.has_session_state(session_id),
        verify_body=_verify_body(),
    )


def test_grade_and_close_never_release_the_environment_workspace(root, stopped):
    server = _server(root)
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200
        _mock_judge(server, _judge_content(1))
        verified = client.post("/verify", json=_verify_body())
        assert verified.status_code == 200 and verified.json()["reward"] == 1.0
        assert client.post("/close_session", json=_close()).status_code == 200
        assert stopped == []


def test_a_verify_retried_after_a_judge_failure_is_graded(root, stopped) -> None:
    """Gym verifies again after a judge failure; the grade reads only the request, so the retry is scored."""
    server = _server(root)
    client = TestClient(server.setup_webserver())
    assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200

    _mock_judge(server, '{"scores": []}')  # never parses: a judge failure, masked by judge_failsafe
    failed = client.post("/verify", json=_verify_body())
    assert failed.status_code == 200, failed.text
    assert failed.json()["mask_sample"] is True

    _mock_judge(server, _judge_content(1))
    retried = client.post("/verify", json=_verify_body())
    assert retried.status_code == 200, retried.text
    assert retried.json()["reward"] == 1.0 and not retried.json().get("mask_sample")
    assert stopped == []


def test_a_verify_after_the_close_is_masked_as_lost(root, stopped) -> None:
    server = _server(root)
    client = TestClient(server.setup_webserver())
    assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200
    assert client.post("/close_session", json=_close()).status_code == 200
    mock = _mock_judge(server, _judge_content(1))

    verified = client.post("/verify", json=_verify_body())

    assert verified.status_code == 200, verified.text
    assert verified.json()["mask_sample"] is True
    assert verified.json()["failure_kind"] == "session_lost"
    assert mock.await_count == 0


# A malformed typed seed: it names a resources session but has no episode, task or task_data.
_ID_ONLY_SEED = {"resources_session_id": "s"}


@pytest.mark.parametrize(
    "body",
    [
        _ID_ONLY_SEED,
        {**_seed().model_dump(mode="json"), "task_data": None},
        # A cookie seed, as an agent's own /run posts: a dataset row with a scalar task_id.
        {"task_id": "t-1", "verifier_metadata": {"prompt": QUESTION, "golden_answer": GOLDEN}},
    ],
)
def test_a_lending_server_lends_only_to_a_typed_episode_seed(root, stopped, body) -> None:
    server = _server(root)
    client = TestClient(server.setup_webserver())

    refused = client.post("/seed_session", json=body)

    assert refused.status_code == 422, refused.text
    assert not server.has_session_state("s") and not server.has_session_state("session")
    assert stopped == []


# ---------------------------------------------------------------------------
# The simple_agent setting: sessions hold nothing
# ---------------------------------------------------------------------------


def test_without_a_sandbox_provider_sessions_hold_no_sandbox() -> None:
    server = _plain_server()
    client = TestClient(server.setup_webserver())

    seeded = client.post("/seed_session", json=_seed().model_dump(mode="json"))

    assert seeded.status_code == 200, seeded.text
    assert seeded.json()["sandbox_access"] is None
    check_resources_session_contract(
        server.setup_webserver(),
        _seed("plain"),
        keeps_state=True,
        holds_state=lambda session_id: server.has_session_state(session_id),
        verify_body=_verify_body(),
    )


def test_without_a_sandbox_provider_a_verify_without_a_seed_is_graded() -> None:
    """An agent's own /run, or a re-verify of stored rollouts, verifies without an episode seed."""
    server = _plain_server()
    client = TestClient(server.setup_webserver())
    _mock_judge(server, _judge_content(1))

    verified = client.post("/verify", json=_verify_body())

    assert verified.status_code == 200, verified.text
    assert verified.json()["reward"] == 1.0


def test_without_a_sandbox_provider_a_cookie_seed_is_accepted() -> None:
    server = _plain_server()
    client = TestClient(server.setup_webserver())

    assert client.post("/seed_session", json=_ID_ONLY_SEED).status_code == 422
    assert client.post("/seed_session", json={"task_id": "t-1"}).status_code == 200


@pytest.mark.parametrize(
    ("fields", "status", "reward", "judge_calls"),
    [
        ({"score_unfinished_as_zero": True}, "incomplete", 0.0, 0),
        ({"score_unfinished_as_zero": True}, "failed", 0.0, 0),
        ({"score_unfinished_as_zero": True}, "completed", 1.0, 1),
        # The default (the field unset) keeps upstream's behavior.
        ({}, "incomplete", 1.0, 1),
        ({}, "failed", 1.0, 1),
    ],
    ids=["opencode_incomplete", "opencode_failed", "opencode_completed", "default_incomplete", "default_failed"],
)
def test_an_unfinished_run_scores_zero_only_when_configured(fields, status, reward, judge_calls):
    """A run whose last message is the right answer. One that did not complete (a timeout, an output cap, a context
    limit, or a failed run that the outcome policy sends to verify) scores 0 only when configured."""
    config = _config(**fields)
    server = ChartographyResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    client = TestClient(server.setup_webserver())
    judge = _mock_judge(server, _judge_content(1))
    body = _verify_body()
    body["response"]["status"] = status

    verified = client.post("/verify", json=body)

    assert verified.status_code == 200, verified.text
    assert verified.json()["reward"] == reward
    assert not verified.json().get("mask_sample")
    assert judge.await_count == judge_calls
