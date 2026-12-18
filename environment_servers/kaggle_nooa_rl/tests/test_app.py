# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The window contract of the environment server, against in-memory resources and agent servers."""

import asyncio
from time import monotonic
from typing import Any

import orjson
import pytest
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict

from environment_servers.kaggle_nooa_rl.app import (
    HASH_UNAVAILABLE,
    KaggleNOOARLEnvironmentServer,
    KaggleNOOARLEnvironmentServerConfig,
    KaggleNOOARLRequest,
    KaggleNOOARLResponse,
    KaggleNOOARLTaskInput,
    _graded,
)
from nemo_gym.agents import AGENT_ACTIVATION_HEADER, AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.config import AgentServerRef, BaseServerConfig, ResourcesServerRef
from nemo_gym.core import EpisodeId, MaterializedTask, ModelCallSampling, TaskId, encode_model_sampling


SANDBOX_ACCESS = {
    "connection": {"kind": "direct", "provider_config_ref": "opensandbox", "descriptor": {"sandbox_id": "box"}},
    "workdir": "/workspace",
}
# A blocked activation: it ends only when the server cancels it.
HANG = "hang"


class _Cookie:
    def __init__(self, value: str) -> None:
        self.value = value


class _Response:
    ok = True
    headers: dict[str, str] = {}

    def __init__(self, body: Any, cookie: str) -> None:
        self.body = orjson.dumps(body)
        self.cookies = {"session": _Cookie(cookie)}

    async def read(self) -> bytes:
        return self.body


def cut(*call_ids: str) -> dict[str, Any]:
    return {"end": "cut", "call_ids": list(call_ids)}


def grade(file_hash: str | None, q: float | None = None, content: str | None = None) -> dict[str, Any]:
    if file_hash is None:
        return {"hash": None, "status": "no_credit", "reason": "no submission file"}
    return {"hash": file_hash, "status": "credit", "q": q, "reason": "", "content": content}


class _Servers(ServerClient):
    """The resources and agent servers: scripted activations, grades and close evidence."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    calls: list[tuple[str, dict]] = []
    activations: list[Any] = []
    grades: list[Any] = []
    final_grade: Any = None
    tail_calls: list[str] = []

    async def post(self, server_name: str, url_path: str, **kwargs: Any) -> _Response:
        body = kwargs.get("json")
        if isinstance(body, BaseModel):
            body = body.model_dump(mode="json", exclude_unset=True)
        self.calls.append((url_path, {**kwargs, "json": body}))
        cookie = f"{server_name}-cookie"
        if url_path == "/seed_session":
            reply = {"resources_session_id": body["resources_session_id"], "sandbox_access": SANDBOX_ACCESS}
        elif url_path == "/v1/agent_sessions":
            AgentSeedSessionRequest.model_validate(body)
            reply = {"agent_session_id": body["agent_session_id"]}
        elif url_path.endswith("/v1/responses"):
            step = self.activations.pop(0)
            if step == HANG:
                await asyncio.Event().wait()
            if isinstance(step, Exception):
                raise step
            reply = _agent_reply(f"reply-{kwargs['headers'][AGENT_ACTIVATION_HEADER]}", step)
        elif url_path == "/grade_submission":
            step = self.grades.pop(0)
            if isinstance(step, Exception):
                raise step
            reply = step
        elif url_path == "/verify":
            reply = {**body, "reward": 0.0, "grade": self.final_grade}
        elif url_path == "/v1/agent_sessions/close":
            reply = {"agent_session_id": body["agent_session_id"], "agent_observations": _evidence(self.tail_calls)}
        else:
            assert url_path == "/close_session"
            reply = {"resources_session_id": body["resources_session_id"]}
        return _Response(reply, cookie)

    def paths(self) -> list[str]:
        return [path for path, _ in self.calls]

    def _resolve_base_url(self, server_name: str) -> str:
        return f"http://{server_name}:8000"


def _agent_reply(response_id: str, window: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": response_id,
        "created_at": 0,
        "model": "policy",
        "object": "response",
        "output": [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "nooa_window": window,
    }


def _evidence(call_ids: list[str]) -> dict[str, Any]:
    model_ref = {"type": "responses_api_models", "name": "policy"}
    calls = [{"model_ref": model_ref, "response_id": call_id} for call_id in call_ids]
    return {"source": "nooa", "records": [{"kind": "agent_invocation", "invocation_id": "root", "model_calls": calls}]}


def _server(**servers: Any) -> tuple[KaggleNOOARLEnvironmentServer, _Servers]:
    global_config = OmegaConf.create(
        {
            "resources": {"resources_servers": {"kaggle": {"host": "r", "port": 1, "entrypoint": "app.py"}}},
            "agent": {
                "responses_api_agents": {
                    "nooa": {"host": "a", "port": 2, "entrypoint": "app.py", "token_id_capture": True}
                }
            },
            "token_id_capture": {"enabled": True},
        }
    )
    client = _Servers(
        head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=global_config, calls=[], **servers
    )
    config = KaggleNOOARLEnvironmentServerConfig(
        name="environment",
        host="environment",
        port=3,
        entrypoint="app.py",
        resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
        agent_server=AgentServerRef(type="responses_api_agents", name="agent"),
        cleanup_timeout_seconds=10,
    )
    return KaggleNOOARLEnvironmentServer(config=config, server_client=client), client


def _request(after: int = 0, *, end: bool = False, task: str = "titanic") -> KaggleNOOARLRequest:
    return KaggleNOOARLRequest(
        episode_id=EpisodeId(rollout_id=f"ep-1-window-{after + 1}"),
        task=MaterializedTask(
            task_id=TaskId(taskset="kaggle", task_id=task),
            task_input=KaggleNOOARLTaskInput(
                responses_create_params={"input": "Solve the task."},
                task_data={"task_id": task},
                window={"episode": "ep-1", "after": after, "end": end},
            ),
        ),
    )


async def _windows(server: KaggleNOOARLEnvironmentServer) -> list[KaggleNOOARLResponse]:
    """Every window of the episode, asked for one after the other as a trainer does."""
    replies = [await server.run_request(_request(0))]
    while replies[-1].failure is None and not replies[-1].result.ng_window.final:
        replies.append(await server.run_request(_request(len(replies))))
    return replies


def _summary(replies: list[KaggleNOOARLResponse]) -> list[tuple]:
    return [
        (
            reply.result.ng_window.call_ids,
            None if reply.result.mask_sample else round(reply.result.reward, 6),
            reply.result.ng_window.final,
        )
        for reply in replies
    ]


async def test_each_file_change_is_one_window_and_the_unchanged_tail_is_masked() -> None:
    server, servers = _server(
        # Activation 1 stops before the first policy call; then one per cut, then the finished run.
        activations=[cut(), cut("c1", "c2"), cut("c3"), cut("c4"), {"end": "finished"}],
        # The start file, then the file at each cut: the third cut rewrites the bytes with the same predictions.
        grades=[grade(None), grade("a", 0.4, "k-a"), grade("b", 0.6, "k-b"), grade("b2", 0.6, "k-b")],
        final_grade=grade("b2", 0.6, "k-b"),
        tail_calls=["c1", "c2", "c3", "c4", "c5"],
    )

    replies = await _windows(server)

    assert _summary(replies) == [(["c1", "c2"], 0.35, False), (["c3"], 0.2, False), (["c4", "c5"], None, True)]
    final = replies[-1].result
    assert (final.ng_window.end_reason, final.response.id) == ("finished", "reply-5")
    assert {reply.result.ng_window.capture_key for reply in replies} == {EpisodeId(rollout_id="ep-1").capture_key}
    activation_calls = [kwargs for path, kwargs in servers.calls if path.endswith("/v1/responses")]
    assert [call["headers"][AGENT_ACTIVATION_HEADER] for call in activation_calls] == ["1", "2", "3", "4", "5"]
    # Every activation repeats the first one's request, and the agent's model calls are captured under the episode.
    assert all(call["json"] == activation_calls[0]["json"] for call in activation_calls)
    assert servers.paths()[-3:] == ["/v1/agent_sessions/close", "/verify", "/close_session"]
    agent_seed = AgentSeedSessionRequest.model_validate(servers.calls[1][1]["json"])
    assert agent_seed.continuation is not None and agent_seed.sandbox_access is not None
    assert servers.paths()[2] == "/ng-rollout/ep-1/training-token-capture/v1/responses"
    # Grading calls send the resources session cookie.
    assert all(
        kwargs["cookies"] == {"session": "resources-cookie"} for path, kwargs in servers.calls[3:] if "grade" in path
    )


async def test_a_window_request_is_idempotent_and_none_follows_the_final_window() -> None:
    server, _ = _server(
        activations=[cut(), cut("c1"), {"end": "finished"}],
        grades=[grade(None), grade("a", 0.4)],
        final_grade=grade("a", 0.4),
        tail_calls=["c1", "c2"],
    )
    replies = await _windows(server)

    assert (await server.run_request(_request(0))).result == replies[0].result
    assert (await server.run_request(_request(1))).result == replies[1].result
    beyond = await server.run_request(_request(2))
    assert beyond.failure is not None and beyond.failure.terminal


async def test_a_file_change_found_at_the_end_closes_a_graded_final_window() -> None:
    server, servers = _server(
        activations=[cut(), {"end": "finished"}],
        grades=[grade("sample", 0.0)],
        final_grade=grade("a", 0.4),
        tail_calls=["c1", "c2"],
    )

    replies = await _windows(server)

    assert _summary(replies) == [(["c1", "c2"], 0.35, True)]
    assert replies[0].result.ng_window.q == 0.4
    assert servers.paths().count("/grade_submission") == 1


async def test_an_episode_that_never_changes_the_file_trains_one_window_at_zero() -> None:
    server, _ = _server(
        activations=[cut(), cut("c1"), {"end": "finished"}],
        grades=[grade(None), grade(None)],
        final_grade=grade(None),
        tail_calls=["c1", "c2"],
    )
    assert _summary(await _windows(server)) == [(["c1", "c2"], 0.0, True)]


async def test_a_grading_outage_masks_its_window_and_the_next() -> None:
    server, _ = _server(
        activations=[cut(), cut("c1"), cut("c2"), cut("c3"), {"end": "finished"}],
        grades=[grade(None), ConnectionError("resources down"), grade("b", 0.6), grade("c", 0.9)],
        final_grade=grade("c", 0.9),
        tail_calls=["c1", "c2", "c3"],
    )
    # The window after an outage starts from an unknown value, so it is masked too. The run ended right at a cut,
    # so an empty masked window tells the trainer the episode is over.
    assert _summary(await _windows(server)) == [
        (["c1"], None, False),
        (["c2"], None, False),
        (["c3"], 0.3, False),
        ([], None, True),
    ]


def test_an_unreadable_file_is_not_read_as_no_file() -> None:
    assert _graded({"hash": None, "status": "infra_error", "reason": "sandbox gone"})[0] == HASH_UNAVAILABLE


async def test_an_agent_failure_masks_the_open_window_and_ends_the_episode() -> None:
    server, servers = _server(
        activations=[cut(), cut("c1"), RuntimeError("worker died")],
        grades=[grade(None), grade("a", 0.4)],
        tail_calls=["c1", "c2"],
    )

    replies = await _windows(server)

    assert _summary(replies) == [(["c1"], 0.35, False), (["c2"], None, True)]
    assert replies[-1].result.ng_window.end_reason.startswith("agent_failed: RuntimeError")
    assert "/verify" not in servers.paths()
    assert servers.paths()[-2:] == ["/v1/agent_sessions/close", "/close_session"]


async def test_end_stops_the_running_episode_and_returns_its_last_window() -> None:
    server, servers = _server(
        activations=[cut(), cut("c1"), HANG],
        grades=[grade(None), grade("a", 0.4)],
        final_grade=grade("b", 0.5),
        tail_calls=["c1", "c2"],
    )
    assert _summary([await server.run_request(_request(0))]) == [(["c1"], 0.35, False)]

    ended = await server.run_request(_request(1, end=True))

    # The calls of the stopped activation come from the agent's close evidence; the file it left is graded.
    assert _summary([ended]) == [(["c2"], 0.1, True)]
    assert ended.result.ng_window.end_reason == "end_requested"
    assert servers.paths()[-3:] == ["/v1/agent_sessions/close", "/verify", "/close_session"]


async def test_an_idle_episode_is_ended_and_then_forgotten() -> None:
    server, servers = _server(
        activations=[cut(), cut("c1"), HANG],
        grades=[grade(None), grade("a", 0.4)],
        final_grade=grade("a", 0.4),
        tail_calls=["c1", "c2"],
    )
    await server.run_request(_request(0))
    idle = monotonic() + server.config.idle_timeout_seconds

    server.sweep_idle(idle)
    final = await server.run_request(_request(1))

    assert (final.result.ng_window.end_reason, final.result.mask_sample) == ("idle_timeout", True)
    assert "/close_session" in servers.paths()
    server.sweep_idle(monotonic() + server.config.idle_timeout_seconds)
    forgotten = await server.run_request(_request(1))
    assert forgotten.failure is not None and forgotten.failure.terminal
    assert "unknown" in forgotten.failure.failure_reason


async def test_after_a_restart_a_running_episode_is_unknown_and_must_start_again() -> None:
    # Episodes live in the process, so a restarted server cannot continue one.
    server, servers = _server()
    assert server.checkpoint_mode_in_effect() == "restart_only"

    reply = await server.run_request(_request(3))

    assert reply.failure is not None and reply.failure.terminal
    assert servers.calls == []


async def test_a_request_for_another_task_under_the_same_episode_is_refused() -> None:
    server, _ = _server(activations=[cut(), HANG], grades=[grade(None)])
    first = asyncio.create_task(server.run_request(_request(0)))
    await asyncio.sleep(0.05)

    other = await server.run_request(_request(0, task="house-prices"))

    assert other.failure is not None and "another task" in other.failure.failure_reason
    await server.end_all_episodes()
    first.cancel()


async def test_shutdown_releases_the_sessions_of_running_episodes() -> None:
    server, servers = _server(activations=[cut(), HANG], grades=[grade(None)], tail_calls=[])
    poller = asyncio.create_task(server.run_request(_request(0)))
    await asyncio.sleep(0.05)

    await server.end_all_episodes()
    reply = await poller

    assert servers.paths()[-2:] == ["/v1/agent_sessions/close", "/close_session"]
    assert reply.failure is not None and reply.failure.terminal


def test_one_worker_only() -> None:
    server, _ = _server()
    assert server.multiple_workers_unsupported_reason() is not None


def test_the_agent_samples_with_the_episodes_values() -> None:
    server, _ = _server()
    sampling = ModelCallSampling(temperature=0.6, top_p=0.95)
    request = _request().model_copy(update={"model_sampling": sampling})

    path = server._agent_responses_path(request)

    assert (
        path == f"/ng-rollout/ep-1/training-token-capture/ng-sampling/{encode_model_sampling(sampling)}/v1/responses"
    )


def test_window_episode_key_follows_the_rollout_id_rules() -> None:
    with pytest.raises(ValueError):
        _request().task.task_input.window.model_validate({"episode": ""})


def test_a_flat_dataset_row_with_a_window_is_a_task_input() -> None:
    row = {"task_id": "titanic", "responses_create_params": {"input": "Solve."}, "window": {"episode": "ep-1"}}

    task_input = KaggleNOOARLTaskInput.model_validate(row)

    assert (task_input.task_data, task_input.window.after) == ({"task_id": "titanic"}, 0)
