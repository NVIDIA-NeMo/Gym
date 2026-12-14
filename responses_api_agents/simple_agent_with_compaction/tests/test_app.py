# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents.context_management import ContextManagedResponsesClient
from nemo_gym.client import ServerClient, get_response_json
from nemo_gym.core import NeMoGymEasyInputMessage
from responses_api_agents.simple_agent_with_compaction.app import (
    SimpleAgentWithCompaction,
    SimpleAgentWithCompactionConfig,
    SimpleAgentWithCompactionRunRequest,
)
from responses_api_agents.simple_agent_with_compaction.tests.test_client import (
    answer,
    http_response,
    observation,
    reasoning,
)


def tool_call(arguments='{"action":"move"}'):
    return {"type": "function_call", "id": "function-1", "call_id": "tool-1", "name": "step", "arguments": arguments}


def make_agent(*, responses=None, agent_type=SimpleAgentWithCompaction, config=None, tool_status=200, failure=None):
    server = MagicMock(
        spec=ServerClient,
        global_config_dict={"token_id_capture": {"enabled": True, "parent_resolution": "source_history"}},
    )
    queue = list(responses or [answer(1, output=[tool_call()]), answer(2)])
    calls = []

    async def post(**kwargs):
        calls.append(deepcopy(kwargs))
        path = kwargs["url_path"]
        if path == failure:
            raise ConnectionError(f"lost acknowledgement from {path}")
        if path == "/seed_session":
            return http_response({"image": "seed"}, cookies={"resource_session": "seeded"})
        if path.endswith("/context/measure"):
            return http_response({"prompt_token_count": 10})
        if path.endswith("/v1/responses"):
            return http_response(queue.pop(0).model_dump(mode="json"), cookies={"model_session": "model"})
        if path == "/step":
            return http_response(
                {"image": "pending", "error": "definite error" if tool_status == 500 else None},
                status=tool_status,
                cookies={"resource_session": "advanced"},
            )
        if path == "/verify":
            return http_response(kwargs["json"] | {"reward": 0.75, "resolved": True})
        if path == "/close_session":
            return http_response({"resources_session_id": kwargs["json"]["resources_session_id"]})
        if path == "/aggregate_metrics":
            return http_response({"custom_metric": 4})
        raise AssertionError(f"Unexpected HTTP hop: {path}")

    server.post = AsyncMock(side_effect=post)
    values = {
        "host": "127.0.0.1",
        "port": 8080,
        "entrypoint": "",
        "name": "simple",
        "model_server": {"type": "responses_api_models", "name": "policy"},
        "resources_server": {"type": "resources_servers", "name": "resources"},
        "max_steps": 5,
    } | (config or {})
    return agent_type(config=SimpleAgentWithCompactionConfig.model_validate(values), server_client=server), calls


def run_body():
    return SimpleAgentWithCompactionRunRequest.model_validate(
        {
            "responses_create_params": {"input": "task", "max_output_tokens": 8},
            "_ng_rollout_id": "dispatch_g0",
            "task_id": "the-task",
        }
    )


async def run_agent(agent):
    return await agent.run(MagicMock(cookies={"upstream": "kept"}), run_body())


async def test_simple_loop_preserves_tools_reward_final_identity_and_cookies_without_self_http():
    agent, calls = make_agent()
    result = await run_agent(agent)
    assert [call["url_path"] for call in calls] == [
        "/seed_session",
        "/ng-rollout/dispatch_g0/training-token-capture/v1/responses",
        "/step",
        "/ng-rollout/dispatch_g0/training-token-capture/v1/responses",
        "/verify",
    ]
    assert all(call["_resend_after_disconnect"] is False for call in calls)
    assert result.reward == 0.75 and result.resolved is True
    assert result.response.id == "response-2"
    assert [item.type for item in result.response.output] == ["function_call", "function_call_output", "message"]
    assert "context_compaction_result" not in result.model_dump()
    assert calls[2]["json"] == {"action": "move"}
    assert calls[2]["cookies"] == {"upstream": "kept", "resource_session": "seeded"}
    assert calls[-1]["cookies"] == {"upstream": "kept", "resource_session": "advanced", "model_session": "model"}
    assert "context_compaction_result" not in calls[-1]["json"]
    encoded = result.model_dump_json()
    assert "generation_token_ids" not in encoded and "prompt_token_ids" not in encoded


class ImageObservationAgent(SimpleAgentWithCompaction):
    """The only agent-specific adapter is decoding observations; policy stays shared."""

    async def _seed_session_response_messages(self, response):
        return [NeMoGymEasyInputMessage.model_validate(observation((await get_response_json(response))["image"]))]

    async def _tool_response_items(self, output, call_id):
        return [
            *await super()._tool_response_items(output, call_id),
            NeMoGymEasyInputMessage.model_validate(observation(json.loads(output)["image"])),
        ]


async def test_small_agent_hooks_enable_pending_image_compaction_and_keep_verification_semantics():
    agent, calls = make_agent(
        agent_type=ImageObservationAgent,
        config={
            "context_history": {
                "enabled": True,
                "policy": {
                    "type": "recency",
                    "config": {"images": {"enabled": True, "keep_last_groups": 1, "protect_initial_context": False}},
                },
            }
        },
    )
    result = await run_agent(agent)
    assert result.reward == 0.75
    assert result.response.id == "response-2"
    assert "context_compaction_result" not in result.model_dump()
    model_calls = [call for call in calls if call["server_name"] == "policy"]
    assert "seed.png" in model_calls[0]["json"].model_dump_json()
    assert "pending.png" in model_calls[1]["json"].model_dump_json()
    assert "seed.png" not in model_calls[1]["json"].model_dump_json()
    verified = calls[-1]["json"]["response"]["output"]
    assert verified[0]["role"] == "user" and "seed.png" in json.dumps(verified[0])
    assert "pending.png" in json.dumps(verified)
    assert "seed.png" not in result.response.model_dump_json()


def test_verifier_sees_repeated_images_but_transport_omits_media(monkeypatch):
    agent, calls = make_agent(
        agent_type=ImageObservationAgent,
        responses=[
            answer(1, output=[tool_call()]),
            answer(2, output=[tool_call() | {"call_id": "tool-2"}]),
            answer(3),
        ],
    )
    body = run_body()
    body.responses_create_params.input = [
        NeMoGymEasyInputMessage.model_validate(observation("initial", "keep this text"))
    ]
    monkeypatch.setattr(type(agent), "get_session_middleware_key", lambda _: "test-secret")
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json=body.model_dump() | {"_ng_rollout_id": "dispatch_g0"})
    assert response.status_code == 200, response.text
    result = response.json()
    verified = json.dumps(calls[-1]["json"]["response"]["output"])
    assert verified.count("https://example.invalid/pending.png") == 2
    assert verified.count("https://example.invalid/seed.png") == 1
    assert "initial.png" in json.dumps(calls[-1]["json"]["responses_create_params"]["input"])
    exported = response.text
    assert exported.count("https://example.invalid/pending.png") == 0
    assert exported.count("https://example.invalid/seed.png") == 0
    assert exported.count("https://example.invalid/initial.png") == 0
    assert "keep this text" in json.dumps(result["responses_create_params"])
    assert "initial.png" not in json.dumps(result["responses_create_params"])
    assert result["reward"] == 0.75


async def test_non_assistant_message_terminates_like_simple_agent():
    agent, calls = make_agent(
        responses=[
            answer(1, output=[{"type": "message", "role": "user", "content": "nonterminal"}]),
            answer(2),
        ]
    )
    result = await run_agent(agent)
    assert result.response.id == "response-1"
    assert sum(call["server_name"] == "policy" for call in calls) == 1


@pytest.mark.parametrize("malformed", [True, False])
async def test_definite_tool_errors_are_observations_and_do_not_invalidate_capture(malformed):
    agent, calls = make_agent(
        responses=[answer(1, output=[tool_call("bad-json" if malformed else "{}")]), answer(2)], tool_status=500
    )
    result = await run_agent(agent)
    assert result.response.id == "response-2"
    observations = [item.output for item in result.response.output if item.type == "function_call_output"]
    assert len(observations) == 1
    assert ("Invalid tool call arguments" if malformed else "definite error") in observations[0]
    assert sum(call["url_path"] == "/step" for call in calls) == (0 if malformed else 1)


@pytest.mark.parametrize("failed_hop", ["/seed_session", "/step"])
async def test_ambiguous_mutation_is_single_attempt_and_never_finishes_a_successful_result(monkeypatch, failed_hop):
    agent, calls = make_agent(failure=failed_hop)
    completed = []
    original = ContextManagedResponsesClient.finish

    def finish(client, *args, **kwargs):
        completed.append(True)
        return original(client, *args, **kwargs)

    monkeypatch.setattr(ContextManagedResponsesClient, "finish", finish)
    with pytest.raises(ConnectionError, match="lost acknowledgement"):
        await run_agent(agent)
    assert sum(call["url_path"] == failed_hop for call in calls) == 1
    assert not completed
    assert all(call["url_path"] != "/verify" for call in calls)


async def test_reasoning_only_response_terminates_like_simple_agent():
    agent, calls = make_agent(
        responses=[answer(1, output=[reasoning(1)]), answer(2, output=[tool_call()])], config={"max_steps": 2}
    )
    result = await run_agent(agent)
    assert "context_compaction_result" not in result.model_dump()
    assert result.response.id == "response-1"
    assert len(result.response.output) == 1
    assert sum(call["url_path"] == "/step" for call in calls) == 0


async def test_max_output_tokens_stops_before_tools_and_remains_normal_termination():
    agent, calls = make_agent(responses=[answer(1, output=[tool_call()], incomplete={"reason": "max_output_tokens"})])
    result = await run_agent(agent)
    assert result.response.incomplete_details.reason == "max_output_tokens"
    assert all(call["url_path"] != "/step" for call in calls)


async def test_skip_verification_uses_configured_reward_and_same_capture_result():
    agent, calls = make_agent(config={"skip_verification": True, "skip_verification_reward": 0.3})
    result = await run_agent(agent)
    assert result.reward == 0.3 and result.verification_skipped is True
    assert result.response.id == "response-2"
    assert all(call["url_path"] != "/verify" for call in calls)
    assert calls[-1]["url_path"] == "/close_session"
    assert calls[-1]["cookies"] == {"upstream": "kept", "resource_session": "advanced", "model_session": "model"}
    assert calls[-1]["json"]["episode_id"] == {"rollout_id": "dispatch_g0", "attempt": 0}


@pytest.mark.parametrize("missing", ["capture", "identity", "invalid_identity"])
async def test_missing_capture_configuration_or_identity_rejects_before_seed_mutation(missing):
    agent, calls = make_agent()
    body = run_body()
    if missing == "capture":
        agent.server_client.global_config_dict = {}
    elif missing == "identity":
        body.capture_rollout_id = None
    else:
        body.capture_rollout_id = "/invalid"
    with pytest.raises(
        ValueError, match="requires training token capture|framework logical rollout|capture attempt ID|_ng_rollout_id"
    ):
        await agent.run(MagicMock(cookies={}), body)
    assert not calls


def test_registered_http_run_returns_ordinary_result_without_cc_contract(monkeypatch):
    agent, calls = make_agent(responses=[answer(1)])
    monkeypatch.setattr(type(agent), "get_session_middleware_key", lambda _: "test-secret")
    with TestClient(agent.setup_webserver()) as client:
        response = client.post(
            "/run",
            json={
                "responses_create_params": {"input": "task"},
                "_ng_rollout_id": "dispatch_g0",
            },
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "context_compaction_result" not in payload
    assert "context_compaction_result" not in payload["response"]
    assert payload["response"]["id"] == "response-1"
    assert all(call["_resend_after_disconnect"] is False for call in calls)


@pytest.mark.parametrize(
    "history,resolution,refused",
    [
        ({"enabled": True, "policy": {"type": "recency", "config": {"images": {"enabled": True}}}}, None, True),
        (
            {"enabled": True, "policy": {"type": "recency", "config": {"images": {"enabled": True}}}},
            "fingerprint",
            True,
        ),
        ({"guards": {"max_total_tokens": 100}}, "fingerprint", True),
        ({"guards": {"max_total_tokens": 100}}, "source_history", False),
        ({"enabled": True}, "fingerprint", False),
        (
            {"enabled": False, "policy": {"type": "recency", "config": {"images": {"enabled": True}}}},
            "fingerprint",
            False,
        ),
        (
            {"enabled": True, "policy": {"type": "recency", "config": {"images": {"enabled": True}}}},
            "source_history",
            False,
        ),
    ],
)
async def test_rewriting_policy_or_token_guard_requires_source_history(history, resolution, refused):
    agent, calls = make_agent(config={"context_history": history})
    capture = {"enabled": True} | ({"parent_resolution": resolution} if resolution else {})
    agent.server_client.global_config_dict = {"token_id_capture": capture}
    if refused:
        with pytest.raises(ValueError, match="parent_resolution=source_history"):
            await run_agent(agent)
        assert calls == []
    else:
        assert (await run_agent(agent)).reward == 0.75


def test_agent_rejects_a_model_call_budget_shorter_than_its_step_limit():
    with pytest.raises(ValueError, match="max_steps.*max_model_calls"):
        make_agent(config={"max_steps": 3, "context_history": {"max_model_calls": 2}})


async def test_equal_step_and_call_budgets_finish_and_verify():
    agent, calls = make_agent(
        responses=[
            answer(1, output=[tool_call()]),
            answer(2, output=[tool_call() | {"id": "function-2", "call_id": "tool-2"}]),
        ],
        config={"max_steps": 2, "context_history": {"max_model_calls": 2}},
    )
    assert (await run_agent(agent)).reward == 0.75
    assert sum(call["url_path"].endswith("/v1/responses") for call in calls) == 2
    assert calls[-1]["url_path"] == "/verify"


async def test_a_run_ended_by_max_steps_is_recorded_as_scored_despite_failure(monkeypatch):
    import responses_api_agents.simple_agent_with_compaction.app as agent_module

    recorded = []
    monkeypatch.setattr(agent_module, "observe_scored_despite_failure", lambda **kwargs: recorded.append(kwargs))
    agent, calls = make_agent(
        responses=[
            answer(1, output=[tool_call()]),
            answer(2, output=[tool_call() | {"id": "function-2", "call_id": "tool-2"}]),
        ],
        config={"max_steps": 2, "context_history": {"max_model_calls": 2}},
    )

    assert (await run_agent(agent)).reward == 0.75  # the reward and verification are as before
    assert calls[-1]["url_path"] == "/verify"
    assert [(call["failure_kind"], call["stage"]) for call in recorded] == [("agent_limit", "agent")]
    assert "max_steps (2)" in recorded[0]["failure_reason"]


async def test_a_run_that_finishes_before_max_steps_is_not_recorded(monkeypatch):
    import responses_api_agents.simple_agent_with_compaction.app as agent_module

    recorded = []
    monkeypatch.setattr(agent_module, "observe_scored_despite_failure", lambda **kwargs: recorded.append(kwargs))
    agent, _ = make_agent(
        responses=[answer(1, output=[tool_call()]), answer(2)],
        config={"max_steps": 2, "context_history": {"max_model_calls": 2}},
    )

    assert (await run_agent(agent)).reward == 0.75
    assert recorded == []


async def test_skip_verification_closes_seeded_session_and_keeps_concurrent_session_open():
    server = MagicMock(
        spec=ServerClient,
        global_config_dict={"token_id_capture": {"enabled": True, "parent_resolution": "source_history"}},
    )
    open_sessions: dict[str, str] = {}
    closes: list[dict] = []
    next_id = 0
    both_seeded = asyncio.Event()
    second_waiting = asyncio.Event()
    release_second = asyncio.Event()

    async def post(**kwargs):
        nonlocal next_id
        path = kwargs["url_path"]
        if path == "/seed_session":
            next_id += 1
            sid = f"compact-sid-{next_id}"
            cookie_val = f"compact-cookie-{next_id}"
            open_sessions[sid] = cookie_val
            if len(open_sessions) == 2:
                both_seeded.set()
            return http_response({"resources_session_id": sid}, cookies={"resource_session": cookie_val})
        if path.endswith("/v1/responses"):
            await both_seeded.wait()
            if "/rollout_2/" in path:
                second_waiting.set()
                await release_second.wait()
            return http_response(answer(1).model_dump(mode="json") | {"id": f"resp-{path}"})
        if path == "/close_session":
            closes.append({"json": kwargs["json"], "cookies": dict(kwargs.get("cookies") or {})})
            sid = kwargs["json"]["resources_session_id"]
            assert open_sessions.get(sid) == (kwargs.get("cookies") or {}).get("resource_session")
            del open_sessions[sid]
            return http_response({"resources_session_id": sid})
        raise AssertionError(f"Unexpected path {path}")

    server.post = AsyncMock(side_effect=post)
    agent = SimpleAgentWithCompaction(
        config=SimpleAgentWithCompactionConfig.model_validate(
            {
                "host": "127.0.0.1",
                "port": 8080,
                "entrypoint": "",
                "name": "simple",
                "model_server": {"type": "responses_api_models", "name": "policy"},
                "resources_server": {"type": "resources_servers", "name": "resources"},
                "max_steps": 5,
                "skip_verification": True,
                "skip_verification_reward": 0.45,
            }
        ),
        server_client=server,
    )
    body_1 = SimpleAgentWithCompactionRunRequest.model_validate(
        {"responses_create_params": {"input": "t1"}, "_ng_rollout_id": "rollout_1"}
    )
    body_2 = SimpleAgentWithCompactionRunRequest.model_validate(
        {"responses_create_params": {"input": "t2"}, "_ng_rollout_id": "rollout_2"}
    )

    task_1 = asyncio.create_task(agent.run(MagicMock(cookies={}), body_1))
    task_2 = asyncio.create_task(agent.run(MagicMock(cookies={}), body_2))

    await asyncio.wait_for(second_waiting.wait(), timeout=5)
    result_1 = await asyncio.wait_for(task_1, timeout=5)

    assert result_1.reward == 0.45 and result_1.verification_skipped is True
    assert len(closes) == 1
    assert closes[0]["json"]["episode_id"] == {"rollout_id": "rollout_1", "attempt": 0}
    assert len(open_sessions) == 1
    assert closes[0]["json"]["resources_session_id"] not in open_sessions

    release_second.set()
    result_2 = await asyncio.wait_for(task_2, timeout=5)

    assert result_2.reward == 0.45 and result_2.verification_skipped is True
    assert open_sessions == {}
    assert len(closes) == 2
    assert closes[1]["json"]["episode_id"] == {"rollout_id": "rollout_2", "attempt": 0}
    assert closes[0]["json"]["resources_session_id"] != closes[1]["json"]["resources_session_id"]
    assert closes[0]["cookies"] != closes[1]["cookies"]


@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_run_closes_seeded_session_on_error_and_cancellation(error_type, close_fails):
    server = MagicMock(
        spec=ServerClient,
        global_config_dict={"token_id_capture": {"enabled": True, "parent_resolution": "source_history"}},
    )
    closes: list[dict] = []
    started = asyncio.Event()

    async def post(**kwargs):
        path = kwargs["url_path"]
        if path == "/seed_session":
            return http_response({"resources_session_id": "compact-err-sid"}, cookies={"resource_session": "seeded"})
        if path.endswith("/v1/responses"):
            if error_type is asyncio.CancelledError:
                started.set()
                await asyncio.Event().wait()
            raise RuntimeError("model failed")
        if path == "/close_session":
            closes.append({"json": kwargs["json"], "cookies": dict(kwargs.get("cookies") or {})})
            if close_fails:
                raise ConnectionError("close failed")
            return http_response({"resources_session_id": kwargs["json"]["resources_session_id"]})
        raise AssertionError(f"Unexpected path {path}")

    server.post = AsyncMock(side_effect=post)
    agent = SimpleAgentWithCompaction(
        config=SimpleAgentWithCompactionConfig.model_validate(
            {
                "host": "127.0.0.1",
                "port": 8080,
                "entrypoint": "",
                "name": "simple",
                "model_server": {"type": "responses_api_models", "name": "policy"},
                "resources_server": {"type": "resources_servers", "name": "resources"},
                "max_steps": 5,
                "skip_verification": True,
            }
        ),
        server_client=server,
    )

    if error_type is asyncio.CancelledError:
        task = asyncio.create_task(run_agent(agent))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="model failed"):
            await run_agent(agent)

    assert closes == [
        {
            "json": {
                "resources_session_id": "compact-err-sid",
                "episode_id": {"rollout_id": "dispatch_g0", "attempt": 0},
            },
            "cookies": {"upstream": "kept", "resource_session": "seeded"},
        }
    ]
