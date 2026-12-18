# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
from copy import deepcopy
from inspect import signature
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientConnectorError, ClientSession, ClientTimeout, ServerDisconnectedError
from omegaconf import DictConfig

import nemo_gym.client.http_client
from nemo_gym.agents.context_management.client import ContextGuardRejected, ContextManagedResponsesClient
from nemo_gym.agents.context_management.config import ContextHistoryConfig
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig, ModelServerRef
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming


def answer(index, *, output=None, incomplete=None):
    return NeMoGymResponse(
        id=f"response-{index}",
        created_at=0,
        error=None,
        incomplete_details=incomplete,
        instructions=None,
        metadata=None,
        model="test",
        object="response",
        parallel_tool_calls=True,
        temperature=None,
        tool_choice="auto",
        tools=[],
        top_p=None,
        output=output
        if output is not None
        else [
            {
                "id": f"message-{index}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": f"answer {index}", "annotations": []}],
            }
        ],
    )


def http_response(payload, *, content=None, cookies=None, status=200):
    response = MagicMock(ok=status < 400, status=status, cookies=cookies or {})
    response.read = AsyncMock(return_value=json.dumps(payload).encode())
    response.content.read = AsyncMock(return_value=(content if content is not None else json.dumps(payload)).encode())
    return response


def observation(image, text="observation"):
    return {
        "role": "user",
        "type": "message",
        "content": [
            {"type": "input_image", "image_url": f"https://example.invalid/{image}.png", "detail": "auto"},
            {"type": "input_text", "text": text},
        ],
    }


def reasoning(index):
    return {
        "id": f"reason-{index}",
        "type": "reasoning",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": f"private {index}"}],
    }


def make_client(*, config=None, request=None, responses=None, seed=()):
    transport = MagicMock(spec=ServerClient)
    queue = list(responses or [answer(index) for index in range(1, 101)])
    calls = []

    async def post(**kwargs):
        calls.append(deepcopy(kwargs))
        if kwargs["url_path"].endswith("/measure"):
            return http_response({"prompt_token_count": 10})
        return http_response(queue.pop(0).model_dump(mode="json"), cookies={"model_session": "kept"})

    transport.post = AsyncMock(side_effect=post)
    initial = request or NeMoGymResponseCreateParamsNonStreaming(input="task", max_output_tokens=8)
    client = ContextManagedResponsesClient(
        server_client=transport,
        model_server=ModelServerRef(name="policy", type="responses_api_models"),
        logical_rollout_id="group_g0",
        config=config or ContextHistoryConfig(),
        initial_request=initial,
        seed_observations=seed,
    )
    return client, transport, calls, initial


async def test_identity_and_full_history_adapter_share_selected_parent_state():
    explicit, _, explicit_calls, initial = make_client()
    full, _, full_calls, _ = make_client(request=initial)
    first = await explicit.create()
    assert (await full.create(initial)).id == first.id
    observation_item = {"type": "function_call_output", "call_id": "call-1", "output": "observed"}
    explicit.append_observation([observation_item])
    second = await explicit.create()
    full_body = NeMoGymResponseCreateParamsNonStreaming(
        **(
            initial.model_dump()
            | {
                "input": [
                    {"role": "user", "content": "task", "type": "message"},
                    *first.output,
                    observation_item,
                ]
            }
        )
    )
    second_full = await full.create(full_body)
    explicit.finish(second)
    full.finish(second_full)
    assert NeMoGymResponse.model_validate(second.model_dump() | {"output": explicit.output_items}).output == (
        NeMoGymResponse.model_validate(second_full.model_dump() | {"output": full.output_items}).output
    )
    assert [call["json"].model_dump() for call in explicit_calls] == [call["json"].model_dump() for call in full_calls]
    assert all("x-nemo-gym-capture-parent" not in call.get("headers", {}) for call in full_calls)
    assert all(call["_resend_after_disconnect"] is False for call in full_calls)
    assert all("/group_g0/training-token-capture/v1/responses" in call["url_path"] for call in full_calls)


async def test_full_history_adapter_accepts_original_source_after_policy_compaction():
    config = ContextHistoryConfig.model_validate(
        {
            "enabled": True,
            "policy": {"type": "recency", "config": {"images": {"enabled": True, "keep_last_groups": 1}}},
        }
    )
    client, _, calls, initial = make_client(config=config, seed=[observation("seed")])
    first = await client.create()
    full_history = [{"role": "user", "type": "message", "content": "task"}, observation("seed"), *first.output]
    full_history.append(observation("next"))
    second = await client.create(
        NeMoGymResponseCreateParamsNonStreaming.model_validate(initial.model_dump() | {"input": full_history})
    )
    full_history.extend([*second.output, observation("newest")])
    third = await client.create(
        NeMoGymResponseCreateParamsNonStreaming.model_validate(initial.model_dump() | {"input": full_history})
    )
    client.finish(third)
    assert [item["id"] for item in client.output_items if item.get("role") == "assistant"] == [
        first.output[0].id,
        second.output[0].id,
        third.output[0].id,
    ]
    assert "seed.png" not in calls[-1]["json"].model_dump_json()
    assert "newest.png" in calls[-1]["json"].model_dump_json()


@pytest.mark.parametrize("measure", [False, True])
@pytest.mark.parametrize("failure", [None, "connect", "disconnect"])
async def test_context_client_uses_real_transport_retry_controls(monkeypatch, measure, failure):
    transport = ServerClient(
        head_server_config=BaseServerConfig(host="head", port=11000),
        global_config_dict=DictConfig(
            {"policy": {"responses_api_models": {"vllm_model": {"host": "model", "port": 9000}}}}
        ),
    )
    calls = []

    async def send(*, method, url, **kwargs):
        # Exercise the real client/retry stack and aiohttp's accepted arguments.
        signature(ClientSession._request).bind(None, method, url, **kwargs)
        calls.append(url)
        if len(calls) == 1:
            if failure == "connect":
                raise ClientConnectorError(MagicMock(), ConnectionRefusedError("not sent"))
            if failure == "disconnect":
                raise ServerDisconnectedError("delivery unknown")
        payload = {"prompt_token_count": 10} if url.endswith("/measure") else answer(1).model_dump(mode="json")
        return http_response(payload)

    monkeypatch.setattr(
        nemo_gym.client.http_client,
        "get_global_aiohttp_client",
        lambda: MagicMock(request=send, timeout=ClientTimeout()),
    )
    client = ContextManagedResponsesClient(
        server_client=transport,
        model_server=ModelServerRef(name="policy", type="responses_api_models"),
        logical_rollout_id="group_g0",
        config=ContextHistoryConfig(guards={"max_total_tokens": 100} if measure else {}),
        initial_request=NeMoGymResponseCreateParamsNonStreaming(input="task"),
    )
    if failure == "disconnect":
        with pytest.raises(ServerDisconnectedError):
            await asyncio.wait_for(client.create(), timeout=2)
        assert len(calls) == 1
    else:
        assert (await asyncio.wait_for(client.create(), timeout=2)).id == "response-1"
        assert len(calls) == 1 + int(measure) + int(failure == "connect")


async def test_measurement_and_generation_use_same_history_without_parent_hint():
    client, _, calls, _ = make_client(config=ContextHistoryConfig(guards={"max_total_tokens": 100}))
    await client.create()
    client.append_observation([{"role": "user", "content": "next"}])
    final = await client.create()
    client.finish(final)
    assert len(calls) == 4
    for measurement, generation in zip(calls[::2], calls[1::2], strict=True):
        assert measurement["url_path"].endswith("/measure")
        assert generation["url_path"].endswith("/v1/responses")
        assert measurement["url_path"] == generation["url_path"].removesuffix("/v1/responses") + "/context/measure"
        assert measurement["json"] == generation["json"]
        assert "x-nemo-gym-capture-parent" not in measurement.get("headers", {})
        assert "x-nemo-gym-capture-parent" not in generation.get("headers", {})


async def test_empty_initial_message_does_not_drop_final_output():
    request = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "type": "message", "content": []}])
    client, _, _, _ = make_client(request=request)
    final = await client.create()
    client.finish(final)
    assert len(client.output_items) == 1
    assert client.output_items[0]["id"] == "message-1"


async def test_retained_image_uses_original_source_and_history_survives_finish():
    client, _, calls, _ = make_client(seed=[observation("A")])
    first = await client.create()
    client.append_observation([observation("B")])
    second = await client.create()
    assert "A.png" in calls[1]["json"].model_dump_json()
    assert "B.png" in calls[1]["json"].model_dump_json()
    history = client.output_items
    assert client.finish(second) is None
    assert client.output_items == history
    assert [item["id"] for item in history if item.get("role") == "assistant"] == [
        first.output[0].id,
        second.output[0].id,
    ]


async def test_initial_guard_rejection_never_generates_or_acknowledges() -> None:
    client, _, calls, _ = make_client(
        config=ContextHistoryConfig(enabled=True, guards={"max_active_images": 0}),
        request=NeMoGymResponseCreateParamsNonStreaming(input=[observation("initial")]),
    )
    history = tuple(client.history.events)
    with pytest.raises(ContextGuardRejected):
        await client.create()
    assert calls == []
    assert tuple(client.history.events) == history
    assert client.controller._completed_view_digest is None
    with pytest.raises(RuntimeError, match="closed"):
        await client.create()
    with pytest.raises(RuntimeError, match="closed"):
        client.finish(answer(1))


@pytest.mark.parametrize("compact", [False, True])
async def test_chunk_guard_admits_only_after_a_sufficient_rewrite(compact: bool) -> None:
    config = {
        "enabled": True,
        "schedule": {"type": "turn_chunked_recency", "actions_per_chunk": 3},
        "guards": {"max_active_images": 1},
    }
    if compact:
        config["policy"] = {"type": "recency", "config": {"images": {"enabled": True, "keep_last_groups": 1}}}
    client, _, calls, _ = make_client(config=ContextHistoryConfig.model_validate(config))
    first = await client.create()
    client.append_observation([observation("a")])
    second = await client.create()
    acknowledged = client.controller._completed_view_digest
    client.append_observation([observation("b")])
    if compact:
        third = await client.create()
        assert third.id == "response-3" and len(calls) == 3
        assert "a.png" not in calls[-1]["json"].model_dump_json()
        assert "b.png" in calls[-1]["json"].model_dump_json()
    else:
        history = tuple(client.history.events)
        with pytest.raises(ContextGuardRejected):
            await client.create()
        assert len(calls) == 2
        assert tuple(client.history.events) == history
        assert client.controller._completed_view_digest == acknowledged
        with pytest.raises(RuntimeError, match="closed"):
            client.finish(second)
    chunk = client.controller.chunk_records[0]
    assert chunk.eligible_action_ids == (first.id, second.id)
    assert chunk.early_close_reason == "guard:active_images"


async def test_only_definite_responses_are_resampled_from_the_accepted_parent():
    client, _, calls, _ = make_client(config=ContextHistoryConfig(max_response_retries=1))
    first = await client.create(select_response=lambda response: response.id != "response-1")
    client.append_observation([{"role": "user", "content": "next"}])
    final = await client.create(select_response=lambda response: response.id != "response-3")
    client.finish(final)
    assert first.id == "response-2"
    assert all("x-nemo-gym-capture-parent" not in call.get("headers", {}) for call in calls)
    assert [item["id"] for item in client.output_items if item.get("role") == "assistant"] == [
        "message-2",
        "message-4",
    ]
    assert "answer 1" not in json.dumps(client.output_items)
    assert "answer 3" not in json.dumps(client.output_items)
    assert calls[0]["json"] == calls[1]["json"]
    assert calls[2]["json"] == calls[3]["json"]
    assert all(call["_resend_after_disconnect"] is False for call in calls)


@pytest.mark.parametrize("accepted_calls", [0, 2])
async def test_finish_rejects_missing_or_nonterminal_accepted_response(accepted_calls):
    client, _, _, _ = make_client()
    for _ in range(accepted_calls):
        await client.create()
    with pytest.raises(ValueError, match="last selected model action"):
        client.finish(answer(1))


async def test_finish_closes_client_and_finalizes_partial_policy_chunk():
    client, _, _, _ = make_client(
        config=ContextHistoryConfig.model_validate(
            {"schedule": {"type": "turn_chunked_recency", "actions_per_chunk": 10}}
        )
    )
    response = await client.create()
    client.finish(response)
    assert client.controller.chunk_records[0].eligible_action_ids == (response.id,)
    assert client.controller.chunk_records[0].early_close_reason == "terminal"
    with pytest.raises(RuntimeError, match="closed"):
        await client.create()
    with pytest.raises(RuntimeError, match="closed"):
        client.append_observation([{"role": "user", "content": "late"}])
    with pytest.raises(RuntimeError, match="closed"):
        client.finish(response)


async def test_reused_accepted_response_id_is_rejected():
    client, _, _, _ = make_client(responses=[answer(1), answer(1)])
    await client.create()
    with pytest.raises(ValueError, match="reused"):
        await client.create()
    assert len(client.output_items) == 1
    with pytest.raises(RuntimeError, match="closed"):
        client.finish(answer(1))


@pytest.mark.parametrize("failure", ["transport", "read"])
async def test_ambiguous_failure_is_not_retried_and_cannot_finish(failure):
    client, transport, _, _ = make_client(config=ContextHistoryConfig(max_response_retries=10))
    if failure == "transport":
        transport.post.side_effect = ConnectionError("ack lost")
    else:
        response = http_response(answer(1).model_dump(mode="json"))
        response.read.side_effect = ConnectionError("ack lost")
        transport.post.side_effect = None
        transport.post.return_value = response
    with pytest.raises(ConnectionError):
        await client.create()
    assert transport.post.await_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        client.finish(answer(1))


@pytest.mark.parametrize("limit", ["retries", "calls"])
async def test_rejected_responses_obey_both_finite_budgets(limit):
    config = ContextHistoryConfig(max_response_retries=1 if limit == "retries" else 10, max_model_calls=2)
    client, transport, _, _ = make_client(config=config)

    async def reject(response):
        return False

    with pytest.raises(RuntimeError, match="resampling budget" if limit == "retries" else "model-call limit"):
        await client.create(select_response=reject)
    assert transport.post.await_count == 2
    assert client.output_items == []
    with pytest.raises(RuntimeError, match="closed"):
        await client.create()
