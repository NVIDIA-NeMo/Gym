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

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image
from starlette.responses import Response

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from resources_servers.image_tools import (
    has_malformed_image_tool_markup,
)
from responses_api_agents.image_tools_agent.app import (
    ImageToolsAgent,
    ImageToolsAgentConfig,
    ImageToolsAgentRunRequest,
)


class _FakeClientResponse:
    def __init__(self, payload: dict[str, Any], cookies: dict[str, str] | None = None):
        self.payload = payload
        self.cookies = cookies or {}
        self.ok = True

    async def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def _assistant_response(
    *,
    response_id: str,
    text: str,
    prompt_token_ids: list[int],
    generation_token_ids: list[int],
) -> dict[str, Any]:
    return {
        "id": response_id,
        "created_at": 1,
        "model": "unit-model",
        "object": "response",
        "output": [
            {
                "id": f"{response_id}-message",
                "content": [
                    {
                        "annotations": [],
                        "text": text,
                        "type": "output_text",
                    }
                ],
                "role": "assistant",
                "status": "completed",
                "type": "message",
                "prompt_token_ids": prompt_token_ids,
                "generation_token_ids": generation_token_ids,
                "generation_log_probs": [-0.1] * len(generation_token_ids),
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _base_verify_response(request_body: dict[str, Any], reward: float) -> dict[str, Any]:
    return {
        "responses_create_params": request_body["responses_create_params"],
        "response": request_body["response"],
        "reward": reward,
    }


def test_image_tool_markup_validation_allows_clean_xml() -> None:
    text = (
        "<tool_call><function=image_zoom_in_tool>"
        "<parameter=bbox_2d>[0, 0, 500, 500]</parameter>"
        "<parameter=label>upper left</parameter>"
        "<parameter=img_idx>0</parameter>"
        "</function></tool_call>"
    )

    assert not has_malformed_image_tool_markup(text)


def test_image_tool_markup_validation_rejects_nested_or_extra_tags() -> None:
    text = (
        "<tool_call><function=image_zoom_in_tool>"
        "<parameter=bbox_2d>[0, 0, 500, 500]</parameter>"
        "<parameter=label>bad\n</think>\n<tool_call>"
        "<function=image_zoom_in_tool>"
        "<parameter=bbox_2d>[10, 10, 100, 100]</parameter>"
        "<parameter=label>nested</parameter>"
        "<parameter=img_idx>0</parameter>"
        "</function></tool_call>"
    )

    assert has_malformed_image_tool_markup(text)


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["run", "responses"])
@pytest.mark.parametrize(
    ("capture_mode", "model_url_path"),
    [
        ("off", "/v1/responses"),
        ("evaluation", "/ng-rollout/test-rollout/v1/responses"),
        ("training", "/ng-rollout/test-rollout/training-token-capture/v1/responses"),
    ],
)
@pytest.mark.parametrize(
    "base_reward,expected_reward",
    [(0.0, 0.02), (0.5, 0.52), (0.99, 1.0), (1.0, 1.0)],
)
async def test_image_tools_agent_runs_tool_loop_and_delegates_reward(
    tmp_path: Path,
    entrypoint: str,
    capture_mode: str,
    model_url_path: str,
    base_reward: float,
    expected_reward: float,
) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (256, 192), color=(120, 80, 40)).save(image_path)

    config = ImageToolsAgentConfig(
        host="localhost",
        port=10001,
        entrypoint="app.py",
        name="image_tools_simple_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        resource_servers_by_agent={
            "string_match_simple_agent": ResourcesServerRef(
                type="resources_servers",
                name="string_match",
            )
        },
        crop_dir=str(tmp_path / "crops"),
        crop_format="jpeg",
        crop_min_pixels=262144,
        crop_max_pixels=1048576,
        tool_success_reward=0.02,
        tool_success_reward_cap=0.05,
    )

    tool_text = (
        "<tool_call><function=image_zoom_in_tool>"
        "<parameter=bbox_2d>[0, 0, 500, 500]</parameter>"
        "<parameter=label>upper left</parameter>"
        "<parameter=img_idx>0</parameter>"
        "</function></tool_call>"
    )
    final_text = "The answer is car."

    server_client_post = AsyncMock()

    async def _post_side_effect(*, server_name: str, url_path: str, **kwargs: Any):
        if url_path == "/seed_session":
            assert server_name == "string_match"
            return _FakeClientResponse({})
        if server_name == "policy_model" and url_path == model_url_path:
            model_calls = [
                call for call in server_client_post.await_args_list if call.kwargs["server_name"] == "policy_model"
            ]
            if len(model_calls) == 1:
                request = kwargs["json"]
                extra_body = json.loads(request.metadata["extra_body"])
                assert extra_body["stop"] == ["</tool_call>"]
                assert extra_body["include_stop_str_in_output"] is True
                return _FakeClientResponse(
                    _assistant_response(
                        response_id="tool",
                        text=tool_text,
                        prompt_token_ids=[1, 2, 3],
                        generation_token_ids=[10, 11, 12],
                    )
                )
            request = kwargs["json"]
            assert len(request.input) == 4
            assert request.input[-2].role == "assistant"
            assert request.input[-1].role == "user"
            return _FakeClientResponse(
                _assistant_response(
                    response_id="final",
                    text=final_text,
                    prompt_token_ids=[1, 2, 3, 10, 11, 12, 20],
                    generation_token_ids=[30, 31],
                )
            )
        if server_name == "string_match" and url_path == "/verify":
            verify_payload = kwargs["json"]
            assert len(verify_payload["response"]["output"]) == 1
            assert verify_payload["response"]["output"][0]["content"][0]["text"] == final_text
            return _FakeClientResponse(_base_verify_response(kwargs["json"], reward=base_reward))
        raise AssertionError(f"Unexpected call: {server_name} {url_path}")

    server_client_post.side_effect = _post_side_effect
    server_client = MagicMock(spec=ServerClient)
    server_client.post = server_client_post
    server_client.global_config_dict = {
        "token_id_capture": {"enabled": capture_mode == "training", "all_agents": True},
        "observability_enabled": capture_mode == "evaluation",
    }

    agent = ImageToolsAgent(config=config, server_client=server_client)
    body = ImageToolsAgentRunRequest.model_validate(
        {
            "_ng_rollout_id": "test-rollout",
            "image_tools_base_agent_ref": {
                "type": "responses_api_agents",
                "name": "string_match_simple_agent",
            },
            "responses_create_params": {
                "input": [
                    {
                        "role": "system",
                        "content": "Use the image zoom tool if needed.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "What object is shown?"},
                            {
                                "type": "input_image",
                                "image_url": str(image_path),
                                "detail": "auto",
                            },
                        ],
                    },
                ],
            },
        }
    )
    if entrypoint == "responses":
        request = SimpleNamespace(
            cookies={},
            path_params={"rollout_id": "test-rollout"} if capture_mode != "off" else {},
            url=SimpleNamespace(path=model_url_path),
        )
        result = await agent.responses(request=request, response=Response(), body=body.responses_create_params)
        assert len(result.output) == 3
        assert server_client_post.await_count == 2
        return

    result = await agent.run(SimpleNamespace(cookies={}), body)
    payload = result.model_dump(mode="json")
    assert payload["base_reward"] == base_reward
    assert payload["image_tools_aux_reward"] == 0.02
    assert payload["reward"] == pytest.approx(expected_reward)
    assert payload["image_tools_call_count"] == 1
    assert payload["image_tools_error_count"] == 0
    assert len(payload["image_tools_output_paths"]) == 1
    assert Path(payload["image_tools_output_paths"][0]).exists()
    # Generation 0 produced no images; generation 1 carries the crop the tool wrote.
    assert payload["image_tools_generation_image_paths"][0] == []
    assert payload["image_tools_generation_image_paths"][1] == payload["image_tools_output_paths"]
    assert payload["image_tools_base_agent_ref"]["name"] == "string_match_simple_agent"

    output = payload["response"]["output"]
    assert len(output) == 3
    assert output[0]["role"] == "assistant"
    assert output[1]["role"] == "user"
    assert output[2]["role"] == "assistant"
    assert server_client_post.await_count == 4


def _usage(input_tokens: int, cached: int | None, output_tokens: int, reasoning: int | None) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": input_tokens + output_tokens,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_usage", "expected"),
    [
        (_usage(200, 80, 20, 6), _usage(300, 120, 30, 10)),
        # A call whose provider reported no details makes the summed details unknown, not 0.
        (_usage(200, None, 20, None), _usage(300, None, 30, None)),
    ],
)
async def test_image_tools_agent_sums_usage_and_details_across_calls(
    tmp_path: Path, second_usage: dict[str, Any], expected: dict[str, Any]
) -> None:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (256, 192), color=(120, 80, 40)).save(image_path)
    config = ImageToolsAgentConfig(
        host="localhost",
        port=10001,
        entrypoint="app.py",
        name="image_tools_simple_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        resource_servers_by_agent={
            "string_match_simple_agent": ResourcesServerRef(type="resources_servers", name="string_match")
        },
        crop_dir=str(tmp_path / "crops"),
        crop_format="jpeg",
        crop_min_pixels=262144,
        crop_max_pixels=1048576,
    )
    tool_text = (
        "<tool_call><function=image_zoom_in_tool>"
        "<parameter=bbox_2d>[0, 0, 500, 500]</parameter>"
        "<parameter=label>upper left</parameter>"
        "<parameter=img_idx>0</parameter>"
        "</function></tool_call>"
    )
    turns = iter(
        [
            _assistant_response(response_id="tool", text=tool_text, prompt_token_ids=[1], generation_token_ids=[2])
            | {"usage": _usage(100, 40, 10, 4)},
            _assistant_response(
                response_id="final", text="The answer is car.", prompt_token_ids=[3], generation_token_ids=[4]
            )
            | {"usage": second_usage},
        ]
    )
    server_client = MagicMock(spec=ServerClient)
    server_client.post = AsyncMock(side_effect=lambda **kwargs: _FakeClientResponse(next(turns)))
    server_client.global_config_dict = {
        "token_id_capture": {"enabled": False, "all_agents": True},
        "observability_enabled": False,
    }
    agent = ImageToolsAgent(config=config, server_client=server_client)
    body = ImageToolsAgentRunRequest.model_validate(
        {
            "responses_create_params": {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "What object is shown?"},
                            {"type": "input_image", "image_url": str(image_path), "detail": "auto"},
                        ],
                    }
                ],
            },
        }
    )
    request = SimpleNamespace(cookies={}, path_params={}, url=SimpleNamespace(path="/v1/responses"))

    result = await agent.responses(request=request, response=Response(), body=body.responses_create_params)

    assert server_client.post.await_count == 2
    expected = expected | {"input_tokens_details": expected["input_tokens_details"] | {"cache_write_tokens": None}}
    assert result.usage.model_dump(mode="json") == expected
