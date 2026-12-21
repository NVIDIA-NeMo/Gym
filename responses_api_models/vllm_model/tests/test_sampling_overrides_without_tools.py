# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""``sampling_overrides_without_tools``: the pins of a request that carries no tools."""

import logging
from typing import Any
from unittest.mock import MagicMock

from pytest import mark, raises

from nemo_gym.client import ServerClient
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


TOOL = {"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}
MESSAGES = [{"role": "user", "content": "hi"}]
# Pins sized for an agent's turns, and the ones a call without tools gets in their place.
TURN_PINS = {"reasoning_effort": "high", "max_tokens": 128000, "temperature": 1.0}
SIDE_CALL_PINS = {"reasoning_effort": "medium"}


def _server(
    overrides: dict[str, Any] | None,
    without_tools: dict[str, Any] | None,
    *,
    global_config: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VLLMModel:
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8081,
        base_url="http://api.openai.com/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy_model",
        entrypoint="",
        name="policy",
        return_token_id_information=False,
        uses_reasoning_parser=False,
        sampling_overrides=overrides,
        sampling_overrides_without_tools=without_tools,
        **kwargs,
    )
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict=global_config or {}))


def _chat(server: VLLMModel, **request: Any) -> dict[str, Any]:
    return server._preprocess_chat_completion_create_params(MagicMock(), {"messages": list(MESSAGES), **request})


def test_unset_every_request_gets_sampling_overrides() -> None:
    server = _server(TURN_PINS, None)
    for request in ({}, {"tools": [TOOL]}):
        out = _chat(server, max_completion_tokens=16000, reasoning_effort="low", **request)
        assert out["reasoning_effort"] == "high"
        assert out["max_tokens"] == 128000
        assert "max_completion_tokens" not in out


def test_a_request_without_tools_gets_its_own_pins_and_keeps_what_they_leave_out() -> None:
    server = _server(TURN_PINS, SIDE_CALL_PINS)
    out = _chat(server, max_completion_tokens=16000, reasoning_effort="low", temperature=0.2)
    assert out["reasoning_effort"] == "medium"
    # Not pinned for such a call: the request's own limit and temperature stay, and no turn pin is added.
    assert out["max_completion_tokens"] == 16000
    assert "max_tokens" not in out
    assert out["temperature"] == 0.2


def test_a_request_with_tools_still_gets_sampling_overrides() -> None:
    server = _server(TURN_PINS, SIDE_CALL_PINS)
    out = _chat(server, tools=[TOOL], max_completion_tokens=16000, reasoning_effort="low", temperature=0.2)
    assert out["reasoning_effort"] == "high"
    assert out["max_tokens"] == 128000
    assert "max_completion_tokens" not in out
    assert out["temperature"] == 1.0


@mark.parametrize("tools", [[], None])
def test_empty_or_null_tools_count_as_no_tools(tools: list | None) -> None:
    server = _server(TURN_PINS, SIDE_CALL_PINS)
    out = server._apply_sampling_overrides({"tools": tools, "max_tokens": 500}, api="chat")
    assert out["reasoning_effort"] == "medium"
    assert out["max_tokens"] == 500


def test_an_empty_set_leaves_a_request_without_tools_as_the_caller_sent_it() -> None:
    server = _server(TURN_PINS, {})
    body = {"max_tokens": 500, "reasoning_effort": "low"}
    assert server._apply_sampling_overrides(dict(body), api="chat") == body
    assert server._apply_sampling_overrides({"tools": [TOOL]}, api="chat")["reasoning_effort"] == "high"


def test_the_set_applies_without_sampling_overrides() -> None:
    server = _server(None, {"max_tokens": 4096, "temperature": None})
    without = _chat(server, max_completion_tokens=16000, temperature=0.2)
    assert without["max_tokens"] == 4096
    assert "max_completion_tokens" not in without
    assert "temperature" not in without
    with_tools = _chat(server, tools=[TOOL], max_completion_tokens=16000, temperature=0.2)
    assert with_tools["max_completion_tokens"] == 16000
    assert with_tools["temperature"] == 0.2


@mark.parametrize("api, limit_name", [("chat", "max_tokens"), ("responses", "max_output_tokens")])
def test_the_set_follows_the_limit_rules_of_sampling_overrides(api: str, limit_name: str) -> None:
    server = _server(TURN_PINS, {"max_tokens": 4096})
    body = {"max_tokens": 500, "max_completion_tokens": 500, "max_output_tokens": 500}
    assert server._apply_sampling_overrides(body, api=api) == {limit_name: 4096}


def test_the_completions_path_reads_the_tools_of_the_chat_request() -> None:
    """``/v1/completions`` renders the tools into the prompt, so its body no longer says whether there were any."""
    server = _server(TURN_PINS, SIDE_CALL_PINS, use_completions_api=True)
    without = server._build_completion_body_from_chat_body({"messages": [], "max_tokens": 500}, "hi")
    assert without["reasoning_effort"] == "medium"
    assert without["max_tokens"] == 500
    with_tools = server._build_completion_body_from_chat_body(
        {"messages": [], "max_tokens": 500, "tools": [TOOL]}, "hi"
    )
    assert with_tools["reasoning_effort"] == "high"
    assert with_tools["max_tokens"] == 128000


def test_startup_logs_both_sets_and_warns_on_mismatched_limits(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="nemo_gym.vllm_model"):
        _server(TURN_PINS, {"max_tokens": 100, "max_completion_tokens": 200})
    assert "pins sampling on every request to the engine" in caplog.text
    assert "pins sampling on a request without tools to these values instead" in caplog.text
    assert "every endpoint sends max_completion_tokens=200" in caplog.text


def test_a_trained_agents_server_cannot_pin_sampling_for_requests_without_tools() -> None:
    global_config = {
        "policy": {"responses_api_models": {"vllm_model": {}}},
        "model_call_sampling": {"required_model_servers": ["policy"]},
    }
    with raises(ValueError, match=r"cannot set sampling_overrides \['temperature'\]"):
        _server(None, {"temperature": 1.0}, global_config=global_config)
    # Pins that only choose what the engine reports stay allowed, as in ``sampling_overrides``.
    _server(None, {"logprobs": True}, global_config=global_config)
