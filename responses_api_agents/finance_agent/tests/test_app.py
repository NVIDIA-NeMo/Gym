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
"""Tests for Finance Agent (responses_api_agents/finance_agent).

The loop is exercised under both shipped profiles, read from the configs that
ship with the two resource servers rather than restated here, so a profile that
stops parsing or stops setting a required field fails these tests.
"""

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientPayloadError, ClientResponseError
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config import (
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    ModelServerRef,
    ResourcesServerRef,
)
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    RequestFailureLog,
)
from nemo_gym.metrics import compute_aggregate_metrics
from responses_api_agents.finance_agent import app as finance_agent_app
from responses_api_agents.finance_agent.app import (
    FinanceAgent,
    FinanceAgentConfig,
    FinanceAgentRunRequest,
)


_MODEL_SERVER = "model_server"
_RS_SERVER = "resources_server"
_TOOLS = ("sec_filing_search", "edgar_search", "price_history", "slow_search", "fast_search", "submit_final_result")
_INPUT = {
    "input": [{"role": "user", "content": "What was revenue?"}],
    "tools": [{"type": "function", "name": name, "parameters": {}, "strict": False} for name in _TOOLS],
}

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Every server instance of this loop, and the config file declaring it.
_SHIPPED_CONFIGS = {
    "big_finance": _REPO_ROOT / "resources_servers/big_finance/configs/big_finance.yaml",
    "big_finance_benchmark_agent": _REPO_ROOT / "benchmarks/big_finance/config.yaml",
    "finance_agent": _REPO_ROOT / "resources_servers/finance_sec_search/configs/finance_sec_search.yaml",
    "finance_agent_v2": _REPO_ROOT / "resources_servers/finance_agent_v2/configs/finance_agent_v2.yaml",
}

#: Fields with no default, so each profile has to state its own policy.
_POLICY_FIELDS = (
    "no_tool_call_nudge",
    "max_time_seconds",
    "abort_on_tool_error_types",
)
_SHIPPED_LOOP_EXPECTATIONS = {
    "big_finance": ("finish", "concurrent", "error_prefix", ["final_answer"]),
    "big_finance_benchmark_agent": ("finish", "concurrent", "error_prefix", ["final_answer"]),
    "finance_agent": ("nudge", "sequential", "json", ["submit_final_result"]),
    "finance_agent_v2": ("nudge", "sequential", "json", ["submit_final_result"]),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shipped_block(instance: str) -> dict:
    """The agent block as the server starts with it. Resolved rather than read straight from the
    file, because a profile may pull shared fields in through `config_paths`."""
    initial = OmegaConf.merge(
        GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
        {"config_paths": [str(_SHIPPED_CONFIGS[instance])]},
    )
    resolved = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=initial,
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    resolved_instance = resolved.get("agent_map", {}).get(instance, instance)
    return OmegaConf.to_container(
        resolved[resolved_instance]["responses_api_agents"]["finance_agent"],
        resolve=True,
    )


def _shipped_policy(instance: str) -> dict:
    block = _shipped_block(instance)
    return {field: block[field] for field in _POLICY_FIELDS if field in block}


_V1_POLICY = _shipped_policy("finance_agent")
_V2_POLICY = _shipped_policy("finance_agent_v2")


def _make_config(policy: dict | None = None, **overrides) -> FinanceAgentConfig:
    defaults = dict(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="finance_agent",
        resources_server=ResourcesServerRef(type="resources_servers", name=_RS_SERVER),
        model_server=ModelServerRef(type="responses_api_models", name=_MODEL_SERVER),
    )
    defaults.update(_V1_POLICY if policy is None else policy)
    defaults.update(overrides)
    return FinanceAgentConfig(**defaults)


def _v2_config(**overrides) -> FinanceAgentConfig:
    return _make_config(policy=_V2_POLICY, **overrides)


def _make_agent_and_client(config: FinanceAgentConfig | None = None):
    """Create agent + TestClient pair (the canonical test pattern for responses_api_agents)."""
    config = config or _make_config()
    agent = FinanceAgent(config=config, server_client=MagicMock(spec=ServerClient))
    app = agent.setup_webserver()
    client = TestClient(app)
    return agent, client


def _text_response(text: str, resp_id: str = "resp_1") -> dict:
    return {
        "id": resp_id,
        "created_at": 0.0,
        "model": "test",
        "object": "response",
        "output": [
            {
                "id": "msg_1",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _tool_call_response(tool_name: str, arguments: str, call_id: str = "call_1", resp_id: str = "resp_1") -> dict:
    return {
        "id": resp_id,
        "created_at": 0.0,
        "model": "test",
        "object": "response",
        "output": [
            {
                "id": "fc_1",
                "call_id": call_id,
                "name": tool_name,
                "arguments": arguments,
                "type": "function_call",
                "status": "completed",
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _multi_tool_call_response(*calls: tuple[str, str]) -> dict:
    response = _tool_call_response(calls[0][0], "{}", call_id=calls[0][1])
    response["output"] = [
        {
            "id": f"fc_{index}",
            "call_id": call_id,
            "name": name,
            "arguments": "{}",
            "type": "function_call",
            "status": "completed",
        }
        for index, (name, call_id) in enumerate(calls)
    ]
    return response


def _reasoning_response(text: str = "thinking", resp_id: str = "resp_1") -> dict:
    return {
        "id": resp_id,
        "created_at": 0.0,
        "model": "test",
        "object": "response",
        "output": [
            {
                "id": "r1",
                "summary": [{"text": text, "type": "summary_text"}],
                "status": "completed",
                "type": "reasoning",
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _dotjson_mock(*json_responses: dict) -> AsyncMock:
    """Mock for server_client.post return value, matching the pattern used by simple_agent tests.

    Sets up both paths used by the finance agent:
    - .read() → JSON string  (used by get_response_json for model calls)
    - .content.read() → bytes (used by tool-call output path)
    """
    mock = AsyncMock()
    mock.ok = True
    mock.content = MagicMock()
    if len(json_responses) == 1:
        data = json.dumps(json_responses[0])
        mock.read.return_value = data
        mock.content.read = AsyncMock(return_value=data.encode())
    else:
        strings = [json.dumps(r) for r in json_responses]
        mock.read.side_effect = strings
        mock.content.read = AsyncMock(side_effect=[s.encode() for s in strings])
    mock.cookies = MagicMock()
    mock.headers = {}
    return mock


def _route(model_mock, rs_mock):
    def route_post(**kwargs):
        return model_mock if kwargs["server_name"] == _MODEL_SERVER else rs_mock

    return route_post


# What a vllm_model server answers with propagate_context_overflow_errors on: OpenAI's
# envelope around the engine's own sentence.
_PROPAGATED_OVERFLOW = {
    "error": {
        "message": "This model's maximum context length is 8192 tokens. However, your request has 9000 input tokens.",
        "type": "invalid_request_error",
        "param": None,
        "code": "context_length_exceeded",
    }
}


def _http_error(status: int) -> ClientResponseError:
    return ClientResponseError(
        request_info=MagicMock(
            url="http://model/v1/responses", real_url="http://model/v1/responses", method="POST", headers={}
        ),
        history=(),
        status=status,
        message="Bad Request",
    )


def _length_cut_reply(output_tokens: int) -> dict:
    """A reply the engine stopped for length after generating ``output_tokens``."""
    return _text_response("partial") | {
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {
            "input_tokens": 9000,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 9000 + output_tokens,
        },
    }


def _search(call_id: str) -> dict:
    """A turn that searches filings, as call ``call_id``."""
    return _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}), call_id=call_id)


def _window_refusal() -> dict:
    """The empty reply Gym's vLLM model server returns, marked, when the prompt fills the context window."""
    return _text_response("") | {
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {
            "input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0,
        },
        "metadata": {"nemo_gym_context_window_exceeded": "true"},
    }


def _model_http_error(status: int, body: dict) -> AsyncMock:
    """A model server's error reply, which ``raise_for_status`` raises with the body on ``response_content``."""
    response = _dotjson_mock({})
    response.ok = False
    response.content.read = AsyncMock(return_value=json.dumps(body).encode())
    response.raise_for_status = MagicMock(side_effect=_http_error(status))
    return response


# ---------------------------------------------------------------------------
# Tests: Config and Construction
# ---------------------------------------------------------------------------


class TestFinanceAgentConfig:
    def test_shared_config_accepts_training_overlay_in_struct_mode(self) -> None:
        config = OmegaConf.load(_REPO_ROOT / "responses_api_agents/finance_agent/configs/finance_agent.yaml")
        OmegaConf.set_struct(config, True)
        assert config.finance_agent.responses_api_agents.finance_agent.resources_server_retries == 0
        assert config.finance_agent.responses_api_agents.finance_agent.keep_response_on_verify_failure is False
        merged = OmegaConf.merge(
            config,
            {
                "finance_agent": {
                    "responses_api_agents": {
                        "finance_agent": {
                            "continue_if_not_tool_call": False,
                            "resources_server_retries": 2,
                            "keep_response_on_verify_failure": True,
                        }
                    }
                }
            },
        )
        agent_config = merged.finance_agent.responses_api_agents.finance_agent
        assert agent_config.continue_if_not_tool_call is False
        assert agent_config.resources_server_retries == 2
        assert agent_config.keep_response_on_verify_failure is True
        assert agent_config.prose_only_behavior == "nudge"
        assert agent_config.tool_call_execution == "sequential"

    @pytest.mark.parametrize("instance", sorted(_SHIPPED_CONFIGS))
    def test_shipped_profile_states_every_required_field(self, instance: str) -> None:
        """A required field with no default is only useful if the shipped configs
        set it; otherwise the server fails to start."""
        block = _shipped_block(instance)
        assert set(_POLICY_FIELDS) <= set(block), f"{instance} is missing {set(_POLICY_FIELDS) - set(block)}"

    @pytest.mark.parametrize("instance", sorted(_SHIPPED_CONFIGS))
    def test_shipped_profile_builds_a_valid_config(self, instance: str) -> None:
        block = _shipped_block(instance)
        loop_overrides = {
            field: block[field]
            for field in (
                "continue_if_not_tool_call",
                "prose_only_behavior",
                "tool_call_execution",
                "tool_error_observation",
                "raise_on_tool_http_error",
                "done_tool_requires_success",
                "done_tools",
            )
            if field in block
        }
        config = _make_config(
            policy=_shipped_policy(instance),
            **loop_overrides,
        )
        expected_prose, expected_execution, expected_error_observation, expected_done_tools = (
            _SHIPPED_LOOP_EXPECTATIONS[instance]
        )
        assert config.no_tool_call_nudge
        assert config.continue_if_not_tool_call is True
        assert config.prose_only_behavior == expected_prose
        assert config.tool_call_execution == expected_execution
        assert config.tool_error_observation == expected_error_observation
        assert config.done_tools == expected_done_tools
        is_big_finance = instance in {"big_finance", "big_finance_benchmark_agent"}
        assert config.raise_on_tool_http_error is is_big_finance
        assert config.done_tool_requires_success is is_big_finance

    @pytest.mark.parametrize("field", _POLICY_FIELDS)
    def test_omitting_a_policy_field_is_rejected(self, field: str) -> None:
        policy = {k: v for k, v in _V2_POLICY.items() if k != field}
        with pytest.raises(ValidationError):
            _make_config(policy=policy)

    def test_the_two_profiles_differ_where_the_loop_branches(self) -> None:
        """The loop has no benchmark-specific branches, so everything that makes
        the two harnesses different has to show up here."""
        assert _V1_POLICY["max_time_seconds"] is None
        assert _V2_POLICY["max_time_seconds"] > 0
        assert _V1_POLICY["abort_on_tool_error_types"] == []
        assert _V2_POLICY["abort_on_tool_error_types"]
        assert _V1_POLICY["no_tool_call_nudge"] != _V2_POLICY["no_tool_call_nudge"]

    def test_default_config(self) -> None:
        config = _make_config()
        assert config.max_steps is None
        assert config.done_tools == ["submit_final_result"]
        assert config.model_call_timeout is None
        assert config.tool_call_timeout is None
        assert config.truncate_on_overflow is False
        assert config.continue_if_not_tool_call is True
        assert config.prose_only_behavior == "nudge"
        assert config.tool_call_execution == "sequential"
        assert config.tool_error_observation == "json"
        assert config.raise_on_tool_http_error is False
        assert config.done_tool_requires_success is False

    def test_custom_config(self) -> None:
        config = _make_config(
            max_steps=10,
            max_time_seconds=60.0,
            done_tools=["submit_final_result", "abort"],
            no_tool_call_nudge="Keep going.",
            continue_if_not_tool_call=False,
            abort_on_tool_error_types=["RetryExhaustedError"],
            model_call_timeout=30.0,
            tool_call_timeout=60.0,
            truncate_on_overflow=True,
            prose_only_behavior="finish",
            tool_call_execution="concurrent",
            tool_error_observation="error_prefix",
        )
        assert config.max_steps == 10
        assert config.max_time_seconds == 60.0
        assert config.done_tools == ["submit_final_result", "abort"]
        assert config.no_tool_call_nudge == "Keep going."
        assert config.continue_if_not_tool_call is False
        assert config.abort_on_tool_error_types == ["RetryExhaustedError"]
        assert config.model_call_timeout == 30.0
        assert config.tool_call_timeout == 60.0
        assert config.truncate_on_overflow is True
        assert config.prose_only_behavior == "finish"
        assert config.tool_call_execution == "concurrent"
        assert config.tool_error_observation == "error_prefix"

    def test_sanity_construction(self) -> None:
        agent, _ = _make_agent_and_client()
        assert agent is not None


# ---------------------------------------------------------------------------
# Tests: Context Overflow Detection
# ---------------------------------------------------------------------------


class TestContextOverflowDetection:
    @pytest.mark.parametrize(
        "msg",
        [
            "maximum context length is 8192 tokens",
            "context length is only 4096 tokens",
            "maximum input length of 32768 tokens exceeded",
            "Please reduce the length of the input",
            "prompt is too long",
            "input exceeded the context window",
            "too large for model with 8192 maximum context length",
            "longer than the model's context length",
            "payload too large",
        ],
    )
    def test_detects_overflow(self, msg: str) -> None:
        assert FinanceAgent._is_context_overflow_error(Exception(msg))

    @pytest.mark.parametrize(
        "msg",
        [
            "connection refused",
            "timeout error",
            "Internal server error",
            "rate limit exceeded",
        ],
    )
    def test_ignores_non_overflow(self, msg: str) -> None:
        assert not FinanceAgent._is_context_overflow_error(Exception(msg))

    @pytest.mark.parametrize(
        "body",
        [
            {"error": {"message": "The prompt does not fit.", "code": "context_length_exceeded"}},
            {"error": {"message": "This model's maximum context length is 8192 tokens.", "code": 400}},
        ],
        ids=["propagated-code", "engine-sentence"],
    )
    def test_detects_overflow_in_http_error_body(self, body: dict) -> None:
        error = _http_error(400)
        error.response_content = json.dumps(body).encode()
        assert FinanceAgent._is_context_overflow_error(error, read_body=True)
        assert not FinanceAgent._is_context_overflow_error(error)

    @pytest.mark.parametrize(
        "body",
        [
            {"error": {"message": "Invalid tool schema", "code": None}},
            {"error": {"message": "Unknown field: context_length_exceeded", "code": "invalid_request"}},
            {"error": {"message": "x" * 10_000 + " maximum context length is 8192 tokens", "code": 400}},
        ],
        ids=["other-error", "code-named-in-the-message", "sentence-past-the-scanned-start"],
    )
    def test_ignores_other_http_error_body(self, body: dict) -> None:
        error = _http_error(400)
        error.response_content = json.dumps(body).encode()
        assert not FinanceAgent._is_context_overflow_error(error, read_body=True)


# ---------------------------------------------------------------------------
# Tests: _is_model_output
# ---------------------------------------------------------------------------


class TestIsModelOutput:
    def test_function_call_is_model_output(self) -> None:
        item = MagicMock(type="function_call")
        assert FinanceAgent._is_model_output(item)

    def test_reasoning_is_model_output(self) -> None:
        item = MagicMock(type="reasoning")
        assert FinanceAgent._is_model_output(item)

    def test_assistant_message_is_model_output(self) -> None:
        item = MagicMock(type="message", role="assistant")
        assert FinanceAgent._is_model_output(item)

    def test_user_message_is_not_model_output(self) -> None:
        item = MagicMock(type="message", role="user")
        assert not FinanceAgent._is_model_output(item)

    def test_function_call_output_is_not_model_output(self) -> None:
        item = MagicMock(type="function_call_output")
        assert not FinanceAgent._is_model_output(item)


# ---------------------------------------------------------------------------
# Tests: _truncate_oldest_exchange
# ---------------------------------------------------------------------------


class TestTruncateOldestExchange:
    @staticmethod
    def _item(type_: str, role: str | None = None) -> MagicMock:
        return MagicMock(type=type_, role=role)

    def test_empty_list(self) -> None:
        assert FinanceAgent._truncate_oldest_exchange([]) == []

    def test_single_item(self) -> None:
        items = [self._item("message", "assistant")]
        assert len(FinanceAgent._truncate_oldest_exchange(items)) == 1

    def test_removes_first_exchange(self) -> None:
        items = [
            self._item("reasoning"),
            self._item("function_call"),
            self._item("function_call_output"),
            self._item("function_call_output"),
            self._item("message", "assistant"),
            self._item("function_call"),
            self._item("function_call_output"),
        ]
        result = FinanceAgent._truncate_oldest_exchange(items)
        assert result[0] is items[4]
        assert len(result) == 3

    def test_no_truncation_when_single_exchange(self) -> None:
        items = [self._item("reasoning"), self._item("function_call")]
        result = FinanceAgent._truncate_oldest_exchange(items)
        assert result == items


# ---------------------------------------------------------------------------
# Tests: _aborting_error_type
# ---------------------------------------------------------------------------


class TestAbortingErrorType:
    def test_matches_abort_error_in_the_servers_envelope(self) -> None:
        """The resource server double-encodes: the error object is a JSON string
        inside ``results``, which is the only shape a tool failure arrives in."""
        agent, _ = _make_agent_and_client(_v2_config())
        payload = json.dumps({"results": json.dumps({"error": "RetryExhaustedError: gave up after 5 attempts"})})
        assert agent._aborting_error_type(payload) == "RetryExhaustedError"

    def test_matches_abort_error_without_an_envelope(self) -> None:
        """A tool call that never reached the server is rendered locally flat."""
        agent, _ = _make_agent_and_client(_v2_config())
        payload = json.dumps({"error": "RetryExhaustedError: gave up after 5 attempts"})
        assert agent._aborting_error_type(payload) == "RetryExhaustedError"

    def test_ignores_other_errors(self) -> None:
        agent, _ = _make_agent_and_client(_v2_config())
        payload = json.dumps({"results": json.dumps({"error": "ConnectionError: server unavailable"})})
        assert agent._aborting_error_type(payload) is None

    def test_ignores_successful_payload_mentioning_the_type(self) -> None:
        """Only the error field aborts, so a tool echoing the name in its
        results cannot kill the rollout."""
        agent, _ = _make_agent_and_client(_v2_config())
        payload = json.dumps({"results": "the filing mentions RetryExhaustedError: nope"})
        assert agent._aborting_error_type(payload) is None

    def test_ignores_non_json_output(self) -> None:
        agent, _ = _make_agent_and_client(_v2_config())
        assert agent._aborting_error_type("RetryExhaustedError: plain text") is None

    def test_ignores_a_successful_reply_that_happens_to_be_json(self) -> None:
        """A tool whose own output is a JSON object with no error field is a
        success, however it is worded."""
        agent, _ = _make_agent_and_client(_v2_config())
        payload = json.dumps({"results": json.dumps({"summary": "RetryExhaustedError: appears in this filing"})})
        assert agent._aborting_error_type(payload) is None

    def test_disabled_under_the_v1_profile(self) -> None:
        agent, _ = _make_agent_and_client()
        payload = json.dumps({"results": json.dumps({"error": "RetryExhaustedError: gave up"})})
        assert agent._aborting_error_type(payload) is None


# ---------------------------------------------------------------------------
# Tests: responses() via TestClient
# ---------------------------------------------------------------------------


class TestRolloutCorrelation:
    """A rollout's id reaches the model server through both HTTP hops, so a router can pin its session."""

    @staticmethod
    def _run_flow(agent: FinanceAgent) -> list[dict]:
        calls: list[dict] = []
        model_response = _text_response("done")

        def post(**kwargs):
            calls.append(kwargs)
            if kwargs["url_path"] == "/verify":
                return _dotjson_mock({"responses_create_params": _INPUT, "response": model_response, "reward": 1.0})
            return _dotjson_mock({} if kwargs["url_path"] == "/seed_session" else model_response)

        agent.server_client.post.side_effect = post
        return calls

    def test_the_model_call_of_a_prefixed_request_keeps_the_rollout_prefix(self) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1))
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hello!"))

        res = client.post("/ng-rollout/3-1/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert agent.server_client.post.call_args.kwargs["url_path"] == "/ng-rollout/3-1/v1/responses"

    def test_the_model_call_of_an_unprefixed_request_stays_unprefixed(self) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1))
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hello!"))

        client.post("/v1/responses", json=_INPUT)

        assert agent.server_client.post.call_args.kwargs["url_path"] == "/v1/responses"

    def test_the_self_dispatch_of_a_run_carries_the_rollout_when_correlation_is_on(self) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1))
        agent.server_client.global_config_dict = {"rollout_correlation": True}
        calls = self._run_flow(agent)

        res = client.post(
            "/run", json={"responses_create_params": _INPUT, "_ng_task_index": 3, "_ng_rollout_index": 1}
        )

        assert res.status_code == 200
        self_calls = [call for call in calls if call["server_name"] == agent.config.name]
        assert [call["url_path"] for call in self_calls] == ["/ng-rollout/3-1/v1/responses"]

    def test_the_self_dispatch_stays_unprefixed_when_correlation_is_off(self) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1))
        agent.server_client.global_config_dict = {}
        calls = self._run_flow(agent)

        client.post("/run", json={"responses_create_params": _INPUT, "_ng_task_index": 3, "_ng_rollout_index": 1})

        self_calls = [call for call in calls if call["server_name"] == agent.config.name]
        assert [call["url_path"] for call in self_calls] == ["/v1/responses"]

    def test_the_self_dispatch_stays_unprefixed_without_a_rollout_identity(self) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1))
        agent.server_client.global_config_dict = {"rollout_correlation": True}
        calls = self._run_flow(agent)

        client.post("/run", json={"responses_create_params": _INPUT})

        self_calls = [call for call in calls if call["server_name"] == agent.config.name]
        assert [call["url_path"] for call in self_calls] == ["/v1/responses"]


class TestResponses:
    @pytest.mark.parametrize("prose_only_behavior", ["nudge", "finish"])
    def test_text_only_turn_ends_episode_when_continue_if_not_tool_call_is_false(
        self, prose_only_behavior: str
    ) -> None:
        """Training overlay: a text-only assistant turn ends the
        episode after a single model call.

        Gym shipped profiles leave ``continue_if_not_tool_call`` true.
        GRPO sets it to false because NeMo-RL requires each turn's prompt tokens
        to extend the previous turn's, and re-serializing a reasoning turn
        back into history strips its thinking block, breaking that prefix.
        """
        agent, client = _make_agent_and_client(
            _make_config(max_steps=3, continue_if_not_tool_call=False, prose_only_behavior=prose_only_behavior)
        )
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hello!"))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200

        assert agent.server_client.post.call_count == 1, (
            "text-only turn should end the episode instead of looping to max_steps"
        )
        output = res.json()["output"]
        assert not [o for o in output if o["type"] == "message" and o["role"] == "user"], (
            "no 'Continue.' should be injected when continue_if_not_tool_call is false"
        )
        assert res.json()["metadata"]["stop_reason"] == "text_only"

    def test_text_only_response_injects_continue_until_max_steps(self) -> None:
        """Text-only assistant responses must inject the nudge and keep looping
        (mirrors vals-ai/finance-agent ``_before_query`` + ``_should_stop=False``)
        rather than terminating after one step.

        Eval default: ``continue_if_not_tool_call`` is true.
        """
        config = _make_config(max_steps=3, continue_if_not_tool_call=True)
        agent, client = _make_agent_and_client(config)
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hello!"))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]

        assert agent.server_client.post.call_count == 3, (
            "loop should have run max_steps=3 model calls instead of breaking after first text response"
        )

        user_continues = [o for o in output if o["type"] == "message" and o["role"] == "user"]
        assert len(user_continues) >= 1, "no 'Continue.' user message injected"
        assert all(o["content"] == _V1_POLICY["no_tool_call_nudge"] for o in user_continues)

    def test_text_only_response_injects_the_v2_nudge(self) -> None:
        """The FABv2 profile names submit_final_result instead of sending a bare
        "Continue."; picking up the other profile's nudge is silent drift."""
        agent, client = _make_agent_and_client(_v2_config(max_steps=3))
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hello!"))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200

        nudges = [o for o in res.json()["output"] if o["type"] == "message" and o["role"] == "user"]
        assert nudges, "no nudge injected after a text-only response"
        assert all(o["content"] == _V2_POLICY["no_tool_call_nudge"] for o in nudges)

    def test_nudge_is_configurable(self) -> None:
        agent, client = _make_agent_and_client(
            _make_config(max_steps=1, continue_if_not_tool_call=True, no_tool_call_nudge="Keep going.")
        )
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hello!"))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        nudges = [o for o in res.json()["output"] if o["type"] == "message" and o["role"] == "user"]
        assert [o["content"] for o in nudges] == ["Keep going."]

    def test_text_only_response_can_finish_without_a_nudge(self) -> None:
        config = _make_config(max_steps=5, prose_only_behavior="finish")
        agent, client = _make_agent_and_client(config)
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Revenue was $100B."))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert agent.server_client.post.call_count == 1
        assert res.json()["metadata"]["stop_reason"] == "assistant_message"
        assert [item["role"] for item in res.json()["output"] if item["type"] == "message"] == ["assistant"]
        assert res.json()["output"][0]["content"][0]["text"] == "Revenue was $100B."

    @pytest.mark.parametrize("empty_output", [False, True], ids=["reasoning-only", "empty"])
    def test_finish_profile_stops_on_any_turn_without_tool_calls(self, empty_output: bool) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=5, prose_only_behavior="finish"))
        model_response = _reasoning_response()
        if empty_output:
            model_response["output"] = []
        agent.server_client.post.return_value = _dotjson_mock(model_response)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert agent.server_client.post.call_count == 1
        assert res.json()["metadata"]["stop_reason"] == "assistant_message"
        assert res.json()["metadata"]["steps"] == "1"
        assert res.json()["metadata"]["final_model_turn_start"] == "0"
        assert [item["type"] for item in res.json()["output"]] == ([] if empty_output else ["reasoning"])
        if not empty_output:
            assert res.json()["output"][0]["summary"] == model_response["output"][0]["summary"]

    @pytest.mark.parametrize("empty_output", [False, True], ids=["reasoning-only", "empty"])
    def test_empty_final_turn_is_separated_from_earlier_assistant_prose(self, empty_output: bool) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=5, prose_only_behavior="finish"))
        first_turn = _text_response("I still need to verify the answer.")
        first_turn["output"].extend(_tool_call_response("sec_filing_search", "{}")["output"])
        final_turn = _reasoning_response(resp_id="resp_2")
        if empty_output:
            final_turn["output"] = []
        model_mock = _dotjson_mock(first_turn, final_turn)
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, _dotjson_mock({"result": "data"})))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        result = res.json()
        assert result["metadata"]["stop_reason"] == "assistant_message"
        model_calls = [
            call for call in agent.server_client.post.call_args_list if call.kwargs["server_name"] == _MODEL_SERVER
        ]
        assert len(model_calls) == 2
        final_start = int(result["metadata"]["final_model_turn_start"])
        assert final_start == 3
        assert [item["type"] for item in result["output"][final_start:]] == ([] if empty_output else ["reasoning"])
        assert not [item for item in result["output"][final_start:] if item["type"] == "message"]
        assert result["output"][0]["content"][0]["text"] == "I still need to verify the answer."

    @pytest.mark.parametrize("instance", ["finance_agent", "finance_agent_v2"])
    @pytest.mark.parametrize("empty_output", [False, True], ids=["reasoning-only", "empty"])
    def test_existing_profiles_continue_after_turns_without_tools_or_prose(
        self, instance: str, empty_output: bool
    ) -> None:
        agent, client = _make_agent_and_client(_make_config(policy=_shipped_policy(instance), max_steps=2))
        model_response = _reasoning_response()
        if empty_output:
            model_response["output"] = []
        agent.server_client.post.return_value = _dotjson_mock(model_response)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert agent.server_client.post.call_count == 2
        assert res.json()["metadata"]["stop_reason"] == "max_turns"
        assert not [item for item in res.json()["output"] if item["type"] == "message"]

    def test_finish_profile_executes_tools_when_prose_and_calls_share_a_turn(self) -> None:
        config = _make_config(
            max_steps=3,
            prose_only_behavior="finish",
            tool_call_execution="concurrent",
        )
        agent, client = _make_agent_and_client(config)
        mixed_response = _text_response("I will verify that figure.")
        mixed_response["output"].extend(
            _tool_call_response("sec_filing_search", "{}", call_id="call_search")["output"]
        )
        model_mock = _dotjson_mock(
            mixed_response,
            _text_response("Revenue was $100B.", resp_id="resp_2"),
        )
        resource_mock = _dotjson_mock({"result": "filing data"})
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        resource_calls = [
            call for call in agent.server_client.post.call_args_list if call.kwargs["server_name"] == _RS_SERVER
        ]
        assert [call.kwargs["url_path"] for call in resource_calls] == ["/sec_filing_search"]
        assert res.json()["metadata"]["stop_reason"] == "assistant_message"

    def test_continue_injection_stops_at_submit_final_result(self) -> None:
        """Continue.-loop must yield as soon as a done-tool fires -- otherwise
        the agent could keep looping past a legitimate terminal tool call.
        """
        config = _make_config(max_steps=5, continue_if_not_tool_call=True)
        agent, client = _make_agent_and_client(config)

        text_then_submit_responses = [
            _text_response("Thinking out loud..."),
            _tool_call_response("submit_final_result", json.dumps({"final_result": "42"})),
        ]
        model_mock = _dotjson_mock(*text_then_submit_responses)
        rs_mock = _dotjson_mock({"status": "ok"})

        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        fn_names = [o.get("name") for o in output if o["type"] == "function_call"]
        assert "submit_final_result" in fn_names, "done-tool should still terminate after Continue. injection"

    def test_tool_call_then_text_continues_until_max_steps(self) -> None:
        """Tool call → text response no longer terminates when
        ``continue_if_not_tool_call`` is true -- the loop injects
        ``Continue.`` and keeps going.  Bounded by max_steps here so the test
        doesn't run forever.
        """
        config = _make_config(max_steps=2, continue_if_not_tool_call=True)
        agent, client = _make_agent_and_client(config)

        tool_call_data = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}))
        text_data = _text_response("Here is the data.")
        tool_result = {"result": "filing data"}

        model_mock = _dotjson_mock(tool_call_data, text_data)
        rs_mock = _dotjson_mock(tool_result)

        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        types = [o["type"] for o in output]
        assert "function_call" in types
        assert "function_call_output" in types
        # Last item is the injected Continue. user message (would have been
        # the seed for a step-3 model call if max_steps had allowed it).
        assert output[-1]["type"] == "message"
        assert output[-1]["role"] == "user"
        assert output[-1]["content"] == "Continue."

    def test_done_tool_terminates_loop(self) -> None:
        """submit_final_result tool call exits the loop immediately."""
        agent, client = _make_agent_and_client()

        tool_call_data = _tool_call_response("submit_final_result", json.dumps({"final_result": "Revenue was $100B"}))
        tool_result = {"status": "ok"}

        model_mock = _dotjson_mock(tool_call_data)
        rs_mock = _dotjson_mock(tool_result)

        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        fn_names = [o.get("name") for o in output if o["type"] == "function_call"]
        assert "submit_final_result" in fn_names

    def test_sequential_default_keeps_existing_terminal_short_circuit(self) -> None:
        agent, client = _make_agent_and_client()
        model_mock = _dotjson_mock(
            _multi_tool_call_response(
                ("submit_final_result", "terminal"),
                ("sec_filing_search", "skipped"),
            )
        )
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, _dotjson_mock({"status": "ok"})))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        resource_calls = [
            call for call in agent.server_client.post.call_args_list if call.kwargs["server_name"] == _RS_SERVER
        ]
        assert [call.kwargs["url_path"] for call in resource_calls] == ["/submit_final_result"]
        assert [item["call_id"] for item in res.json()["output"] if item["type"] == "function_call_output"] == [
            "terminal"
        ]

    def test_concurrent_calls_all_execute_and_outputs_keep_model_order(self) -> None:
        config = _make_config(tool_call_execution="concurrent")
        agent, client = _make_agent_and_client(config)
        model_mock = _dotjson_mock(
            _multi_tool_call_response(
                ("slow_search", "call_slow"),
                ("submit_final_result", "call_terminal"),
                ("fast_search", "call_fast"),
            )
        )
        completed = []

        async def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return model_mock
            delays = {
                "/slow_search": 0.03,
                "/submit_final_result": 0.02,
                "/fast_search": 0.0,
            }
            await asyncio.sleep(delays[kwargs["url_path"]])
            completed.append(kwargs["url_path"])
            return _dotjson_mock({"result": kwargs["url_path"]})

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert completed == ["/fast_search", "/submit_final_result", "/slow_search"]
        assert [item["call_id"] for item in res.json()["output"] if item["type"] == "function_call_output"] == [
            "call_slow",
            "call_terminal",
            "call_fast",
        ]
        assert res.json()["metadata"]["stop_reason"] == "done_tool"

    def test_failed_concurrent_terminal_call_does_not_finish(self) -> None:
        config = _make_config(
            max_steps=1,
            tool_call_execution="concurrent",
            done_tool_requires_success=True,
            tool_error_observation="error_prefix",
        )
        agent, client = _make_agent_and_client(config)
        model_mock = _dotjson_mock(
            _multi_tool_call_response(
                ("submit_final_result", "call_terminal"),
                ("sec_filing_search", "call_search"),
            )
        )

        async def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return model_mock
            if kwargs["url_path"] == "/submit_final_result":
                return _dotjson_mock({"error": "ValidationError: missing answer"})
            return _dotjson_mock({"result": "data"})

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "max_turns"
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert len(tool_outputs) == 2
        assert tool_outputs[0]["output"] == "[ERROR] ValidationError: missing answer"

    @pytest.mark.parametrize("instance", ["finance_agent", "finance_agent_v2"])
    def test_existing_profiles_stop_on_failed_terminal_tool(self, instance: str) -> None:
        agent, client = _make_agent_and_client(_make_config(policy=_shipped_policy(instance), max_steps=2))
        model_mock = _dotjson_mock(
            _multi_tool_call_response(("submit_final_result", "terminal"), ("sec_filing_search", "skipped"))
        )
        error = {"error": "answer is required"}
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, _dotjson_mock(error)))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "done_tool"
        resource_calls = [
            call for call in agent.server_client.post.call_args_list if call.kwargs["server_name"] == _RS_SERVER
        ]
        assert [call.kwargs["url_path"] for call in resource_calls] == ["/submit_final_result"]
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert len(tool_outputs) == 1
        assert json.loads(tool_outputs[0]["output"]) == error

    def test_failed_sequential_terminal_call_does_not_finish(self) -> None:
        config = _make_config(
            max_steps=2,
            prose_only_behavior="finish",
            tool_error_observation="error_prefix",
            done_tool_requires_success=True,
        )
        agent, client = _make_agent_and_client(config)
        model_mock = _dotjson_mock(
            _tool_call_response("submit_final_result", "{}", call_id="terminal"),
            _text_response("I could not produce a valid answer.", resp_id="resp_2"),
        )
        agent.server_client.post = AsyncMock(
            side_effect=_route(model_mock, _dotjson_mock({"error": "answer is required"}))
        )

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "assistant_message"
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert tool_outputs[0]["output"] == "[ERROR] answer is required"

    @pytest.mark.parametrize("execution", ["sequential", "concurrent"])
    @pytest.mark.parametrize("requires_success", [False, True])
    @pytest.mark.parametrize("is_error", [False, True])
    def test_terminal_success_requirement_applies_to_both_execution_modes(
        self, execution: str, requires_success: bool, is_error: bool
    ) -> None:
        agent, client = _make_agent_and_client(
            _make_config(
                max_steps=1,
                tool_call_execution=execution,
                tool_error_observation="error_prefix",
                done_tool_requires_success=requires_success,
            )
        )
        # Successful tool output can itself be JSON with an "error" field.
        # Only the transport's explicit status determines whether it failed.
        result = {"error": "answer is required"}
        resource_mock = _dotjson_mock(result)
        if is_error:
            resource_mock.content.read.return_value = b"answer is required"
        resource_mock.headers = {"x-nemo-gym-tool-error": str(is_error).lower()}
        model_mock = _dotjson_mock(_tool_call_response("submit_final_result", "{}", call_id="terminal"))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        expected_stop = "max_turns" if requires_success and is_error else "done_tool"
        assert res.json()["metadata"]["stop_reason"] == expected_stop
        assert json.loads(res.json()["metadata"]["tool_call_error_status"]) == {"terminal": is_error}
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        expected_output = "[ERROR] answer is required" if is_error else json.dumps(result)
        assert [item["output"] for item in tool_outputs] == [expected_output]

    @pytest.mark.parametrize("execution", ["sequential", "concurrent"])
    def test_explicit_tool_error_status_handles_non_json_failures(self, execution: str) -> None:
        agent, client = _make_agent_and_client(
            _make_config(max_steps=1, tool_call_execution=execution, tool_error_observation="error_prefix")
        )
        resource_mock = _dotjson_mock({})
        resource_mock.content.read.return_value = b"query is required"
        resource_mock.headers = {"x-nemo-gym-tool-error": "true"}
        model_mock = _dotjson_mock(_tool_call_response("sec_filing_search", "{}", call_id="search"))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert json.loads(res.json()["metadata"]["tool_call_error_status"]) == {"search": True}
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert [item["output"] for item in tool_outputs] == ["[ERROR] query is required"]

    @pytest.mark.parametrize(
        "tool_output", ["[ERROR] This is a quoted log entry.", "1" * 5000], ids=["marker", "large-int"]
    )
    def test_explicitly_successful_output_is_preserved(self, tool_output: str) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1, tool_error_observation="error_prefix"))
        resource_mock = _dotjson_mock({})
        resource_mock.content.read.return_value = tool_output.encode()
        resource_mock.headers = {"x-nemo-gym-tool-error": "false"}
        model_mock = _dotjson_mock(_tool_call_response("sec_filing_search", "{}", call_id="search"))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert json.loads(res.json()["metadata"]["tool_call_error_status"]) == {"search": False}
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert [item["output"] for item in tool_outputs] == [tool_output]

    @pytest.mark.parametrize("execution", ["sequential", "concurrent"])
    def test_local_tool_failure_is_recorded_as_an_error(self, execution: str) -> None:
        agent, client = _make_agent_and_client(
            _make_config(
                max_steps=1,
                tool_call_execution=execution,
                tool_error_observation="error_prefix",
                done_tool_requires_success=True,
            )
        )
        model_mock = _dotjson_mock(_tool_call_response("submit_final_result", "{}", call_id="terminal"))

        def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return model_mock
            raise ConnectionError("connection refused")

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "max_turns"
        assert json.loads(res.json()["metadata"]["tool_call_error_status"]) == {"terminal": True}
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert len(tool_outputs) == 1
        assert tool_outputs[0]["output"].startswith("[ERROR] Tool call failed: ConnectionError: connection refused")

    @pytest.mark.parametrize("execution", ["sequential", "concurrent"])
    def test_only_the_requests_tools_reach_the_resources_server(self, execution: str) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1, tool_call_execution=execution))
        resource_mock = _dotjson_mock({"results": "[]"})
        model_mock = _dotjson_mock(
            _multi_tool_call_response(
                ("verify", "forged_verify"), ("seed_session", "reseed"), ("sec_filing_search", "search")
            )
        )
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        posted = [call.kwargs["url_path"] for call in agent.server_client.post.await_args_list]
        assert [path for path in posted if path != "/v1/responses"] == ["/sec_filing_search"]
        outputs = {
            item["call_id"]: item["output"] for item in res.json()["output"] if item["type"] == "function_call_output"
        }
        available = ", ".join(_TOOLS)
        assert outputs["forged_verify"] == json.dumps(
            {"error": f"Tool 'verify' does not exist. Available tools: {available}"}
        )
        assert outputs["reseed"] == json.dumps(
            {"error": f"Tool 'seed_session' does not exist. Available tools: {available}"}
        )

    @pytest.mark.parametrize("execution", ["sequential", "concurrent"])
    def test_a_function_declared_in_a_namespace_runs_with_the_sessions_cookies(self, execution: str) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1, tool_call_execution=execution))
        model_response = _multi_tool_call_response(("edgar_search", "search"), ("verify", "forged_verify"))
        model_response["output"][0]["namespace"] = "finance"
        agent.server_client.post = AsyncMock(
            side_effect=_route(_dotjson_mock(model_response), _dotjson_mock({"results": "[]"}))
        )
        namespace = {
            "type": "namespace",
            "name": "finance",
            "description": "SEC filing search",
            "tools": [{"type": "function", "name": "edgar_search", "parameters": {}, "strict": False}],
        }
        client.cookies.set("session", "seeded")

        res = client.post("/v1/responses", json={"input": _INPUT["input"], "tools": [namespace]})

        assert res.status_code == 200
        resource_calls = [
            call for call in agent.server_client.post.await_args_list if call.kwargs["server_name"] == _RS_SERVER
        ]
        assert [(call.kwargs["url_path"], call.kwargs["cookies"]["session"]) for call in resource_calls] == [
            ("/edgar_search", "seeded")
        ]
        outputs = {
            item["call_id"]: item["output"] for item in res.json()["output"] if item["type"] == "function_call_output"
        }
        assert outputs["forged_verify"] == json.dumps(
            {"error": "Tool 'verify' does not exist. Available tools: finance.edgar_search"}
        )

    def test_an_undeclared_tool_is_an_error_under_the_error_prefix(self) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=1, tool_error_observation="error_prefix"))
        model_mock = _dotjson_mock(_tool_call_response("verify", "{}", call_id="forged_verify"))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, _dotjson_mock({})))

        res = client.post("/v1/responses", json=_INPUT)

        assert json.loads(res.json()["metadata"]["tool_call_error_status"]) == {"forged_verify": True}
        tool_outputs = [item["output"] for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert tool_outputs == [f"[ERROR] Tool 'verify' does not exist. Available tools: {', '.join(_TOOLS)}"]

    def test_successful_output_with_error_field_does_not_trigger_abort_policy(self) -> None:
        agent, client = _make_agent_and_client(_v2_config(max_steps=1, tool_error_observation="error_prefix"))
        result = {"error": "RetryExhaustedError: quoted source text"}
        resource_mock = _dotjson_mock(result)
        resource_mock.headers = {"x-nemo-gym-tool-error": "false"}
        model_mock = _dotjson_mock(_tool_call_response("sec_filing_search", "{}", call_id="search"))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "max_turns"
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert [item["output"] for item in tool_outputs] == [json.dumps(result)]

    @pytest.mark.parametrize(
        ("instance", "tool_name"),
        [
            ("finance_agent", "sec_filing_search"),
            ("finance_agent", "submit_final_result"),
            ("finance_agent_v2", "submit_final_result"),
        ],
    )
    def test_existing_profiles_preserve_raw_large_integer_tool_output(self, instance: str, tool_name: str) -> None:
        agent, client = _make_agent_and_client(_make_config(policy=_shipped_policy(instance), max_steps=1))
        # A raw tool body need not fit Python's integer conversion limit.
        # V1 forwards it unchanged; V2 also short-circuits its error check on a terminal tool.
        tool_output = '{"value":' + "1" * 5000 + "}"
        resource_mock = _dotjson_mock({})
        resource_mock.content.read.return_value = tool_output.encode()
        model_mock = _dotjson_mock(_tool_call_response(tool_name, "{}"))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, resource_mock))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert [item["output"] for item in tool_outputs] == [tool_output]
        expected_stop_reason = "done_tool" if tool_name == "submit_final_result" else "max_turns"
        assert res.json()["metadata"]["stop_reason"] == expected_stop_reason

    def test_max_steps_terminates_loop(self) -> None:
        """Loop exits after max_steps even if model keeps producing tool calls."""
        config = _make_config(max_steps=2)
        agent, client = _make_agent_and_client(config)

        tool_call_data = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}))
        tool_result = {"result": "data"}

        model_mock = _dotjson_mock(tool_call_data, tool_call_data)
        rs_mock = _dotjson_mock(tool_result)

        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        fn_calls = [o for o in output if o["type"] == "function_call"]
        assert len(fn_calls) == 2

    def test_exhausted_time_budget_prevents_any_model_call(self) -> None:
        """The budget is checked before the turn's query, so an already-expired
        budget must not pay for one more call."""
        agent, client = _make_agent_and_client(_v2_config(max_time_seconds=0))
        agent.server_client.post = AsyncMock()

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["id"] == "error"
        assert agent.server_client.post.call_count == 0

    def test_time_budget_stops_loop_mid_run(self) -> None:
        agent, client = _make_agent_and_client(_v2_config(max_steps=5, max_time_seconds=0.05))

        tool_call = _tool_call_response("edgar_search", json.dumps({"search_query": "AAPL"}))
        rs_mock = _dotjson_mock({"results": "data"})

        async def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                await asyncio.sleep(0.06)
                return _dotjson_mock(tool_call)
            return rs_mock

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        model_calls = [c for c in agent.server_client.post.call_args_list if c.kwargs["server_name"] == _MODEL_SERVER]
        assert len(model_calls) == 1, "budget should have expired before the second turn"

    def test_no_time_budget_under_the_v1_profile(self) -> None:
        """max_time_seconds: null must leave the loop turn-bounded, with no clock
        check able to cut a training rollout short."""
        agent, client = _make_agent_and_client(_make_config(max_steps=2))

        tool_call = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}))
        model_mock = _dotjson_mock(tool_call, tool_call)

        async def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                await asyncio.sleep(0.02)
                return model_mock
            return _dotjson_mock({"result": "data"})

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "max_turns"

    def test_stop_reason_recorded_for_a_clean_submission(self) -> None:
        agent, client = _make_agent_and_client()

        model_mock = _dotjson_mock(_tool_call_response("submit_final_result", json.dumps({"final_result": "$100B"})))
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, _dotjson_mock({"status": "ok"})))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "done_tool"
        assert res.json()["metadata"]["steps"] == "1"

    @pytest.mark.parametrize(
        "config, expected",
        [
            (dict(max_steps=2), "max_turns"),
            (dict(max_steps=5, max_time_seconds=0.05), "max_time"),
        ],
    )
    def test_stop_reason_distinguishes_truncated_rollouts(self, config, expected) -> None:
        """A trajectory cut short scores like a confident miss under dealbreaker
        gating, so the results file has to say which one it was."""
        agent, client = _make_agent_and_client(_v2_config(**config))
        tool_call = _tool_call_response("edgar_search", json.dumps({"search_query": "AAPL"}))
        rs_mock = _dotjson_mock({"results": "data"})

        async def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                if config.get("max_time_seconds"):
                    await asyncio.sleep(0.06)
                return _dotjson_mock(tool_call)
            return rs_mock

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == expected

    def test_abort_error_terminates_rollout(self) -> None:
        """The FABv2 profile aborts on retry exhaustion rather than letting the
        model continue without the data."""
        agent, client = _make_agent_and_client(_v2_config(max_steps=5))

        tool_call = _tool_call_response("price_history", json.dumps({"ticker": "AAPL"}))
        model_mock = _dotjson_mock(tool_call, tool_call)
        rs_mock = _dotjson_mock({"results": json.dumps({"error": "RetryExhaustedError: gave up after 5 attempts"})})
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        model_calls = [c for c in agent.server_client.post.call_args_list if c.kwargs["server_name"] == _MODEL_SERVER]
        assert len(model_calls) == 1, "rollout should abort instead of starting a second turn"
        metadata = res.json()["metadata"]
        assert (metadata["stop_reason"], metadata["error_cause"]) == ("error", "tool_aborted")

    def test_ordinary_tool_error_does_not_abort(self) -> None:
        agent, client = _make_agent_and_client(_v2_config(max_steps=2))

        tool_call = _tool_call_response("price_history", json.dumps({"ticker": "AAPL"}))
        model_mock = _dotjson_mock(tool_call, tool_call)
        rs_mock = _dotjson_mock({"results": json.dumps({"error": "ConnectionError: server unavailable"})})
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        model_calls = [c for c in agent.server_client.post.call_args_list if c.kwargs["server_name"] == _MODEL_SERVER]
        assert len(model_calls) == 2, "a plain tool failure is fed back to the model"

    def test_abort_error_is_fed_back_under_the_v1_profile(self) -> None:
        """With no abort types configured, the same error keeps the loop going."""
        agent, client = _make_agent_and_client(_make_config(max_steps=2))

        tool_call = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}))
        model_mock = _dotjson_mock(tool_call, tool_call)
        rs_mock = _dotjson_mock({"results": json.dumps({"error": "RetryExhaustedError: gave up after 5 attempts"})})
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, rs_mock))

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        model_calls = [c for c in agent.server_client.post.call_args_list if c.kwargs["server_name"] == _MODEL_SERVER]
        assert len(model_calls) == 2

    def test_model_call_timeout(self) -> None:
        """Model call timeout → loop terminates gracefully."""
        config = _make_config(model_call_timeout=0.01)
        agent, client = _make_agent_and_client(config)

        async def slow_post(**kwargs):
            await asyncio.sleep(10)

        agent.server_client.post = AsyncMock(side_effect=slow_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["id"] == "error"
        assert res.json()["metadata"]["error_cause"] == "model_call_failed"

    def test_tool_call_timeout_returns_error(self) -> None:
        """Tool call timeout → error JSON fed back to model, loop continues."""
        config = _make_config(tool_call_timeout=0.01, max_steps=2)
        agent, client = _make_agent_and_client(config)

        tool_call_data = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}))
        text_data = _text_response("I'll try something else.")

        model_mock = _dotjson_mock(tool_call_data, text_data)

        async def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return model_mock
            await asyncio.sleep(10)

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        tool_outputs = [o for o in output if o["type"] == "function_call_output"]
        assert len(tool_outputs) >= 1
        error_payload = json.loads(tool_outputs[0]["output"])
        assert "timed out" in error_payload["error"]

    @pytest.mark.parametrize("raise_on_tool_http_error", [False, True])
    def test_tool_http_error_handling_is_opt_in(self, raise_on_tool_http_error: bool) -> None:
        config = _make_config(max_steps=1, raise_on_tool_http_error=raise_on_tool_http_error)
        agent, client = _make_agent_and_client(config)
        model_mock = _dotjson_mock(_tool_call_response("sec_filing_search", "{}"))
        tool_response = _dotjson_mock({})
        tool_response.ok = False
        tool_response.content.read = AsyncMock(return_value=b"service unavailable")
        tool_response.raise_for_status = MagicMock(
            side_effect=ClientResponseError(
                request_info=MagicMock(
                    url="http://resources/sec_filing_search",
                    real_url="http://resources/sec_filing_search",
                    method="POST",
                    headers={},
                ),
                history=(),
                status=503,
                message="Service Unavailable",
            )
        )
        agent.server_client.post = AsyncMock(side_effect=_route(model_mock, tool_response))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert len(tool_outputs) == 1
        if raise_on_tool_http_error:
            assert "503" in json.loads(tool_outputs[0]["output"])["error"]
        else:
            assert tool_outputs[0]["output"] == "service unavailable"

    def test_tool_call_exception_returns_error(self) -> None:
        """Tool call exception → error JSON fed back to model, loop continues."""
        config = _make_config(max_steps=2)
        agent, client = _make_agent_and_client(config)

        tool_call_data = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}))
        text_data = _text_response("Something went wrong.")

        model_mock = _dotjson_mock(tool_call_data, text_data)

        def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return model_mock
            raise ConnectionError("server unavailable")

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        tool_outputs = [o for o in output if o["type"] == "function_call_output"]
        assert len(tool_outputs) >= 1
        error_payload = json.loads(tool_outputs[0]["output"])
        assert "ConnectionError" in error_payload["error"]

    @pytest.mark.parametrize(
        "body_result",
        [ConnectionError("body read failed"), asyncio.TimeoutError(), b"\xff"],
        ids=["read-error", "read-timeout", "decode-error"],
    )
    def test_sequential_calls_keep_session_cookie_when_tool_body_fails(self, body_result: Exception | bytes) -> None:
        agent, client = _make_agent_and_client()
        model_mock = _dotjson_mock(
            _multi_tool_call_response(("sec_filing_search", "search"), ("submit_final_result", "terminal"))
        )
        failed_response = _dotjson_mock({})
        failed_response.cookies = {"session": "updated"}
        failed_response.content.read = AsyncMock(side_effect=[body_result])
        final_response = _dotjson_mock({"status": "ok"})
        final_response.cookies = {"session": "updated"}
        resource_responses = iter([failed_response, final_response])

        def route_post(**kwargs):
            return model_mock if kwargs["server_name"] == _MODEL_SERVER else next(resource_responses)

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        resource_calls = [
            call for call in agent.server_client.post.call_args_list if call.kwargs["server_name"] == _RS_SERVER
        ]
        assert [call.kwargs["url_path"] for call in resource_calls] == ["/sec_filing_search", "/submit_final_result"]
        assert resource_calls[1].kwargs["cookies"] == {"session": "updated"}
        tool_outputs = [item for item in res.json()["output"] if item["type"] == "function_call_output"]
        assert "error" in json.loads(tool_outputs[0]["output"])
        assert res.json()["metadata"]["stop_reason"] == "done_tool"

    def test_model_error_terminates_loop(self) -> None:
        """Non-overflow model error → loop breaks."""
        agent, client = _make_agent_and_client()

        def fail_post(**kwargs):
            raise RuntimeError("internal server error")

        agent.server_client.post = AsyncMock(side_effect=fail_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["id"] == "error"

    def test_context_overflow_with_truncation(self) -> None:
        """Context overflow with truncate_on_overflow=True → retries after truncation.

        Need >=2 tool-call rounds so _truncate_oldest_exchange can drop one
        and keep another. Overflow on model call 3, recovery on model call 4
        via a done-tool so the loop terminates cleanly (under C1 a text
        response would keep looping with Continue. injection).
        """
        config = _make_config(truncate_on_overflow=True, max_steps=10)
        agent, client = _make_agent_and_client(config)

        tc1 = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}), call_id="c1")
        tc2 = _tool_call_response("sec_filing_search", json.dumps({"ticker": "MSFT"}), call_id="c2")
        submit = _tool_call_response("submit_final_result", json.dumps({"final_result": "Got it."}), call_id="c3")

        model_calls = {"n": 0}

        def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                model_calls["n"] += 1
                if model_calls["n"] <= 2:
                    data = tc1 if model_calls["n"] == 1 else tc2
                    return _dotjson_mock(data)
                if model_calls["n"] == 3:
                    raise Exception("maximum context length is 8192 tokens")
                return _dotjson_mock(submit)
            return _dotjson_mock({"result": "filing data"})

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        output = res.json()["output"]
        fn_names = [o.get("name") for o in output if o["type"] == "function_call"]
        assert "submit_final_result" in fn_names
        assert model_calls["n"] == 4
        assert "truncated_exchanges" not in res.json()["metadata"]

    def test_context_overflow_without_truncation_breaks(self) -> None:
        """Context overflow with truncate_on_overflow=False → loop breaks."""
        agent, client = _make_agent_and_client(_make_config(truncate_on_overflow=False))

        def fail_post(**kwargs):
            raise Exception("maximum context length is 8192 tokens")

        agent.server_client.post = AsyncMock(side_effect=fail_post)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert res.json()["id"] == "error"
        assert res.json()["metadata"]["error_cause"] == "context_overflow"

    def test_propagated_overflow_http_error_truncates_and_retries(self) -> None:
        """The model server's HTTP 400 names the overflow only in its body; the retry drops the oldest exchange."""
        agent, client = _make_agent_and_client(
            _make_config(truncate_on_overflow=True, truncate_on_window_cut=True, max_steps=10)
        )
        tc1 = _tool_call_response("sec_filing_search", json.dumps({"ticker": "AAPL"}), call_id="c1")
        tc2 = _tool_call_response("sec_filing_search", json.dumps({"ticker": "MSFT"}), call_id="c2")
        submit = _tool_call_response("submit_final_result", json.dumps({"final_result": "Got it."}), call_id="c3")
        replies = iter([_dotjson_mock(tc1), _dotjson_mock(tc2), _model_http_error(400, _PROPAGATED_OVERFLOW)])

        def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return next(replies, None) or _dotjson_mock(submit)
            return _dotjson_mock({"result": "filing data"})

        agent.server_client.post = AsyncMock(side_effect=route_post)

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["stop_reason"] == "done_tool"
        model_inputs = [
            [getattr(item, "call_id", None) for item in call.kwargs["json"].input]
            for call in agent.server_client.post.call_args_list
            if call.kwargs["server_name"] == _MODEL_SERVER
        ]
        assert len(model_inputs) == 4
        assert "c1" in model_inputs[2]
        assert "c1" not in model_inputs[3] and "c2" in model_inputs[3]
        assert res.json()["metadata"]["truncated_exchanges"] == "1"

    def _run_until_cut(self, cut: dict, budget: int | None, **config) -> tuple[Any, list[list[Any]]]:
        """Two tool rounds, then ``cut``, then a submission; returns the response and each model call's input."""
        return self._run_replies([_search("c1"), _search("c2"), cut], budget, **config)

    def _run_replies(self, replies: list[dict], budget: int | None, **config) -> tuple[Any, list[list[Any]]]:
        """The model's ``replies`` in turn, then a submission; returns the response and each model call's input."""
        agent, client = _make_agent_and_client(
            _make_config(**({"truncate_on_overflow": True, "max_steps": 10} | config))
        )
        submit = _tool_call_response("submit_final_result", json.dumps({"final_result": "Got it."}), call_id="done")
        queued = iter([_dotjson_mock(reply) for reply in replies])

        def route_post(**kwargs):
            if kwargs["server_name"] == _MODEL_SERVER:
                return next(queued, None) or _dotjson_mock(submit)
            return _dotjson_mock({"result": "filing data"})

        agent.server_client.post = AsyncMock(side_effect=route_post)
        request = _INPUT if budget is None else _INPUT | {"max_output_tokens": budget}
        res = client.post("/v1/responses", json=request)
        assert res.status_code == 200
        model_inputs = [
            list(call.kwargs["json"].input)
            for call in agent.server_client.post.call_args_list
            if call.kwargs["server_name"] == _MODEL_SERVER
        ]
        return res, model_inputs

    @pytest.mark.parametrize(
        ("reply", "budget"),
        [(_length_cut_reply(300), 1000), (_window_refusal(), 1000), (_window_refusal(), None)],
        ids=["cut", "refusal", "refusal-without-a-budget"],
    )
    def test_a_full_window_truncates_and_retries(self, reply: dict, budget: int | None) -> None:
        res, model_inputs = self._run_until_cut(reply, budget=budget, truncate_on_window_cut=True)

        assert res.json()["metadata"]["stop_reason"] == "done_tool"
        assert res.json()["metadata"]["truncated_exchanges"] == "1"
        assert len(model_inputs) == 4
        retried = [getattr(item, "call_id", None) for item in model_inputs[3]]
        assert "c1" not in retried and "c2" in retried
        assert not any(getattr(item, "type", None) == "message" for item in model_inputs[3][1:])
        assert all(item.get("type") != "message" for item in res.json()["output"])

    def test_a_discarded_reply_counts_toward_usage(self) -> None:
        res, _ = self._run_until_cut(_length_cut_reply(300), budget=1000, truncate_on_window_cut=True)

        assert res.json()["metadata"]["truncated_exchanges"] == "1"
        assert (res.json()["usage"]["input_tokens"], res.json()["usage"]["output_tokens"]) == (9000, 300)

    @pytest.mark.parametrize(
        ("reply", "budget", "config"),
        [
            (_length_cut_reply(1000), 1000, {"truncate_on_window_cut": True}),
            (_length_cut_reply(300), None, {"truncate_on_window_cut": True}),
            (_length_cut_reply(300), 1000, {"truncate_on_window_cut": False}),
            (_window_refusal(), 1000, {"truncate_on_window_cut": False}),
            (_window_refusal(), 1000, {"truncate_on_window_cut": True, "truncate_on_overflow": False}),
        ],
        ids=["whole-budget-used", "no-budget", "setting-off", "refusal-setting-off", "overflow-setting-off"],
    )
    def test_other_length_stops_still_end_the_episode(self, reply: dict, budget: int | None, config: dict) -> None:
        res, model_inputs = self._run_until_cut(reply, budget=budget, **config)

        assert res.json()["metadata"]["stop_reason"] == "max_output_tokens"
        assert "truncated_exchanges" not in res.json()["metadata"]
        assert len(model_inputs) == 3

    @pytest.mark.parametrize(
        ("reply", "stop_reason", "error_cause"),
        [(_length_cut_reply(300), "max_output_tokens", None), (_window_refusal(), "error", "context_overflow")],
        ids=["cut", "refusal"],
    )
    def test_a_full_window_with_no_exchange_to_drop_ends_the_episode(
        self, reply: dict, stop_reason: str, error_cause: str | None
    ) -> None:
        res, model_inputs = self._run_replies([reply], budget=1000, truncate_on_window_cut=True)

        metadata = res.json()["metadata"]
        assert (metadata["stop_reason"], metadata.get("error_cause")) == (stop_reason, error_cause)
        assert "truncated_exchanges" not in metadata
        assert len(model_inputs) == 1

    @pytest.mark.parametrize(
        ("replies", "stop_reason", "truncated"),
        [
            ([_length_cut_reply(300), _length_cut_reply(500)], "done_tool", "2"),
            ([_length_cut_reply(300), _length_cut_reply(300)], "max_output_tokens", "1"),
            ([_length_cut_reply(300), _search("c4"), _length_cut_reply(200)], "done_tool", "2"),
            ([_window_refusal(), _length_cut_reply(300)], "done_tool", "2"),
        ],
        ids=["longer-each-time", "capped-below-the-budget", "a-kept-reply-between", "after-a-refusal"],
    )
    def test_a_cut_right_after_another_counts_only_when_longer(
        self, replies: list[dict], stop_reason: str, truncated: str
    ) -> None:
        res, _ = self._run_replies(
            [_search("c1"), _search("c2"), _search("c3"), *replies], budget=1000, truncate_on_window_cut=True
        )

        metadata = res.json()["metadata"]
        assert (metadata["stop_reason"], metadata["truncated_exchanges"]) == (stop_reason, truncated)

    def test_the_step_limit_after_a_discarded_reply_keeps_the_last_reply_kept(self) -> None:
        res, model_inputs = self._run_until_cut(
            _length_cut_reply(300), budget=1000, truncate_on_window_cut=True, max_steps=3
        )

        assert res.json()["metadata"]["stop_reason"] == "max_turns"
        assert res.json()["metadata"]["truncated_exchanges"] == "1"
        assert len(model_inputs) == 3
        assert [item.get("call_id") for item in res.json()["output"]] == ["c2", "c2"]

    def test_propagated_overflow_http_error_without_truncation_records_overflow(self) -> None:
        agent, client = _make_agent_and_client(_make_config(truncate_on_overflow=False, truncate_on_window_cut=True))
        agent.server_client.post = AsyncMock(return_value=_model_http_error(400, _PROPAGATED_OVERFLOW))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["id"] == "error"
        assert res.json()["metadata"]["error_cause"] == "context_overflow"

    @pytest.mark.parametrize(
        "config", [{"truncate_on_overflow": True}, {}], ids=["truncate-on-overflow-only", "defaults"]
    )
    def test_without_truncate_on_window_cut_the_error_body_is_not_read(self, config: dict) -> None:
        agent, client = _make_agent_and_client(_make_config(max_steps=10, **config))
        agent.server_client.post = AsyncMock(return_value=_model_http_error(400, _PROPAGATED_OVERFLOW))

        res = client.post("/v1/responses", json=_INPUT)

        assert res.status_code == 200
        assert res.json()["metadata"]["error_cause"] == "model_call_failed"
        assert agent.server_client.post.call_count == 1

    def test_failed_model_call_records_its_cause(self) -> None:
        agent, client = _make_agent_and_client(_make_config())

        def fail_post(**kwargs):
            raise Exception("503 Service Unavailable")

        agent.server_client.post = AsyncMock(side_effect=fail_post)

        res = client.post("/v1/responses", json=_INPUT)
        metadata = res.json()["metadata"]
        assert (metadata["stop_reason"], metadata["error_cause"]) == ("error", "model_call_failed")

    def test_usage_accumulation(self) -> None:
        """Usage tokens accumulate across multiple model calls."""
        config = _make_config(max_steps=3)
        agent, client = _make_agent_and_client(config)

        usage1 = {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 30,
        }
        usage2 = {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 200,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 300,
        }

        resp1 = _reasoning_response() | {"usage": usage1}
        resp2 = _text_response("Done.") | {"usage": usage2}

        agent.server_client.post.return_value = _dotjson_mock(resp1, resp2)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        u = res.json()["usage"]
        assert u["input_tokens"] == 110
        assert u["output_tokens"] == 220
        assert u["total_tokens"] == 330

    def test_string_input_converted_to_message(self) -> None:
        """String input is automatically wrapped in a user message.

        Bounded by max_steps=1 because under C1 a text-only response no
        longer terminates the loop on its own.
        """
        config = _make_config(max_steps=1)
        agent, client = _make_agent_and_client(config)
        agent.server_client.post.return_value = _dotjson_mock(_text_response("Hi!"))

        res = client.post("/v1/responses", json={"input": "hello"})
        assert res.status_code == 200

        post_kwargs = agent.server_client.post.call_args_list[0].kwargs
        body = post_kwargs["json"]
        assert isinstance(body.input[0], NeMoGymEasyInputMessage)
        assert body.input[0].content == "hello"

    def test_incomplete_details_max_tokens_breaks(self) -> None:
        """incomplete_details with reason=max_output_tokens → loop exits."""
        agent, client = _make_agent_and_client()

        resp = _text_response("partial") | {"incomplete_details": {"reason": "max_output_tokens"}}
        agent.server_client.post.return_value = _dotjson_mock(resp)

        res = client.post("/v1/responses", json=_INPUT)
        assert res.status_code == 200
        assert len(res.json()["output"]) == 1


# ---------------------------------------------------------------------------
# Tests: run() — top-level error handling
# ---------------------------------------------------------------------------


class TestRun:
    @pytest.mark.asyncio
    async def test_run_catches_exceptions(self) -> None:
        """run() wraps exceptions and returns reward=0."""
        agent, _ = _make_agent_and_client()

        agent.server_client.post = AsyncMock(side_effect=RuntimeError("catastrophic failure"))

        body = FinanceAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": [{"role": "user", "content": "test"}]},
            }
        )
        req = MagicMock()
        req.cookies = {}
        with RequestFailureLog.capture() as log:
            result = await agent.run(req, body)
        assert result.reward == 0.0
        assert result.response.id == "error"
        # The reward is unchanged, and the crash is recorded on the request.
        (recorded,) = [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]
        assert (recorded.boundary.value, recorded.failure_kind, recorded.stage) == (
            "agent",
            "agent_run_error",
            "agent",
        )
        assert "catastrophic failure" in recorded.failure_reason
        assert log.report.failure_id is None


def _status_mock(status: int) -> MagicMock:
    response = MagicMock()
    response.ok = status < 400
    response.status = status
    response.content.read = AsyncMock(return_value=b'{"detail": "Could not reach the server worker"}')
    return response


class TestResourcesServerRetries:
    @pytest.fixture(autouse=True)
    def _no_waits(self, monkeypatch) -> list:
        self.raised = []

        async def fake_raise_for_status(response) -> None:
            if not response.ok:
                self.raised.append(response.status)
                raise ClientResponseError(request_info=MagicMock(), history=(), status=response.status)

        self.sleeps = []

        async def fake_sleep(delay: float) -> None:
            self.sleeps.append(delay)

        monkeypatch.setattr(finance_agent_app, "raise_for_status", fake_raise_for_status)
        monkeypatch.setattr(finance_agent_app.asyncio, "sleep", fake_sleep)

    @pytest.mark.asyncio
    async def test_a_gateway_status_is_retried_until_it_succeeds(self) -> None:
        agent, _ = _make_agent_and_client(_make_config(resources_server_retries=3))
        ok = _status_mock(200)
        agent.server_client.post = AsyncMock(side_effect=[_status_mock(502), _status_mock(504), ok])

        assert await agent._post_resources_server("/verify", {"a": 1}, {}) is ok
        assert agent.server_client.post.await_count == 3
        assert all(call.kwargs["url_path"] == "/verify" for call in agent.server_client.post.await_args_list)
        assert self.sleeps == [1.0, 2.0]
        assert self.raised == []

    @pytest.mark.asyncio
    async def test_the_last_gateway_status_fails_the_call(self) -> None:
        agent, _ = _make_agent_and_client(_make_config(resources_server_retries=1))
        agent.server_client.post = AsyncMock(side_effect=[_status_mock(502), _status_mock(502)])

        with pytest.raises(ClientResponseError, match="^502"):
            await agent._post_resources_server("/verify", {}, {})
        assert agent.server_client.post.await_count == 2

    @pytest.mark.asyncio
    async def test_other_statuses_are_not_retried(self) -> None:
        agent, _ = _make_agent_and_client(_make_config(resources_server_retries=3))
        agent.server_client.post = AsyncMock(side_effect=[_status_mock(500)])

        with pytest.raises(ClientResponseError, match="^500"):
            await agent._post_resources_server("/seed_session", {}, {})
        assert agent.server_client.post.await_count == 1
        assert self.sleeps == []

    @pytest.mark.asyncio
    async def test_a_gateway_status_whose_body_cannot_be_read_is_still_retried(self) -> None:
        agent, _ = _make_agent_and_client(_make_config(resources_server_retries=1))
        cut = _status_mock(502)
        cut.content.read = AsyncMock(side_effect=ClientPayloadError("cut"))
        ok = _status_mock(200)
        agent.server_client.post = AsyncMock(side_effect=[cut, ok])

        assert await agent._post_resources_server("/seed_session", {"a": 1}, {"c": "1"}) is ok
        first, second = agent.server_client.post.await_args_list
        assert first.kwargs == second.kwargs
        assert self.sleeps == [1.0]

    _GENERATED = _text_response("Revenue was $5B.")
    _GRADED = {"responses_create_params": _INPUT, "response": _GENERATED, "reward": 1.0, "final_answer": "$5B"}

    async def _run(self, *verify_replies, seed_replies=(), **overrides):
        agent, _ = _make_agent_and_client(_make_config(resources_server_retries=1, **overrides))
        agent.server_client.post = AsyncMock(
            side_effect=[*seed_replies, _status_mock(200), _dotjson_mock(self._GENERATED), *verify_replies]
        )
        body = FinanceAgentRunRequest.model_validate(
            {"responses_create_params": _INPUT, "instance_config": {"task": "t1"}}
        )
        request = MagicMock()
        request.cookies = {}
        return await agent.run(request, body)

    def _assert_masked_rollout(self, result, failure_kind: str) -> None:
        assert result.reward == 0.0
        assert result.mask_sample is True
        assert result.failure_kind == failure_kind
        assert result.instance_config == {"task": "t1", "mask_sample": True}
        assert result.response.id == self._GENERATED["id"]
        assert result.response.output[0].content[0].text == "Revenue was $5B."

    @pytest.mark.asyncio
    async def test_exhausted_gateway_retries_keep_the_rollout_masked_when_enabled(self) -> None:
        result = await self._run(_status_mock(502), _status_mock(502), keep_response_on_verify_failure=True)

        self._assert_masked_rollout(result, "judge_failed")

    @pytest.mark.asyncio
    async def test_a_verify_reply_cut_off_mid_read_keeps_the_rollout_masked_when_enabled(self) -> None:
        cut = _status_mock(200)
        cut.read = AsyncMock(side_effect=ClientPayloadError("cut"))

        result = await self._run(cut, keep_response_on_verify_failure=True)

        self._assert_masked_rollout(result, "agent_route_failed")

    @pytest.mark.asyncio
    async def test_a_seed_gateway_status_with_an_unreadable_body_is_retried_through_run(self) -> None:
        cut = _status_mock(502)
        cut.content.read = AsyncMock(side_effect=ClientPayloadError("cut"))

        result = await self._run(_dotjson_mock(self._GRADED), seed_replies=[cut])

        assert result.reward == 1.0
        assert result.response.id == self._GENERATED["id"]
        assert self.sleeps == [1.0]

    @pytest.mark.asyncio
    async def test_a_successful_verify_passes_through_unchanged_when_enabled(self) -> None:
        result = await self._run(_dotjson_mock(self._GRADED), keep_response_on_verify_failure=True)

        assert result.reward == 1.0
        assert result.mask_sample is False
        assert result.failure_kind is None
        assert result.final_answer == "$5B"

    @pytest.mark.asyncio
    async def test_a_failed_verify_returns_the_empty_error_response_by_default(self) -> None:
        result = await self._run(_status_mock(502), _status_mock(502))

        assert result.reward == 0.0
        assert result.response.id == "error"
        assert result.response.output == []

    @pytest.mark.asyncio
    async def test_a_verify_reply_cut_off_mid_read_returns_the_empty_error_response_by_default(self) -> None:
        cut = _status_mock(200)
        cut.read = AsyncMock(side_effect=ClientPayloadError("cut"))

        result = await self._run(cut)

        assert result.reward == 0.0
        assert result.mask_sample is False
        assert result.response.id == "error"
        assert result.response.output == []

    @pytest.mark.asyncio
    async def test_a_masked_rollout_is_left_out_of_the_mean_reward(self) -> None:
        masked = await self._run(_status_mock(502), _status_mock(502), keep_response_on_verify_failure=True)
        rows = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, **masked.model_dump()},
        ]

        metrics = compute_aggregate_metrics(rows).agent_metrics

        assert metrics["mean/reward"] == 1.0
        assert metrics["coverage/masked_rollouts"] == 1

    @pytest.mark.asyncio
    async def test_no_retries_by_default(self) -> None:
        agent, _ = _make_agent_and_client()
        agent.server_client.post = AsyncMock(side_effect=[_status_mock(502)])

        with pytest.raises(ClientResponseError, match="^502"):
            await agent._post_resources_server("/verify", {}, {})
        assert agent.server_client.post.await_count == 1
