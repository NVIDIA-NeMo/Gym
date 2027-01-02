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
from copy import deepcopy
from types import SimpleNamespace, UnionType
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    NotRequired,
    Required,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import openai
import orjson
import pytest
from openai.types.chat import ChatCompletionToolChoiceOptionParam
from openai.types.chat.chat_completion import ChatCompletion
from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming
from openai.types.responses import (
    EasyInputMessage,
    FunctionTool,
    ResponseCodeInterpreterToolCall,
    ResponseComputerToolCall,
    ResponseCustomToolCall,
    ResponseFileSearchToolCall,
    ResponseFunctionToolCall,
    ResponseFunctionWebSearch,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseReasoningItem,
)
from openai.types.responses.response import Response
from openai.types.responses.response_create_params import ResponseCreateParamsBase, ToolChoice, ToolParam
from openai.types.responses.response_input_item import (
    AdditionalTools as InputAdditionalTools,
)
from openai.types.responses.response_input_item import (
    ComputerCallOutput as InputComputerCallOutput,
)
from openai.types.responses.response_input_item import (
    FunctionCallOutput as InputFunctionCallOutput,
)
from openai.types.responses.response_input_item import (
    Message as InputMessage,
)
from openai.types.responses.response_input_item import ResponseInputItem
from openai.types.responses.response_output_item import (
    ImageGenerationCall,
    LocalShellCall,
    McpApprovalRequest,
    McpCall,
    McpListTools,
)
from pydantic import ValidationError

from nemo_gym.core import responses_api_types as responses_api_types_module
from nemo_gym.core.responses_api_types import (
    CHAT_REQUEST_IGNORED_CLIENT_FIELDS,
    CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS,
    RESPONSES_TO_TRAIN,
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymChatCompletionMessage,
    NeMoGymChatCompletionMessageCustomToolCall,
    NeMoGymChoice,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymImageGenerationCall,
    NeMoGymLocalShellCall,
    NeMoGymMessage,
    NeMoGymResponse,
    NeMoGymResponseAdditionalTools,
    NeMoGymResponseCodeInterpreterToolCall,
    NeMoGymResponseComputerCallOutput,
    NeMoGymResponseComputerToolCall,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseCustomToolCall,
    NeMoGymResponseCustomToolCallOutput,
    NeMoGymResponseCustomToolCallOutputInputItem,
    NeMoGymResponseCustomToolCallOutputItem,
    NeMoGymResponseFileSearchToolCall,
    NeMoGymResponseFunctionCallOutput,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseFunctionWebSearch,
    NeMoGymResponseInputItem,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseMcpApprovalRequest,
    NeMoGymResponseMcpCall,
    NeMoGymResponseMcpListTools,
    NeMoGymResponseOutputItem,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    TokenIDLogProbMixin,
    accumulate_response_usage,
    training_variant_of,
)
from nemo_gym.models.chat_completions_converter import (
    _RESPONSE_NON_BOUNDARY_TYPES,
    _RESPONSE_OUTPUT_BOUNDARY_TYPES,
)
from nemo_gym.trajectory.trajectory_record import AgentInvocation


def _response_with_output(output: list) -> dict:
    return {
        "id": "resp_1",
        "created_at": 0.0,
        "model": "gpt-oss-120b",
        "object": "response",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": output,
    }


class TestNeMoGymResponseCreateParamsNonStreaming:
    def test_seed_rejected_at_top_level(self) -> None:
        """seed is not part of the OpenAI Responses schema; it must be passed via metadata.extra_body."""
        with pytest.raises(ValidationError):
            NeMoGymResponseCreateParamsNonStreaming(input="hello", seed=42)

    def test_seed_via_metadata_extra_body(self) -> None:
        """seed passed through metadata.extra_body round-trips through the strict schema."""
        params = NeMoGymResponseCreateParamsNonStreaming(input="hello", metadata={"extra_body": '{"seed": 42}'})
        assert params.metadata["extra_body"] == '{"seed": 42}'

    def test_unknown_field_still_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            NeMoGymResponseCreateParamsNonStreaming(input="hello", not_a_real_field=1)

    def test_response_tool_null_defer_loading_normalized_for_replay(self) -> None:
        response_tool = FunctionTool(
            name="get_weather",
            parameters={"type": "object", "properties": {}},
            strict=None,
            type="function",
        )
        response_tool_dump = response_tool.model_dump()
        assert response_tool_dump["defer_loading"] is None

        replay = NeMoGymResponseCreateParamsNonStreaming(input="hello", tools=[response_tool_dump])

        assert replay.tools[0]["defer_loading"] is False
        assert replay.tools[0]["strict"] is None

    @pytest.mark.parametrize(
        "role",
        ["unknown", "user", "assistant", "system", "critic", "discriminator", "developer", "tool"],
    )
    def test_additional_tools_output_preserved_then_normalized_for_replay(self, role: str) -> None:
        payload = {"type": "additional_tools", "id": "at_1", "role": role, "tools": []}

        response = NeMoGymResponse.model_validate(_response_with_output([payload]))
        assert isinstance(response.output[0], NeMoGymResponseAdditionalTools)
        assert response.output[0].role == role
        output_dump = response.model_dump(mode="json")["output"][0]
        assert output_dump["role"] == role

        replay = NeMoGymResponseCreateParamsNonStreaming(input=[output_dump])
        replay_dump = replay.model_dump(mode="json", exclude_unset=True)["input"][0]
        assert replay_dump["role"] == "developer"
        assert (
            InputAdditionalTools.model_validate(replay_dump).model_dump(mode="json", exclude_unset=True) == replay_dump
        )

    @pytest.mark.parametrize(
        "item",
        [
            NeMoGymResponseOutputMessage(
                id="msg_1", content=[NeMoGymResponseOutputText(text="hi", annotations=[])], status="completed"
            ),
            NeMoGymResponseFunctionToolCall(call_id="call_1", name="get_weather", arguments="{}"),
            NeMoGymResponseReasoningItem(id="rs_1", summary=[]),
        ],
        ids=["message", "function_call", "reasoning"],
    )
    def test_typed_output_item_keeps_its_default_tags_on_replay(self, item: Any) -> None:
        # A typed item left at its default type and role must replay as the same item, not lose those tags.
        replay = NeMoGymResponseCreateParamsNonStreaming(input=[item])

        assert type(replay.input[0]) is type(item)
        assert replay.input[0].model_dump(mode="json") == item.model_dump(mode="json")

    def test_failed_computer_output_preserved_then_status_removed_for_replay(self) -> None:
        payload = {
            "type": "computer_call_output",
            "id": "cco_1",
            "call_id": "call_1",
            "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,x"},
            "status": "failed",
        }

        response = NeMoGymResponse.model_validate(_response_with_output([payload]))
        assert isinstance(response.output[0], NeMoGymResponseComputerCallOutput)
        assert response.output[0].status == "failed"
        output_dump = response.model_dump(mode="json")["output"][0]
        assert output_dump["status"] == "failed"

        replay = NeMoGymResponseCreateParamsNonStreaming(input=[output_dump])
        replay_dump = replay.model_dump(mode="json", exclude_unset=True)["input"][0]
        assert "status" not in replay_dump
        assert (
            InputComputerCallOutput.model_validate(replay_dump).model_dump(mode="json", exclude_unset=True)
            == replay_dump
        )

    @pytest.mark.parametrize(
        "tool_type",
        [
            "web_search",
            "web_search_2025_08_26",
            "web_search_preview",
            "web_search_preview_2025_03_11",
        ],
    )
    def test_web_search_tool_variants_validate(self, tool_type: str) -> None:
        params = NeMoGymResponseCreateParamsNonStreaming.model_validate(
            {
                "input": "Find the current documentation.",
                "tools": [{"type": tool_type}],
            }
        )

        assert params.model_dump(mode="json")["tools"] == [{"type": tool_type}]


class TestNeMoGymResponse:
    def test_web_search_call_round_trip(self) -> None:
        response_payload = {
            "id": "resp_123",
            "created_at": 1_725_000_000,
            "model": "gpt-5-mini-2025-08-07",
            "object": "response",
            "output": [
                {
                    "id": "rs_123",
                    "type": "reasoning",
                    "summary": [],
                },
                {
                    "id": "ws_123",
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "query": "Python package documentation",
                        "provider_trace": "forward-compatible",
                        "sources": [
                            {
                                "type": "url",
                                "url": "https://docs.python.org/3/",
                            }
                        ],
                    },
                },
                {
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "The Python documentation is available.",
                            "annotations": [],
                        }
                    ],
                },
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        response = NeMoGymResponse.model_validate(response_payload)

        web_search_call = response.output[1]
        assert isinstance(web_search_call, NeMoGymResponseFunctionWebSearch)
        assert web_search_call.status == "completed"
        assert web_search_call.model_dump(mode="json")["action"] == response_payload["output"][1]["action"]

        serialized = response.model_dump(mode="json")
        assert serialized["output"][1] == response_payload["output"][1]
        assert NeMoGymResponse.model_validate(serialized).model_dump(mode="json") == serialized

    @pytest.mark.parametrize(
        "action",
        [
            {
                "type": "search",
                "queries": ["Python package documentation", "Python package API"],
                "provider_trace": "queries-only",
            },
            {
                "type": "open_page",
                "url": None,
                "provider_trace": "nullable-url",
            },
            {
                "type": "find_in_page",
                "url": "https://docs.python.org/3/",
                "pattern": "socket",
                "provider_trace": "current-action-name",
            },
            {
                "type": "browse",
                "url": "https://example.com",
                "provider_trace": "future-action",
            },
        ],
    )
    def test_web_search_call_accepts_current_action_shapes_and_preserves_payload(
        self,
        action: dict,
    ) -> None:
        payload = {
            "id": "ws_123",
            "type": "web_search_call",
            "status": "completed",
            "action": action,
        }

        web_search_call = NeMoGymResponseFunctionWebSearch.model_validate(payload)

        assert web_search_call.model_dump(mode="json")["action"] == action
        assert web_search_call.model_dump(mode="json") == payload
        assert (
            NeMoGymResponseFunctionWebSearch.model_validate(web_search_call.model_dump(mode="json")).model_dump(
                mode="json"
            )
            == payload
        )

    def test_web_search_call_can_be_replayed_as_input(self) -> None:
        payload = {
            "id": "ws_123",
            "type": "web_search_call",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "provider bookkeeping",
            },
        }

        params = NeMoGymResponseCreateParamsNonStreaming.model_validate({"input": [payload]})

        assert isinstance(params.input, list)
        assert isinstance(params.input[0], NeMoGymResponseFunctionWebSearch)
        assert params.input[0].model_dump(mode="json") == payload

    def test_output_text_logprobs_replay_as_input_and_serialize_repeatedly(self) -> None:
        """A next-turn request that replays assistant logprobs encodes completely on every serialization."""
        logprobs = [
            {
                "token": "hi",
                "bytes": [104, 105],
                "logprob": -0.1,
                "top_logprobs": [{"token": "hi", "bytes": [104, 105], "logprob": -0.1}],
            }
        ]
        response = NeMoGymResponse.model_validate(
            {
                "id": "resp_1",
                "created_at": 0,
                "model": "m",
                "object": "response",
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hi", "annotations": [], "logprobs": logprobs}],
                    },
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "lookup",
                        "arguments": "{}",
                        "status": "completed",
                    },
                ],
            }
        )
        body = NeMoGymResponseCreateParamsNonStreaming.model_validate({"input": [{"role": "user", "content": "q"}]})
        # This follows simple_agent, which deep-copies the body and then appends the model output and the tool result.
        body = body.model_copy(deep=True)
        new_body = body.model_copy(
            update={"input": [*body.input, *response.output, NeMoGymFunctionCallOutput(call_id="call_1", output="ok")]}
        )

        for _ in range(2):
            encoded = orjson.loads(orjson.dumps(new_body.model_dump(exclude_unset=True)))
            assert encoded["input"][1]["content"][0]["logprobs"] == logprobs
            assert encoded["input"][2]["type"] == "function_call"
            assert encoded["input"][3] == {"call_id": "call_1", "output": "ok"}
            assert response.model_dump(mode="json")["output"][0]["content"][0]["logprobs"] == logprobs

    def test_web_search_call_keeps_typed_sdk_actions(self) -> None:
        from openai.types.responses.response_function_web_search import (
            ActionOpenPage,
            ActionSearch,
            ResponseFunctionWebSearch,
        )

        payload = {
            "id": "ws_1",
            "type": "web_search_call",
            "status": "completed",
            "action": {"type": "search", "query": "q"},
        }
        web_search_call = NeMoGymResponseFunctionWebSearch.model_validate(payload)
        assert isinstance(web_search_call.action, ActionSearch)
        assert web_search_call.action.query == "q"
        assert web_search_call.model_dump(mode="json") == payload

        built = NeMoGymResponseFunctionWebSearch(
            id="ws_2", type="web_search_call", status="completed", action=ActionSearch(type="search", query="q")
        )
        assert built.model_dump(mode="json")["action"] == {"type": "search", "query": "q"}

        sdk_item = ResponseFunctionWebSearch(
            id="ws_3",
            type="web_search_call",
            status="completed",
            action=ActionOpenPage(type="open_page", url="https://a"),
        )
        converted = NeMoGymResponseFunctionWebSearch.model_validate(sdk_item, from_attributes=True)
        assert isinstance(converted.action, ActionOpenPage)

        unknown = {"id": "ws_4", "type": "web_search_call", "status": "completed", "action": {"type": "future-action"}}
        assert NeMoGymResponseFunctionWebSearch.model_validate(unknown).action == {"type": "future-action"}

    def test_web_search_call_accepts_missing_action_and_preserves_omission(self) -> None:
        payload = {
            "id": "ws_123",
            "type": "web_search_call",
            "status": "completed",
        }

        web_search_call = NeMoGymResponseFunctionWebSearch.model_validate(payload)

        assert web_search_call.action is None
        assert web_search_call.model_dump(mode="json") == payload


class TestChatCompletionFinishReasons:
    @pytest.mark.parametrize("stop_reason", [None, 0, 11, "repetition_detected"])
    def test_vllm_repetition_finish_reason_is_sdk_compatible(self, stop_reason: str | int | None) -> None:
        payload = {
            "id": "chatcmpl-repetition",
            "object": "chat.completion",
            "created": 1,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "repetition",
                    "stop_reason": stop_reason,
                    "message": {"role": "assistant", "content": "Retained answer."},
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        original = deepcopy(payload)

        completion = NeMoGymChatCompletion.model_validate(payload)
        saved = NeMoGymChatCompletion.model_validate_json(completion.model_dump_json(exclude_unset=True))

        expected = deepcopy(original)
        expected["choices"][0].update(finish_reason="stop", native_finish_reason="repetition")
        assert saved.model_dump(exclude_unset=True) == expected
        assert payload == original
        assert type(saved.choices[0].stop_reason) is type(stop_reason)
        sdk = ChatCompletion.model_validate_json(saved.model_dump_json(exclude_unset=True))
        assert sdk.choices[0].finish_reason == "stop"
        assert sdk.choices[0].native_finish_reason == "repetition"

    @pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter", "tool_calls", "function_call"])
    def test_standard_finish_reasons_are_unchanged(self, finish_reason: str) -> None:
        payload = {
            "index": 0,
            "finish_reason": finish_reason,
            "stop_reason": 0,
            "message": {"role": "assistant", "content": "Retained answer."},
        }

        choice = NeMoGymChoice.model_validate(payload)

        assert choice.model_dump(exclude_unset=True) == payload
        assert "native_finish_reason" not in choice.model_dump()

    def test_unrecognized_finish_reason_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="finish_reason"):
            NeMoGymChoice.model_validate(
                {
                    "index": 0,
                    "finish_reason": "unknown_provider_error",
                    "stop_reason": "repetition_detected",
                    "message": {"role": "assistant", "content": "Retained answer."},
                }
            )


class TestTokenMetadataValidation:
    @pytest.mark.parametrize(
        "token_metadata",
        [
            {"generation_token_ids": [2], "generation_log_probs": [-0.1]},
            {
                "prompt_token_ids": [1],
                "generation_token_ids": {"invalid": "shape"},
                "generation_log_probs": [-0.1],
            },
        ],
        ids=["partial", "malformed"],
    )
    def test_chat_request_rejects_invalid_metadata_instead_of_falling_back(self, token_metadata: dict) -> None:
        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[
                    {
                        "role": "assistant",
                        "content": "answer",
                        **token_metadata,
                    }
                ]
            )

    def test_chat_response_rejects_partial_metadata_instead_of_falling_back(self) -> None:
        with pytest.raises(ValidationError):
            NeMoGymChoice(
                index=0,
                finish_reason="stop",
                message={
                    "role": "assistant",
                    "content": "answer",
                    "prompt_token_ids": [1],
                },
            )

    @pytest.mark.parametrize("container", ["input", "output"])
    def test_response_items_reject_partial_metadata(self, container: str) -> None:
        item = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "answer", "annotations": []}],
            "prompt_token_ids": [1],
        }

        with pytest.raises(ValidationError, match="Token metadata must include all required fields"):
            if container == "input":
                NeMoGymResponseCreateParamsNonStreaming(input=[item])
            else:
                NeMoGymResponse.model_validate(_response_with_output([item]))


class TestDiscriminatedResponseItems:
    _TOKEN_METADATA = {
        "prompt_token_ids": [1, 2],
        "generation_token_ids": [3],
        "generation_log_probs": [-0.1],
        "routed_experts": [[[0, 1]]],
    }

    @pytest.mark.parametrize(
        "payload, expected_type",
        [
            (
                {"type": "message", "role": "user", "content": "question", "phase": "commentary"},
                NeMoGymEasyInputMessage,
            ),
            (
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "question"}],
                },
                NeMoGymEasyInputMessage,
            ),
            (
                {
                    "type": "message",
                    "role": "system",
                    "status": "completed",
                    "content": [{"type": "input_text", "text": "instructions"}],
                },
                NeMoGymMessage,
            ),
            (
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "answer", "annotations": []}],
                    "phase": "final_answer",
                },
                NeMoGymResponseOutputMessage,
            ),
            (
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "input_text", "text": "local observation"}],
                },
                NeMoGymEasyInputMessage,
            ),
            (
                {
                    "type": "message",
                    "id": "msg_2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [],
                },
                NeMoGymResponseOutputMessage,
            ),
            (
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                },
                NeMoGymEasyInputMessage,
            ),
        ],
        ids=[
            "easy-string",
            "easy-input-content",
            "input-status",
            "output-content",
            "assistant-input-content",
            "output-empty-content",
            "easy-empty-content",
        ],
    )
    def test_message_shape_selects_concrete_class(self, payload: dict, expected_type: type) -> None:
        request_item = NeMoGymResponseCreateParamsNonStreaming(input=[payload]).input[0]
        response_item = NeMoGymResponse.model_validate(_response_with_output([payload])).output[0]

        assert type(request_item) is expected_type
        assert type(response_item) is expected_type

    @pytest.mark.parametrize(
        "base_type, payload",
        [
            (
                NeMoGymEasyInputMessage,
                {"type": "message", "role": "user", "content": "question", "phase": "commentary"},
            ),
            (
                NeMoGymMessage,
                {
                    "type": "message",
                    "role": "developer",
                    "status": "in_progress",
                    "content": [{"type": "input_text", "text": "instructions"}],
                },
            ),
            (
                NeMoGymResponseOutputMessage,
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "incomplete",
                    "content": [{"type": "refusal", "refusal": "no"}],
                    "phase": "final_answer",
                },
            ),
            (
                NeMoGymResponseFunctionToolCall,
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{}",
                    "status": "completed",
                    "namespace": "tools",
                },
            ),
            (
                NeMoGymResponseReasoningItem,
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": "opaque",
                },
            ),
        ],
        ids=["easy-message", "input-message", "output-message", "function-call", "reasoning"],
    )
    def test_all_training_variants_preserve_fields_and_revalidate(self, base_type: type, payload: dict) -> None:
        payload = {**payload, **self._TOKEN_METADATA}
        expected_type = RESPONSES_TO_TRAIN[base_type]

        request = NeMoGymResponseCreateParamsNonStreaming(input=[payload])
        response = NeMoGymResponse.model_validate(_response_with_output([payload]))
        assert type(request.input[0]) is expected_type
        assert type(response.output[0]) is expected_type

        request_dump = request.model_dump(mode="json", exclude_unset=True)
        response_dump = response.model_dump(mode="json", exclude_unset=True)
        for key, value in payload.items():
            assert request_dump["input"][0][key] == value
            assert response_dump["output"][0][key] == value

        revalidated_request = NeMoGymResponseCreateParamsNonStreaming.model_validate(request_dump)
        revalidated_response = NeMoGymResponse.model_validate(response_dump)
        assert type(revalidated_request.input[0]) is expected_type
        assert type(revalidated_response.output[0]) is expected_type
        assert revalidated_request.model_dump(mode="json", exclude_unset=True) == request_dump
        assert revalidated_response.model_dump(mode="json", exclude_unset=True) == response_dump

        instance = expected_type.model_validate(payload)
        assert type(NeMoGymResponseCreateParamsNonStreaming(input=[instance]).input[0]) is expected_type
        assert type(NeMoGymResponse.model_validate(_response_with_output([instance])).output[0]) is expected_type

    def test_typeless_input_uses_field_preserving_fallback(self) -> None:
        payload = {"role": "tool", "tool_call_id": "call_1", "content": "result", "provider_field": {"x": 1}}

        request = NeMoGymResponseCreateParamsNonStreaming(input=[payload])

        assert type(request.input[0]) is NeMoGymResponseMcpListTools
        assert request.model_dump(mode="json", exclude_unset=True)["input"][0] == payload

    def test_function_call_output_models_route_by_output_fields(self) -> None:
        input_payload = {"type": "function_call_output", "call_id": "call_1", "output": "result"}
        output_payload = {
            **input_payload,
            "id": "fco_1",
            "status": "completed",
        }

        request_item = NeMoGymResponseCreateParamsNonStreaming(input=[input_payload]).input[0]
        local_output_item = NeMoGymResponse.model_validate(_response_with_output([input_payload])).output[0]
        provider_output_item = NeMoGymResponse.model_validate(_response_with_output([output_payload])).output[0]

        assert type(request_item) is NeMoGymFunctionCallOutput
        assert type(local_output_item) is NeMoGymFunctionCallOutput
        assert type(provider_output_item) is NeMoGymResponseFunctionCallOutput
        assert provider_output_item.model_dump(mode="json", exclude_unset=True) == output_payload

    @pytest.mark.parametrize("id_fields", [{}, {"id": None}, {"id": "provider-message"}])
    @pytest.mark.parametrize("mode", ["python", "json"])
    @pytest.mark.parametrize("token_metadata", [{}, _TOKEN_METADATA], ids=["plain", "training"])
    @pytest.mark.parametrize("content", [[], [{"type": "input_text", "text": "literal <think>text</think>\n"}]])
    def test_canonical_input_message_id_survives_wire_round_trip(
        self, id_fields: dict, mode: str, token_metadata: dict, content: list
    ) -> None:
        payload = {
            "type": "message",
            "role": "assistant",
            "content": content,
            **id_fields,
            **token_metadata,
        }
        request = NeMoGymResponseCreateParamsNonStreaming(input=[payload])
        request_dump = request.model_dump(mode=mode)
        item = request_dump["input"][0]
        assert item.get("id") == id_fields.get("id")
        assert ("id" in item) == (id_fields.get("id") is not None)
        assert "status" not in item
        reloaded = NeMoGymResponseCreateParamsNonStreaming.model_validate(request_dump)
        assert reloaded.model_dump(mode=mode) == request_dump
        response = NeMoGymResponse.model_validate(_response_with_output(reloaded.input))
        response_dump = response.model_dump(mode=mode)
        assert response_dump["output"][0] == item
        assert NeMoGymResponse.model_validate(response_dump).model_dump(mode=mode) == response_dump
        assert isinstance(response.output[0], TokenIDLogProbMixin) == bool(token_metadata)

    @pytest.mark.parametrize("with_id", [False, True])
    def test_custom_tool_output_input_round_trips_without_inventing_status(self, with_id: bool) -> None:
        payload = {"type": "custom_tool_call_output", "call_id": "call_1", "output": "tool failed"}
        if with_id:
            payload["id"] = "provider-result"
        request_item = NeMoGymResponseCreateParamsNonStreaming(input=[payload]).input[0]
        response = NeMoGymResponse.model_validate(_response_with_output([payload]))
        assert type(request_item) is NeMoGymResponseCustomToolCallOutput
        assert type(response.output[0]) is NeMoGymResponseCustomToolCallOutputInputItem
        assert request_item.model_dump(mode="json", exclude_unset=True) == payload
        dumped = response.model_dump(mode="json", exclude_unset=True)
        assert dumped["output"] == [payload]
        assert NeMoGymResponse.model_validate(dumped).model_dump(mode="json", exclude_unset=True) == dumped
        assert "status" not in dumped["output"][0]

    def test_custom_tool_output_provider_envelope_preserves_status(self) -> None:
        payload = {
            "type": "custom_tool_call_output",
            "call_id": "call_1",
            "output": "tool failed",
            "id": "provider-result",
            "status": "incomplete",
        }
        response = NeMoGymResponse.model_validate(_response_with_output([payload]))
        assert type(response.output[0]) is NeMoGymResponseCustomToolCallOutputItem
        assert response.model_dump(mode="json", exclude_unset=True)["output"] == [payload]

    @pytest.mark.parametrize("token_metadata", [{}, _TOKEN_METADATA], ids=["plain", "training"])
    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_reasoning_input_without_id_survives_full_dumps(self, token_metadata: dict, mode: str) -> None:
        payload = {"type": "reasoning", "summary": [], "encrypted_content": "opaque", **token_metadata}

        request = NeMoGymResponseCreateParamsNonStreaming(input=[payload])
        dumped = request.model_dump(mode=mode)
        revalidated = NeMoGymResponseCreateParamsNonStreaming.model_validate(dumped)
        invocation = AgentInvocation(invocation_id="i", conversation=request.input)
        reloaded = AgentInvocation.model_validate(invocation.model_dump(mode=mode))

        assert "id" not in dumped["input"][0]
        assert type(revalidated.input[0]) is type(request.input[0])
        assert revalidated.input[0].model_dump(mode=mode) == dumped["input"][0]
        assert "id" not in reloaded.model_dump(mode=mode)["conversation"][0]
        assert isinstance(request.input[0], TokenIDLogProbMixin) == bool(token_metadata)

    def test_reasoning_with_id_keeps_it_and_null_or_missing_output_id_is_rejected(self) -> None:
        with_id = {"type": "reasoning", "id": "rs_original", "summary": [], "encrypted_content": "opaque"}

        request = NeMoGymResponseCreateParamsNonStreaming(input=[with_id])

        assert type(request.input[0]) is NeMoGymResponseReasoningItem
        assert request.model_dump(mode="json")["input"][0]["id"] == "rs_original"
        with pytest.raises(ValidationError):
            NeMoGymResponseCreateParamsNonStreaming(input=[{**with_id, "id": None}])
        without_id = {key: value for key, value in with_id.items() if key != "id"}
        with pytest.raises(ValidationError):
            NeMoGymResponse.model_validate(_response_with_output([without_id]))


class TestNeMoGymChatCompletionSchemas:
    def test_copilot_replays_chat_response_with_null_annotations(self) -> None:
        message = NeMoGymChatCompletionMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}
            ],
        ).model_dump(mode="json")
        assert message["annotations"] is None
        original = deepcopy(message)
        params = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[message, {"role": "tool", "tool_call_id": "call_1", "content": "/app"}]
        )
        replayed = params.model_dump(exclude_unset=True)["messages"]
        assert replayed[0] == {key: value for key, value in original.items() if key != "annotations"}
        assert replayed[1] == {"role": "tool", "tool_call_id": "call_1", "content": "/app"}
        assert message == original

    def test_copilot_replays_chat_response_with_empty_annotations(self) -> None:
        # A provider may return "annotations": []; the Model Server passes the message through unchanged.
        message = NeMoGymChatCompletionMessage(role="assistant", content="done", annotations=[]).model_dump(
            mode="json"
        )
        assert message["annotations"] == []
        params = NeMoGymChatCompletionCreateParamsNonStreaming(messages=[{"role": "user", "content": "x"}, message])
        assert "annotations" not in params.model_dump(exclude_unset=True)["messages"][1]

    @pytest.mark.parametrize(
        "content",
        ["Build finished\n<shellId: 30 completed with exit code 0>", [{"type": "text", "text": "Build finished"}]],
    )
    def test_copilot_background_tool_message_source_is_not_forwarded(self, content: object) -> None:
        tool_result = {
            "role": "tool",
            "tool_call_id": "background-call",
            "content": content,
            "__copilotMessageSource": {"kind": "tool", "name": "read_bash", "summary": "Reading command output"},
        }
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "background-call",
                            "type": "function",
                            "function": {"name": "read_bash", "arguments": '{"shellId":"30","delay":0}'},
                        }
                    ],
                },
                tool_result,
            ]
        }
        original = deepcopy(payload)
        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)
        expected = deepcopy(original)
        del expected["messages"][1]["__copilotMessageSource"]
        assert params.model_dump(exclude_unset=True) == expected
        assert payload == original

    @pytest.mark.parametrize("extra", ["__copilotMessageSourceUnknown", "other_client_metadata"])
    def test_copilot_background_tool_other_metadata_remains_strict(self, extra: str) -> None:
        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
                {"messages": [{"role": "tool", "tool_call_id": "call", "content": "result", extra: {"kind": "tool"}}]}
            )

    def test_nonempty_response_annotations_are_not_silently_discarded(self) -> None:
        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[{"role": "assistant", "content": "answer", "annotations": [{"type": "url_citation"}]}]
            )

    @pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
    @pytest.mark.parametrize("value", ["Inspect the repository first.", None])
    def test_assistant_reasoning_round_trips_between_tool_calls(self, field: str, value: str | None) -> None:
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    field: value,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "terminal", "arguments": '{"command":"ls"}'},
                        }
                    ],
                }
            ]
        }

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)

        assert params.model_dump(mode="json", exclude_unset=True) == payload

    @pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
    @pytest.mark.parametrize("value", [42, ["reasoning"], {"text": "reasoning"}])
    def test_assistant_reasoning_rejects_non_string_values(self, field: str, value: object) -> None:
        with pytest.raises(ValidationError) as exc_info:
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
                {"messages": [{"role": "assistant", "content": "", field: value}]}
            )

        assert any(error["loc"][-1] == field and error["type"] == "string_type" for error in exc_info.value.errors())

    def test_assistant_reasoning_does_not_allow_unknown_fields(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
                {"messages": [{"role": "assistant", "reasoning": "Think first.", "unknown_assistant_field": "value"}]}
            )

        assert any(
            error["loc"][-1] == "unknown_assistant_field" and error["type"] == "extra_forbidden"
            for error in exc_info.value.errors()
        )

    def test_user_audio_and_file_content_parts_round_trip(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "UklGRg==", "format": "wav"},
                        },
                        {
                            "type": "file",
                            "file": {"file_id": "file-123"},
                        },
                    ],
                }
            ],
            "model": "gpt-test",
        }

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)
        round_tripped = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate_json(params.model_dump_json())

        assert round_tripped == params
        assert [part["type"] for part in params.messages[0]["content"]] == ["input_audio", "file"]

    @pytest.mark.parametrize("audio_format", ["m4a", "flac"])
    def test_input_audio_accepts_formats_outside_sdk_literal(self, audio_format: str) -> None:
        part = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": audio_format}}

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
            {"messages": [{"role": "user", "content": [part]}]}
        )

        assert params.messages[0]["content"][0] == part

    def test_input_audio_still_requires_format(self) -> None:
        part = {"type": "input_audio", "input_audio": {"data": "AAAA"}}

        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
                {"messages": [{"role": "user", "content": [part]}]}
            )

    def test_provider_extension_fields_pass_strict_schema(self) -> None:
        extensions = {
            "chat_template_kwargs": {"enable_thinking": False},
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
        }
        assert set(extensions) == CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate({"messages": [], **extensions})

        assert params.model_dump(exclude_unset=True) == {"messages": [], **extensions}
        for field in CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS:
            with pytest.raises(ValidationError):
                NeMoGymChatCompletionCreateParamsNonStreaming.model_validate({"messages": [], field: "not-a-mapping"})

    @pytest.mark.parametrize("field", sorted(CHAT_REQUEST_IGNORED_CLIENT_FIELDS))
    @pytest.mark.parametrize("value", [None, "us-east-1", 123, {"ignored": ["value"]}])
    def test_ignored_client_fields_are_accepted_but_not_forwarded(self, field: str, value: object) -> None:
        # The pinned OpenHands direct client includes aws_region_name even when unset (null).
        # Every ignored field must be excluded regardless of its value or serialization mode.
        assert NeMoGymChatCompletionCreateParamsNonStreaming.model_fields[field].exclude is True
        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
            {"messages": [{"role": "user", "content": "hi"}], field: value}
        )

        assert field in params.model_fields_set
        assert params.model_dump(exclude_unset=True) == {"messages": [{"role": "user", "content": "hi"}]}
        assert field not in params.model_dump()
        assert field not in orjson.loads(params.model_dump_json())
        assert field not in orjson.loads(params.model_dump_json(exclude_unset=True))

    def test_tool_message_accepts_openhands_name(self) -> None:
        # OpenHands' Message serializer includes name on tool-result messages.
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "ls", "content": "ok"},
        ]
        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate({"messages": messages})

        assert params.model_dump(exclude_unset=True)["messages"][2] == messages[2]

    def test_tool_message_accepts_image_parts(self) -> None:
        # A vision tool may return the image it loaded inside its result for a vision-capable model to see.
        tool_message = {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [
                {"type": "text", "text": "Image loaded."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj", "detail": "auto"}},
            ],
        }
        messages = [
            {"role": "user", "content": "What color is the image?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "load_image", "arguments": "{}"}}
                ],
            },
            tool_message,
        ]
        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate({"messages": messages})

        assert params.model_dump(exclude_unset=True)["messages"][2] == tool_message

    @pytest.mark.parametrize("url", ["file:///clips/segment.mp4", "data:video/mp4;base64,YWJj"])
    def test_tool_video_urls_survive_request_and_trajectory_validation(self, url: str) -> None:
        part = {"type": "video_url", "video_url": {"url": url}}
        tool = {"role": "tool", "tool_call_id": "clip", "content": [part]}
        assert NeMoGymChatCompletionCreateParamsNonStreaming(messages=[tool]).messages == [tool]

        image = {"type": "image_url", "image_url": {"url": "file:///frames/one.jpg", "detail": "high"}}
        result = {"call_id": "clip", "type": "function_call_output", "output": [part, image]}
        canonical = [
            {"type": "input_video", "video_url": url},
            {"type": "input_image", "image_url": "file:///frames/one.jpg", "detail": "high"},
        ]
        assert NeMoGymResponseCreateParamsNonStreaming(input=[result]).input[0].output == canonical
        for extra in ({}, {"id": "result", "status": "completed"}):
            response = NeMoGymResponse.model_validate(_response_with_output([{**result, **extra}]))
            assert response.model_dump(mode="json", exclude_unset=True)["output"][0]["output"] == canonical

    @pytest.mark.parametrize("source", [None, "", "  ", {}, {"url": ""}, {"url": 5}])
    def test_tool_video_requires_a_url_in_both_apis(self, source: object) -> None:
        with pytest.raises(ValidationError, match="non-empty URL"):
            NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[
                    {"role": "tool", "tool_call_id": "clip", "content": [{"type": "video_url", "video_url": source}]}
                ]
            )
        part = {"type": "input_video", "video_url": source}
        result = {"type": "function_call_output", "call_id": "clip", "output": [part]}
        with pytest.raises(ValidationError, match="non-empty URL"):
            NeMoGymResponseCreateParamsNonStreaming(input=[result])
        with pytest.raises(ValidationError, match="non-empty URL"):
            NeMoGymResponse.model_validate(_response_with_output([{**result, "id": "result", "status": "completed"}]))

    @pytest.mark.parametrize("sources", [{}, {"video": "file:///a.mp4", "video_url": "file:///b.mp4"}])
    def test_tool_video_requires_exactly_one_source(self, sources: dict) -> None:
        part = {"type": "input_video", **sources}
        with pytest.raises(ValidationError, match="exactly one"):
            NeMoGymResponseCreateParamsNonStreaming(
                input=[{"type": "function_call_output", "call_id": "a", "output": [part]}]
            )

    @pytest.mark.parametrize(
        "url",
        ["data:video/mp4;base64,", "data:image/png;base64,YWJj", "data:video/mp4,YWJj", "file://clip.mp4", "file:///"],
    )
    def test_tool_video_rejects_malformed_data_and_file_urls(self, url: str) -> None:
        with pytest.raises(ValidationError, match="tool video"):
            NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[
                    {"role": "tool", "tool_call_id": "clip", "content": [{"type": "video_url", "video_url": url}]}
                ]
            )
        with pytest.raises(ValidationError, match="tool video"):
            NeMoGymFunctionCallOutput(call_id="clip", output=[{"type": "input_video", "video_url": url}])

    def test_tool_message_refuses_audio_parts(self) -> None:
        part = {"type": "input_audio", "input_audio": {"data": "YWJj", "format": "wav"}}
        tool_message = {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "x"}, part]}

        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate({"messages": [tool_message]})

    def test_custom_tool_and_training_tool_call_round_trip(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "custom",
                            "custom": {"name": "shell", "input": "echo hello"},
                        }
                    ],
                    "prompt_token_ids": [1],
                    "generation_token_ids": [2],
                    "generation_log_probs": [-0.1],
                }
            ],
            "model": "gpt-test",
            "tools": [
                {
                    "type": "custom",
                    "custom": {
                        "name": "shell",
                        "description": "Run a shell command",
                        "format": {"type": "text"},
                    },
                }
            ],
        }

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)
        round_tripped = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate_json(params.model_dump_json())

        assert round_tripped == params
        assert params.tools[0]["type"] == "custom"
        assert params.messages[0]["tool_calls"][0]["type"] == "custom"
        assert params.messages[0]["generation_token_ids"] == [2]

    def test_tool_call_strips_only_the_outer_name_without_mutating_input(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "name": "KB_search",
                            "function": {
                                "name": "KB_search",
                                "arguments": '{"query": "hello"}',
                            },
                            "type": "function",
                        }
                    ],
                }
            ],
            "model": "gpt-test",
        }
        original = deepcopy(payload)

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)

        tool_call = params.messages[0]["tool_calls"][0]
        assert tool_call["type"] == "function"
        assert tool_call["function"] == {"name": "KB_search", "arguments": '{"query": "hello"}'}
        assert "name" not in tool_call
        dumped = params.model_dump()["messages"][0]["tool_calls"][0]
        assert "name" not in dumped
        assert dumped["function"]["name"] == "KB_search"
        assert payload == original

    def test_custom_tool_call_strips_only_the_outer_name_without_mutating_input(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "custom",
                            "custom": {"name": "shell", "input": "echo hello"},
                            "name": "shell",
                        }
                    ],
                }
            ],
            "model": "gpt-test",
        }
        original = deepcopy(payload)

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)

        tool_call = params.messages[0]["tool_calls"][0]
        assert tool_call["type"] == "custom"
        assert tool_call["custom"] == {"name": "shell", "input": "echo hello"}
        assert "name" not in tool_call
        assert tool_call["custom"]["name"] == "shell"
        assert payload == original

    @pytest.mark.parametrize(
        "tool_call",
        [
            {"id": "call_1", "type": "function", "index": 0, "function": {"name": "bash", "arguments": "{}"}},
            {"id": "call_1", "type": "custom", "index": 0, "custom": {"name": "bash", "input": "ls"}},
            {
                "id": "call_1",
                "type": "function",
                "index": 1,
                "name": "bash",
                "function": {"name": "bash", "arguments": "{}"},
            },
        ],
    )
    def test_tool_call_strips_the_outer_index_without_mutating_input(self, tool_call: dict[str, Any]) -> None:
        # Some providers return index on non-streaming tool calls, and agents replay the assistant message unchanged.
        payload = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
            "model": "m",
        }
        original = deepcopy(payload)

        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)

        expected = {key: value for key, value in tool_call.items() if key not in ("index", "name")}
        assert params.messages[1]["tool_calls"][0] == expected
        assert params.model_dump(exclude_unset=True)["messages"][1]["tool_calls"][0] == expected
        assert payload == original

    @pytest.mark.parametrize(
        "tool_call",
        [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"},
                "not_a_real_field": 1,
            },
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}", "index": 0},
            },
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}", "not_a_real_field": 1},
            },
            {
                "id": "call-1",
                "type": "custom",
                "custom": {"name": "shell", "input": "echo hello"},
                "not_a_real_field": 1,
            },
            {
                "id": "call-1",
                "type": "custom",
                "custom": {"name": "shell", "input": "echo hello", "not_a_real_field": 1},
            },
        ],
    )
    def test_tool_calls_still_reject_other_unknown_fields(self, tool_call: dict[str, Any]) -> None:
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [tool_call],
                }
            ],
            "model": "gpt-test",
        }

        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)

    def test_unknown_top_level_request_key_is_still_rejected(self) -> None:
        """Normalizing the tool-call name must not loosen the request model."""
        with pytest.raises(ValidationError):
            NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "model": "gpt-test",
                    "not_a_real_request_field": True,
                }
            )

    def test_custom_response_tool_call_round_trip(self) -> None:
        payload = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "custom",
                                "custom": {"name": "shell", "input": "echo hello"},
                            }
                        ],
                    },
                }
            ],
        }

        completion = NeMoGymChatCompletion.model_validate(payload)
        round_tripped = NeMoGymChatCompletion.model_validate_json(completion.model_dump_json())

        assert round_tripped == completion
        assert isinstance(completion.choices[0].message.tool_calls[0], NeMoGymChatCompletionMessageCustomToolCall)

    def test_accepts_provider_specific_service_tier(self) -> None:
        """Third-party providers return tier strings outside the SDK's fixed enum.

        The SDK ``ChatCompletion.service_tier`` is a closed ``Literal``, so a
        non-OpenAI value would otherwise fail validation and turn the model
        server response into a 500.
        """
        payload = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "service_tier": "on-demand",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
        }
        with pytest.raises(ValidationError):
            ChatCompletion.model_validate(payload)

        completion = NeMoGymChatCompletion.model_validate(payload)

        assert completion.service_tier == "on-demand"


class TestNeMoGymFunctionCallOutput:
    @pytest.mark.parametrize(
        "output",
        [
            "plain text",
            [{"type": "input_text", "text": "structured text"}],
            [{"type": "input_image", "image_url": "https://example.com/image.png", "detail": "high"}],
            [{"type": "input_file", "file_id": "file_123", "filename": "result.txt"}],
        ],
        ids=["string", "text", "image", "file"],
    )
    def test_accepts_and_preserves_openai_2_7_2_payloads(self, output) -> None:
        item = NeMoGymFunctionCallOutput(call_id="call_1", output=output)

        assert item.model_dump()["output"] == output


class TestNeMoGymResponseHostedMcpItems:
    """Hosted-MCP output items (``mcp_call`` etc.) must validate rather than 500.

    Endpoints that run tools server-side (e.g. NVIDIA-hosted gpt-oss surfacing
    its built-in python tool as MCP) emit these in ``response.output``; before
    they were in the union, ``NeMoGymResponse.model_validate`` raised and the
    model server returned a 500 that aborted the whole rollout collection.
    """

    def test_mcp_call_in_response_output_validates(self) -> None:
        mcp_call = {
            "type": "mcp_call",
            "id": "mcp_1",
            "name": "python",
            "server_label": "exec",
            "arguments": '{"code": "print(42)"}',
            "output": "42\n",
            "status": "completed",
        }
        response = NeMoGymResponse.model_validate(
            _response_with_output(
                [
                    {"type": "reasoning", "id": "r1", "summary": []},
                    mcp_call,
                    {
                        "type": "message",
                        "id": "m1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "(Answer: 42)", "annotations": []}],
                    },
                ]
            )
        )
        call = response.output[1]
        assert isinstance(call, NeMoGymResponseMcpCall)
        assert call.type == "mcp_call"
        assert call.output == "42\n"

    def test_mcp_call_tolerates_missing_optional_fields(self) -> None:
        call = NeMoGymResponseMcpCall.model_validate({"type": "mcp_call", "name": "python", "arguments": "{}"})
        assert call.id is None and call.server_label is None and call.output is None

    def test_mcp_list_tools_and_approval_request_validate(self) -> None:
        listing = NeMoGymResponseMcpListTools.model_validate(
            {"type": "mcp_list_tools", "id": "l1", "server_label": "s", "tools": [{"name": "python"}]}
        )
        approval = NeMoGymResponseMcpApprovalRequest.model_validate(
            {"type": "mcp_approval_request", "id": "a1", "name": "python", "arguments": "{}", "server_label": "s"}
        )
        assert listing.tools == [{"name": "python"}]
        assert approval.name == "python"

    def test_hosted_mcp_items_inherit_upstream_types(self) -> None:
        # These must inherit the upstream openai typing (only relaxing the fields
        # NVIDIA-hosted endpoints omit/widen) rather than redefine it from scratch.
        assert issubclass(NeMoGymResponseMcpCall, McpCall)
        assert issubclass(NeMoGymResponseMcpListTools, McpListTools)
        assert issubclass(NeMoGymResponseMcpApprovalRequest, McpApprovalRequest)


class TestNeMoGymResponseToolCallItems:
    """Responses API output-call items (``web_search_call`` etc.) must validate rather than 500.

    The OpenAI Responses API emits these in ``response.output`` for provider-
    executed tools and client-executed actions. Before they were in the union,
    ``NeMoGymResponse.model_validate`` raised and the model server returned a 500
    for an upstream response that succeeded (issue #2436).
    """

    def test_web_search_call_in_response_output_validates(self) -> None:
        response = NeMoGymResponse.model_validate(
            _response_with_output(
                [
                    {
                        "type": "web_search_call",
                        "id": "ws_1",
                        "action": {"type": "search", "query": "official OpenAI homepage domain"},
                        "status": "completed",
                    },
                    {"type": "reasoning", "id": "r1", "summary": []},
                    {
                        "type": "message",
                        "id": "m1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "openai.com", "annotations": []}],
                    },
                ]
            )
        )
        call = response.output[0]
        assert isinstance(call, NeMoGymResponseFunctionWebSearch)
        assert call.type == "web_search_call"
        assert call.status == "completed"

    def test_local_prompt_message_in_response_output_validates(self) -> None:
        response = NeMoGymResponse.model_validate(
            _response_with_output([{"type": "message", "role": "user", "content": "environment observation"}])
        )

        assert isinstance(response.output[0], NeMoGymEasyInputMessage)

    def test_remaining_output_call_items_validate(self) -> None:
        response = NeMoGymResponse.model_validate(
            _response_with_output(
                [
                    {
                        "type": "file_search_call",
                        "id": "fs_1",
                        "queries": ["quarterly revenue"],
                        "status": "completed",
                    },
                    {
                        "type": "computer_call",
                        "id": "cu_1",
                        "call_id": "call_1",
                        "action": {"type": "screenshot"},
                        "pending_safety_checks": [],
                        "status": "completed",
                    },
                    {
                        "type": "image_generation_call",
                        "id": "ig_1",
                        "result": None,
                        "status": "completed",
                    },
                    {
                        "type": "code_interpreter_call",
                        "id": "ci_1",
                        "code": "print(42)",
                        "container_id": "cntr_1",
                        "outputs": [{"type": "logs", "logs": "42\n"}],
                        "status": "completed",
                    },
                    {
                        "type": "local_shell_call",
                        "id": "ls_1",
                        "call_id": "call_2",
                        "action": {"type": "exec", "command": ["echo", "42"], "env": {}},
                        "status": "completed",
                    },
                    {
                        "type": "custom_tool_call",
                        "id": "ct_1",
                        "call_id": "call_3",
                        "name": "my_tool",
                        "input": "{}",
                    },
                ]
            )
        )
        assert isinstance(response.output[0], NeMoGymResponseFileSearchToolCall)
        assert isinstance(response.output[1], NeMoGymResponseComputerToolCall)
        assert isinstance(response.output[2], NeMoGymImageGenerationCall)
        assert isinstance(response.output[3], NeMoGymResponseCodeInterpreterToolCall)
        assert isinstance(response.output[4], NeMoGymLocalShellCall)
        assert isinstance(response.output[5], NeMoGymResponseCustomToolCall)

    def test_output_call_items_accepted_as_input(self) -> None:
        # The upstream SDK also allows output-call items in ResponseInputItemParam:
        # a rollout echoes response.output back as input on the next turn, so
        # request validation must accept them too.
        params = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "action": {"type": "search", "query": "official OpenAI homepage domain"},
                    "status": "completed",
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What did you find?"}],
                },
            ]
        )
        assert isinstance(params.input[0], NeMoGymResponseFunctionWebSearch)

    def test_output_call_items_require_type_discriminator(self) -> None:
        with pytest.raises(ValidationError):
            NeMoGymResponse.model_validate(
                _response_with_output(
                    [
                        {
                            "id": "ws_1",
                            "action": {"type": "search", "query": "official OpenAI homepage domain"},
                            "status": "completed",
                        }
                    ]
                )
            )

        pairs = (
            (NeMoGymResponseFileSearchToolCall, ResponseFileSearchToolCall),
            (NeMoGymResponseFunctionWebSearch, ResponseFunctionWebSearch),
            (NeMoGymResponseComputerToolCall, ResponseComputerToolCall),
            (NeMoGymImageGenerationCall, ImageGenerationCall),
            (NeMoGymResponseCodeInterpreterToolCall, ResponseCodeInterpreterToolCall),
            (NeMoGymLocalShellCall, LocalShellCall),
            (NeMoGymResponseCustomToolCall, ResponseCustomToolCall),
        )
        assert all(gym_cls.model_fields["type"].is_required() for gym_cls, _ in pairs)

    def test_output_call_items_inherit_upstream_types(self) -> None:
        # These must inherit the upstream openai typing rather than redefine it
        # from scratch, so schema drift is caught when the openai pin moves.
        assert issubclass(NeMoGymResponseFileSearchToolCall, ResponseFileSearchToolCall)
        assert issubclass(NeMoGymResponseFunctionWebSearch, ResponseFunctionWebSearch)
        assert issubclass(NeMoGymResponseComputerToolCall, ResponseComputerToolCall)
        assert issubclass(NeMoGymImageGenerationCall, ImageGenerationCall)
        assert issubclass(NeMoGymResponseCodeInterpreterToolCall, ResponseCodeInterpreterToolCall)
        assert issubclass(NeMoGymLocalShellCall, LocalShellCall)
        assert issubclass(NeMoGymResponseCustomToolCall, ResponseCustomToolCall)


class TestRoutedExpertsWireFormats:
    _BASE = {
        "prompt_token_ids": [1, 2],
        "generation_token_ids": [3],
        "generation_log_probs": [-0.1],
    }

    def test_accepts_nested_int_lists(self) -> None:
        mixin = TokenIDLogProbMixin.model_validate({**self._BASE, "routed_experts": [[[0, 1]], [[2, 3]]]})
        assert mixin.routed_experts == [[[0, 1]], [[2, 3]]]

    def test_accepts_opaque_string_envelope(self) -> None:
        # Training frameworks may ship routes as a single opaque string (e.g. NeMo-RL's
        # "nrlre1:<dtype>:<SxLxK>:<base64>") so multi-MB payloads validate in O(1).
        envelope = "nrlre1:int16:2x1x2:AAABAAIAAwA="
        mixin = TokenIDLogProbMixin.model_validate({**self._BASE, "routed_experts": envelope})
        assert mixin.routed_experts == envelope

    def test_rejects_non_list_non_string(self) -> None:
        with pytest.raises(ValidationError):
            TokenIDLogProbMixin.model_validate({**self._BASE, "routed_experts": 42})


def _usage(*, cached_tokens: int | None, reasoning_tokens: int | None) -> NeMoGymResponseUsage:
    return NeMoGymResponseUsage(
        input_tokens=10,
        input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=cached_tokens),
        output_tokens=5,
        output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=reasoning_tokens),
        total_tokens=15,
    )


def test_accumulate_response_usage_preserves_all_counts_and_missing_values() -> None:
    first = _usage(cached_tokens=0, reasoning_tokens=1)
    second = _usage(cached_tokens=7, reasoning_tokens=4)

    assert accumulate_response_usage(None, first) == first
    result = accumulate_response_usage(first, second)
    assert result is not None
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (20, 10, 30)
    assert (result.input_tokens_details.cached_tokens, result.output_tokens_details.reasoning_tokens) == (7, 5)
    assert first.input_tokens_details.cached_tokens == 0
    assert accumulate_response_usage(result, None) == result


def test_accumulate_response_usage_keeps_unknown_details_unknown() -> None:
    known = _usage(cached_tokens=7, reasoning_tokens=4)
    unknown = _usage(cached_tokens=None, reasoning_tokens=None)

    forward = accumulate_response_usage(known, unknown)
    reverse = accumulate_response_usage(unknown, known)

    assert forward is not None
    assert reverse is not None
    assert forward.input_tokens_details.cached_tokens is None
    assert forward.output_tokens_details.reasoning_tokens is None
    assert reverse.input_tokens_details.cached_tokens is None
    assert reverse.output_tokens_details.reasoning_tokens is None


def test_accumulate_response_usage_tolerates_missing_detail_objects() -> None:
    first = _usage(cached_tokens=0, reasoning_tokens=1).model_copy(update={"input_tokens_details": None})
    second = _usage(cached_tokens=7, reasoning_tokens=4).model_copy(update={"output_tokens_details": None})

    result = accumulate_response_usage(first, second)

    assert result is not None
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (20, 10, 30)
    assert result.input_tokens_details is None
    assert result.output_tokens_details.reasoning_tokens == 1


# Responses item coverage against the installed OpenAI SDK.
#
# Gym defines its own item classes.
# It also maintains three lists that correspond to SDK union members:
# - ``NeMoGymResponseInputItem`` lists the item types Gym can represent.
# - ``_RESPONSE_OUTPUT_BOUNDARY_TYPES`` lists model-generated item types.
# - ``RESPONSES_TO_TRAIN`` maps item types that can carry sampled token IDs.
#
# An outdated list can cause non-streaming requests to fail.
# It can also cause streaming requests to omit transcript items.


# ``split_responses_input_output_items`` detects assistant messages by role.
# The boundary type set therefore excludes ``message``.
_BOUNDARY_EXEMPT = frozenset({"message"})


def _unwrap(annotation: Any) -> Any:
    """Strip ``Annotated`` wrappers.

    ``ResponseOutputItem`` is ``Annotated[Union[...], PropertyInfo]``.
    Gym's output item is ``Annotated[Union[...], BeforeValidator]``.
    Without unwrapping, ``get_args`` returns the ``Annotated`` arguments.
    It does not return the union members.
    """
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return annotation


def _union_members(annotation: Any) -> List[type]:
    annotation = _unwrap(annotation)
    args = get_args(annotation)
    return [_unwrap(arg) for arg in args] if args else [annotation]


def _literal_domain(annotation: Any) -> frozenset[Any] | None:
    """Return a finite top-level Literal domain after removing transparent wrappers.

    Return ``None`` when the annotation is not bounded by Literals.
    Do not descend into containers or nested models.
    """
    origin = get_origin(annotation)
    if origin in (Annotated, Required, NotRequired):
        return _literal_domain(get_args(annotation)[0])
    if origin is Literal:
        return frozenset(get_args(annotation))
    if origin in (Union, UnionType):
        domain: set[Any] = set()
        for member in get_args(annotation):
            if member is type(None):
                continue
            member_domain = _literal_domain(member)
            if member_domain is None:
                return None
            domain.update(member_domain)
        return frozenset(domain) if domain else None
    return None


def _field_annotations(model: type) -> Dict[str, Any]:
    """Read fields from either an SDK/Gym Pydantic model or SDK TypedDict."""
    model_fields = getattr(model, "model_fields", None)
    if model_fields is not None:
        return {name: field.annotation for name, field in model_fields.items()}
    return dict(getattr(model, "__annotations__", {}))


def _type_tags(model: type) -> List[str]:
    """The ``Literal`` values of a pydantic model's ``type`` field."""
    annotation = _field_annotations(model).get("type")
    if annotation is None:
        return []
    domain = _literal_domain(annotation)
    return [] if domain is None else [str(value) for value in domain]


def _tag_owners(union: Any) -> Dict[str, List[type]]:
    owners: Dict[str, List[type]] = {}
    for member in _union_members(union):
        for tag in _type_tags(member):
            owners.setdefault(tag, []).append(member)
    return owners


def _literal_fields(owners: List[type]) -> Dict[str, frozenset[Any] | None]:
    """Aggregate Literal domains accepted by all same-tag union alternatives.

    A ``None`` value means at least one owner accepts an unbounded annotation.
    Missing fields are omitted.
    """
    fields: Dict[str, frozenset[Any] | None] = {}
    for owner in owners:
        for field, annotation in _field_annotations(owner).items():
            domain = _literal_domain(annotation)
            if field not in fields:
                fields[field] = domain
            elif fields[field] is not None and domain is not None:
                fields[field] = fields[field] | domain
            else:
                fields[field] = None
    return fields


# Input and output ownership must remain independent.
# Some fields with the same type tag have different input and output ``Literal`` domains.
SDK_INPUT_TAG_OWNERS = _tag_owners(ResponseInputItem)
SDK_OUTPUT_TAG_OWNERS = _tag_owners(ResponseOutputItem)
GYM_INPUT_TAG_OWNERS = _tag_owners(NeMoGymResponseInputItem)
GYM_OUTPUT_TAG_OWNERS = _tag_owners(NeMoGymResponseOutputItem)
SDK_INPUT_TAGS = frozenset(SDK_INPUT_TAG_OWNERS)
SDK_OUTPUT_TAGS = frozenset(SDK_OUTPUT_TAG_OWNERS)

# Gym accepts provider-specific MCP status strings.
# Each exemption must identify a finite SDK ``Literal`` field.
_UNBOUNDED_GYM_INPUT_LITERAL_FIELDS = {
    ("mcp_call", "status"): "NVIDIA-hosted MCP endpoints may return statuses outside the SDK Literal.",
}

# Types Gym deliberately does not represent.
# ``item_reference`` points to an item held by the server.
# Gym keeps no item store.
# It cannot resolve the reference while replaying a transcript.
GYM_UNREPRESENTABLE_TYPES = frozenset({"item_reference"})


# Pair each manually defined Gym model with the SDK model it mirrors.
# ``_derived_hand_written_models`` identifies which Gym models require a pairing.
_HAND_WRITTEN_MODELS = [
    (NeMoGymEasyInputMessage, EasyInputMessage),
    (NeMoGymMessage, InputMessage),
    (NeMoGymResponseOutputMessage, ResponseOutputMessage),
    (NeMoGymResponseFunctionToolCall, ResponseFunctionToolCall),
    (NeMoGymFunctionCallOutput, InputFunctionCallOutput),
    (NeMoGymResponseReasoningItem, ResponseReasoningItem),
]

# Fields intentionally omitted from manually defined models.
# The OpenAI API can return ``None`` for ``NeMoGymResponseReasoningItem.status``.
# It rejects that field when Gym sends it in a later request.
_DELIBERATE_FIELD_OMISSIONS = {("NeMoGymResponseReasoningItem", "status")}


def _deliberately_omitted_tag_fields() -> set[tuple[str, str]]:
    models = {gym.__name__: gym for gym, _ in _HAND_WRITTEN_MODELS}
    return {
        (tag, field) for model_name, field in _DELIBERATE_FIELD_OMISSIONS for tag in _type_tags(models[model_name])
    }


def _derived_hand_written_models() -> List[type]:
    """Return union members that define SDK fields without subclassing an SDK model.

    A member with an OpenAI class in its MRO inherits SDK fields.
    A member that subclasses another Gym model inherits that model's fields.
    The remaining members define their own fields and require explicit parity checks.
    """
    union_members = set(_union_members(NeMoGymResponseInputItem)) | set(_union_members(NeMoGymResponseOutputItem))
    copies = [
        member
        for member in union_members
        if not any(base.__module__.startswith("openai.") for base in member.__mro__[1:])
    ]
    # A training variant inherits the fields of its base Gym model.
    # Checking the base model therefore covers the variant.
    return [model for model in copies if not any(other in model.__mro__[1:] for other in copies)]


def test_hand_written_model_list_is_complete() -> None:
    """Every hand-written union member must be paired with the SDK model it mirrors.

    The parity test iterates over ``_HAND_WRITTEN_MODELS``.
    It derives the Gym model set independently.
    Each SDK model pairing must be declared explicitly.
    """
    derived = {model.__name__ for model in _derived_hand_written_models()}
    declared = {gym.__name__ for gym, _ in _HAND_WRITTEN_MODELS}

    unpaired = sorted(derived - declared)
    assert not unpaired, (
        f"{unpaired} declare their own fields rather than subclassing an openai model, so they can "
        f"fall behind the SDK, and nothing checks them.\n"
        f"Fix: add each to _HAND_WRITTEN_MODELS with the SDK model it mirrors."
    )

    no_longer_hand_written = sorted(declared - derived)
    assert not no_longer_hand_written, (
        f"{no_longer_hand_written} are in _HAND_WRITTEN_MODELS but now subclass an openai model, "
        f"so they inherit its fields. Remove them from that list."
    )


@pytest.mark.parametrize("gym_model, sdk_model", _HAND_WRITTEN_MODELS, ids=lambda m: getattr(m, "__name__", m))
def test_hand_written_models_carry_every_sdk_field(gym_model: type, sdk_model: type) -> None:
    """A copied model must not fall behind the SDK model it copies.

    Union membership depends on the ``type`` discriminator.
    It does not verify field parity.
    Validation drops SDK fields that the corresponding Gym model omits.
    """
    missing = sorted(
        field
        for field in sdk_model.model_fields
        if field not in gym_model.model_fields and (gym_model.__name__, field) not in _DELIBERATE_FIELD_OMISSIONS
    )
    assert not missing, (
        f"{sdk_model.__name__} at openai {openai.__version__} has {missing} and "
        f"{gym_model.__name__} does not, so those fields are silently dropped.\n"
        f"Fix: add the field with the SDK's type, or record it in _DELIBERATE_FIELD_OMISSIONS "
        f"with the reason."
    )


def test_deliberate_omissions_are_still_real_sdk_fields() -> None:
    """Require each deliberate omission to identify an existing SDK field."""
    by_name = {gym.__name__: sdk for gym, sdk in _HAND_WRITTEN_MODELS}
    unknown_models = sorted(model for model, _ in _DELIBERATE_FIELD_OMISSIONS if model not in by_name)
    assert not unknown_models, f"Deliberate omissions name unknown Gym models: {unknown_models}"
    stale = sorted(
        f"{model}.{field}"
        for model, field in _DELIBERATE_FIELD_OMISSIONS
        if model in by_name and field not in by_name[model].model_fields
    )
    assert not stale, f"{stale} are recorded as deliberate omissions but the SDK no longer has them."


def test_sdk_union_is_introspectable() -> None:
    """Verify that the SDK union introspection returns members.

    The other parity tests would pass vacuously if this introspection returned no members.
    """
    for name, tags in (("ResponseInputItem", SDK_INPUT_TAGS), ("ResponseOutputItem", SDK_OUTPUT_TAGS)):
        assert len(tags) >= 13, (
            f"Only found {len(tags)} tagged members in {name} at openai {openai.__version__}. "
            f"The union shape probably changed and this file's introspection needs updating -- "
            f"do not relax this assertion."
        )
        assert "message" in tags
        assert "function_call" in tags


def test_gym_unions_are_introspectable_independently() -> None:
    """Verify input and output union introspection independently."""
    for name, owners in (
        ("NeMoGymResponseInputItem", GYM_INPUT_TAG_OWNERS),
        ("NeMoGymResponseOutputItem", GYM_OUTPUT_TAG_OWNERS),
    ):
        assert len(owners) >= 12, (
            f"Only found {len(owners)} tagged members in {name}. Its union shape probably changed "
            f"and this file's introspection needs updating -- do not point both sides at one alias."
        )
        assert all(tag and tagged_owners for tag, tagged_owners in owners.items())


def test_sdk_literal_domains_are_introspectable() -> None:
    """Verify that field introspection returns ``Literal`` domains."""
    for name, owners in (
        ("ResponseInputItem", SDK_INPUT_TAG_OWNERS),
        ("ResponseOutputItem", SDK_OUTPUT_TAG_OWNERS),
        ("NeMoGymResponseInputItem", GYM_INPUT_TAG_OWNERS),
        ("NeMoGymResponseOutputItem", GYM_OUTPUT_TAG_OWNERS),
    ):
        literal_fields = {
            (tag, field)
            for tag, tag_owners in owners.items()
            for field, domain in _literal_fields(tag_owners).items()
            if domain is not None
        }
        assert len(literal_fields) >= 20, (
            f"Only found {len(literal_fields)} top-level Literal fields in {name}; "
            f"the structural parity checks would be mostly vacuous."
        )
        assert ("message", "role") in literal_fields
        assert ("function_call", "type") in literal_fields


def test_literal_domain_unwraps_transparent_typing_layers() -> None:
    wrapped = Annotated[
        Union[Required[Literal["first"]], NotRequired[Literal["second"]], None],
        "metadata",
    ]
    assert _literal_domain(wrapped) == frozenset({"first", "second"})
    assert _literal_domain(Union[Literal["bounded"], str]) is None


@pytest.mark.parametrize("tag", sorted(SDK_OUTPUT_TAGS))
def test_gym_output_accepts_every_sdk_output_literal(tag: str) -> None:
    """Provider output Literal values must survive Gym response validation."""
    sdk_fields = _literal_fields(SDK_OUTPUT_TAG_OWNERS[tag])
    gym_fields = _literal_fields(GYM_OUTPUT_TAG_OWNERS.get(tag, []))
    for field, sdk_domain in sdk_fields.items():
        if sdk_domain is None:
            continue
        if (tag, field) in _deliberately_omitted_tag_fields():
            continue
        assert field in gym_fields, (
            f"openai {openai.__version__} output {tag}.{field} has Literal domain "
            f"{sorted(sdk_domain, key=repr)}, but no Gym output owner declares that field."
        )
        gym_domain = gym_fields[field]
        if gym_domain is None:  # An unbounded annotation accepts every provider value.
            continue
        missing = sdk_domain - gym_domain
        assert not missing, (
            f"openai {openai.__version__} can output {tag}.{field} values "
            f"{sorted(missing, key=repr)} that Gym rejects. SDK={sorted(sdk_domain, key=repr)}, "
            f"Gym output={sorted(gym_domain, key=repr)}."
        )


@pytest.mark.parametrize("tag", sorted(SDK_INPUT_TAGS))
def test_gym_input_literal_domains_match_sdk_input(tag: str) -> None:
    """Gym must accept the SDK input domain without admitting unsendable Literals."""
    if tag in GYM_UNREPRESENTABLE_TYPES:
        return
    sdk_fields = _literal_fields(SDK_INPUT_TAG_OWNERS[tag])
    gym_fields = _literal_fields(GYM_INPUT_TAG_OWNERS.get(tag, []))
    for field, sdk_domain in sdk_fields.items():
        if sdk_domain is None:
            continue
        if (tag, field) in _deliberately_omitted_tag_fields():
            continue
        assert field in gym_fields, (
            f"openai {openai.__version__} input {tag}.{field} has Literal domain "
            f"{sorted(sdk_domain, key=repr)}, but no Gym input owner declares that field."
        )
        gym_domain = gym_fields[field]
        if gym_domain is None:
            assert (tag, field) in _UNBOUNDED_GYM_INPUT_LITERAL_FIELDS, (
                f"Gym input {tag}.{field} is unbounded while the SDK domain is "
                f"{sorted(sdk_domain, key=repr)}. Narrow it to the SDK domain or explicitly "
                f"document the provider-tolerance widening."
            )
            continue
        missing = sdk_domain - gym_domain
        extra = gym_domain - sdk_domain
        assert not missing, f"Gym rejects SDK-supported input values for {tag}.{field}: {sorted(missing, key=repr)}."
        assert not extra, (
            f"Gym input {tag}.{field} accepts {sorted(extra, key=repr)}, but openai "
            f"{openai.__version__} input accepts only {sorted(sdk_domain, key=repr)}. "
            f"This usually means one Gym class is shared with a wider SDK output model. "
            f"Split the Gym input/output owners and normalize provider output before input validation."
        )
    gym_only_literals = {
        field: domain for field, domain in gym_fields.items() if domain is not None and field not in sdk_fields
    }
    assert not gym_only_literals, (
        f"Gym input {tag!r} declares Literal fields absent from the SDK input model: "
        f"{gym_only_literals}. These are usually output-only fields leaking through a shared owner."
    )


@pytest.mark.parametrize("status", ["completed", "in_progress", "incomplete"])
@pytest.mark.parametrize("typed", [False, True])
def test_custom_tool_provider_result_replays_without_output_only_status(status: str, typed: bool) -> None:
    payload = {
        "type": "custom_tool_call_output",
        "id": "result_1",
        "call_id": "call_1",
        "output": "Exact tool output.\n",
        "status": status,
    }
    original = deepcopy(payload)
    item = (
        responses_api_types_module.NeMoGymResponseCustomToolCallOutputItem.model_validate(payload)
        if typed
        else payload
    )

    request = NeMoGymResponseCreateParamsNonStreaming(input=[item])
    expected = {key: value for key, value in original.items() if key != "status"}

    assert request.model_dump(mode="json", exclude_unset=True)["input"] == [expected]
    restored = NeMoGymResponseCreateParamsNonStreaming.model_validate_json(request.model_dump_json(exclude_unset=True))
    assert restored.model_dump(mode="json", exclude_unset=True)["input"] == [expected]
    assert payload == original
    if typed:
        assert item.model_dump(exclude_unset=True) == original


def test_client_shaped_custom_tool_transcript_result_replays_its_explicit_type_tag() -> None:
    payload = {"type": "custom_tool_call_output", "call_id": "call_1", "output": "kept"}
    item = NeMoGymResponseCustomToolCallOutputInputItem.model_validate(payload)
    response = NeMoGymResponse.model_validate(_response_with_output([item]))

    request = NeMoGymResponseCreateParamsNonStreaming(input=response.output)

    assert type(response.output[0]) is NeMoGymResponseCustomToolCallOutputInputItem
    assert type(request.input[0]) is NeMoGymResponseCustomToolCallOutput
    assert item.model_dump(mode="json", exclude_unset=True) == payload
    assert response.model_dump(mode="json", exclude_unset=True)["output"] == [payload]
    assert request.model_dump(mode="json", exclude_unset=True)["input"] == [payload]
    restored = NeMoGymResponseCreateParamsNonStreaming.model_validate_json(request.model_dump_json(exclude_unset=True))
    assert restored.model_dump(mode="json", exclude_unset=True)["input"] == [payload]


def test_custom_tool_replay_rejects_unknown_provider_status() -> None:
    with pytest.raises(ValidationError, match="Invalid provider custom-tool output status"):
        NeMoGymResponseCreateParamsNonStreaming(
            input=[{"type": "custom_tool_call_output", "call_id": "call_1", "output": "kept", "status": "unknown"}]
        )


def test_shared_gym_owners_do_not_hide_unreplayable_output_literals() -> None:
    """A shared class cannot model output values that the SDK rejects as input."""
    for tag in sorted(SDK_OUTPUT_TAGS & SDK_INPUT_TAGS):
        output_fields = _literal_fields(SDK_OUTPUT_TAG_OWNERS[tag])
        input_fields = _literal_fields(SDK_INPUT_TAG_OWNERS[tag])
        shared_owners = set(GYM_OUTPUT_TAG_OWNERS.get(tag, [])) & set(GYM_INPUT_TAG_OWNERS.get(tag, []))
        for field, output_domain in output_fields.items():
            input_domain = input_fields.get(field, frozenset())
            if output_domain is None or input_domain is None:
                continue
            unreplayable = output_domain - input_domain
            if not unreplayable:
                continue
            unsafe_shared = [
                owner.__name__
                for owner in shared_owners
                if (domain := _literal_domain(_field_annotations(owner).get(field))) is None
                or bool(domain & unreplayable)
            ]
            assert not unsafe_shared, (
                f"openai {openai.__version__} output {tag}.{field} adds "
                f"{sorted(unreplayable, key=repr)}, which its input schema rejects, while Gym shares "
                f"{unsafe_shared} between input and output. Split the Gym owners, then normalize "
                f"provider output before validating replay input."
            )


def test_unbounded_input_literal_exemptions_are_live() -> None:
    """Require each exemption to match bounded SDK and unbounded Gym fields."""
    for tag, field in _UNBOUNDED_GYM_INPUT_LITERAL_FIELDS:
        assert tag in SDK_INPUT_TAG_OWNERS and tag in GYM_INPUT_TAG_OWNERS, (
            f"Unbounded input exemption {(tag, field)} names a tag absent from one input union."
        )
        sdk_domain = _literal_fields(SDK_INPUT_TAG_OWNERS[tag]).get(field)
        gym_domain = _literal_fields(GYM_INPUT_TAG_OWNERS[tag]).get(field, frozenset())
        assert sdk_domain is not None, (
            f"Unbounded input exemption {(tag, field)} is dead: SDK has no finite Literal domain."
        )
        assert gym_domain is None, f"Unbounded input exemption {(tag, field)} is dead: Gym is no longer unbounded."


def test_sdk_output_types_are_a_subset_of_input_types() -> None:
    """Verify that the input union includes every output item type.

    The tests use the input union as the source of item types.
    An output-only type would otherwise go unchecked.
    Gym could then fail when replaying that item as history.
    """
    emitted_but_not_sendable = sorted(set(SDK_OUTPUT_TAGS) - set(SDK_INPUT_TAGS))
    assert not emitted_but_not_sendable, (
        f"openai {openai.__version__} can return {emitted_but_not_sendable} but does not accept "
        f"them as input items, so driving these tests off ResponseInputItem no longer covers "
        f"everything. Check both unions here."
    )


def test_gym_output_union_represents_every_sdk_output_type() -> None:
    missing = sorted(set(SDK_OUTPUT_TAGS) - set(GYM_OUTPUT_TAG_OWNERS))
    unexpected = sorted(set(GYM_OUTPUT_TAG_OWNERS) - set(SDK_OUTPUT_TAGS))
    assert not (missing or unexpected), (
        f"NeMoGymResponseOutputItem differs from openai {openai.__version__} ResponseOutputItem: "
        f"missing={missing} unexpected={unexpected}"
    )


@pytest.mark.parametrize("tag", sorted(SDK_INPUT_TAGS))
def test_gym_union_represents_every_sdk_item_type(tag: str) -> None:
    """Require a Gym union member or explicit exclusion for each SDK input type.

    Without one, ``NeMoGymResponse.model_validate`` returns a 500 on the non-streaming path.
    ``sanitize_streaming_responses_body`` drops the item on the streaming path.
    """
    if tag in GYM_UNREPRESENTABLE_TYPES:
        assert tag not in GYM_INPUT_TAG_OWNERS, (
            f"{tag!r} is listed in GYM_UNREPRESENTABLE_TYPES but NeMoGymResponseInputItem now has "
            f"a member for it. Remove it from that list."
        )
        return
    assert tag in GYM_INPUT_TAG_OWNERS, (
        f"openai {openai.__version__} accepts a {tag!r} item and "
        f"NeMoGymResponseInputItem has no member for it.\n"
        f"Fix: add a NeMoGym* wrapper in nemo_gym/core/responses_api_types.py and list it in "
        f"NeMoGymResponseInputItem. Then classify it in nemo_gym/models/chat_completions_converter.py as "
        f"either _RESPONSE_OUTPUT_BOUNDARY_TYPES (the model generated it) or "
        f"_RESPONSE_NON_BOUNDARY_TYPES (a client-supplied result or bookkeeping).\n"
        f"If Gym should not represent it, add it to GYM_UNREPRESENTABLE_TYPES with the reason."
    )


@pytest.mark.parametrize("tag", sorted(SDK_INPUT_TAGS))
def test_every_sdk_item_type_is_classified(tag: str) -> None:
    """Classify each represented SDK item type by whether the model generated it.

    The classification cannot be read off the SDK.
    ``ResponseOutputItem`` can contain tool results and generated items.
    An unclassified type falls to the "not a boundary" side by default.
    That labels sampled tokens as prompt.
    """
    if tag in _BOUNDARY_EXEMPT or tag in GYM_UNREPRESENTABLE_TYPES:
        return
    is_boundary = tag in _RESPONSE_OUTPUT_BOUNDARY_TYPES
    is_not_boundary = tag in _RESPONSE_NON_BOUNDARY_TYPES
    assert is_boundary or is_not_boundary, (
        f"openai {openai.__version__} has an output item type {tag!r} that is in neither "
        f"_RESPONSE_OUTPUT_BOUNDARY_TYPES nor _RESPONSE_NON_BOUNDARY_TYPES "
        f"(nemo_gym/models/chat_completions_converter.py).\n"
        f"Decide: did the model generate this item (boundary), or did the client supply it as a "
        f"tool result / approval / bookkeeping (not a boundary)? Defaulting is not safe."
    )
    assert not (is_boundary and is_not_boundary), (
        f"{tag!r} is in both the boundary and non-boundary sets; they must stay disjoint."
    )


def test_boundary_sets_are_disjoint() -> None:
    overlap = _RESPONSE_OUTPUT_BOUNDARY_TYPES & _RESPONSE_NON_BOUNDARY_TYPES
    assert not overlap, f"a type cannot be both a boundary and not a boundary: {sorted(overlap)}"


def test_message_is_not_in_the_boundary_set() -> None:
    """Keep user and system messages out of the generated output segment.

    ``split_responses_input_output_items`` handles assistant messages through its ``role == "assistant"`` check.
    Adding ``message`` to the type set would classify prompt messages as generated output.
    """
    assert "message" not in _RESPONSE_OUTPUT_BOUNDARY_TYPES


@pytest.mark.parametrize(
    "set_name, tags",
    [
        ("_RESPONSE_OUTPUT_BOUNDARY_TYPES", _RESPONSE_OUTPUT_BOUNDARY_TYPES),
        ("_RESPONSE_NON_BOUNDARY_TYPES", _RESPONSE_NON_BOUNDARY_TYPES),
        ("GYM_UNREPRESENTABLE_TYPES", GYM_UNREPRESENTABLE_TYPES),
        ("_BOUNDARY_EXEMPT", _BOUNDARY_EXEMPT),
    ],
)
def test_no_dead_entries_in_any_type_list(set_name: str, tags: frozenset) -> None:
    """Require every listed tag to be an item type in the installed SDK.

    An unknown tag never matches an item.
    The SDK-based parameterization also cannot exercise an unknown tag.
    """
    suspicious = tags - set(SDK_INPUT_TAGS)
    assert not suspicious, (
        f"{sorted(suspicious)} are in {set_name} but are not Responses item types at openai "
        f"{openai.__version__}. Either the tag is a typo, or it belongs to a later SDK and should "
        f"be added when the pin moves."
    )


def _classes_the_converter_can_emit() -> List[str]:
    """Return classes that can enter the converter's response output list.

    ``training_variant_of`` has one production caller, ``_attach_token_information``, which passes it
    ``response_output[-1].__class__``. That list is built by ``_lift_assistant_message``; the AST identifies
    the classes appended to it there.
    """
    import ast
    import inspect

    from nemo_gym.models import chat_completions_converter

    tree = ast.parse(inspect.getsource(chat_completions_converter))
    func = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_lift_assistant_message"
    )

    # Map each local variable to the class used to construct it.
    local_classes = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and isinstance(node.value, ast.Call):
                    if isinstance(node.value.func, ast.Name):
                        local_classes[target.id] = node.value.func.id

    emitted = set()
    for node in ast.walk(func):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        base = node.func.value
        if not (isinstance(base, ast.Name) and base.id == "response_output"):
            continue
        if node.func.attr not in ("append", "extend", "insert"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name):
                emitted.add(arg.func.id)
            elif isinstance(arg, ast.Name) and arg.id in local_classes:
                emitted.add(local_classes[arg.id])
            else:  # pragma: no cover - an unsupported AST expression
                emitted.add(f"<unresolved: {ast.dump(arg)[:60]}>")
    return sorted(emitted)


def test_every_item_the_converter_can_emit_has_a_training_variant() -> None:
    """Require a training variant for each class passed to ``training_variant_of``.

    Each variant is a member of ``NeMoGymResponseInputItem``.
    A type needs a variant when the converter can attach sampled token IDs to it.
    """
    emitted = _classes_the_converter_can_emit()
    # An empty set means the AST walk found no appends, for example because the lift moved to another
    # function; the invariant would then pass without checking anything.
    assert emitted, "found no response_output appends in ChatCompletionsConverter._lift_assistant_message"
    unresolved = [name for name in emitted if name.startswith("<unresolved")]
    assert not unresolved, (
        f"this test's AST analysis could not resolve {unresolved} in "
        f"_lift_assistant_message, so it cannot prove the invariant. Extend "
        f"_classes_the_converter_can_emit rather than deleting the assertion."
    )

    registered = {cls.__name__ for cls in RESPONSES_TO_TRAIN}
    missing = sorted(set(emitted) - registered)
    assert not missing, (
        f"ChatCompletionsConverter._lift_assistant_message can emit {missing}, and "
        f"chat_completions_converter.py hands response_output[-1] to training_variant_of(), so a "
        f"rollout carrying token IDs would fail there.\n"
        f"Fix: declare `class <Name>ForTraining(<Name>, TokenIDLogProbMixin)`, add it to "
        f"NeMoGymResponseInputItem, and register the pair in RESPONSES_TO_TRAIN."
    )


def test_training_variants_actually_carry_token_fields() -> None:
    """Require each registered variant to define the token payload fields."""
    for base, variant in RESPONSES_TO_TRAIN.items():
        assert issubclass(variant, base), f"{variant.__name__} must subclass {base.__name__}"
        assert issubclass(variant, TokenIDLogProbMixin), f"{variant.__name__} must mix in TokenIDLogProbMixin"
        for field in ("prompt_token_ids", "generation_token_ids", "generation_log_probs"):
            assert field in variant.model_fields, f"{variant.__name__} is missing {field}"


def test_training_variants_are_in_the_union() -> None:
    """Require each training variant to belong to the input union.

    A variant outside the union serializes but fails validation.
    """
    union_members = set(_union_members(NeMoGymResponseInputItem))
    missing = sorted(v.__name__ for v in RESPONSES_TO_TRAIN.values() if v not in union_members)
    assert not missing, f"ForTraining variants missing from NeMoGymResponseInputItem: {missing}"


def test_training_variant_lookup_fails_with_a_named_error() -> None:
    """Require a descriptive error for an unregistered class.

    A bare ``KeyError`` would produce an unexplained server error.
    """

    class _Unregistered:
        pass

    with pytest.raises(NotImplementedError, match="has no ForTraining variant"):
        training_variant_of(_Unregistered)


def test_duplicate_type_tags_are_documented() -> None:
    """Require explicit coverage for tags that map to several union members.

    Duplicate tags prevent use of ``Field(discriminator="type")``.
    They also make an unrecognized item report errors from every union member.
    """
    duplicates = {tag for tag, owners in GYM_INPUT_TAG_OWNERS.items() if len(owners) > 1}
    assert duplicates == {"message", "function_call", "custom_tool_call", "reasoning"}, (
        f"duplicate type tags changed: {sorted(duplicates)}. Each duplicate widens the error "
        f"report for an unrecognised item; update this test if the change is intended."
    )


def test_request_model_carries_every_sdk_request_field() -> None:
    """Keep the strict request model aligned with the SDK request schema.

    Missing fields cause non-streaming validation errors.
    The streaming sanitizer would otherwise remove them.
    """
    sdk_fields = set(get_type_hints(ResponseCreateParamsBase, include_extras=True))
    missing = sorted(sdk_fields - set(NeMoGymResponseCreateParamsNonStreaming.model_fields))
    assert not missing, (
        f"openai {openai.__version__} accepts {missing} on a Responses request and "
        f"NeMoGymResponseCreateParamsNonStreaming does not, so those are rejected when sent "
        f"plainly and dropped when streaming.\n"
        f"Fix: mirror each field with the SDK's type."
    )


def test_chat_request_field_set_matches_sdk_without_deprecated_fields() -> None:
    """Keep the strict Chat request model aligned with the supported SDK fields.

    Deprecated fields remain disabled.
    """
    sdk_fields = set(get_type_hints(CompletionCreateParamsNonStreaming, include_extras=True))
    expected = (
        (sdk_fields - {"function_call", "functions"})
        | CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS
        | CHAT_REQUEST_IGNORED_CLIENT_FIELDS
    )
    actual = set(NeMoGymChatCompletionCreateParamsNonStreaming.model_fields)
    assert actual == expected, (
        f"openai {openai.__version__} Chat request fields changed: "
        f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
    )

    with pytest.raises(ValidationError):
        NeMoGymChatCompletionCreateParamsNonStreaming(messages=[], not_a_real_field=True)


def test_response_field_set_is_pinned() -> None:
    """Detect changes to the SDK ``Response`` fields.

    ``NeMoGymResponse`` inherits the SDK ``Response`` model.
    New SDK fields therefore appear in Gym model dumps.
    Update the expected set after deciding how Gym handles each changed field.
    """
    expected = {
        "background",
        "completed_at",
        "conversation",
        "created_at",
        "error",
        "id",
        "incomplete_details",
        "instructions",
        "max_output_tokens",
        "max_tool_calls",
        "metadata",
        "metrics",  # Gym extension: provider metrics preserved by the converter.
        "model",
        "moderation",
        "object",
        "output",
        "parallel_tool_calls",
        "previous_response_id",
        "prompt",
        "prompt_cache_key",
        "prompt_cache_retention",
        "prompt_cache_options",
        "reasoning",
        "safety_identifier",
        "service_tier",
        "status",
        "temperature",
        "text",
        "tool_choice",
        "tools",
        "top_logprobs",
        "top_p",
        "truncation",
        "usage",
        "user",
    }
    actual = set(NeMoGymResponse.model_fields)
    added = sorted(actual - expected)
    removed = sorted(expected - actual)
    assert not (added or removed), (
        f"openai {openai.__version__} changed Response's field set: added={added} removed={removed}.\n"
        f"Decide what Gym does with each, then update this list."
    )


_PUBLIC_WIRE_MODELS = [
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymChatCompletion,
]


def _generator_schema_paths(schema: Any, path: str, definitions: Dict[str, Any], seen: frozenset[str]) -> List[str]:
    """Return the field path of every ``generator`` schema reachable from ``schema``."""
    if isinstance(schema, list):
        return [found for item in schema for found in _generator_schema_paths(item, path, definitions, seen)]
    if not isinstance(schema, dict):
        return []
    schema_type = schema.get("type")
    if schema_type == "generator":
        return [path]
    if schema_type == "definitions":
        definitions = {**definitions, **{item["ref"]: item for item in schema["definitions"]}}
        return _generator_schema_paths(schema["schema"], path, definitions, seen)
    if schema_type == "definition-ref":
        ref = schema["schema_ref"]
        if ref in seen:
            return []
        return _generator_schema_paths(definitions[ref], path, definitions, seen | {ref})
    if schema_type in ("model-fields", "typed-dict"):
        owner = f"{schema['cls'].__name__}:" if schema_type == "typed-dict" else ""
        return [
            found
            for name, field in schema["fields"].items()
            for found in _generator_schema_paths(field, f"{path}.{owner}{name}", definitions, seen)
        ]
    return [
        found
        for value in schema.values()
        if isinstance(value, (dict, list))
        for found in _generator_schema_paths(value, path, definitions, seen)
    ]


@pytest.mark.parametrize("model", _PUBLIC_WIRE_MODELS, ids=lambda m: m.__name__)
def test_public_wire_models_have_no_lazy_iterable_fields(model: type) -> None:
    """Pydantic validates an ``Iterable`` field into an iterator that can be read only once.

    orjson cannot encode it, ``model_copy(deep=True)`` cannot pickle it,
    and a second ``model_dump`` returns an empty list.
    """
    paths = _generator_schema_paths(model.__pydantic_core_schema__, model.__name__, {}, frozenset())
    assert not paths, (
        f"{paths} validate into lazy iterators.\n"
        f"Fix: add a Gym copy of the SDK type that declares the field as a List."
    )


@pytest.mark.parametrize(
    "gym_union, sdk_union",
    [
        (responses_api_types_module.NeMoGymToolParam, ToolParam),
        (responses_api_types_module.NeMoGymToolChoice, ToolChoice),
        (responses_api_types_module.NeMoGymChatCompletionToolChoiceOptionParam, ChatCompletionToolChoiceOptionParam),
    ],
    ids=["ToolParam", "ToolChoice", "ChatCompletionToolChoiceOptionParam"],
)
def test_list_copies_of_sdk_unions_keep_every_member_in_order(gym_union: Any, sdk_union: Any) -> None:
    """Each Gym union member is the SDK member or a subclass of it, so no SDK shape is dropped or reordered."""
    gym_members = get_args(gym_union)
    sdk_members = get_args(sdk_union)
    assert len(gym_members) == len(sdk_members), (
        f"openai {openai.__version__} changed the members of {sdk_union}.\nFix: mirror the change in {gym_union}."
    )
    for gym_member, sdk_member in zip(gym_members, sdk_members):
        # A TypedDict subclass records its SDK base in __orig_bases__ rather than __mro__.
        assert gym_member == sdk_member or sdk_member in getattr(gym_member, "__orig_bases__", ())


@pytest.mark.parametrize(
    "model, payload",
    [
        (
            NeMoGymResponseCreateParamsNonStreaming,
            {
                "input": "q",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "ns",
                        "description": "d",
                        "tools": [{"type": "function", "name": "f", "parameters": {}}],
                    }
                ],
            },
        ),
        (
            NeMoGymResponseCreateParamsNonStreaming,
            {
                "input": "q",
                "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "f"}]},
            },
        ),
        (
            NeMoGymResponseCreateParamsNonStreaming,
            {
                "input": "q",
                "tools": [
                    {
                        "type": "file_search",
                        "vector_store_ids": ["vs_1"],
                        "filters": {
                            "type": "and",
                            "filters": [
                                {"type": "eq", "key": "a", "value": "x"},
                                {"type": "or", "filters": [{"type": "eq", "key": "b", "value": "y"}]},
                            ],
                        },
                    }
                ],
            },
        ),
        (
            NeMoGymResponseCreateParamsNonStreaming,
            {
                "input": "q",
                "tools": [
                    {
                        "type": "shell",
                        "environment": {
                            "type": "container_auto",
                            "network_policy": {
                                "type": "allowlist",
                                "allowed_domains": ["example.com"],
                                "domain_secrets": [{"domain": "example.com", "name": "TOKEN", "value": "v"}],
                            },
                            "skills": [{"type": "skill_reference", "skill_id": "skill_1"}],
                        },
                    },
                    {
                        "type": "shell",
                        "environment": {"type": "local", "skills": [{"name": "n", "description": "d", "path": "/p"}]},
                    },
                ],
            },
        ),
        (
            NeMoGymChatCompletionCreateParamsNonStreaming,
            {
                "messages": [{"role": "user", "content": "q"}],
                "prediction": {"type": "content", "content": [{"type": "text", "text": "p"}]},
                "tool_choice": {
                    "type": "allowed_tools",
                    "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "f"}}]},
                },
            },
        ),
    ],
    ids=["namespace_tools", "allowed_tool_choice", "compound_filter", "shell_skills", "chat_prediction_tool_choice"],
)
def test_requests_with_sdk_iterable_fields_encode_copy_and_dump_repeatedly(model: type, payload: dict) -> None:
    """``ServerClient.request`` encodes a python-mode dump with orjson; agents deep-copy and re-send request bodies."""
    params = model.model_validate(payload)

    for _ in range(2):
        assert orjson.loads(orjson.dumps(params.model_dump(exclude_unset=True))) == payload
        assert params.model_dump(mode="json", exclude_unset=True) == payload
    assert orjson.loads(orjson.dumps(params.model_copy(deep=True).model_dump(exclude_unset=True))) == payload


def test_response_accepts_provider_specific_service_tier() -> None:
    """Third-party providers return tier strings outside the SDK's fixed enum.

    The SDK ``Response.service_tier`` is a closed ``Literal``, so a
    non-OpenAI value would otherwise fail validation and turn the model
    server response into a 500.
    """
    payload = _response_with_output([]) | {"service_tier": "on-demand"}

    with pytest.raises(ValidationError):
        Response.model_validate(payload)

    response = NeMoGymResponse.model_validate(payload)

    assert response.service_tier == "on-demand"


def test_chat_request_drops_cache_control_from_messages_and_content_parts() -> None:
    from nemo_gym.core.responses_api_types import NeMoGymChatCompletionCreateParamsNonStreaming

    params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
        {
            "messages": [
                {"role": "system", "content": "be brief", "cache_control": {"type": "ephemeral"}},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}],
                },
            ]
        }
    )

    assert params.messages[0] == {"role": "system", "content": "be brief"}
    assert params.messages[1]["content"] == [{"type": "text", "text": "hi"}]


def test_chat_request_drops_litellm_provider_specific_fields_from_history() -> None:
    from nemo_gym.core.responses_api_types import NeMoGymChatCompletionCreateParamsNonStreaming

    params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                    ],
                    "provider_specific_fields": {"refusal": None},
                },
            ]
        }
    )

    assert "provider_specific_fields" not in params.messages[1]
    assert params.messages[1]["tool_calls"][0]["function"]["name"] == "bash"


@pytest.mark.parametrize("counts", [[], [None], [0], [3], [3, 4], [None, 4], [3, None], [3, None, 4]])
def test_cache_write_usage_preserves_known_and_unknown(counts: list[int | None]) -> None:
    usages = []
    for count in counts:
        usage = _usage(cached_tokens=0, reasoning_tokens=0)
        usage.input_tokens_details.cache_write_tokens = count
        usages.append(usage)
    before = [usage.model_dump() for usage in usages]
    expected = sum(counts) if all(count is not None for count in counts) else None
    summed = NeMoGymResponseUsage.sum_from_list(usages)
    assert summed.input_tokens_details.cache_write_tokens == expected
    assert summed.input_tokens == sum(usage.input_tokens for usage in usages)
    assert summed.output_tokens == sum(usage.output_tokens for usage in usages)
    assert [usage.model_dump() for usage in usages] == before
    accumulated = None
    for usage in usages:
        accumulated = accumulate_response_usage(accumulated, usage)
    if accumulated is not None:
        assert accumulated.input_tokens_details.cache_write_tokens == expected


def test_cache_write_usage_omission_is_unknown() -> None:
    details = NeMoGymResponseInputTokensDetails(cached_tokens=None)
    assert details.cache_write_tokens is None
    assert "cache_write_tokens" not in details.model_dump(exclude_unset=True)


@pytest.mark.parametrize(("reported", "expected"), [(True, None), ("60", None), (60.0, None), (0, 0), (60, 60)])
def test_chat_completion_keeps_a_malformed_cache_write_count_unknown(reported: object, expected: int | None) -> None:
    payload = {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_tokens_details": {"cache_write_tokens": reported, "cache_creation_tokens": 7},
        },
    }
    before = deepcopy(payload)

    details = NeMoGymChatCompletion.model_validate(payload).usage.prompt_tokens_details

    assert details.cache_write_tokens == expected
    assert details.model_extra == {"cache_creation_tokens": 7}
    assert payload == before


class TestUntypedInputItems:
    """A replayed input item without a type is classified by its fields; one that fits no item is rejected."""

    @pytest.mark.parametrize(
        ("item", "tag"),
        [
            pytest.param({"name": "f", "arguments": "{}", "call_id": "c1"}, "function_call", id="function-call"),
            pytest.param({"name": "f", "arguments": "{}"}, "mcp_call", id="call-without-call-id"),
            pytest.param({"call_id": "c1", "output": "42"}, "function_call_output", id="function-call-output"),
            pytest.param({"id": "rs_1", "summary": []}, "reasoning", id="reasoning"),
        ],
    )
    def test_fields_name_the_item(self, item: dict, tag: str) -> None:
        from nemo_gym.core.responses_api_types import _discriminate_response_input_item

        assert _discriminate_response_input_item(item) == tag

    def test_an_object_item_uses_its_own_type(self) -> None:
        from nemo_gym.core.responses_api_types import _discriminate_response_input_item

        assert _discriminate_response_input_item(SimpleNamespace(type="function_call")) == "function_call"

    def test_an_item_with_a_non_string_type_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            NeMoGymResponseCreateParamsNonStreaming.model_validate({"input": [{"type": 7, "content": "x"}]})


@pytest.mark.parametrize(
    ("model", "body"),
    [
        pytest.param("responses", "not a request", id="responses-non-object"),
        pytest.param("chat", "not a request", id="chat-non-object"),
        pytest.param("chat", {"messages": "not a list"}, id="chat-messages-not-a-list"),
    ],
)
def test_a_malformed_request_body_fails_validation_without_replay_normalization(model: str, body: object) -> None:
    # The replay normalizers leave a body they cannot normalize alone, so validation reports it.
    from nemo_gym.core.responses_api_types import NeMoGymChatCompletionCreateParamsNonStreaming

    cls = (
        NeMoGymResponseCreateParamsNonStreaming
        if model == "responses"
        else NeMoGymChatCompletionCreateParamsNonStreaming
    )
    with pytest.raises(ValidationError):
        cls.model_validate(body)


def test_sum_from_list_adds_reported_counts() -> None:
    total = NeMoGymResponseUsage.sum_from_list(
        [_usage(cached_tokens=2, reasoning_tokens=1), _usage(cached_tokens=3, reasoning_tokens=4)]
    )

    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (20, 10, 30)
    assert (total.input_tokens_details.cached_tokens, total.output_tokens_details.reasoning_tokens) == (5, 5)


@pytest.mark.parametrize("unknown_first", [True, False])
def test_sum_from_list_keeps_an_unknown_detail_unknown(unknown_first: bool) -> None:
    known = _usage(cached_tokens=2, reasoning_tokens=1)
    unknown = _usage(cached_tokens=None, reasoning_tokens=None)

    total = NeMoGymResponseUsage.sum_from_list([unknown, known] if unknown_first else [known, unknown])

    # The reported totals still add up; a detail one usage did not report is unknown, not a measured zero.
    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (20, 10, 30)
    assert total.input_tokens_details.cached_tokens is None
    assert total.output_tokens_details.reasoning_tokens is None


def test_sum_from_list_of_no_usages_is_a_known_zero() -> None:
    total = NeMoGymResponseUsage.sum_from_list([])

    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (0, 0, 0)
    assert (total.input_tokens_details.cached_tokens, total.output_tokens_details.reasoning_tokens) == (0, 0)


def test_empty_usage_seed_preserves_later_cache_write_counts() -> None:
    seed = NeMoGymResponseUsage.sum_from_list([])
    usage = _usage(cached_tokens=2, reasoning_tokens=3)
    usage.input_tokens_details.cache_write_tokens = 7
    before = usage.model_dump()

    total = accumulate_response_usage(seed, usage)

    assert total.input_tokens_details.cache_write_tokens == 7
    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (
        usage.input_tokens,
        usage.output_tokens,
        usage.total_tokens,
    )
    assert seed.input_tokens_details.cache_write_tokens == 0
    assert usage.model_dump() == before
