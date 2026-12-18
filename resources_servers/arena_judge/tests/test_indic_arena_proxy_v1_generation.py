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
from copy import deepcopy
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi import HTTPException
from omegaconf import OmegaConf
from pydantic import ValidationError
from starlette.requests import Request

import nemo_gym.client.server_client
from benchmarks.indic.arena_proxy_v1.generation_model import ArenaProxyGenerationConfig, ArenaProxyGenerationModel
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.core import (
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper
from resources_servers.arena_judge.app import ArenaJudgeServer, final_answer_only
from responses_api_models.vllm_model.app import VLLMModel


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks/indic/arena_proxy_v1"


def _model(
    monkeypatch: pytest.MonkeyPatch, *, context_length: int, prompt_tokens: int, config_overrides: dict | None = None
) -> tuple:
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", lambda: {})
    config_dict = OmegaConf.to_container(
        OmegaConf.load(BENCHMARK / "generation.yaml").policy_model.responses_api_models.vllm_model,
        resolve=False,
    )
    config_dict.update(
        host="127.0.0.1",
        port=8001,
        name="policy_model",
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        model="candidate",
        context_length=context_length,
        extra_body={"temperature": 1.0, "top_p": 0.95, "top_k": -1, "seed": 42},
    )
    config_dict.update(config_overrides or {})
    model = ArenaProxyGenerationModel(
        config=ArenaProxyGenerationConfig.model_validate(config_dict),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    endpoint = MagicMock(base_url="http://127.0.0.1:8000/v1")
    endpoint.create_tokenize = AsyncMock(return_value={"count": prompt_tokens})
    endpoint.create_chat_completion = AsyncMock()
    endpoint.create_response = AsyncMock()
    model._clients = [endpoint]
    return model, endpoint


def _completion(*, content: str, finish_reason: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "candidate",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content, "reasoning_content": "Private reasoning."},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


@pytest.mark.parametrize("multi_turn", [False, True])
@pytest.mark.parametrize("temperature,top_p,top_k", [(1.0, 0.95, -1), (0.6, 0.9, "64")])
@pytest.mark.parametrize(
    "context_length,prompt_tokens,budget", [(163840, 1000, 120000), (131072, 21665, 109343), (32768, 2000, 30704)]
)
async def test_generation_matches_reference_chat_payload(
    monkeypatch: pytest.MonkeyPatch,
    multi_turn: bool,
    context_length: int,
    prompt_tokens: int,
    budget: int,
    temperature: float,
    top_p: float,
    top_k: int | str,
) -> None:
    model, endpoint = _model(monkeypatch, context_length=context_length, prompt_tokens=prompt_tokens)
    model.config.extra_body["top_k"] = top_k
    messages = [{"role": "user", "content": "पहला प्रश्न?\nKeep whitespace. "}]
    if multi_turn:
        messages.extend(
            [
                {"role": "assistant", "content": "<think>Historical text</think>Answer."},
                {"role": "user", "content": "क्यों?"},
            ]
        )
    original = deepcopy(messages)
    endpoint.create_chat_completion.return_value = _completion(content="Final answer.", finish_reason="stop")
    request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}})
    response = await model.responses(
        request,
        NeMoGymResponseCreateParamsNonStreaming(
            input=messages, temperature=temperature, top_p=top_p, max_output_tokens=120000
        ),
    )
    expected_tokenize = {
        "model": "candidate",
        "messages": original,
        "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    expected_generation = {
        "model": "candidate",
        "messages": original,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": int(top_k),
        "seed": 42,
        "max_tokens": budget,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    endpoint.create_tokenize.assert_awaited_once_with(**expected_tokenize)
    endpoint.create_chat_completion.assert_awaited_once_with(**expected_generation)
    assert endpoint.mock_calls[:2] == [
        call.create_tokenize(**expected_tokenize),
        call.create_chat_completion(**expected_generation),
    ]
    endpoint.create_response.assert_not_called()
    assert ArenaJudgeServer._extract_response_output_text(response) == "Final answer."
    assert messages == original
    assert model.config.request_timeout_seconds is None


async def test_responses_preserves_profile_fields_and_metadata_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    model, endpoint = _model(
        monkeypatch,
        context_length=163840,
        prompt_tokens=100,
        config_overrides={"chat_template_kwargs": {"enable_thinking": True, "reasoning_budget": 8192}},
    )
    model.config.extra_body.update(stop=["PROFILE_STOP"], presence_penalty=0.4, frequency_penalty=0.2, min_p=0.05)
    endpoint.create_chat_completion.return_value = _completion(content="Final answer.", finish_reason="stop")
    response = await model.responses(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
        NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "user", "content": "Question"}],
            max_output_tokens=2048,
            reasoning={"effort": "high"},
            metadata={
                "chat_template_kwargs": json.dumps({"reasoning_budget": 4096}),
                "extra_body": json.dumps({"stop": ["REQUEST_STOP"], "presence_penalty": 0.7}),
            },
        ),
    )
    sent = endpoint.create_chat_completion.call_args.kwargs
    assert sent["stop"] == ["REQUEST_STOP"]
    assert sent["presence_penalty"] == 0.7
    assert sent["frequency_penalty"] == 0.2
    assert sent["min_p"] == 0.05
    assert sent["reasoning_effort"] == "high"
    assert sent["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_budget": 4096}
    assert sent["max_tokens"] == 2048
    measured = endpoint.create_tokenize.call_args.kwargs
    assert measured["chat_template_kwargs"] == sent["chat_template_kwargs"]
    assert measured["reasoning_effort"] == sent["reasoning_effort"]
    assert ArenaJudgeServer._extract_response_output_text(response) == "Final answer."


@pytest.mark.parametrize("api", ["chat", "responses", "instructions"])
async def test_system_prompt_is_preserved_in_tokenization_and_generation(
    monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    model, endpoint = _model(monkeypatch, context_length=131072, prompt_tokens=12000)
    endpoint.create_chat_completion.return_value = _completion(content="Final answer.", finish_reason="stop")
    system_prompt = "  Explain your reasoning in Hindi.\nPreserve this spacing. "
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "पहला प्रश्न?"},
        {"role": "assistant", "content": "पिछला उत्तर।"},
        {"role": "user", "content": "क्यों?"},
    ]
    original = deepcopy(messages)
    request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}})
    if api == "chat":
        await model.chat_completions(
            request, NeMoGymChatCompletionCreateParamsNonStreaming(messages=messages, max_tokens=120000)
        )
    else:
        params = {"input": messages, "max_output_tokens": 120000}
        if api == "instructions":
            params.update(input=messages[1:], instructions=system_prompt)
        await model.responses(request, NeMoGymResponseCreateParamsNonStreaming(**params))
    measured = endpoint.create_tokenize.call_args.kwargs
    generated = endpoint.create_chat_completion.call_args.kwargs
    assert measured["messages"] == generated["messages"] == original
    assert generated["max_tokens"] == 119008
    assert messages == original
    endpoint.create_tokenize.assert_awaited_once()
    endpoint.create_chat_completion.assert_awaited_once()


async def test_system_text_parts_preserve_content_and_message_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    model, endpoint = _model(monkeypatch, context_length=131072, prompt_tokens=100)
    endpoint.create_chat_completion.return_value = _completion(content="Final answer.", finish_reason="stop")
    messages = [
        {
            "role": "system",
            "name": "reasoning_control",
            "content": [{"type": "text", "text": " पहला निर्देश।\n"}, {"type": "text", "text": "Second instruction. "}],
        },
        {"role": "user", "content": "Question"},
    ]
    original = deepcopy(messages)
    await model.chat_completions(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
        NeMoGymChatCompletionCreateParamsNonStreaming(messages=messages, max_tokens=120000),
    )
    expected = [
        {"role": "system", "name": "reasoning_control", "content": " पहला निर्देश।\nSecond instruction. "},
        {"role": "user", "content": "Question"},
    ]
    assert endpoint.create_tokenize.call_args.kwargs["messages"] == expected
    assert endpoint.create_chat_completion.call_args.kwargs["messages"] == expected
    assert messages == original


@pytest.mark.parametrize(
    "message",
    [
        {"role": "developer", "content": "Unsupported role without profile remapping."},
        {"role": "tool", "content": "Tool result", "tool_call_id": "call-test"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}],
        },
    ],
)
async def test_unsupported_message_roles_and_nontext_parts_fail_before_model_calls(
    monkeypatch: pytest.MonkeyPatch, message: dict
) -> None:
    model, endpoint = _model(monkeypatch, context_length=131072, prompt_tokens=100)
    with pytest.raises(HTTPException) as error:
        await model.chat_completions(
            Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
            NeMoGymChatCompletionCreateParamsNonStreaming(messages=[message], max_tokens=120000),
        )
    assert error.value.status_code == 422
    endpoint.create_tokenize.assert_not_called()
    endpoint.create_chat_completion.assert_not_called()


def test_generation_requires_an_explicit_context_window(monkeypatch: pytest.MonkeyPatch) -> None:
    model, _ = _model(monkeypatch, context_length=131072, prompt_tokens=100)
    config = model.config.model_dump()
    del config["context_length"]
    with pytest.raises(ValidationError) as error:
        ArenaProxyGenerationConfig.model_validate(config)
    assert any(item["loc"] == ("context_length",) and item["type"] == "missing" for item in error.value.errors())


@pytest.mark.parametrize("context_length", [None, 0, -1])
def test_generation_rejects_invalid_context_window(monkeypatch: pytest.MonkeyPatch, context_length: object) -> None:
    with pytest.raises(ValidationError, match="context_length"):
        _model(
            monkeypatch, context_length=131072, prompt_tokens=100, config_overrides={"context_length": context_length}
        )


async def test_chat_preserves_request_fields_and_the_budget_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    model, endpoint = _model(monkeypatch, context_length=32768, prompt_tokens=2000)
    endpoint.create_chat_completion.return_value = _completion(content="Final answer.", finish_reason="stop")
    await model.chat_completions(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "Question", "name": "speaker"}],
            max_completion_tokens=120000,
            stop=["STOP"],
            presence_penalty=0.3,
            frequency_penalty=0.4,
            logit_bias={"42": -1},
            seed=7,
            chat_template_kwargs={"reasoning_budget": 6000},
            metadata={"chat_template_kwargs": json.dumps({"reasoning_budget": 4000})},
        ),
    )
    sent = endpoint.create_chat_completion.call_args.kwargs
    assert sent["max_completion_tokens"] == 30704
    assert "max_tokens" not in sent
    assert sent["messages"][0]["name"] == "speaker"
    assert sent["stop"] == ["STOP"]
    assert sent["presence_penalty"] == 0.3 and sent["frequency_penalty"] == 0.4
    assert sent["logit_bias"] == {"42": -1} and sent["seed"] == 7
    assert sent["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_budget": 4000}
    assert endpoint.create_tokenize.call_args.kwargs["messages"] == sent["messages"]
    assert endpoint.create_tokenize.call_args.kwargs["chat_template_kwargs"] == sent["chat_template_kwargs"]


async def test_direct_template_settings_and_sampling_pins_reach_both_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, endpoint = _model(
        monkeypatch,
        context_length=163840,
        prompt_tokens=100,
        config_overrides={"sampling_overrides": {"max_output_tokens": 1024, "temperature": 0.6}},
    )
    endpoint.create_chat_completion.return_value = _completion(content="Final answer.", finish_reason="stop")
    await model.chat_completions(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "Question"}],
            max_tokens=2048,
            temperature=1.0,
            chat_template_kwargs={"reasoning_budget": 512},
            metadata={"extra_body": json.dumps({"add_special_tokens": False, "documents": [{"title": "Context"}]})},
        ),
    )
    sent = endpoint.create_chat_completion.call_args.kwargs
    measured = endpoint.create_tokenize.call_args.kwargs
    assert sent["max_tokens"] == 1024 and sent["temperature"] == 0.6
    assert sent["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_budget": 512}
    assert sent["add_special_tokens"] is False and sent["documents"] == [{"title": "Context"}]
    for field in ("chat_template_kwargs", "add_special_tokens", "documents"):
        assert measured[field] == sent[field]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_tokens": 120001}, "120000"),
        ({"max_completion_tokens": 120001}, "120000"),
        ({"max_tokens": 100, "max_completion_tokens": 200}, "one output budget"),
        ({"chat_template_kwargs": {"enable_thinking": False}}, "enable_thinking"),
        ({"metadata": {"chat_template_kwargs": '{"enable_thinking":false}'}}, "enable_thinking"),
        (
            {"metadata": {"extra_body": '{"chat_template_kwargs":{"reasoning_budget":100}}'}},
            "metadata.chat_template_kwargs",
        ),
        ({"metadata": {"extra_body": '{"continue_final_message":true}'}}, "new assistant turn"),
        ({"metadata": {"extra_body": '{"add_generation_prompt":false}'}}, "new assistant turn"),
        ({"metadata": {"extra_body": '{"truncate_prompt_tokens":10}'}}, "full conversation"),
        ({"metadata": {"extra_body": "null"}}, "JSON object"),
        ({"metadata": {"extra_body": "{"}}, "JSON object"),
        ({"n": 2}, "one completion"),
    ],
)
async def test_conflicting_requests_fail_before_tokenization_or_generation(monkeypatch, overrides, message):
    model, endpoint = _model(monkeypatch, context_length=163840, prompt_tokens=100)
    with pytest.raises(HTTPException, match=message) as error:
        await model.chat_completions(
            Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
            NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[{"role": "user", "content": "Question"}], **overrides
            ),
        )
    assert error.value.status_code == 422
    endpoint.create_tokenize.assert_not_called()
    endpoint.create_chat_completion.assert_not_called()


@pytest.mark.parametrize(
    "overrides",
    [
        {"is_responses_native": True},
        {"use_completions_api": True},
        {"dynamo_frontend": True},
        {"uses_reasoning_parser": False},
        {"preserve_reasoning_in_assistant_content": False},
        {"preserve_thinking_blocks": True},
        {"forward_request_chat_template_kwargs": False},
        {"continue_final_assistant_message": True},
        {"refit_output_budget_to_window": True},
        {"refit_output_budget_to_prompt": True},
        {"drop_unrepresentable_request_fields": True},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        {"extra_body": {"max_tokens": 120001}},
        {"sampling_overrides": {"max_completion_tokens": 120001}},
        {"sampling_overrides": {"max_output_tokens": None}},
    ],
)
def test_conflicting_model_profiles_fail_at_startup(monkeypatch, overrides):
    with pytest.raises(ValidationError):
        _model(monkeypatch, context_length=163840, prompt_tokens=100, config_overrides=overrides)


@pytest.mark.parametrize(
    "content,finish_reason,expected",
    [
        ("", "length", ""),
        ("", "stop", ""),
        ("Partial answer", "length", "Partial answer"),
        ("prefix<think>hidden</think>final", "stop", "final"),
        ("prefix<think>a</think>middle<think>b</think> final ", "stop", " final "),
        ("prefix</think>final", "stop", "final"),
        ("prefix<think>unfinished", "length", ""),
        ("prefix<think>a</think>middle<think>unfinished", "length", ""),
        ("Use <think> to start reasoning.", "stop", ""),
        ('Use "<think>reason</think>" literally.', "stop", '" literally.'),
        ("Example:\n```xml\n<think>reason</think>\n```\nExplanation.", "stop", "\n```\nExplanation."),
        ("<thinking>reason</thinking>Answer.", "stop", "<thinking>reason</thinking>Answer."),
    ],
)
async def test_generation_preserves_reference_final_answer_rule_without_resampling(
    monkeypatch: pytest.MonkeyPatch, content: str, finish_reason: str, expected: str
) -> None:
    """Reference parity includes truncating literal think tags in quoted text and code."""
    model, endpoint = _model(monkeypatch, context_length=163840, prompt_tokens=100)
    endpoint.create_chat_completion.return_value = _completion(content=content, finish_reason=finish_reason)
    response = await model.responses(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
        NeMoGymResponseCreateParamsNonStreaming(
            input=[{"role": "user", "content": "Question"}], max_output_tokens=120000
        ),
    )
    assert final_answer_only(ArenaJudgeServer._extract_response_output_text(response)) == expected
    assert ArenaJudgeServer._extract_response_output_text(response) == expected
    assert any(item.type == "reasoning" for item in response.output)
    assert bool(response.incomplete_details) == (finish_reason == "length")
    endpoint.create_chat_completion.assert_awaited_once()


@pytest.mark.parametrize("count", [None, True, -1, 163800])
async def test_bad_token_count_or_full_context_fails_before_generation(
    monkeypatch: pytest.MonkeyPatch, count: object
) -> None:
    model, endpoint = _model(monkeypatch, context_length=163840, prompt_tokens=100)
    endpoint.create_tokenize.return_value = {"count": count}
    with pytest.raises(ValueError):
        await model.responses(
            Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "test"}}),
            NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": "Question"}], max_output_tokens=120000
            ),
        )
    endpoint.create_chat_completion.assert_not_called()


def test_entrypoint_launches_the_benchmark_model(monkeypatch: pytest.MonkeyPatch) -> None:
    launched = []

    def run_webserver(cls: type[VLLMModel]) -> None:
        launched.append(cls)

    monkeypatch.setattr(VLLMModel, "run_webserver", classmethod(run_webserver))
    run_path(str(BENCHMARK / "generation_model.py"), run_name="__main__")
    assert len(launched) == 1
    assert launched[0].__name__ == "ArenaProxyGenerationModel"
    assert issubclass(launched[0], VLLMModel)


@pytest.mark.parametrize("temperature", [1.0, 0.6])
@pytest.mark.parametrize("prompt_tokens,budget", [(100, 120000), (14000, 117008)])
async def test_composed_sampling_reaches_the_reference_generation_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    temperature: float,
    prompt_tokens: int,
    budget: int,
) -> None:
    input_path = tmp_path / "inputs.jsonl"
    messages = [
        {"role": "user", "content": "पहला प्रश्न?\nKeep spacing. "},
        {"role": "assistant", "content": "<think>Earlier reasoning</think>Earlier answer."},
        {"role": "user", "content": "क्यों?"},
    ]
    row = {
        "agent_ref": {"type": "responses_api_agents", "name": "indic_arena_proxy_v1_agent"},
        "responses_create_params": {"input": deepcopy(messages)},
        "uid": "hi:config-parity",
    }
    original_input = json.dumps(row) + "\n"
    input_path.write_text(original_input)
    model_profile = tmp_path / "model-profile.yaml"
    model_profile.write_text(
        "policy_model:\n"
        "  responses_api_models:\n"
        "    vllm_model:\n"
        "      context_length: 131072\n"
        "      extra_body: {top_k: 64}\n"
    )
    overrides = {} if temperature == 1.0 else {"responses_create_params": {"temperature": temperature}}
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        str(BENCHMARK / "config.yaml"),
                        str(BENCHMARK / "generation.yaml"),
                        str(model_profile),
                    ],
                    "policy_base_url": "http://127.0.0.1:8000/v1",
                    "policy_api_key": "EMPTY",
                    "policy_model_name": "candidate",
                    "input_jsonl": str(input_path),
                    **overrides,
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    sampling = OmegaConf.to_container(config.responses_create_params, resolve=True)
    collection = RolloutCollectionConfig(
        input_jsonl_fpath=str(input_path),
        output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
        responses_create_params=sampling,
        num_repeats=1,
        num_repeats_add_seed=False,
    )
    [prepared] = RolloutCollectionHelper()._preprocess_rows_from_config(collection)
    assert prepared["responses_create_params"] == {"input": messages, **sampling}
    assert input_path.read_text() == original_input
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", lambda: {})
    model_config = OmegaConf.to_container(config.policy_model.responses_api_models.vllm_model, resolve=True)
    model_config["name"] = "policy_model"
    model = ArenaProxyGenerationModel(
        config=ArenaProxyGenerationConfig.model_validate(model_config),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    endpoint = MagicMock(base_url="http://127.0.0.1:8000/v1")
    endpoint.create_tokenize = AsyncMock(return_value={"count": prompt_tokens})
    endpoint.create_chat_completion = AsyncMock(
        return_value={
            "id": "chatcmpl-config-parity",
            "object": "chat.completion",
            "created": 0,
            "model": "candidate",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Answer."}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 10, "total_tokens": prompt_tokens + 10},
        }
    )
    model._clients = [endpoint]
    response = await model.responses(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "config-parity"}}),
        NeMoGymResponseCreateParamsNonStreaming(**prepared["responses_create_params"]),
    )
    endpoint.create_tokenize.assert_awaited_once_with(
        model="candidate",
        messages=messages,
        add_generation_prompt=True,
        chat_template_kwargs={"enable_thinking": True},
    )
    endpoint.create_chat_completion.assert_awaited_once_with(
        model="candidate",
        messages=messages,
        temperature=temperature,
        top_p=0.95,
        top_k=64,
        seed=42,
        max_tokens=budget,
        chat_template_kwargs={"enable_thinking": True},
    )
    assert response.output[-1].content[0].text == "Answer."
