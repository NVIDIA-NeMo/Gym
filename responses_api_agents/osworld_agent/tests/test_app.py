# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the OSWorld responses-api agent.

Heavy dependencies (``ray``, ``desktop_env``) are mocked at the module
boundary so the suite runs on a login node without OSWorld installed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import ray
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, AggregateMetricsRequest, ModelServerRef
from nemo_gym.core import FailureHeader, NeMoGymResponseCreateParamsNonStreaming, NgFailureEvent
from responses_api_agents.osworld_agent.app import (
    OSWORLD_GROUP_SNAPSHOT_PREFIX,
    OSWorldAgent,
    OSWorldAgentConfig,
    OSWorldRunRequest,
    OSWorldVerifyResponse,
    _append_model_io,
    _apply_sandbox_provider_overrides,
    _build_messages_model_fn,
    _build_response,
    _empty_response,
    _log_context_headers,
    _model_io_images,
    _normalize_chat_message,
    _resolve_configured_agent_contract,
    _resolve_policy_model_name,
    _resolve_run_rollout_purpose,
    _validate_runner_runtime,
)
from responses_api_agents.osworld_agent.client import EPISODE_END_KINDS
from responses_api_agents.osworld_agent.rollout_outcome import (
    LEGACY_RUNTIME_ADMISSION_POLICY_ID,
    RUNTIME_ADMISSION_POLICY_ID,
)
from responses_api_agents.osworld_agent.runtime_errors import OSWorldModelTimeoutError
from responses_api_agents.osworld_agent.trajectory import canonical_digest, resolve_trajectory_identity, stable_id


DEFAULT_OSWORLD_TASK: Dict[str, Any] = {
    "id": "test-task-001",
    "instruction": "Open Chrome and enable Do Not Track.",
    "snapshot": "chrome",
    "config": [],
    "evaluator": {"func": "exact_match"},
    "related_apps": ["chrome"],
}

DEFAULT_RUN_RESULT: Dict[str, Any] = {
    "reward": 1.0,
    "score": 1.0,
    "finished": True,
    "horizon_reached": False,
    "evaluation_completed": True,
    "runtime_eligible": True,
    "runtime_admission_reason": "valid_evaluated_outcome",
    "runtime_admission_policy_id": RUNTIME_ADMISSION_POLICY_ID,
    "mask_sample": False,
    "error": None,
    "artifact_dir": "/tmp/osworld-artifacts/chrome/test-task-001",
    "steps": [
        {
            "step": 0,
            "model_text": "```python\npyautogui.click(100, 200)\n```",
            "actions": ["pyautogui.click(100, 200)"],
            "reward": 0.0,
            "done": False,
            "info": {},
        },
        {
            "step": 1,
            "model_text": "```DONE```",
            "actions": ["DONE"],
            "reward": 1.0,
            "done": True,
            "info": {},
        },
    ],
}


def test_full_model_io_writer_keeps_payload_and_indexes_images(monkeypatch, tmp_path) -> None:
    log_path = tmp_path / "model-io-agent.jsonl"
    monkeypatch.setenv("OSWORLD_MODEL_IO_LOG", str(log_path))
    data_url = "data:image/png;base64,YWJj"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "inspect this image"},
            ],
        }
    ]
    image_index = _model_io_images(messages)

    _append_model_io(
        {
            "schema_version": 1,
            "event": "model_request",
            "openai_request": {"messages": messages},
            "embedded_images": image_index,
        }
    )

    row = json.loads(log_path.read_text(encoding="utf-8"))
    assert row["openai_request"]["messages"] == messages
    assert row["embedded_images"] == [
        {
            "message_index": 0,
            "part_index": 0,
            "data_url_chars": len(data_url),
            "encoded_sha256": hashlib.sha256(b"YWJj").hexdigest(),
            "decoded_bytes": 3,
            "decoded_sha256": hashlib.sha256(b"abc").hexdigest(),
        }
    ]


def test_log_context_headers_do_not_change_model_payload() -> None:
    context = {
        "run_id": "run-001",
        "adapter": "gym",
        "sampling_event_id": "sampling-training-001",
        "source_group_id": "dataset-group-001",
        "rollout_id": "rollout-001",
        "group_id": "group-001",
        "rollout_index": 4,
        "attempt_index": 2,
        "task_id": "task-001",
        "domain": "chrome",
        "task_attempt": 2,
        "step": 3,
        "parse_attempt": 1,
    }

    assert _log_context_headers(context) == {
        "x-nemo-gym-log-run-id": "run-001",
        "x-nemo-gym-log-adapter": "gym",
        "x-nemo-gym-log-sampling-event-id": "sampling-training-001",
        "x-nemo-gym-log-source-group-id": "dataset-group-001",
        "x-nemo-gym-log-rollout-id": "rollout-001",
        "x-nemo-gym-log-group-id": "group-001",
        "x-nemo-gym-log-rollout-index": "4",
        "x-nemo-gym-log-attempt-index": "2",
        "x-nemo-gym-log-task-id": "task-001",
        "x-nemo-gym-log-domain": "chrome",
        "x-nemo-gym-log-task-attempt": "2",
        "x-nemo-gym-log-step": "3",
        "x-nemo-gym-log-parse-attempt": "1",
    }


@patch("openai.DefaultHttpxClient")
@patch("openai.OpenAI")
def test_messages_model_fn_propagates_task_context_in_headers_and_logs(
    mock_openai, mock_http_client, monkeypatch, tmp_path
) -> None:
    log_path = tmp_path / "model-io-agent.jsonl"
    monkeypatch.setenv("OSWORLD_MODEL_IO_LOG", str(log_path))
    message = SimpleNamespace(content="done", tool_calls=[], model_extra={})
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])
    client = mock_openai.return_value
    client.chat.completions.create.return_value = response
    call = _build_messages_model_fn(
        base_url="http://policy/v1",
        model_name="policy",
        api_key="test-key",  # pragma: allowlist secret
        log_context={
            "run_id": "run-001",
            "adapter": "gym",
            "rollout_id": "rollout-001",
            "group_id": "group-001",
            "rollout_index": 4,
            "attempt_index": 2,
            "task_id": "task-001",
        },
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "inspect"}]}]
    payload = {
        "model": "policy",
        "messages": messages,
        "max_tokens": 32,
        "temperature": 0.6,
        "_nemo_gym_return_message": True,
        "_osworld_log_context": {"step": 4, "parse_attempt": 2},
    }

    call(messages, payload)

    mock_http_client.assert_called_once_with(trust_env=False)
    mock_openai.assert_called_once_with(
        base_url="http://policy/v1",
        api_key="test-key",  # pragma: allowlist secret
        http_client=mock_http_client.return_value,
    )
    sent = client.chat.completions.create.call_args.kwargs
    assert sent["messages"] == messages
    assert "_osworld_log_context" not in sent
    assert sent["extra_headers"]["x-nemo-gym-log-task-id"] == "task-001"
    assert sent["extra_headers"]["x-nemo-gym-log-rollout-id"] == "rollout-001"
    assert sent["extra_headers"]["x-nemo-gym-log-group-id"] == "group-001"
    assert sent["extra_headers"]["x-nemo-gym-log-step"] == "4"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["model_request", "model_response"]
    assert all(row["task_id"] == "task-001" for row in rows)
    assert all(row["rollout_id"] == "rollout-001" for row in rows)
    assert all(row["group_id"] == "group-001" for row in rows)
    assert all(row["step"] == 4 for row in rows)
    assert all(row["parse_attempt"] == 2 for row in rows)
    assert rows[0]["openai_request"] == {
        "model": "policy",
        "messages": messages,
        "max_tokens": 32,
        "temperature": 0.6,
        "timeout": 900.0,
    }


@patch("openai.DefaultHttpxClient")
@patch("openai.OpenAI")
def test_messages_model_fn_enforces_and_types_model_timeout(mock_openai, _mock_http_client) -> None:
    import httpx
    from openai import APITimeoutError

    client = mock_openai.return_value
    client.chat.completions.create.side_effect = APITimeoutError(
        request=httpx.Request("POST", "http://policy/v1/chat/completions")
    )
    call = _build_messages_model_fn(
        base_url="http://policy/v1",
        model_name="policy",
        api_key="test-key",  # pragma: allowlist secret
        model_timeout_s=12,
    )
    messages = [{"role": "user", "content": "inspect"}]

    with pytest.raises(OSWorldModelTimeoutError, match="exceeded 12s"):
        call(
            messages,
            {
                "model": "policy",
                "messages": messages,
                "max_tokens": 32,
                "temperature": 0.6,
            },
        )

    assert client.chat.completions.create.call_args.kwargs["timeout"] == 12.0


@patch("openai.DefaultHttpxClient")
@patch("openai.OpenAI")
def test_messages_model_fn_preserves_structured_length_response_for_adapter_facts(
    mock_openai, _mock_http_client, monkeypatch, tmp_path
) -> None:
    log_path = tmp_path / "model-io-length.jsonl"
    monkeypatch.setenv("OSWORLD_MODEL_IO_LOG", str(log_path))
    message = SimpleNamespace(
        content="partial action",
        tool_calls=[],
        model_extra={
            "prompt_token_ids": [1, 2],
            "generation_token_ids": [3, 4],
            "generation_log_probs": [-0.1, -0.2],
        },
    )
    mock_openai.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="length")]
    )
    call = _build_messages_model_fn(
        base_url="http://policy/v1",
        model_name="policy",
        api_key="test-key",  # pragma: allowlist secret
    )
    messages = [{"role": "user", "content": "inspect"}]

    normalized = call(
        messages,
        {
            "model": "policy",
            "messages": messages,
            "max_tokens": 2048,
            "temperature": 1.0,
            "_nemo_gym_return_message": True,
            "_nemo_gym_require_stop": True,
        },
    )

    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["model_request", "model_response"]
    assert rows[-1]["finish_reason"] == "length"
    assert rows[-1]["normalized_response"]["generation_token_ids"] == [3, 4]
    assert normalized["finish_reason"] == "length"
    assert normalized["prompt_token_ids"] == [1, 2]
    assert normalized["generation_token_ids"] == [3, 4]
    assert normalized["generation_log_probs"] == [-0.1, -0.2]


@patch("openai.DefaultHttpxClient")
@patch("openai.OpenAI")
def test_messages_model_fn_keeps_nonstructured_finish_reason_guard(mock_openai, _mock_http_client) -> None:
    message = SimpleNamespace(content="partial action", tool_calls=[], model_extra={})
    mock_openai.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="length")]
    )
    call = _build_messages_model_fn(
        base_url="http://policy/v1",
        model_name="policy",
        api_key="test-key",  # pragma: allowlist secret
    )
    messages = [{"role": "user", "content": "inspect"}]

    with pytest.raises(ValueError, match="finish_reason='length'"):
        call(
            messages,
            {
                "model": "policy",
                "messages": messages,
                "max_tokens": 2048,
                "temperature": 1.0,
                "_nemo_gym_require_stop": True,
            },
        )


@patch("openai.DefaultHttpxClient")
@patch("openai.OpenAI")
def test_messages_model_fn_forwards_explicit_nemo_rl_rollout_purpose(mock_openai, mock_http_client) -> None:
    message = SimpleNamespace(content="done", tool_calls=[], model_extra={})
    client = mock_openai.return_value
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")]
    )
    call = _build_messages_model_fn(
        base_url="http://policy/v1",
        model_name="policy",
        api_key="test-key",  # pragma: allowlist secret
        rollout_purpose="evaluation",
    )
    messages = [{"role": "user", "content": "inspect"}]

    call(
        messages,
        {
            "model": "policy",
            "messages": messages,
            "max_tokens": 64,
            "temperature": 0.6,
        },
    )

    sent = client.chat.completions.create.call_args.kwargs
    assert json.loads(sent["metadata"]["extra_body"]) == {"nemo_rl_rollout_purpose": "evaluation"}


def test_omni_runtime_model_overrides_stale_global_provenance(monkeypatch, caplog) -> None:
    monkeypatch.setenv("NANO_OMNI_VLLM_MODEL", "nvidia/nemotron-3-nano-omni")
    monkeypatch.delenv("OSWORLD_POLICY_MODEL_NAME", raising=False)

    with caplog.at_level("WARNING"):
        resolved = _resolve_policy_model_name(
            {"policy_model_name": "azure/anthropic/claude-opus-4-7"},
            "nemotron_v3_nano_omni_agent",
        )

    assert resolved == "nvidia/nemotron-3-nano-omni"
    assert "stale global policy_model_name" in caplog.text


def test_non_omni_runner_keeps_configured_policy_model(monkeypatch) -> None:
    monkeypatch.setenv("NANO_OMNI_VLLM_MODEL", "nvidia/nemotron-3-nano-omni")
    monkeypatch.delenv("OSWORLD_POLICY_MODEL_NAME", raising=False)

    assert (
        _resolve_policy_model_name(
            {"policy_model_name": "nvidia/minimaxai/minimax-m3"},
            "m3_agent",
        )
        == "nvidia/minimaxai/minimax-m3"
    )


def test_normalize_chat_message_preserves_reasoning_and_native_tool_calls() -> None:
    message = SimpleNamespace(
        content="Action: Click the target.",
        tool_calls=[
            SimpleNamespace(
                function=SimpleNamespace(
                    name="computer_use",
                    arguments='{"action":"left_click","coordinate":[500,250]}',
                )
            )
        ],
        model_extra={"reasoning_content": "Inspect the screenshot."},
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["reasoning_content"] == "Inspect the screenshot."
    assert "<tool_call>" in normalized["content"]
    assert '"name": "computer_use"' in normalized["content"]
    assert '"coordinate": [500, 250]' in normalized["content"]


def test_normalize_chat_message_preserves_training_metadata_from_model_extra() -> None:
    raw_content = (
        "<think>Inspect the screenshot.</think>## Action:\nClick.\n## Code:\n```python\npyautogui.click(1, 2)\n```"
    )
    message = SimpleNamespace(
        content=raw_content,
        tool_calls=[],
        model_extra={
            "prompt_token_ids": [10, 11],
            "generation_token_ids": [20, 21],
            "generation_log_probs": [-0.1, -0.2],
        },
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["raw_content"] == raw_content
    assert normalized["prompt_token_ids"] == [10, 11]
    assert normalized["generation_token_ids"] == [20, 21]
    assert normalized["generation_log_probs"] == [-0.1, -0.2]


def test_normalize_chat_message_recovers_vllm_wrapped_reasoning() -> None:
    message = SimpleNamespace(
        content="<think>\nInspect the screenshot.\n</think>## Action:\nClick.\n## Code:\n```python\npass\n```",
        tool_calls=[],
        model_extra={},
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["reasoning_content"] == "Inspect the screenshot."
    assert normalized["content"].startswith("## Action:")
    assert "<think>" not in normalized["content"]


def test_normalize_chat_message_extracts_one_text_part() -> None:
    message = SimpleNamespace(
        content=[
            {
                "type": "text",
                "text": "## Action:\nClick.\n## Code:\n```python\npyautogui.click(1, 2)\n```",
            }
        ],
        tool_calls=[],
        model_extra={},
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["content"].startswith("## Action:")
    assert normalized["content"].endswith("pyautogui.click(1, 2)\n```")


def test_normalize_chat_message_selects_first_action_from_multiple_text_parts() -> None:
    message = SimpleNamespace(
        content=[
            {
                "type": "text",
                "text": "Click the first target.\n## Code:\n```python\npyautogui.click(1, 2)\n```",
            },
            {
                "type": "text",
                "text": "Finish.\n## Code:\n```python\ncomputer.terminate(status='success')\n```",
            },
        ],
        tool_calls=[],
        model_extra={},
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["content"].startswith("## Action:\nClick the first target.")
    assert "pyautogui.click(1, 2)" in normalized["content"]
    assert "computer.terminate" not in normalized["content"]


def test_normalize_chat_message_recovers_serialized_text_parts() -> None:
    parts = [
        {
            "type": "text",
            "text": "Click the first target.\n## Code:\n```python\npyautogui.click(1, 2)\n```",
        },
        {
            "type": "text",
            "text": "Finish.\n## Code:\n```python\ncomputer.terminate(status='success')\n```",
        },
    ]
    message = SimpleNamespace(content=repr(parts), tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["content"].startswith("## Action:\nClick the first target.")
    assert "pyautogui.click(1, 2)" in normalized["content"]
    assert "computer.terminate" not in normalized["content"]


def test_normalize_chat_message_recovers_serialized_click_part() -> None:
    parts = [
        {"type": "click", "x": 0.984, "y": 0.129},
        {
            "type": "text",
            "text": "## Action:\nClose the Chrome update notification.\n",
        },
    ]
    message = SimpleNamespace(content=repr(parts), tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["content"] == (
        "## Action:\nClose the Chrome update notification.\n## Code:\n```python\npyautogui.click(0.984, 0.129)\n```"
    )
    assert "normalization_error" not in normalized


def test_normalize_chat_message_recovers_action_click_after_think_wrapper() -> None:
    parts = [
        {
            "type": "action",
            "action": "click",
            "target": "close_tab",
            "input": {"x": 0.17, "y": 0.042},
        }
    ]
    raw_content = "<think>Close the unexpected tab.</think>\n" + repr(parts)
    message = SimpleNamespace(
        content=raw_content,
        tool_calls=[],
        model_extra={
            "prompt_token_ids": [10, 11],
            "generation_token_ids": [20, 21],
            "generation_log_probs": [-0.1, -0.2],
        },
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["reasoning_content"] == "Close the unexpected tab."
    assert normalized["content"] == (
        "## Action:\nExecute the generated click action.\n## Code:\n```python\npyautogui.click(0.17, 0.042)\n```"
    )
    assert normalized["raw_content"] == raw_content
    assert normalized["generation_token_ids"] == [20, 21]
    assert "normalization_error" not in normalized


def test_structured_normalization_failure_preserves_exact_generation_evidence() -> None:
    raw_content = [{"type": "unsupported-native-action", "value": 7}]
    message = SimpleNamespace(
        content=raw_content,
        tool_calls=[],
        model_extra={
            "prompt_token_ids": [10, 11],
            "generation_token_ids": [20, 21],
            "generation_log_probs": [-0.1, -0.2],
            "routed_experts": "route-evidence",
        },
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["content"] == repr(raw_content)
    assert normalized["raw_content"] == raw_content
    assert normalized["normalization_error"]["type"] == "ValueError"
    assert normalized["prompt_token_ids"] == [10, 11]
    assert normalized["generation_token_ids"] == [20, 21]
    assert normalized["generation_log_probs"] == [-0.1, -0.2]
    assert normalized["routed_experts"] == "route-evidence"


def test_post_think_normalization_failure_preserves_exact_generation_evidence() -> None:
    parts = [{"type": "unsupported-native-action", "value": 7}]
    raw_content = "<think>Inspect the screenshot.</think>\n" + repr(parts)
    message = SimpleNamespace(
        content=raw_content,
        tool_calls=[],
        model_extra={
            "prompt_token_ids": [10, 11],
            "generation_token_ids": [20, 21],
            "generation_log_probs": [-0.1, -0.2],
            "routed_experts": "route-evidence",
        },
    )

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["reasoning_content"] == "Inspect the screenshot."
    assert normalized["content"] == repr(parts)
    assert normalized["raw_content"] == raw_content
    assert normalized["normalization_error"]["type"] == "ValueError"
    assert normalized["prompt_token_ids"] == [10, 11]
    assert normalized["generation_token_ids"] == [20, 21]
    assert normalized["generation_log_probs"] == [-0.1, -0.2]
    assert normalized["routed_experts"] == "route-evidence"


def test_normalize_chat_message_recovers_nested_serialized_text_parts() -> None:
    inner_parts = [
        {
            "type": "text",
            "text": "Click the first target.\n## Code:\n```python\npyautogui.click(1, 2)\n```",
        },
        {
            "type": "text",
            "text": "Finish.\n## Code:\n```python\ncomputer.terminate(status='success')\n```",
        },
    ]
    outer_parts = [{"type": "text", "text": repr(inner_parts)}]
    message = SimpleNamespace(content=outer_parts, tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["content"].startswith("## Action:\nClick the first target.")
    assert "pyautogui.click(1, 2)" in normalized["content"]
    assert "computer.terminate" not in normalized["content"]


def test_normalize_chat_message_recovers_serialized_parts_after_think_wrapper() -> None:
    parts = [
        {
            "type": "text",
            "text": "Click the first target.\n## Code:\n```python\npyautogui.click(1, 2)\n```",
        },
        {
            "type": "text",
            "text": "Finish.\n## Code:\n```python\ncomputer.terminate(status='success')\n```",
        },
    ]
    content = "<think>\nInspect the screenshot.\n</think>" + repr(parts)
    message = SimpleNamespace(content=content, tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["reasoning_content"] == "Inspect the screenshot."
    assert normalized["content"].startswith("## Action:\nClick the first target.")
    assert "pyautogui.click(1, 2)" in normalized["content"]
    assert "computer.terminate" not in normalized["content"]


def test_normalize_chat_message_recovers_malformed_serialized_parts() -> None:
    malformed = (
        "[{'type': 'text', 'text': 'Click user's target.\\n## Code:\\n"
        "```python\\npyautogui.click(1, 2)\\n```'},"
        " {'type': 'text', 'text': 'Finish.\\n## Code:\\n"
        '```python\\ncomputer.terminate(status=\\"success\\")\\n```\'}]'
    )
    content = "<think>\nInspect the screenshot.\n</think>" + malformed
    message = SimpleNamespace(content=content, tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert normalized["reasoning_content"] == "Inspect the screenshot."
    assert normalized["content"].startswith("## Action:\nExecute the first generated action.")
    assert "pyautogui.click(1, 2)" in normalized["content"]
    assert "computer.terminate" not in normalized["content"]


def test_normalize_chat_message_recovers_double_escaped_apostrophe() -> None:
    malformed = (
        "[{'type': 'text', 'text': 'GIMP\\\\'s theme is light.\\n## Action:\\n"
        "Finish.\\n## Code:\\n```code\\n"
        'computer.terminate(status=\\"success\\")\\n```\\n\'}]'
    )
    message = SimpleNamespace(content=malformed, tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert not normalized["content"].startswith("[")
    assert normalized["content"].startswith("## Action:\nExecute the first generated action.")
    assert "computer.terminate" in normalized["content"]


def test_normalize_chat_message_recovers_truncated_serialized_parts() -> None:
    malformed = (
        "[{'type': 'text', 'text': 'GIMP\\\\'s theme is light.\\n## Action:\\n"
        "Finish.\\n## Code:\\n```code\\n"
        'computer.terminate(status=\\"success\\")\\n```\\n\'}'
    )
    message = SimpleNamespace(content=malformed, tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert not normalized["content"].startswith("[")
    assert normalized["content"].startswith("## Action:\nExecute the first generated action.")
    assert "computer.terminate" in normalized["content"]


def test_normalize_chat_message_recovers_action_after_serialized_prefix() -> None:
    malformed = (
        "[{'type': 'text', 'text': \"The task is complete.\"}]\n"
        "## Action:\nMark the task as successfully completed.\n"
        "## Code:\n```code\ncomputer.terminate(status='success')\n```"
    )
    message = SimpleNamespace(content=malformed, tool_calls=[], model_extra={})

    normalized = _normalize_chat_message(message, structured=True)

    assert not normalized["content"].startswith("[")
    assert normalized["content"].startswith("## Action:\nExecute the first generated action.")
    assert "computer.terminate" in normalized["content"]


def make_config(**overrides: Any) -> OSWorldAgentConfig:
    base: Dict[str, Any] = dict(
        name="osworld_agent",
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        concurrency=1,
        provider_name="docker",
        headless=True,
        screen_width=1280,
        screen_height=800,
        require_a11y_tree=False,
        client_password="password",  # pragma: allowlist secret
        max_steps=3,
        max_trajectory_length=3,
        sleep_after_execution=0.0,
        cache_dir="cache",
        max_tokens=512,
        temperature=1.0,
        top_p=0.9,
    )
    base.update(overrides)
    return OSWorldAgentConfig(**base)


def test_sandbox_provider_overrides_merge_only_selected_provider() -> None:
    provider = {
        "opensandbox": {
            "connection": {"domain": "sandbox.internal"},
            "create": {"timeout_s": 1500, "retries": 10},
        }
    }
    overrides = {
        "opensandbox": {"create": {"timeout_s": 180, "retries": 1}},
        "docker": {"create": {"start_timeout_s": 60}},
    }

    resolved = _apply_sandbox_provider_overrides(provider, overrides)

    assert resolved == {
        "opensandbox": {
            "connection": {"domain": "sandbox.internal"},
            "create": {"timeout_s": 180, "retries": 1},
        }
    }
    assert provider["opensandbox"]["create"] == {"timeout_s": 1500, "retries": 10}


def make_run_request(
    osworld_task: Optional[Dict[str, Any]] = None,
    *,
    extra_metadata: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    rollout_purpose: Optional[Literal["training", "evaluation"]] = None,
) -> OSWorldRunRequest:
    metadata: Dict[str, Any] = {"task_id": "test-task-001", "domain": "chrome"}
    if osworld_task is not None:
        metadata["osworld_task"] = osworld_task
    if extra_metadata:
        metadata.update(extra_metadata)
    return OSWorldRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[],
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
        ),
        verifier_metadata=metadata,
        rollout_purpose=rollout_purpose,
    )


def test_resolve_run_rollout_purpose_accepts_metadata_carrier() -> None:
    request = make_run_request(rollout_purpose=None)
    request.responses_create_params.metadata = {"nemo_rl_rollout_purpose": "evaluation"}

    assert _resolve_run_rollout_purpose(request) == "evaluation"


def test_resolve_run_rollout_purpose_rejects_carrier_conflict() -> None:
    request = make_run_request(rollout_purpose="training")
    request.responses_create_params.metadata = {"nemo_rl_rollout_purpose": "evaluation"}

    with pytest.raises(ValueError, match="carriers disagree"):
        _resolve_run_rollout_purpose(request)


def test_gym_and_delegate_resolve_the_same_policy_overlay() -> None:
    from responses_api_agents.osworld_agent.harness_mcp import DEFAULT_AGENT_CONFIG, load_agent_config

    base = Path(__file__).resolve().parents[1] / "configs" / "osworld_agent.yaml"
    merged = OmegaConf.merge(OmegaConf.load(base), OmegaConf.load(DEFAULT_AGENT_CONFIG))
    settings = merged.osworld_simple_agent.responses_api_agents.osworld_agent
    gym = OSWorldAgentConfig(name="osworld_simple_agent", host="127.0.0.1", port=8080, **settings)
    policy = load_agent_config()
    for purpose in (None, "training", "evaluation"):
        resolved = _resolve_configured_agent_contract(gym, purpose)
        assert resolved == policy.resolve(purpose, screen_size=(gym.screen_width, gym.screen_height))
    assert (gym.max_tokens, gym.temperature, gym.top_p) == (policy.max_tokens, policy.temperature, policy.top_p)
    assert gym.sleep_after_execution == policy.sleep_after_execution


def test_strict_agent_contract_rejects_train_eval_history_drift() -> None:
    config = make_config(
        runner_name="nemotron_v3_nano_omni_agent",
        history_policy_by_rollout_purpose={
            "training": {
                "name": "hysteresis",
                "params": {"low_water": 3, "high_water": 10},
            },
            "evaluation": {"name": "fixed", "params": {"keep_images": 3}},
        },
    )

    with pytest.raises(ValueError, match="contracts differ"):
        OSWorldAgent(config=config, server_client=MagicMock(spec=ServerClient))


def test_declared_agent_contract_selects_and_identifies_each_purpose() -> None:
    config = make_config(
        runner_name="nemotron_v3_nano_omni_agent",
        model_protocol_id="nano-omni-v3-osworld-v1",
        agent_contract_parity_mode="declared",
        history_policy_by_rollout_purpose={
            "training": {
                "name": "hysteresis",
                "params": {"low_water": 3, "high_water": 10},
            },
            "evaluation": {"name": "fixed", "params": {"keep_images": 3}},
        },
    )

    OSWorldAgent(config=config, server_client=MagicMock(spec=ServerClient))
    training = _resolve_configured_agent_contract(config, "training")
    evaluation = _resolve_configured_agent_contract(config, "evaluation")

    assert training.contract_id != evaluation.contract_id
    assert training.contract["history_policy"]["name"] == "hysteresis"
    assert evaluation.contract["history_policy"]["name"] == "fixed"
    assert training.contract["model_protocol"] == evaluation.contract["model_protocol"]


def test_build_response_always_emits_semantic_trajectory() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    response = _build_response(request, DEFAULT_RUN_RESULT, "test-policy", 1.0, 0.9)

    contract = response.response.trajectory_contract
    assert contract is not None
    assert contract["schema_version"] == 2
    assert contract["mode"] == "osworld_semantic_trajectory"
    assert contract["identity_source"] == "derived"
    assert contract["capabilities"]["semantic_trajectory"] is True
    assert contract["capabilities"]["exact_model_call_evidence"] is False
    assert contract["runtime_admission"] == {
        "eligible": True,
        "reason": "valid_evaluated_outcome",
        "policy_id": RUNTIME_ADMISSION_POLICY_ID,
    }
    assert contract["exact_trace_admission"] == {
        "decision_owner": "training_consumer",
        "evidence_complete": False,
        "caller_identity_available": False,
        "incomplete_reasons": [
            "caller_owned_rollout_identity_unavailable",
            "model_call_evidence_unavailable",
        ],
    }
    assert response.runtime_eligible is True
    assert response.mask_sample is False
    assert response.response.context_compaction_contract is None
    assert len(response.response.trajectory_transitions or []) == 2


@pytest.mark.parametrize(("score", "reward"), [(0.0, 0.0), (1.0, 1.0)])
def test_build_response_preserves_evaluated_horizon_without_runtime_mask(score: float, reward: float) -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    result = {
        **DEFAULT_RUN_RESULT,
        "score": score,
        "reward": reward,
        "finished": False,
        "horizon_reached": True,
        "termination_reason": "max_steps",
    }

    response = _build_response(request, result, "test-policy", 1.0, 0.9)

    assert response.reward == reward
    assert response.horizon_reached is True
    assert response.evaluation_completed is True
    assert response.runtime_eligible is True
    assert response.mask_sample is False
    assert response.verifier_metadata["osworld_termination_reason"] == "max_steps"
    assert response.verifier_metadata["osworld_horizon_reached"] is True


@pytest.mark.parametrize("episode_end", EPISODE_END_KINDS)
def test_build_response_exposes_episode_end_as_one_hot_scalars(episode_end: str) -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    result = {**DEFAULT_RUN_RESULT, "episode_end": episode_end}

    response = _build_response(request, result, "test-policy", 1.0, 0.9)
    dumped = response.model_dump()

    assert response.verifier_metadata["osworld_episode_end"] == episode_end
    assert {key: value for key, value in dumped.items() if key.startswith("episode_end_")} == {
        f"episode_end_{kind}": float(kind == episode_end) for kind in EPISODE_END_KINDS
    }


def test_build_response_without_episode_end_adds_no_scalars() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)

    response = _build_response(request, dict(DEFAULT_RUN_RESULT), "test-policy", 1.0, 0.9)

    assert "osworld_episode_end" not in response.verifier_metadata
    assert not any(key.startswith("episode_end_") for key in response.model_dump())


def test_build_response_rejects_inconsistent_legacy_runtime_mask() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    result = {**DEFAULT_RUN_RESULT, "mask_sample": True}

    with pytest.raises(ValueError, match="mask_sample must equal not runtime_eligible"):
        _build_response(request, result, "test-policy", 1.0, 0.9)


def test_build_response_rejects_runtime_eligible_before_evaluation() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    result = {**DEFAULT_RUN_RESULT, "evaluation_completed": False}

    with pytest.raises(ValueError, match="before evaluation completes"):
        _build_response(request, result, "test-policy", 1.0, 0.9)


def test_build_response_accepts_legacy_mask_only_child_result() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    legacy_result = {
        key: value
        for key, value in DEFAULT_RUN_RESULT.items()
        if key
        not in {
            "horizon_reached",
            "evaluation_completed",
            "runtime_eligible",
            "runtime_admission_reason",
            "runtime_admission_policy_id",
        }
    }

    response = _build_response(request, legacy_result, "test-policy", 1.0, 0.9)

    assert response.runtime_eligible is True
    assert response.evaluation_completed is True
    assert response.mask_sample is False
    assert response.runtime_admission_reason == "legacy_runtime_valid"
    assert response.runtime_admission_policy_id == LEGACY_RUNTIME_ADMISSION_POLICY_ID


def test_build_response_rejects_child_result_without_any_runtime_admission_field() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    malformed_result = {
        key: value
        for key, value in DEFAULT_RUN_RESULT.items()
        if key
        not in {
            "horizon_reached",
            "evaluation_completed",
            "runtime_eligible",
            "runtime_admission_reason",
            "runtime_admission_policy_id",
            "mask_sample",
        }
    }

    with pytest.raises(ValueError, match="must include mask_sample"):
        _build_response(request, malformed_result, "test-policy", 1.0, 0.9)


def test_build_exact_trace_response_preserves_noncontiguous_turns() -> None:
    request = OSWorldRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        verifier_metadata={"task_id": "task-001", "domain": "chrome"},
        context_compaction_contract_version=2,
        context_compaction_rollout_id="rollout-test-001",
        context_compaction_group_id="group-test-001",
        context_compaction_task_id="task-001",
        context_compaction_rollout_index=0,
        context_compaction_attempt_index=0,
    )
    result = {
        **DEFAULT_RUN_RESULT,
        "agent_contract": {
            "schema_version": 1,
            "agent_contract_id": "osworld-agent-contract-fixed-three",
            "model_protocol": {
                "protocol_id": "nano-omni-v3-osworld-v1",
                "wire_contract_id": "wire-contract-test",
            },
            "history_policy": {
                "name": "fixed",
                "params": {"keep_images": 3},
                "history_policy_id": "history-policy-fixed-three",
            },
            "agent_options": {"thinking": True},
            "rollout_purpose": "training",
            "parity_mode": "strict",
        },
        "steps": [
            {
                "step": 0,
                "actions": ["pyautogui.click(10, 20)"],
                "reward": 0.0,
                "done": False,
                "info": {
                    "agent": {
                        "model_calls": [
                            {
                                "parse_attempt": 1,
                                "prompt_messages": [
                                    {"role": "system", "content": "system"},
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "image_url",
                                                "image_url": {"url": "data:image/png;base64,Zmlyc3Q="},
                                            }
                                        ],
                                    },
                                ],
                                "response": {
                                    "raw_content": "first action",
                                    "prompt_token_ids": [10, 11],
                                    "generation_token_ids": [20, 21],
                                    "generation_log_probs": [-0.1, -0.2],
                                },
                                "accepted": True,
                                "parse_error": None,
                                "parsed_actions": ["pyautogui.click(10, 20)"],
                            }
                        ]
                    }
                },
            },
            {
                "step": 1,
                "actions": ["DONE"],
                "reward": 1.0,
                "done": True,
                "info": {
                    "agent": {
                        "model_calls": [
                            {
                                "parse_attempt": 1,
                                "prompt_messages": [
                                    {"role": "system", "content": "rewritten system"},
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "image_url",
                                                "image_url": {"url": "data:image/png;base64,c2Vjb25k"},
                                            }
                                        ],
                                    },
                                ],
                                "response": {
                                    "raw_content": "finish",
                                    # Deliberately not prefixed by turn 1's prompt + completion.
                                    "prompt_token_ids": [99, 100],
                                    "generation_token_ids": [101],
                                    "generation_log_probs": [-0.3],
                                },
                                "accepted": True,
                                "parse_error": None,
                                "parsed_actions": ["DONE"],
                            }
                        ]
                    }
                },
            },
        ],
    }

    response = _build_response(
        request,
        result,
        "test-policy",
        1.0,
        0.9,
        max_trajectory_length=3,
        max_output_tokens=512,
    )

    trace_response = response.response
    output = [item.model_dump(exclude_none=True) for item in trace_response.output]
    assert [item["role"] for item in output] == ["assistant", "assistant"]
    assert output[0]["generation_token_ids"] == [20, 21]
    assert output[1]["prompt_token_ids"] == [99, 100]
    contract = trace_response.context_compaction_contract
    assert contract is not None
    assert contract["schema_version"] == 2
    assert contract["mode"] == "exact_trace_authority"
    assert contract["rollout_id"] == "rollout-test-001"
    assert contract["group_id"] == "group-test-001"
    assert contract["task_id"] == "task-001"
    assert contract["rollout_index"] == 0
    assert contract["attempt_index"] == 0
    assert contract["identity_source"] == "caller"
    assert trace_response.agent_contract == result["agent_contract"]
    assert response.verifier_metadata["osworld_agent_contract_id"] == ("osworld-agent-contract-fixed-three")
    assert contract["generation_contract"]["compaction_policy_id"] == stable_id(
        "compaction-policy",
        {
            "adapter": "osworld_agent",
            "agent_contract_id": "osworld-agent-contract-fixed-three",
            "model_protocol": result["agent_contract"]["model_protocol"],
            "history_policy": result["agent_contract"]["history_policy"],
            "agent_options": result["agent_contract"]["agent_options"],
        },
    )
    evidence = trace_response.completion_evidence
    assert evidence is not None
    assert [item["segment_index"] for item in evidence] == [0, 1]
    assert [item["expected_append_compatible"] for item in evidence] == [False, False]
    assert evidence[1]["compaction_event_id"] is not None
    assert len(trace_response.boundary_events or []) == 1
    assert len(trace_response.media_assets or {}) == 2
    model_calls = trace_response.trajectory_model_calls or []
    assert len(model_calls) == 2
    assert model_calls[0]["state"]["prompt_messages"][1]["content"][0] == {
        "type": "input_image",
        "media_id": model_calls[0]["state"]["media_ids"][0],
        "detail": "high",
    }
    assert model_calls[0]["action"] == {
        "raw_completion": "first action",
        "parsed_actions": ["pyautogui.click(10, 20)"],
    }
    assert model_calls[0]["generation_evidence"]["generation_log_probs"] == [
        -0.1,
        -0.2,
    ]
    first_media_id = model_calls[0]["state"]["media_ids"][0]
    assert (trace_response.media_assets or {})[first_media_id]["source_part"][
        "image_url"
    ] == "data:image/png;base64,Zmlyc3Q="
    assert response.verifier_metadata["osworld_steps"][0]["info"]["agent"] == {"model_call_count": 1}
    assert [item["action"]["parsed_actions"] for item in trace_response.trajectory_transitions or []] == [
        ["pyautogui.click(10, 20)"],
        ["DONE"],
    ]

    transport_response = _build_response(
        request,
        result,
        "test-policy",
        1.0,
        0.9,
        max_trajectory_length=3,
        max_output_tokens=512,
        exact_trace_transport_version=3,
    )
    transport = transport_response.response
    assert transport.context_compaction_contract is not None
    assert transport.context_compaction_contract["schema_version"] == 3
    assert transport.completion_evidence is None
    assert transport.trajectory_model_calls is None
    metadata = transport.model_call_metadata or []
    assert len(metadata) == 2
    assert "prompt_token_ids" not in metadata[0]
    assert "sampled_token_ids" not in metadata[0]
    assert "sampled_logprobs" not in metadata[0]
    assert metadata[0]["generation_evidence_digest"] == canonical_digest(
        {
            "prompt_token_ids": [10, 11],
            "sampled_token_ids": [20, 21],
            "sampled_logprobs": [-0.1, -0.2],
        }
    )
    assert len(transport_response.model_dump_json()) < len(response.model_dump_json())


def test_build_exact_trace_response_derives_identity_for_benchmarking() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    result = {
        **DEFAULT_RUN_RESULT,
        "steps": [
            {
                "step": 0,
                "model_text": "action",
                "actions": ["DONE"],
                "reward": 1.0,
                "done": True,
                "info": {
                    "agent": {
                        "model_calls": [
                            {
                                "parse_attempt": 1,
                                "prompt_messages": [{"role": "user", "content": "inspect"}],
                                "response": {
                                    "raw_content": "action",
                                    "prompt_token_ids": [1],
                                    "generation_token_ids": [2],
                                    "generation_log_probs": [-0.1],
                                },
                                "accepted": True,
                                "parse_error": None,
                                "parsed_actions": ["DONE"],
                            }
                        ]
                    }
                },
            }
        ],
    }

    response = _build_response(request, result, "test-policy", 1.0, 0.9)

    trajectory_contract = response.response.trajectory_contract
    exact_contract = response.response.context_compaction_contract
    assert trajectory_contract is not None
    assert exact_contract is not None
    assert trajectory_contract["identity_source"] == "derived"
    assert trajectory_contract["training_eligibility"]["status"] == "ineligible"
    assert exact_contract["identity_source"] == "derived"
    assert exact_contract["rollout_id"] == trajectory_contract["rollout_id"]


def test_runtime_and_exact_trace_admission_are_independent() -> None:
    request = OSWorldRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        verifier_metadata={"task_id": "task-001"},
        trajectory_identity={
            "schema_version": 1,
            "rollout_id": "rollout-runtime-failure-001",
            "group_id": "group-runtime-failure-001",
            "task_id": "task-001",
            "rollout_index": 0,
            "attempt_index": 0,
        },
    )
    result = {
        **DEFAULT_RUN_RESULT,
        "reward": 0.0,
        "score": 0.0,
        "evaluation_completed": False,
        "runtime_eligible": False,
        "runtime_admission_reason": "evaluator_error",
        "mask_sample": True,
        "termination_reason": "evaluator_error",
        "steps": [
            {
                "step": 0,
                "model_text": "sampled action",
                "actions": ["pyautogui.click(1, 2)"],
                "reward": 0.0,
                "done": False,
                "info": {
                    "agent": {
                        "model_calls": [
                            {
                                "parse_attempt": 1,
                                "prompt_messages": [{"role": "user", "content": "inspect"}],
                                "response": {
                                    "raw_content": "sampled action",
                                    "prompt_token_ids": [1],
                                    "generation_token_ids": [2],
                                    "generation_log_probs": [-0.1],
                                },
                                "accepted": True,
                                "parse_error": None,
                                "parsed_actions": ["pyautogui.click(1, 2)"],
                            }
                        ]
                    }
                },
            }
        ],
    }

    response = _build_response(request, result, "test-policy", 1.0, 0.9)

    contract = response.response.trajectory_contract
    assert contract is not None
    assert contract["runtime_admission"] == {
        "eligible": False,
        "reason": "evaluator_error",
        "policy_id": RUNTIME_ADMISSION_POLICY_ID,
    }
    assert contract["exact_trace_admission"] == {
        "decision_owner": "training_consumer",
        "evidence_complete": True,
        "caller_identity_available": True,
        "incomplete_reasons": [],
    }
    assert contract["training_eligibility"] == {
        "status": "ineligible",
        "incomplete_reasons": ["rollout_sample_masked"],
    }
    assert response.runtime_eligible is False
    assert response.mask_sample is True


def test_build_response_accepts_generic_caller_trajectory_identity() -> None:
    request = OSWorldRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        verifier_metadata={"task_id": "task-001", "domain": "chrome"},
        trajectory_identity={
            "schema_version": 1,
            "rollout_id": "rollout-generic-001",
            "group_id": "group-generic-001",
            "task_id": "task-001",
            "rollout_index": 2,
            "attempt_index": 0,
        },
    )

    response = _build_response(request, DEFAULT_RUN_RESULT, "test-policy", 1.0, 0.9)

    contract = response.response.trajectory_contract
    assert contract is not None
    assert contract["identity_source"] == "caller"
    assert contract["rollout_id"] == "rollout-generic-001"
    assert contract["rollout_index"] == 2


def test_capture_rollout_id_is_excluded_from_semantic_digest() -> None:
    def build(capture_rollout_id: str):
        request = OSWorldRunRequest.model_validate(
            {
                "responses_create_params": {"input": []},
                "verifier_metadata": {
                    "task_id": "task-001",
                    "domain": "chrome",
                },
                "trajectory_identity": {
                    "schema_version": 1,
                    "sampling_event_id": "sampling-training-001",
                    "source_group_id": "dataset-group-001",
                    "rollout_id": "rollout-generic-001",
                    "group_id": "group-event-001",
                    "task_id": "task-001",
                    "rollout_index": 2,
                    "attempt_index": 0,
                },
                "_ng_rollout_id": capture_rollout_id,
            }
        )
        assert request.capture_rollout_id == capture_rollout_id
        assert "_ng_rollout_id" not in request.model_dump()
        result = {
            **DEFAULT_RUN_RESULT,
            "steps": [
                {
                    "step": 0,
                    "model_text": "```DONE```",
                    "actions": ["DONE"],
                    "reward": 1.0,
                    "done": True,
                    "info": {
                        "agent": {
                            "model_calls": [
                                {
                                    "parse_attempt": 1,
                                    "prompt_messages": [{"role": "user", "content": "inspect"}],
                                    "response": {
                                        "raw_content": "```DONE```",
                                        "prompt_token_ids": [1],
                                        "generation_token_ids": [2],
                                        "generation_log_probs": [-0.1],
                                    },
                                    "accepted": True,
                                    "parse_error": None,
                                    "parsed_actions": ["DONE"],
                                }
                            ]
                        }
                    },
                }
            ],
        }
        return _build_response(
            request,
            result,
            "test-policy",
            1.0,
            0.9,
        )

    first = build("capture-first")
    second = build("capture-second")

    first_contract = first.response.trajectory_contract
    second_contract = second.response.trajectory_contract
    assert first_contract is not None
    assert second_contract is not None
    assert first_contract["sampling_event_id"] == "sampling-training-001"
    assert first_contract["source_group_id"] == "dataset-group-001"
    assert first_contract["trajectory_contract_id"] == second_contract["trajectory_contract_id"]
    first_exact = first.response.context_compaction_contract
    second_exact = second.response.context_compaction_contract
    assert first_exact is not None
    assert first_exact == second_exact
    assert "capture-first" not in json.dumps(first_exact, sort_keys=True)


def test_build_response_rejects_partial_caller_identity() -> None:
    request = OSWorldRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        verifier_metadata={"task_id": "task-001"},
        context_compaction_contract_version=2,
    )

    with pytest.raises(ValueError, match="identity is incomplete"):
        _build_response(request, DEFAULT_RUN_RESULT, "test-policy", 1.0, 0.9)


def test_empty_response_reports_runtime_admission() -> None:
    request = OSWorldRunRequest.model_validate(
        {
            "responses_create_params": {"input": []},
            "verifier_metadata": {"task_id": "task-001"},
            "trajectory_identity": {
                "schema_version": 1,
                "sampling_event_id": "sampling-evaluation-001",
                "source_group_id": "dataset-group-001",
                "rollout_id": "rollout-evaluation-001",
                "group_id": "group-evaluation-001",
                "task_id": "task-001",
                "rollout_index": 0,
                "attempt_index": 0,
            },
        }
    )

    response = _empty_response(request, error="fixture unavailable")

    assert response.evaluation_completed is False
    assert response.runtime_eligible is False
    assert response.mask_sample is True
    assert response.runtime_admission_reason == "rollout_error"
    assert response.runtime_admission_policy_id == RUNTIME_ADMISSION_POLICY_ID
    assert response.verifier_metadata["osworld_termination_reason"] == "rollout_error"


@pytest.mark.parametrize("served_call_output", [False, True])
def test_exact_trace_keeps_parser_retries_as_distinct_model_calls(served_call_output: bool) -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    calls = []
    for attempt, token_id, accepted in ((1, 20, False), (2, 21, True)):
        calls.append(
            {
                "parse_attempt": attempt,
                "prompt_messages": [{"role": "user", "content": f"attempt {attempt}"}],
                "response": {
                    "raw_content": f"sample {attempt}",
                    "prompt_token_ids": [10, attempt],
                    "generation_token_ids": [token_id],
                    "generation_log_probs": [-0.1 * attempt],
                },
                "accepted": accepted,
                "parse_error": None if accepted else "invalid Python",
                "parsed_actions": ["DONE"] if accepted else [],
            }
        )
    result = {
        **DEFAULT_RUN_RESULT,
        "steps": [
            {
                "step": 0,
                "model_text": "sample 2",
                "actions": ["DONE"],
                "reward": 1.0,
                "done": True,
                "info": {"agent": {"model_calls": calls}},
            }
        ],
    }

    response = _build_response(request, result, "test-policy", 1.0, 0.9, served_call_output=served_call_output)

    assert len(response.response.output) == 2
    assert [item["accepted"] for item in response.response.completion_evidence or []] == [
        False,
        True,
    ]
    [transition] = response.response.trajectory_transitions or []
    assert len(transition["state"]["model_call_ids"]) == 2
    assert transition["action"]["accepted_model_call_id"] == transition["state"]["model_call_ids"][1]


def setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict, extra_global_config=None):
    mock_server_client.global_config_dict = {
        "policy_model_name": "test-policy",
        "policy_api_key": "test-key",  # pragma: allowlist secret
        **(extra_global_config or {}),
    }
    mock_get_first_server_config_dict.return_value = {"host": "127.0.0.1", "port": 8000}


def make_server_client(mock_get_first_server_config_dict, **extra_global_config) -> MagicMock:
    """A ServerClient stand-in wired the way the agent actually reads it.

    The agent takes global config off its own client, so a bare
    ``MagicMock(spec=ServerClient)`` is not enough: the attribute has to be set.
    """
    server_client = MagicMock(spec=ServerClient)
    setup_server_client_mocks(
        server_client,
        mock_get_first_server_config_dict,
        extra_global_config=extra_global_config or None,
    )
    return server_client


class TestApp:
    def test_sanity(self) -> None:
        OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))

    @pytest.mark.parametrize("resources", [{"": 1.0}, {"nrl_gym_node": 0.0}, {"nrl_gym_node": float("inf")}])
    def test_ray_task_resources_reject_invalid_requirements(self, resources) -> None:
        with pytest.raises(ValueError, match="ray_task_resources"):
            make_config(ray_task_resources=resources)

    def test_removed_training_switches_fail_loudly(self) -> None:
        with pytest.raises(ValueError, match="trajectory evidence is now automatic"):
            OSWorldAgent(
                config=make_config(training_mode=True),
                server_client=MagicMock(spec=ServerClient),
            )

    @patch("responses_api_agents.osworld_agent.app.load_attr")
    def test_startup_validates_runner_in_agent_runtime(self, mock_load_attr) -> None:
        agent = OSWorldAgent(
            config=make_config(
                runner_name="m3_agent",
                agent_class_path="custom_runtime.M3Agent",
            ),
            server_client=MagicMock(spec=ServerClient),
        )

        assert agent.sem is not None
        mock_load_attr.assert_called_once_with("custom_runtime.M3Agent")

    @patch("responses_api_agents.osworld_agent.app.load_attr")
    def test_pointer_startup_disables_unconfigured_parallel_tools(self, mock_load_attr, monkeypatch) -> None:
        monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        def load_pointer(_path: str) -> None:
            assert os.environ["ANTHROPIC_API_KEY"] == "__nemo_gym_anthropic_key_deferred__"  # pragma: allowlist secret

        mock_load_attr.side_effect = load_pointer

        class_path = _validate_runner_runtime(make_config(runner_name="pointer_agent"))

        assert class_path == "mm_agents.pointer.PointerAgent"
        assert os.environ["PARALLEL_API_KEY"] == "__nemo_gym_parallel_tools_disabled__"  # pragma: allowlist secret
        assert "ANTHROPIC_API_KEY" not in os.environ
        mock_load_attr.assert_called_once_with(class_path)

    def test_metrics_report_binary_and_raw_osworld_scores(self) -> None:
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))
        tasks = [
            [
                {"reward": 1.0, "verifier_metadata": {"osworld_score": 1.0}},
                {"reward": 0.0, "verifier_metadata": {"osworld_score": 0.5}},
            ],
            [
                {
                    "reward": 0.0,
                    "mask_sample": False,
                    "verifier_metadata": {"osworld_score": 0.25},
                }
            ],
        ]

        metrics = agent.compute_metrics(tasks)

        assert metrics["osworld/scored_rollout_count"] == 3
        assert "osworld/masked_rollout_count" not in metrics
        assert metrics["osworld/binary_success_count"] == 1
        assert metrics["osworld/binary_success_rate"] == pytest.approx(100.0 / 3.0)
        assert metrics["osworld/raw_reward_sum"] == pytest.approx(1.75)
        assert metrics["osworld/raw_reward_rate"] == pytest.approx(175.0 / 3.0)

        key_metrics = agent.get_key_metrics({"mean/reward": 1.0, **metrics})
        assert key_metrics == {
            "mean/reward": 1.0,
            "osworld/binary_success_rate": pytest.approx(100.0 / 3.0),
            "osworld/raw_reward_rate": pytest.approx(175.0 / 3.0),
        }

    async def test_aggregate_metrics_uses_shared_masking_and_coverage(self) -> None:
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))
        rows = [
            {
                TASK_INDEX_KEY_NAME: index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": reward,
                "mask_sample": masked,
                "verifier_metadata": {"osworld_score": reward},
            }
            for index, (reward, masked) in enumerate([(1.0, False), (0.0, False), (1.0, True)])
        ]
        body = AggregateMetricsRequest(verify_responses=rows)

        result = await agent.aggregate_metrics(body)

        assert result.agent_metrics["osworld/scored_rollout_count"] == 2
        assert result.agent_metrics["osworld/binary_success_count"] == 1
        assert result.agent_metrics["osworld/binary_success_rate"] == 50.0
        assert result.agent_metrics["osworld/raw_reward_rate"] == 50.0
        assert result.agent_metrics["coverage/measured_rollouts"] == 2
        assert result.agent_metrics["coverage/masked_rollouts"] == 1
        assert result.agent_metrics["coverage/fully_masked_tasks"] == 1
        assert "osworld/masked_rollout_count" not in result.agent_metrics
        assert len(body.verify_responses) == 3
        assert body.verify_responses[2]["mask_sample"] is True

    async def test_all_masked_aggregate_reports_coverage_without_a_score(self) -> None:
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))
        result = await agent.aggregate_metrics(
            AggregateMetricsRequest(
                verify_responses=[
                    {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0, "mask_sample": True}
                ]
            )
        )

        assert result.key_metrics["coverage/masked_rollouts"] == 1
        assert result.key_metrics["coverage/measured_rollouts"] == 0
        assert "osworld/binary_success_rate" not in result.key_metrics
        assert "mean/reward" not in result.key_metrics

    async def test_responses_not_implemented(self) -> None:
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))
        with pytest.raises(NotImplementedError):
            await agent.responses(NeMoGymResponseCreateParamsNonStreaming(input=[], temperature=1.0, top_p=0.9))

    def test_endpoints_registration(self) -> None:
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))
        app = agent.setup_webserver()
        client = TestClient(app, raise_server_exceptions=False)

        # /v1/responses raises NotImplementedError -> 500 (not 404).
        resp = client.post("/v1/responses", json={"input": [], "temperature": 1.0, "top_p": 0.9})
        assert resp.status_code == 500

        # /run is registered (anything other than 404 satisfies registration).
        run_resp = client.post("/run", json={})
        assert run_resp.status_code != 404

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    def test_http_run_recovers_evaluation_rollout_purpose_from_metadata(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
    ) -> None:
        """Exercise the real FastAPI/Pydantic boundary used by NeMo-RL."""
        assert "rollout_purpose" in OSWorldRunRequest.__annotations__
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = {**DEFAULT_RUN_RESULT}

        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(
            server_client,
            mock_get_first_server_config_dict,
            extra_global_config={"observability_enabled": True},
        )
        agent = OSWorldAgent(config=make_config(), server_client=server_client)
        request = make_run_request(
            osworld_task=DEFAULT_OSWORLD_TASK,
            temperature=0.6,
            top_p=0.95,
            max_output_tokens=768,
            rollout_purpose="evaluation",
        )
        payload = {
            **request.model_dump(mode="json"),
            "_ng_rollout_id": "capture-http-test",
            "_ng_task_index": 4,
            "_ng_rollout_index": 0,
            "trajectory_identity": {
                "schema_version": 1,
                "sampling_event_id": "sampling-evaluation-http",
                "source_group_id": "dataset-group-http",
                "rollout_id": "rollout-evaluation-http",
                "group_id": "group-evaluation-http",
                "task_id": "test-task-001",
                "rollout_index": 0,
                "attempt_index": 0,
            },
        }
        # Reproduce a generic /run boundary that keeps the standard
        # responses_create_params model but discards a top-level extension.
        payload.pop("rollout_purpose")
        payload["responses_create_params"]["metadata"] = {"nemo_rl_rollout_purpose": "evaluation"}

        response = TestClient(agent.setup_webserver()).post("/run", json=payload)

        assert response.status_code == 200
        payload = response.json()
        assert payload["rollout_purpose"] == "evaluation"
        assert payload["runtime_eligible"] is True
        assert payload["runtime_admission_policy_id"] == RUNTIME_ADMISSION_POLICY_ID
        assert payload["mask_sample"] is False
        positional_args, _ = mock_remote.options.return_value.remote.call_args
        assert positional_args[1]["rollout_purpose"] == "evaluation"
        assert positional_args[1]["log_context"]["sampling_event_id"] == ("sampling-evaluation-http")
        assert positional_args[1]["log_context"]["rollout_id"] == ("rollout-evaluation-http")

    @patch("benchmarks.osworld.assets.ensure_osworld_assets")
    def test_setup_webserver_idempotently_prefetches_configured_assets(self, mock_ensure) -> None:
        mock_ensure.return_value = SimpleNamespace(
            task_count=5,
            asset_count=7,
            materialized_count=0,
            cache_dir="/cache",
        )
        agent = OSWorldAgent(
            config=make_config(asset_input_jsonl="/data/tasks.jsonl", setup_cache_dir="/cache"),
            server_client=MagicMock(spec=ServerClient),
        )

        agent.setup_webserver()

        mock_ensure.assert_called_once_with(
            "/data/tasks.jsonl",
            "/cache",
            token=os.environ.get("HF_TOKEN"),
            proxy_url=os.environ.get("OSWORLD_ASSET_PROXY_URL"),
        )

    async def test_run_missing_task_returns_empty_response(self) -> None:
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))
        request = make_run_request(osworld_task=None)  # no osworld_task -> short-circuit
        response = await agent.run(request)
        assert isinstance(response, OSWorldVerifyResponse)
        assert response.reward == 0.0
        assert "osworld_error" in response.verifier_metadata
        assert "No 'osworld_task'" in response.verifier_metadata["osworld_error"]

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_successful_execution(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        monkeypatch,
    ) -> None:
        monkeypatch.setenv("RUN_TAG", "run-001")

        # Mock the Ray-remote ``.options(...).remote(...)`` call chain.
        future = MagicMock()
        mock_remote.options.return_value.remote.return_value = future
        mock_to_thread.return_value = DEFAULT_RUN_RESULT

        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(
            server_client,
            mock_get_first_server_config_dict,
            extra_global_config={"observability_enabled": True},
        )
        agent = OSWorldAgent(
            config=make_config(
                ray_task_resources={"nrl_gym_node": 0.001},
                agent_kwargs={"parse_retries": 5},
                agent_kwargs_by_rollout_purpose={
                    "training": {"parse_retries": 1},
                    "evaluation": {"parse_retries": 5},
                },
            ),
            server_client=server_client,
        )
        request = make_run_request(
            osworld_task=DEFAULT_OSWORLD_TASK,
            temperature=0.7,
            top_p=0.95,
            max_output_tokens=4096,
            rollout_purpose="evaluation",
        )
        request = OSWorldRunRequest.model_validate(
            {
                **request.model_dump(),
                "_ng_task_index": 4,
                "_ng_rollout_index": 0,
                "trajectory_identity": {
                    "schema_version": 1,
                    "rollout_id": "rollout-eval-001",
                    "group_id": "group-eval-001",
                    "task_id": "test-task-001",
                    "rollout_index": 0,
                    "attempt_index": 0,
                },
            }
        )

        response = await agent.run(request)

        assert isinstance(response, OSWorldVerifyResponse)
        assert response.reward == 1.0
        assert response.verifier_metadata["osworld_score"] == 1.0
        assert response.verifier_metadata["osworld_finished"] is True
        assert response.verifier_metadata["osworld_error"] is None
        assert response.verifier_metadata["osworld_artifact_dir"] == DEFAULT_RUN_RESULT["artifact_dir"]
        assert response.verifier_metadata["osworld_model_name"] == "test-policy"
        assert response.response.model == "test-policy"
        # Two model steps -> two output messages. ``response.response`` is a
        # ``NeMoGymResponse`` Pydantic model (coerced from the dict in app.py),
        # so use attribute access.
        assert len(response.response.output) == 2
        # Per-request overrides win over the agent default.
        assert response.response.temperature == 0.7
        assert response.response.top_p == 0.95
        assert response.rollout_purpose == "evaluation"
        # Ray remote was dispatched exactly once with our task spec.
        mock_remote.options.assert_called_once()
        mock_remote.options.return_value.remote.assert_called_once()
        positional_args, _ = mock_remote.options.return_value.remote.call_args
        assert positional_args[0] == DEFAULT_OSWORLD_TASK
        assert positional_args[1]["base_url"] == "http://127.0.0.1:8000/ng-rollout/4-0/v1"
        assert positional_args[1]["evaluator_disable_gpu"] is True
        assert positional_args[1]["docker_port_lock_timeout"] == 300.0
        assert positional_args[1]["enable_proxy"] is False
        assert positional_args[1]["proxy_config_file"] is None
        assert positional_args[1]["max_tokens"] == 4096
        assert positional_args[1]["rollout_purpose"] == "evaluation"
        assert positional_args[1]["agent_kwargs"]["parse_retries"] == 5
        assert positional_args[1]["log_context"] == {
            "run_id": "run-001",
            "adapter": "gym",
            "rollout_purpose": "evaluation",
            "rollout_id": "rollout-eval-001",
            "group_id": "group-eval-001",
            "rollout_index": 0,
            "attempt_index": 0,
            "task_id": "test-task-001",
            "domain": "chrome",
            "task_attempt": 1,
            "agent_contract_id": positional_args[1]["agent_contract"]["agent_contract_id"],
        }
        runtime_env = mock_remote.options.call_args.kwargs["runtime_env"]
        assert runtime_env["py_executable"]
        assert runtime_env["env_vars"]["RUN_TAG"] == "run-001"
        assert mock_remote.options.call_args.kwargs["resources"] == {"nrl_gym_node": 0.001}

    def test_derived_run_identity_is_stable_for_standalone_benchmark(self) -> None:
        identity_a = resolve_trajectory_identity(
            request_extra={"_ng_rollout_index": 2, "_ng_attempt_index": 1},
            verifier_metadata={"task_id": "task-standalone"},
            model_name="policy-model",
        )
        identity_b = resolve_trajectory_identity(
            request_extra={"_ng_rollout_index": 2, "_ng_attempt_index": 1},
            verifier_metadata={"task_id": "task-standalone"},
            model_name="policy-model",
        )

        assert identity_a == identity_b
        assert identity_a["identity_source"] == "derived"
        assert identity_a["rollout_index"] == 2
        assert identity_a["attempt_index"] == 1

    def test_caller_run_identity_rejects_task_mismatch(self) -> None:
        with pytest.raises(
            ValueError,
            match="trajectory_identity.task_id must match verifier_metadata task_id",
        ):
            resolve_trajectory_identity(
                request_extra={
                    "trajectory_identity": {
                        "schema_version": 1,
                        "rollout_id": "rollout-001",
                        "group_id": "group-001",
                        "task_id": "wrong-task",
                        "rollout_index": 0,
                        "attempt_index": 0,
                    }
                },
                verifier_metadata={"task_id": "actual-task"},
                model_name="policy-model",
            )

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_forwards_required_rollout_env_to_ray_child(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        monkeypatch,
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_CONFIG_DICT", "global_aiohttp_connector_limit: 64")
        monkeypatch.setenv("NEMO_GYM_CONFIG_PATH", "osworld_nano_omni_agent")
        monkeypatch.setenv("OSWORLD_MODEL_IO_LOG", "/workspace/output/r6f/osworld-model-io.jsonl")
        monkeypatch.setenv("OSWORLD_TASK_ARTIFACT_ROOT", "/workspace/output/r6f/osworld-tasks")
        monkeypatch.setenv("OSWORLD_VM_EXEC_LOG", "/workspace/output/r6f/osworld-vm-exec.jsonl")
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT

        agent = OSWorldAgent(config=make_config(), server_client=make_server_client(mock_get_first_server_config_dict))
        await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        runtime_env = mock_remote.options.call_args.kwargs["runtime_env"]
        expected_env = {
            "NEMO_GYM_CONFIG_PATH": "osworld_nano_omni_agent",
            "OSWORLD_MODEL_IO_LOG": "/workspace/output/r6f/osworld-model-io.jsonl",
            "OSWORLD_TASK_ARTIFACT_ROOT": "/workspace/output/r6f/osworld-tasks",
            "OSWORLD_VM_EXEC_LOG": "/workspace/output/r6f/osworld-vm-exec.jsonl",
        }
        assert {name: runtime_env["env_vars"][name] for name in expected_env} == expected_env
        assert "NEMO_GYM_CONFIG_DICT" not in runtime_env["env_vars"]

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_resolves_named_gym_sandbox_config_to_plain_ray_payload(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
    ) -> None:
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT
        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(
            server_client,
            mock_get_first_server_config_dict,
            extra_global_config={
                "osworld_sandbox": {
                    "default_metadata": {"sandbox-api": "docker-cli", "owner": "provider"},
                    "docker": {"create": {"use_init": False}},
                }
            },
        )
        agent = OSWorldAgent(
            config=make_config(
                sandbox_provider="osworld_sandbox",
                sandbox_spec={
                    "image": "docker://osworld@sha256:fixed",
                    "metadata": {"owner": "agent"},
                },
                vm_path="/assets/Ubuntu.qcow2",
            ),
            server_client=server_client,
        )

        response = await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        assert response.reward == 1.0
        positional_args, _ = mock_remote.options.return_value.remote.call_args
        runner_kwargs = positional_args[1]
        assert runner_kwargs["base_url"] == "http://127.0.0.1:8000/v1"
        assert runner_kwargs["sandbox_provider_config"] == {"docker": {"create": {"use_init": False}}}
        assert runner_kwargs["sandbox_spec"] == {
            "image": "docker://osworld@sha256:fixed",
            "metadata": {"sandbox-api": "docker-cli", "owner": "agent"},
        }
        assert runner_kwargs["vm_path"] == "/assets/Ubuntu.qcow2"
        assert runner_kwargs["sandbox_vm_path"] is None

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_applies_osworld_scoped_opensandbox_create_budget(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
    ) -> None:
        server_client = make_server_client(mock_get_first_server_config_dict)
        global_config = server_client.global_config_dict
        global_config["sandbox"] = {
            "opensandbox": {
                "connection": {"domain": "sandbox.internal"},
                "create": {"timeout_s": 1500, "retries": 10},
            }
        }
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT
        agent = OSWorldAgent(
            config=make_config(
                sandbox_provider="sandbox",
                sandbox_provider_overrides={"opensandbox": {"create": {"timeout_s": 180, "retries": 1}}},
            ),
            server_client=server_client,
        )

        await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        runner_kwargs = mock_remote.options.return_value.remote.call_args.args[1]
        assert runner_kwargs["sandbox_provider_config"] == {
            "opensandbox": {
                "connection": {"domain": "sandbox.internal"},
                "create": {"timeout_s": 180, "retries": 1},
            }
        }

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_proxy_required_task_runs_directly_when_proxy_is_disabled(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        monkeypatch,
    ) -> None:
        monkeypatch.setenv("PROXY_CONFIG_FILE", "/unused/proxy.json")
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT
        task = {**DEFAULT_OSWORLD_TASK, "proxy": True}
        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(server_client, mock_get_first_server_config_dict)
        agent = OSWorldAgent(config=make_config(enable_proxy=False), server_client=server_client)

        response = await agent.run(make_run_request(osworld_task=task))

        positional_args, _ = mock_remote.options.return_value.remote.call_args
        assert positional_args[1]["enable_proxy"] is False
        assert positional_args[1]["proxy_config_file"] is None
        assert response.mask_sample is False
        assert response.verifier_metadata["osworld_proxy_required"] is True
        assert response.verifier_metadata["osworld_proxy_enabled"] is False
        assert response.verifier_metadata["osworld_proxy_configured"] is False

    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    async def test_proxy_required_task_is_masked_in_explicit_strict_mode(self, mock_remote) -> None:
        task = {**DEFAULT_OSWORLD_TASK, "proxy": True}
        agent = OSWorldAgent(
            config=make_config(enable_proxy=False, allow_direct_proxy_tasks=False),
            server_client=MagicMock(spec=ServerClient),
        )

        response = await agent.run(make_run_request(osworld_task=task))

        assert response.mask_sample is True
        assert response.verifier_metadata["osworld_termination_reason"] == "proxy_required_but_disabled"
        assert response.verifier_metadata["osworld_proxy_required"] is True
        assert response.verifier_metadata["osworld_proxy_enabled"] is False
        mock_remote.options.assert_not_called()

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_proxy_required_task_can_run_directly_when_explicitly_allowed(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        monkeypatch,
    ) -> None:
        monkeypatch.setenv("OSWORLD_ALLOW_DIRECT_PROXY_TASKS", "1")
        monkeypatch.setenv("PROXY_CONFIG_FILE", "/unused/proxy.json")
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT
        task = {**DEFAULT_OSWORLD_TASK, "proxy": True}
        agent = OSWorldAgent(config=make_config(), server_client=make_server_client(mock_get_first_server_config_dict))

        response = await agent.run(make_run_request(osworld_task=task))

        positional_args, _ = mock_remote.options.return_value.remote.call_args
        assert positional_args[1]["enable_proxy"] is False
        assert positional_args[1]["allow_direct_proxy_tasks"] is True
        assert positional_args[1]["proxy_config_file"] is None
        assert response.mask_sample is False
        assert response.verifier_metadata["osworld_proxy_required"] is True
        assert response.verifier_metadata["osworld_proxy_enabled"] is False

    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    async def test_direct_proxy_mode_rejects_remote_resources_before_ray(self, mock_remote) -> None:
        task = {**DEFAULT_OSWORLD_TASK, "proxy": True}
        agent = OSWorldAgent(
            config=make_config(
                allow_direct_proxy_tasks=True,
                resources_server={"type": "resources_servers", "name": "osworld_resources"},
            ),
            server_client=MagicMock(spec=ServerClient),
        )

        response = await agent.run(make_run_request(osworld_task=task))

        assert response.mask_sample is True
        assert response.verifier_metadata["osworld_termination_reason"] == "proxy_configuration_error"
        assert "remote Resources Server" in response.verifier_metadata["osworld_error"]
        mock_remote.options.assert_not_called()

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_proxy_enable_env_validates_and_reaches_ray(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        monkeypatch,
        tmp_path,
    ) -> None:
        proxy_path = tmp_path / "proxy.json"
        proxy_path.write_text('[{"host":"proxy.example.com","port":3128}]\n', encoding="utf-8")
        monkeypatch.setenv("OSWORLD_ENABLE_PROXY", "1")
        monkeypatch.setenv("PROXY_CONFIG_FILE", str(proxy_path))
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT
        task = {**DEFAULT_OSWORLD_TASK, "proxy": True}
        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(server_client, mock_get_first_server_config_dict)
        agent = OSWorldAgent(config=make_config(), server_client=server_client)

        response = await agent.run(make_run_request(osworld_task=task))

        positional_args, _ = mock_remote.options.return_value.remote.call_args
        assert positional_args[1]["enable_proxy"] is True
        assert positional_args[1]["proxy_config_file"] == str(proxy_path)
        assert response.mask_sample is False
        assert response.verifier_metadata["osworld_proxy_required"] is True
        assert response.verifier_metadata["osworld_proxy_enabled"] is True
        assert response.verifier_metadata["osworld_proxy_configured"] is True

    async def test_invalid_proxy_env_value_is_masked(self, monkeypatch) -> None:
        monkeypatch.setenv("OSWORLD_ENABLE_PROXY", "sometimes")
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))

        response = await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        assert response.mask_sample is True
        assert response.verifier_metadata["osworld_termination_reason"] == "proxy_configuration_error"

    async def test_invalid_direct_proxy_env_value_is_masked(self, monkeypatch) -> None:
        monkeypatch.setenv("OSWORLD_ALLOW_DIRECT_PROXY_TASKS", "sometimes")
        agent = OSWorldAgent(config=make_config(), server_client=MagicMock(spec=ServerClient))

        response = await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        assert response.mask_sample is True
        assert response.verifier_metadata["osworld_termination_reason"] == "proxy_configuration_error"

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_ray_failure_returns_empty_response(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
    ) -> None:
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.side_effect = RuntimeError("docker daemon unreachable")

        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(server_client, mock_get_first_server_config_dict)
        agent = OSWorldAgent(config=make_config(), server_client=server_client)
        request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)

        response = await agent.run(request)

        assert response.reward == 0.0
        assert "RuntimeError" in response.verifier_metadata["osworld_error"]
        assert "docker daemon unreachable" in response.verifier_metadata["osworld_error"]

    @patch("responses_api_agents.osworld_agent.app.ray.cancel")
    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_end_to_end_timeout_cancels_ray_task_and_masks_sample(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        mock_ray_cancel,
    ) -> None:
        future = MagicMock()
        mock_remote.options.return_value.remote.return_value = future
        mock_to_thread.side_effect = [ray.exceptions.GetTimeoutError("deadline"), RuntimeError("cancelled")]

        agent = OSWorldAgent(
            config=make_config(task_timeout=12),
            server_client=make_server_client(mock_get_first_server_config_dict),
        )
        response = await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        mock_ray_cancel.assert_called_once_with(future, force=False)
        assert response.reward == 0.0
        assert response.mask_sample is True
        assert response.verifier_metadata["osworld_termination_reason"] == "task_timeout"
        assert response.verifier_metadata["osworld_error"] == ("task_timeout exceeded (12s) during end-to-end rollout")

    @patch("responses_api_agents.osworld_agent.app.ray.cancel")
    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_end_to_end_timeout_force_cancels_after_cleanup_grace(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
        mock_ray_cancel,
    ) -> None:
        future = MagicMock()
        mock_remote.options.return_value.remote.return_value = future
        mock_to_thread.side_effect = [
            ray.exceptions.GetTimeoutError("deadline"),
            ray.exceptions.GetTimeoutError("cleanup grace"),
        ]

        agent = OSWorldAgent(
            config=make_config(task_timeout=12, task_cancel_grace_s=3),
            server_client=make_server_client(mock_get_first_server_config_dict),
        )
        response = await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        assert mock_ray_cancel.call_args_list == [call(future, force=False), call(future, force=True)]
        assert response.mask_sample is True
        assert response.verifier_metadata["osworld_termination_reason"] == "task_timeout"

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_run_partial_score_thresholds_to_zero(
        self,
        mock_to_thread,
        mock_remote,
        mock_get_first_server_config_dict,
    ) -> None:
        """Score < 1.0 -> reward 0.0 (matches gym's 0/1 reward convention)."""
        mock_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = {
            **DEFAULT_RUN_RESULT,
            "reward": 0.0,
            "score": 0.4,
            "finished": False,
            "steps": [],
        }

        server_client = MagicMock(spec=ServerClient)
        setup_server_client_mocks(server_client, mock_get_first_server_config_dict)
        agent = OSWorldAgent(config=make_config(), server_client=server_client)
        response = await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        assert response.reward == 0.0
        assert response.verifier_metadata["osworld_score"] == 0.4
        assert response.verifier_metadata["osworld_finished"] is False


def _policy_completion(content: str, finish_reason: str, usage: Optional[Dict[str, Any]]) -> Any:
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-policy",
            "object": "chat.completion",
            "created": 0,
            "model": "policy",
            "choices": [
                {"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}
            ],
            "usage": usage,
        }
    )


def _chat_usage(prompt: int, cached: int, completion: int, reasoning: int) -> Dict[str, Any]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


def _child_result(**fields: Any) -> SimpleNamespace:
    steps = [SimpleNamespace(**step, state=None, next_state=None) for step in DEFAULT_RUN_RESULT["steps"]]
    values = {k: v for k, v in DEFAULT_RUN_RESULT.items() if k != "steps"}
    return SimpleNamespace(
        **values, termination_reason="done", agent_contract=None, episode_end=None, steps=steps, **fields
    )


def _run_child(fake_run_osworld_task: Any, completions: list[Any]) -> Dict[str, Any]:
    from responses_api_agents.osworld_agent.app import _run_osworld_task_remote

    client = MagicMock()
    client.chat.completions.create.side_effect = completions
    runner_kwargs = {
        "base_url": "http://policy/v1",
        "model_name": "policy",
        "api_key": "test-key",  # pragma: allowlist secret
        "max_tokens": 64,
        "temperature": 1.0,
        "top_p": None,
    }
    with (
        patch("responses_api_agents.osworld_agent.app._build_policy_openai_client", return_value=client),
        patch("responses_api_agents.osworld_agent.client.run_osworld_task", side_effect=fake_run_osworld_task),
    ):
        return _run_osworld_task_remote._function({"id": "test-task-001"}, runner_kwargs)


def test_child_result_sums_usage_of_every_policy_response_gym_received() -> None:
    def fake_run_osworld_task(task_config, *, model_fn, messages_model_fn, **kwargs):
        model_fn("system", "Open the browser.", [{"screenshot_b64": ""}])
        # A response rejected for its finish reason still finished, so its tokens count.
        with pytest.raises(ValueError, match="did not finish cleanly"):
            messages_model_fn(
                [{"role": "user", "content": "next"}],
                {"model": "policy", "max_tokens": 8, "temperature": 0.0, "_nemo_gym_require_stop": True},
            )
        model_fn("system", "Open the browser.", [{"screenshot_b64": ""}])
        return _child_result()

    result = _run_child(
        fake_run_osworld_task,
        [
            _policy_completion("```python\npyautogui.click(1, 2)\n```", "stop", _chat_usage(1000, 256, 50, 10)),
            _policy_completion("```python\npyautogui", "length", _chat_usage(1200, 512, 8, 8)),
            _policy_completion("```DONE```", "stop", _chat_usage(1500, 768, 60, 12)),
        ],
    )
    expected = {
        "input_tokens": 3700,
        "input_tokens_details": {"cached_tokens": 1536, "cache_write_tokens": None},
        "output_tokens": 118,
        "output_tokens_details": {"reasoning_tokens": 30},
        "total_tokens": 3818,
    }
    assert result["usage"] == expected

    response = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), result, "test-policy", 1.0, 0.9)
    assert response.response.usage.model_dump(mode="json") == expected


def test_child_result_usage_is_unknown_when_the_runner_calls_its_own_model_client() -> None:
    # m3_agent and pointer_agent call the model through their own clients, which Gym does not see.
    def fake_native_runner(task_config, **kwargs):
        return _child_result()

    result = _run_child(fake_native_runner, [])

    assert result["usage"] is None
    response = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), result, "test-policy", 1.0, 0.9)
    assert response.response.usage is None


def test_policy_usage_treats_a_malformed_usage_block_as_unknown() -> None:
    from openai.types.completion_usage import CompletionUsage

    from responses_api_agents.osworld_agent.app import _PolicyUsage

    policy_usage = _PolicyUsage()
    # The SDK builds responses without validating them, so a provider's partial usage block arrives as-is.
    partial = CompletionUsage.model_construct(prompt_tokens=None, completion_tokens=5, total_tokens=None)
    policy_usage.add(SimpleNamespace(usage=partial))
    assert policy_usage.reported() is None

    # A later known call does not turn the lost usage into a complete total.
    policy_usage.add(_policy_completion("```DONE```", "stop", _chat_usage(1500, 768, 60, 12)))
    assert policy_usage.reported() is None


@pytest.mark.parametrize("unknown_first", [True, False])
def test_child_result_usage_is_unknown_when_a_finished_response_lost_its_usage(unknown_first: bool) -> None:
    def fake_run_osworld_task(task_config, *, model_fn, messages_model_fn, **kwargs):
        model_fn("system", "Open the browser.", [{"screenshot_b64": ""}])
        model_fn("system", "Open the browser.", [{"screenshot_b64": ""}])
        return _child_result()

    known = _policy_completion("```python\npyautogui.click(1, 2)\n```", "stop", _chat_usage(1000, 256, 50, 10))
    unknown = _policy_completion("```DONE```", "stop", None)
    result = _run_child(fake_run_osworld_task, [unknown, known] if unknown_first else [known, unknown])

    # Rollout usage is the sum over finished responses; one whose usage was lost makes it unknown, not a subtotal.
    assert result["usage"] is None
    response = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), result, "test-policy", 1.0, 0.9)
    assert response.response.usage is None


def _start_timeout_result(http_status: Optional[int] = 502) -> Dict[str, Any]:
    """What run_osworld_task returns when the sandbox guest never became ready."""
    return DEFAULT_RUN_RESULT | {
        "reward": 0.0,
        "score": 0.0,
        "finished": False,
        "steps": [],
        "evaluation_completed": False,
        "runtime_eligible": False,
        "runtime_admission_reason": "rollout_error",
        "mask_sample": True,
        "termination_reason": "rollout_error",
        "error": "RuntimeError: environment start failed\nTraceback (most recent call last): ...",
        "sandbox_start_failure": {
            "provider": "docker",
            "http_status": http_status,
            "message": f"OSWorld guest did not become ready within 900s: HTTP {http_status}, bytes=0",
            "sandbox_id": "sbx-1",
        },
    }


def test_a_sandbox_start_timeout_is_a_typed_infrastructure_error_row() -> None:
    response = _build_response(
        make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), _start_timeout_result(), "test-policy", 1.0, 0.9
    )
    row = response.model_dump(mode="json")

    assert (row["failure_kind"], row["_ng_failure_class"]) == ("infrastructure_error", "infrastructure_error")
    assert (row["reward"], row["mask_sample"], row["evaluation_completed"]) == (0.0, True, False)  # no score change
    assert (row["sandbox_provider"], row["sandbox_http_status"], row["sandbox_id"]) == ("docker", 502, "sbx-1")
    event = row["_ng_failure_events"][row["_ng_failure_id"]]
    assert event["operation_id"] == "sbx-1"
    assert (event["boundary"], event["failure_kind"], event["operation"], event["http_status"]) == (
        "agent",
        "infrastructure_error",
        "osworld.sandbox_start",
        502,
    )
    assert event["failure_reason"] == (
        "OSWorld sandbox start failed on provider=docker: "
        "TimeoutError: OSWorld guest did not become ready within 900s: HTTP 502, bytes=0"
    )


def test_a_result_without_a_sandbox_start_failure_has_no_failure_fields() -> None:
    row = _build_response(
        make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), DEFAULT_RUN_RESULT, "test-policy", 1.0, 0.9
    ).model_dump(mode="json")
    assert row.get("failure_kind") is None
    assert not {"_ng_failure_class", "_ng_failure_events", "sandbox_provider"} & set(row)


def test_a_sandbox_start_timeout_is_retried_within_the_attempt_cap_and_then_stops(tmp_path, monkeypatch) -> None:
    from nemo_gym.rollouts import RolloutStore, RunManifest

    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "2")
    rows = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "agent_ref": {"name": "osworld"}}]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))

    def prepare():
        return rows, RunManifest.create(source, rows, {}, {"osworld": {"responses_api_agents": {}}})

    output = tmp_path / "rollouts.jsonl"
    failure = _build_response(
        make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), _start_timeout_result(), "test-policy", 1.0, 0.9
    ).model_dump(mode="json")
    for attempt in range(2):
        with RolloutStore.start_or_resume(output, prepare, resume=attempt > 0) as store:
            (row,) = store.pending()  # retried: the run still has a failure attempt for this task
            store.record_dispatch(row)
            store.record_outcome(row | failure)

    with RolloutStore.start_or_resume(output, prepare, resume=True) as store:
        assert store.pending() == []  # stopped: both attempts are spent
        (saved,) = store.failures()
        assert saved["failure_kind"] == "infrastructure_error" and saved["sandbox_http_status"] == 502


def test_the_ray_child_carries_the_sandbox_start_failure_and_defaults_it_for_other_runners() -> None:
    failure = {
        "provider": "docker",
        "http_status": 502,
        "message": "OSWorld guest did not become ready within 900s: HTTP 502, bytes=0",
    }

    carried = _run_child(lambda task_config, **kwargs: _child_result(sandbox_start_failure=failure), [])
    assert carried["sandbox_start_failure"] == failure
    # A runner whose own result type has no such attribute still returns a result.
    assert _run_child(lambda task_config, **kwargs: _child_result(), [])["sandbox_start_failure"] is None


# --- Typed runtime-admission refusals: an infrastructure cause is a retryable failure row, a failed policy call a -----
# --- model failure of the kind the call shows, and a configuration refusal stays as it was. ------------------------


def _masked_result(reason: str, *, error: str, steps: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """What run_osworld_task returns when runtime admission refused the rollout for ``reason``."""
    return DEFAULT_RUN_RESULT | {
        "reward": 0.0,
        "score": 0.0,
        "finished": False,
        "evaluation_completed": False,
        "runtime_eligible": False,
        "runtime_admission_reason": reason,
        "mask_sample": True,
        "termination_reason": reason,
        "error": error,
        "steps": steps or [],
    }


def _failure_event(row: Dict[str, Any]) -> Dict[str, Any]:
    return row["_ng_failure_events"][row["_ng_failure_id"]]


@pytest.mark.parametrize(
    "reason",
    ["timeout", "action_timeout", "evaluator_error", "proxy_setup_error", "rollout_error", "rollout_state_incomplete"],
)
def test_an_infrastructure_admission_reason_is_a_typed_retryable_failure_row(reason: str) -> None:
    result = _masked_result(reason, error="RuntimeError: the VM controller went away")
    row = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), result, "test-policy", 1.0, 0.9)
    row = row.model_dump(mode="json")

    assert (row["failure_kind"], row["_ng_failure_class"]) == ("infrastructure_error", "infrastructure_error")
    assert (row["reward"], row["mask_sample"], row["evaluation_completed"]) == (0.0, True, False)  # no score change
    assert row["runtime_admission_reason"] == reason
    assert row["verifier_metadata"]["osworld_runtime_admission_reason"] == reason
    event = _failure_event(row)
    assert (event["boundary"], event["failure_kind"], event["operation"], event["stage"]) == (
        "agent",
        "infrastructure_error",
        f"osworld.{reason}",
        "agent",
    )
    assert reason in event["failure_reason"] and "RuntimeError: the VM controller went away" in event["failure_reason"]
    assert row["failure_reason"] == event["failure_reason"]


@pytest.mark.parametrize(
    ("error", "kind", "status"),
    [
        (
            "agent/model call failed at step 2: Error code: 400 - {'message': \"Input length (64782) exceeds "
            "model's maximum context length (64000).\"}",
            "model_context_limit",
            400,
        ),
        ("agent/model call failed at step 2: Error code: 503 - upstream unavailable", "model_request_error", 503),
        (
            "model call failed at step 2: ClientOSError: [Errno 104] Connection reset by peer",
            "model_transport_error",
            None,
        ),
    ],
)
def test_a_failed_policy_call_is_a_model_failure_of_the_kind_the_call_shows(
    error: str, kind: str, status: Optional[int]
) -> None:
    result = _masked_result("model_call_failed", error=error)
    row = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), result, "test-policy", 1.0, 0.9)
    row = row.model_dump(mode="json")

    assert row["failure_kind"] == kind == row["_ng_failure_class"]
    assert (row["reward"], row["mask_sample"]) == (0.0, True)
    event = _failure_event(row)
    # A saved event carries http_status only when the call recorded one.
    assert (event["boundary"], event["failure_kind"], event["operation"], event.get("http_status")) == (
        "agent",
        kind,
        "agent.policy_request",
        status,
    )
    assert error in event["failure_reason"]


def test_a_policy_call_that_timed_out_is_a_model_response_timeout() -> None:
    result = _masked_result("model_timeout", error="agent/model call failed at step 1: OSWorldModelTimeoutError: 600s")
    row = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), result, "test-policy", 1.0, 0.9)
    row = row.model_dump(mode="json")
    assert row["failure_kind"] == "model_policy_response_timeout" == row["_ng_failure_class"]
    assert _failure_event(row)["operation"] == "agent.policy_request"


def test_an_end_to_end_timeout_of_the_worker_is_a_typed_infrastructure_failure_row() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    row = _empty_response(
        request, error="task_timeout exceeded (1800s) during end-to-end rollout", termination_reason="task_timeout"
    ).model_dump(mode="json")
    assert (row["failure_kind"], row["_ng_failure_class"]) == ("infrastructure_error", "infrastructure_error")
    assert (row["reward"], row["mask_sample"], row["evaluation_completed"]) == (0.0, True, False)
    assert _failure_event(row)["operation"] == "osworld.task_timeout"
    assert "task_timeout exceeded (1800s)" in _failure_event(row)["failure_reason"]


def test_a_crashed_worker_is_a_typed_infrastructure_failure_row() -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    row = _empty_response(request, error="RayTaskError: the worker died").model_dump(mode="json")
    assert row["runtime_admission_reason"] == "rollout_error"
    assert (row["failure_kind"], row["_ng_failure_class"]) == ("infrastructure_error", "infrastructure_error")
    assert _failure_event(row)["operation"] == "osworld.rollout_error"


@pytest.mark.parametrize(
    "reason", ["proxy_configuration_error", "proxy_required_but_disabled", "task_configuration_error"]
)
def test_a_configuration_refusal_is_a_masked_row_typed_without_a_retry(reason: str) -> None:
    request = make_run_request(osworld_task=DEFAULT_OSWORLD_TASK)
    row = _empty_response(request, error=f"{reason}: see the task", termination_reason=reason).model_dump(mode="json")
    assert (row["mask_sample"], row["runtime_admission_reason"]) == (True, reason)
    assert row["failure_kind"] == "osworld_agent:configuration_error"
    assert reason in row["failure_reason"]
    assert not {"_ng_failure_class", "_ng_failure_events", "_ng_failure_id"} & set(row)


def test_a_legacy_masked_result_is_left_as_it_was() -> None:
    legacy = {
        key: value
        for key, value in DEFAULT_RUN_RESULT.items()
        if key
        not in ("runtime_eligible", "runtime_admission_reason", "runtime_admission_policy_id", "evaluation_completed")
    } | {"mask_sample": True, "termination_reason": "rollout_error", "reward": 0.0, "steps": []}
    row = _build_response(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), legacy, "test-policy", 1.0, 0.9)
    row = row.model_dump(mode="json")
    assert row["mask_sample"] is True and row["runtime_admission_policy_id"] == LEGACY_RUNTIME_ADMISSION_POLICY_ID
    assert row.get("failure_kind") is None and "_ng_failure_class" not in row


def test_a_sandbox_start_failure_keeps_its_own_fields_beside_the_generic_typing() -> None:
    row = _build_response(
        make_run_request(osworld_task=DEFAULT_OSWORLD_TASK), _start_timeout_result(), "test-policy", 1.0, 0.9
    ).model_dump(mode="json")
    assert _failure_event(row)["operation"] == "osworld.sandbox_start"
    assert (row["failure_kind"], row["sandbox_provider"]) == ("infrastructure_error", "docker")


def _fork_request(rollout_index: int, *, active: list[int] | None = None, **extra: Any) -> OSWorldRunRequest:
    return OSWorldRunRequest.model_validate(
        {
            **make_run_request(osworld_task=DEFAULT_OSWORLD_TASK).model_dump(),
            "_ng_group_id": "group-7",
            "_ng_group_attempt": 0,
            "_ng_rollout_index": rollout_index,
            "_ng_group_rollout_indices": [0, 1, 2] if active is None else active,
            **extra,
        }
    )


class TestForkRolloutGroups:
    def test_fork_requires_a_sandbox_provider(self) -> None:
        with pytest.raises(ValueError, match="fork_rollout_groups requires sandbox_provider"):
            OSWorldAgent(config=make_config(fork_rollout_groups=True), server_client=MagicMock(spec=ServerClient))

    def test_fork_refuses_multiple_workers(self) -> None:
        from nemo_gym.server_runtime.base_server import refuse_unsupported_num_workers

        agent = OSWorldAgent(
            config=make_config(sandbox_provider="osworld_sandbox", fork_rollout_groups=True, num_workers=2),
            server_client=MagicMock(spec=ServerClient),
        )
        with pytest.raises(ValueError, match="needs num_workers=1: fork_rollout_groups"):
            refuse_unsupported_num_workers(agent)

        single_worker = OSWorldAgent(
            config=make_config(sandbox_provider="osworld_sandbox", fork_rollout_groups=True, num_workers=1),
            server_client=MagicMock(spec=ServerClient),
        )
        refuse_unsupported_num_workers(single_worker)

    @pytest.mark.parametrize("weights", [{"a": 0.0}, {"a": -1.0}, {"a": float("inf")}, {" ": 1.0}])
    def test_image_weights_must_be_positive(self, weights: dict[str, float]) -> None:
        with pytest.raises(ValueError, match="sandbox_image_weights"):
            make_config(sandbox_image_weights=weights)

    @patch("responses_api_agents.osworld_agent.app.with_sandbox_provider")
    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._prepare_osworld_snapshot_remote")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_one_setup_snapshot_serves_every_rollout_of_the_group(
        self,
        mock_to_thread,
        mock_run_remote,
        mock_prepare_remote,
        mock_get_first_server_config_dict,
        mock_with_sandbox_provider,
    ) -> None:
        prepare_future, run_future = MagicMock(name="prepare"), MagicMock(name="run")
        mock_prepare_remote.options.return_value.remote.return_value = prepare_future
        mock_run_remote.options.return_value.remote.return_value = run_future
        mock_to_thread.side_effect = lambda _fn, future, **_kwargs: (
            "snap-1" if future is prepare_future else dict(DEFAULT_RUN_RESULT)
        )
        provider = MagicMock()
        provider.delete_snapshot = AsyncMock()

        async def with_provider(config, call):
            assert config == {"e2b": {"create": {"template": "base"}}}
            return await call(provider)

        mock_with_sandbox_provider.side_effect = with_provider
        server_client = make_server_client(
            mock_get_first_server_config_dict, osworld_sandbox={"e2b": {"create": {"template": "base"}}}
        )
        agent = OSWorldAgent(
            config=make_config(
                sandbox_provider="osworld_sandbox",
                sandbox_spec={"image": "osworld-slim"},
                fork_rollout_groups=True,
                fork_post_setup_settle_s=20.0,
                sandbox_image_weights={"osworld-slim-v2": 1.0},
            ),
            server_client=server_client,
        )

        responses = await asyncio.gather(*(agent.run(_fork_request(index)) for index in (2, 0, 1)))

        assert [response.reward for response in responses] == [1.0, 1.0, 1.0]
        assert mock_prepare_remote.options.return_value.remote.call_count == 1
        task_config, prepare_kwargs = mock_prepare_remote.options.return_value.remote.call_args.args
        assert task_config["id"] == "test-task-001"
        assert prepare_kwargs["sandbox_provider_config"] == {"e2b": {"create": {"template": "base"}}}
        assert prepare_kwargs["sandbox_spec"]["image"] == "osworld-slim-v2"
        assert prepare_kwargs["post_setup_settle_s"] == 20.0
        assert prepare_kwargs["snapshot_name"].startswith(OSWORLD_GROUP_SNAPSHOT_PREFIX)
        started_from = [
            call_args.args[1]["sandbox_snapshot_id"]
            for call_args in mock_run_remote.options.return_value.remote.call_args_list
        ]
        assert started_from == ["snap-1", "snap-1", "snap-1"]
        provider.delete_snapshot.assert_awaited_once_with("snap-1")

        # Without the same-state requirement a re-sent row still gets a fresh guest.
        assert (await agent.run(_fork_request(0))).reward == 1.0
        assert "sandbox_snapshot_id" not in mock_run_remote.options.return_value.remote.call_args.args[1]
        assert mock_prepare_remote.options.return_value.remote.call_count == 1

    @patch("responses_api_agents.osworld_agent.app.with_sandbox_provider")
    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._prepare_osworld_snapshot_remote")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("ray.get", side_effect=lambda ref, **_kwargs: ref)
    async def test_flashreinforce_late_claim_requires_a_new_snapshot_for_all_siblings(
        self, _get, run_remote, prepare_remote, get_config, with_provider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OSWORLD_FORK_ROLLOUT_GROUPS", raising=False)
        configs = Path(__file__).resolve().parents[3] / "benchmarks/osworld/configs"
        profile = OmegaConf.load(configs / "osworld_nemo_rl_agentenv_flashreinforce.yaml")
        settings = profile.osworld_nano_omni_agent.responses_api_agents.osworld_agent
        indices = [0, 1, 2, 3]
        agent = OSWorldAgent(
            config=make_config(
                sandbox_provider="osworld_sandbox",
                fork_rollout_groups=settings.fork_rollout_groups,
                fork_require_snapshot=settings.fork_require_snapshot,
                fork_claim_timeout_s=0.02,
                concurrency=len(indices),
            ),
            server_client=make_server_client(get_config, osworld_sandbox={"e2b": {}}),
        )
        prepare = prepare_remote.options.return_value.remote
        prepare.side_effect = ["snap-0", "snap-1"]
        run = run_remote.options.return_value.remote
        run.side_effect = lambda *_args: dict(DEFAULT_RUN_RESULT)
        expired = asyncio.Event()
        delete = AsyncMock(side_effect=lambda _snapshot_id: expired.set())

        async def release(_config, call_provider):
            await call_provider(SimpleNamespace(delete_snapshot=delete))

        with_provider.side_effect = release

        def request(index: int, attempt: int) -> OSWorldRunRequest:
            return _fork_request(index, active=indices, _ng_group_attempt=attempt, rollout_purpose="training")

        assert (await agent.run(request(0, 0))).reward == 1.0
        # Wait for the real registry's timeout and cleanup, not a guessed sleep.
        await asyncio.wait_for(expired.wait(), timeout=2)
        with pytest.raises(NgFailureEvent, match="group-7:0:test-task-001") as late:
            await agent.run(request(1, 0))
        assert late.value.failure_kind == "infrastructure_error"
        assert run.call_count == prepare.call_count == 1

        # Mirror NeMo RL's prompt_group retry, including the sibling that already finished.
        responses = await asyncio.gather(*(agent.run(request(index, 1)) for index in indices))
        assert all(response.reward == 1.0 for response in responses)
        assert prepare.call_count == 2
        assert [c.args[1]["sandbox_snapshot_id"] for c in run.call_args_list] == ["snap-0"] + ["snap-1"] * 4
        assert delete.await_args_list == [call("snap-0"), call("snap-1")]

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch.object(OSWorldAgent, "_run_rollout")
    @patch.object(OSWorldAgent, "_claim_group_snapshot", return_value=None)
    @pytest.mark.parametrize(
        ("request_extra", "setup_error", "reason"),
        [
            ({"_ng_group_id": None}, None, "Missing _ng_group_id"),
            ({"_ng_group_rollout_indices": [1]}, None, "must be unique and contain _ng_rollout_index"),
            ({}, None, "rollout 0 already claimed"),
            ({}, RuntimeError("snapshot refused"), "snapshot refused"),
        ],
    )
    def test_required_snapshot_failure_reaches_the_caller_as_http_500(
        self, claim, run, get_config, request_extra: dict, setup_error: Exception | None, reason: str
    ) -> None:
        claim.side_effect = setup_error
        agent = OSWorldAgent(
            config=make_config(
                sandbox_provider="osworld_sandbox", fork_rollout_groups=True, fork_require_snapshot=True
            ),
            server_client=make_server_client(get_config, osworld_sandbox={"e2b": {}}),
        )
        app = agent.setup_webserver()
        agent.setup_exception_middleware(app)
        request = _fork_request(0, **request_extra)
        response = TestClient(app).post("/run", json=request.model_dump(mode="json"))

        assert response.status_code == 500
        report = FailureHeader.decode(response.headers)
        event = report.events[report.failure_id]
        assert event.failure_kind == "infrastructure_error"
        assert event.operation == "osworld.sandbox_fork_failure"
        assert reason in event.failure_reason
        run.assert_not_awaited()

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._prepare_osworld_snapshot_remote")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_rows_without_group_identity_start_fresh(
        self, mock_to_thread, mock_run_remote, mock_prepare_remote, mock_get_first_server_config_dict, caplog
    ) -> None:
        mock_run_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.return_value = DEFAULT_RUN_RESULT
        agent = OSWorldAgent(
            config=make_config(sandbox_provider="osworld_sandbox", fork_rollout_groups=True),
            server_client=make_server_client(mock_get_first_server_config_dict, osworld_sandbox={"e2b": {}}),
        )

        with caplog.at_level("WARNING", logger="nemo_gym.osworld_agent"):
            await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))
            await agent.run(make_run_request(osworld_task=DEFAULT_OSWORLD_TASK))

        mock_prepare_remote.options.return_value.remote.assert_not_called()
        assert "sandbox_snapshot_id" not in mock_run_remote.options.return_value.remote.call_args.args[1]
        warnings = [r for r in caplog.records if "_ng_group_rollout_indices" in r.message]
        assert len(warnings) == 1

    @patch("responses_api_agents.osworld_agent.app.get_first_server_config_dict")
    @patch("responses_api_agents.osworld_agent.app._prepare_osworld_snapshot_remote")
    @patch("responses_api_agents.osworld_agent.app._run_osworld_task_remote")
    @patch("asyncio.to_thread")
    async def test_a_failed_group_setup_is_an_infrastructure_failure(
        self, mock_to_thread, mock_run_remote, mock_prepare_remote, mock_get_first_server_config_dict
    ) -> None:
        mock_prepare_remote.options.return_value.remote.return_value = MagicMock()
        mock_to_thread.side_effect = RuntimeError("snapshot refused")
        agent = OSWorldAgent(
            config=make_config(sandbox_provider="osworld_sandbox", fork_rollout_groups=True),
            server_client=make_server_client(mock_get_first_server_config_dict, osworld_sandbox={"e2b": {}}),
        )

        response = await agent.run(_fork_request(0, active=[0]))

        assert response.verifier_metadata["osworld_termination_reason"] == "sandbox_fork_failure"
        assert "snapshot refused" in response.verifier_metadata["osworld_error"]
        mock_run_remote.options.return_value.remote.assert_not_called()
