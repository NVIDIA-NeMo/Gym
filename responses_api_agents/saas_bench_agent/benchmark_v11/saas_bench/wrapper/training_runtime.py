# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/training_runtime.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/training_runtime.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Explicit GRPO runtime adapter for the isolated native Browser-Use child.

No sampled outputs are manufactured or retokenized here. Gym owns capture.
Evaluation never installs this adapter.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import MethodType

from saas_bench.wrapper.core import write_json


def install(config: dict, output: Path) -> None:
    if config.get("version") != "wrapper-grpo-2":
        raise ValueError("Unknown wrapper training runtime")
    if config["temperature"] != 1 or config["top_p"] != 1:
        raise ValueError("Raw GRPO capture requires unfiltered unit-temperature sampling")
    if not 0 < config["output_tokens"] < config["context_tokens"]:
        raise ValueError("Invalid wrapper training token budgets")
    # Context budgeting/recovery in the native evaluation adapter can rewrite
    # history. Disable it explicitly, along with telemetry-only regeneration.
    for key in (
        "SAAS_EVAL_TOKEN_SETTINGS",
        "SAAS_LLM_CONTEXT_WINDOW",
        "SAAS_KIMI_THINKING_MODE",
        "SAAS_KIMI_SDG_RECOVER_ACTION_FROM_REASONING",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        SAAS_RETRY_INCOMPLETE_REASONING_TELEMETRY="0",
        SAAS_LLM_CONTEXT_RECOVERY_ATTEMPTS="0",
        SAAS_AGENT_STEP_TIMEOUT=str(config["model_call_timeout_s"] + 120),
        SAAS_LLM_MAX_TOKENS=str(config["output_tokens"]),
        SAAS_LLM_TEMPERATURE="1.0",
        SAAS_LLM_TOP_P="1.0",
        SAAS_LLM_CHAT_TEMPLATE_KWARGS_JSON='{"enable_thinking":true}',
        SAAS_MAX_REPEATED_STATE_ACTIONS="0",
        SAAS_SDG_DOM_REFRESH="0",
        SAAS_CAPTURE_SFT_TRAINING="0",
    )
    import saas_bench.wrapper.native_agent as native

    original_build = native._build_llm
    original_agent = native.Agent
    original_chrome = native._start_chrome
    original_record = native._CleanOutputChatOpenAI._record_openai_response
    receipt = {
        "version": config["version"],
        "settings": config,
        "sdk_retries": 0,
        "raw_refetch_on_parse_failure": False,
        "context_preflight_trimming": False,
        "message_compaction": False,
        "max_history_items": None,
        "internal_judge": False,
        "structured_response_parser": "native-first-response",
        "raw_capture_before_normalization": True,
    }

    async def record_response(self, response, **kwargs):
        record = await original_record(self, response, **kwargs)
        if not response.id or len(response.choices) != 1:
            raise ValueError("Wrapper training requires a unique single-choice completion")
        message = response.choices[0].message
        witness = {
            "response_id": response.id,
            "content_sha256": hashlib.sha256((message.content or "").encode()).hexdigest(),
            "tool_call_ids": [t.id for t in message.tool_calls or []],
        }
        with (output / "inner_served_responses.jsonl").open("a") as stream:
            stream.write(json.dumps(witness) + "\n")
        record["response_id"] = response.id
        return record

    def build(model):
        llm = original_build(model)
        # The native parser now normalizes the first response before SDK
        # validation, with no parser-triggered regeneration. Keep that exact
        # path instead of bypassing it through the SDK base implementation.
        assert llm.ainvoke.__func__ is native._CleanOutputChatOpenAI.ainvoke
        assert llm._structured_output_context.get() is None
        llm.timeout = config["model_call_timeout_s"]
        llm.max_retries = 0
        llm.frequency_penalty = 0.0
        llm.default_headers = {**(llm.default_headers or {}), "x-saas-wrapper-role": "actor"}
        llm._record_openai_response = MethodType(record_response, llm)
        receipt.update(
            observed_sdk_timeout=llm.timeout,
            observed_sdk_max_retries=llm.max_retries,
            observed_frequency_penalty=llm.frequency_penalty,
            native_first_response_parser_preserved=True,
        )
        write_json(output / "grpo_runtime.json", receipt)
        return llm

    def agent(*args, **kwargs):
        kwargs.update(
            message_compaction=False,
            max_history_items=None,
            use_judge=False,
            llm_timeout=config["model_call_timeout_s"] + 60,
            step_timeout=config["model_call_timeout_s"] + 120,
        )
        value = original_agent(*args, **kwargs)
        settings = value.settings
        assert not settings.message_compaction.enabled
        assert settings.max_history_items is None and settings.use_judge is False
        receipt.update(
            observed_compaction_enabled=settings.message_compaction.enabled,
            observed_max_history_items=settings.max_history_items,
            observed_llm_timeout=settings.llm_timeout,
            observed_step_timeout=settings.step_timeout,
        )
        write_json(output / "grpo_runtime.json", receipt)
        return value

    def chrome(executable, port, initial_url="about:blank", *, cancel_event=None):
        return original_chrome(
            config.get("browser_executable") or executable, port, initial_url=initial_url, cancel_event=cancel_event
        )

    native._build_llm = build
    native.Agent = agent
    native._start_chrome = chrome
    write_json(output / "grpo_runtime.json", receipt)
