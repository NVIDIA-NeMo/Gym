# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise fingerprint and source-history capture after Hermes repairs a tool name."""

import pytest

from nemo_gym.client import NeMoGymAsyncOpenAI
from nemo_gym.models.token_capture import UNRESOLVED_PARENT_REASON, assistant_fingerprint
from responses_api_models.vllm_model.tests.test_framework_context import make_capture_harness


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
def test_tool_repair_keeps_original_sample_and_respects_capture_mode(monkeypatch, tmp_path, mode):
    harness = make_capture_harness(monkeypatch, tmp_path, parent_resolution_mode=mode)
    worker = NeMoGymAsyncOpenAI.create_chat_completion

    async def replies(client, **body):
        payload = await worker(client, **body)
        if len(harness.worker_calls) == 1:
            payload["choices"][0].update(
                finish_reason="tool_calls",
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "trmnl", "arguments": "{}"}}
                    ],
                },
            )
        return payload

    monkeypatch.setattr(NeMoGymAsyncOpenAI, "create_chat_completion", replies)
    path = "/ng-rollout/rollout/training-token-capture/v1/chat/completions"
    history = [{"role": "user", "content": "task"}]
    first = harness.client.post(path, json={"messages": history})
    assert first.status_code == 200, first.text
    message = first.json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "trmnl"
    original = {"type": "function_call", "call_id": "call-1", "name": "trmnl", "arguments": "{}"}
    assert harness.manifest("rollout").records[0].output_fingerprint == assistant_fingerprint([original])
    repaired = {
        **message,
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
    }
    second = harness.client.post(
        path, json={"messages": [*history, repaired, {"role": "tool", "tool_call_id": "call-1", "content": "done"}]}
    )
    manifest = harness.manifest("rollout")
    if mode == "source_history":
        assert second.status_code == 200, second.text
        assert len(manifest.records) == len(harness.worker_calls) == 2
        assert not manifest.failures and not manifest.pending_call_ids
        assert manifest.records[1].parent_call_id is None
        assert manifest.records[1].root_reason == "no_prefix_match"
    else:
        assert second.status_code == 200, second.text
        assert len(manifest.records) == 1 and len(harness.worker_calls) == 2
        assert any(failure.reason == UNRESOLVED_PARENT_REASON for failure in manifest.failures)
