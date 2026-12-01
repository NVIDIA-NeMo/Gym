# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harness capture requirements reject incompatible training before inference."""

from copy import deepcopy
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

import nemo_gym.models.base_responses_api_model as base_model
from nemo_gym.core import NeMoGymChatCompletionCreateParamsNonStreaming, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models.token_capture import CaptureContext, reset_token_sink, set_token_sink
from responses_api_models.vllm_model.app import VLLMModel, _consume_capture_parent_requirement
from responses_api_models.vllm_model.tests.test_framework_context import make_capture_harness


@pytest.mark.parametrize("mode", [None, "fingerprint", "source_history"])
@pytest.mark.parametrize(
    "body_type", [NeMoGymChatCompletionCreateParamsNonStreaming, NeMoGymResponseCreateParamsNonStreaming]
)
@pytest.mark.parametrize("requirement", [None, "source_history", "fingerprint", "unknown"])
def test_internal_capture_requirement_is_validated_and_consumed(mode, body_type, requirement):
    kwargs = (
        {"messages": [{"role": "user", "content": "task"}]}
        if body_type is NeMoGymChatCompletionCreateParamsNonStreaming
        else {"input": "task"}
    )
    metadata = {"keep": "value"}
    if requirement is not None:
        metadata["ng_capture_parent_resolution"] = requirement
    body = body_type(**kwargs, metadata=metadata)
    token = (
        set_token_sink(
            CaptureContext(capture_key="owner", model_call_id="call", token_sink=None, parent_resolution_mode=mode)
        )
        if mode
        else None
    )
    try:
        rejected = (
            requirement not in (None, "source_history") or requirement == "source_history" and mode == "fingerprint"
        )
        if rejected:
            with pytest.raises(HTTPException) as error:
                _consume_capture_parent_requirement(body)
            assert error.value.status_code == 422
        else:
            _consume_capture_parent_requirement(body)
            assert body.metadata == {"keep": "value"}
    finally:
        if token is not None:
            reset_token_sink(token)


def test_internal_only_metadata_is_omitted_from_the_backend_body():
    body = NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[{"role": "user", "content": "task"}], metadata={"ng_capture_parent_resolution": "source_history"}
    )
    _consume_capture_parent_requirement(body)
    assert "metadata" not in body.model_dump(exclude_unset=True)
    assert body.messages == [{"role": "user", "content": "task"}]


@pytest.mark.parametrize("dialect", ["chat/completions", "responses"])
@pytest.mark.parametrize("mode", [None, "fingerprint", "source_history"])
@pytest.mark.parametrize("requirement", [None, "source_history", "unknown"])
def test_api_guard_precedes_parent_lookup_and_backend(monkeypatch, tmp_path, dialect, mode, requirement):
    harness = make_capture_harness(monkeypatch, tmp_path, parent_resolution_mode=mode or "source_history")
    resolve = AsyncMock(wraps=base_model.resolve_parent)
    monkeypatch.setattr(base_model, "resolve_parent", resolve)
    original_engine = VLLMModel._engine_chat_completion
    forwarded = []

    async def engine(self, client, transport_options, body_dict, *, summary):
        forwarded.append(deepcopy(body_dict))
        return await original_engine(self, client, transport_options, body_dict, summary=summary)

    monkeypatch.setattr(VLLMModel, "_engine_chat_completion", engine)
    body = {"messages" if dialect == "chat/completions" else "input": [{"role": "user", "content": "task"}]}
    if requirement is not None:
        body["metadata"] = {"ng_capture_parent_resolution": requirement}
    path = ("/ng-rollout/attempt/training-token-capture" if mode else "") + "/v1/" + dialect
    before = harness.manifest("attempt")
    rejected = requirement == "unknown" or requirement == "source_history" and mode == "fingerprint"
    try:
        response = harness.client.post(path, json=body)
        if rejected:
            assert response.status_code == 422, response.text
            assert not forwarded and not harness.worker_calls
            resolve.assert_not_awaited()
            assert harness.manifest("attempt") == before
            assert "source_history" in response.text
        else:
            assert response.status_code == 200, response.text
            assert len(forwarded) == 1
            assert "ng_capture_parent_resolution" not in (forwarded[0].get("metadata") or {})
            assert "metadata" not in forwarded[0]
            assert forwarded[0]["messages"] == [{"role": "user", "content": "task"}]
            assert resolve.await_count == int(mode is not None)
    finally:
        harness.client.close()
