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
"""Role attribution and framework-sampling checks on the actual gateway schemas."""

import hashlib
import json
import sys
from unittest.mock import MagicMock

import pytest
from starlette.requests import Request

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymChatCompletion, NeMoGymChatCompletionCreateParamsNonStreaming, rollout_context
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE
from responses_api_models.vllm_model import saas_v11 as module
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    # Production servers isolate releases in separate processes. A shared test
    # interpreter may already hold the other benchmark release.
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(RELEASE))
    configuration = {
        "saas_v11_bundle_root": str(tmp_path),
        "saas_v11_purpose": "grpo",
        "saas_training_capture_root": str(tmp_path),
    }
    monkeypatch.setattr(module, "get_global_config_dict", lambda: configuration)
    monkeypatch.setattr(module, "check_bundle", lambda root: {})
    (tmp_path / (hashlib.sha256(b"rollout-1").hexdigest() + ".request.json")).write_text(
        json.dumps(
            {
                "rollout_id": "rollout-1",
                "sampling": {"temperature": 1, "top_p": 1, "max_tokens": 16384},
            }
        )
    )
    observed = []

    async def upstream(self, request, body):
        observed.append(body)
        return NeMoGymChatCompletion.model_validate(
            {
                "id": "chatcmpl-served",
                "object": "chat.completion",
                "created": 1,
                "model": "policy",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "<think>Checked</think>Finished"},
                    }
                ],
            }
        )

    monkeypatch.setattr(VLLMModel, "chat_completions", upstream)
    config = VLLMModelConfig(
        host="127.0.0.1",
        port=1234,
        name="policy_model",
        entrypoint="saas_v11.py",
        base_url="http://localhost:9999/v1",
        api_key="EMPTY",
        model="policy",
        return_token_id_information=False,
        uses_reasoning_parser=True,
    )
    return module.SaasV11Model(config=config, server_client=MagicMock(spec=ServerClient)), observed


def request(role):
    return Request({"type": "http", "headers": [(b"x-saas-wrapper-role", role.encode())] if role else []})


def body(**overrides):
    return NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
        {
            "model": "policy",
            "messages": [{"role": "user", "content": "Complete task"}],
            "temperature": 1,
            "top_p": 1,
            "max_tokens": 16384,
            **overrides,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("role,reasoning", [("actor", True), ("launcher", False)])
async def test_gateway_roles_and_served_capture_identity(gateway, tmp_path, role, reasoning):
    server, observed = gateway
    with rollout_context("rollout-1"):
        response = await server.chat_completions(request(role), body())
    assert response.id == "chatcmpl-served"
    assert json.loads(observed[0].metadata["chat_template_kwargs"])["enable_thinking"] == reasoning
    call = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert call["response"]["id"] == call["capture_response"]["id"] == response.id
    assert call["wrapper_role"] == role and call["rollout_id"] == "rollout-1"
    assert call["capture_response"]["choices"][0]["message"]["content"] == "<think>Checked</think>Finished"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,overrides,correlated",
    [
        (None, {}, True),
        ("unknown", {}, True),
        ("actor", {"temperature": 0.6}, True),
        ("actor", {"top_p": 0.95}, True),
        ("actor", {"max_tokens": 16385}, True),
        ("actor", {}, False),
    ],
)
async def test_invalid_sampling_or_role_never_reaches_inference(gateway, role, overrides, correlated):
    server, observed = gateway
    with rollout_context("rollout-1" if correlated else None), pytest.raises(ValueError):
        await server.chat_completions(request(role), body(**overrides))
    assert not observed
