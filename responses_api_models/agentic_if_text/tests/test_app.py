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
import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from resources_servers.agentic_if_realworld.benchmark.core import Dataset
from resources_servers.agentic_if_realworld.benchmark.synthetic import create
from responses_api_models.agentic_if_text import app


@pytest.mark.parametrize("reported", [None, {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}])
@pytest.mark.parametrize("reasoning_effort", [None, "medium", "high", "max"])
def test_adapter_preserves_usage_and_does_not_invent_missing_counts(tmp_path, monkeypatch, reported, reasoning_effort):
    create(tmp_path / "data")
    dataset = Dataset(tmp_path / "data", synthetic=True)
    body = NeMoGymResponseCreateParamsNonStreaming(
        input=dataset.request("synthetic")["messages"],
        temperature=0.7,
        max_output_tokens=32768,
        metadata={"seed": "17", "receipt_id": "a" * 64},
    )
    requests = []

    async def generate(request, **kwargs):
        requests.append(request)
        return {
            "response": {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK."}}],
                "usage": reported,
            }
        }

    monkeypatch.setattr(app, "wire_call", generate)
    monkeypatch.setenv("SYNTHETIC", "synthetic")
    # The real config: an effort it does not accept fails here, before any request.
    model = app.TextModel.model_construct(
        config=app.TextModelConfig(
            host="",
            port=0,
            name="policy_model",
            entrypoint="app.py",
            model="synthetic-policy",
            endpoint="http://synthetic.invalid",
            api_key_env="SYNTHETIC",
            receipt_dir=str(tmp_path / "receipts"),
            reasoning_effort=reasoning_effort,
        )
    )
    result = asyncio.run(model.responses(body))
    assert result.output_text == "OK."
    assert requests[0]["messages"] == dataset.request("synthetic")["messages"]
    assert requests[0]["stream_options"] == {"include_usage": True}
    if reasoning_effort is None:
        assert "chat_template_kwargs" not in requests[0]
    else:
        assert requests[0]["chat_template_kwargs"] == {"reasoning_effort": reasoning_effort}
    assert requests[0]["temperature"] == 0.7 and "top_p" not in requests[0]
    if reported is None:
        assert result.usage is None
    else:
        assert result.usage.input_tokens == 10 and result.usage.output_tokens == 2
        assert result.usage.output_tokens_details.reasoning_tokens is None
    body.instructions = "injected instruction"
    with pytest.raises(ValueError, match="additional prompt"):
        asyncio.run(model.responses(body))
    assert len(requests) == 1


def test_config_refuses_an_effort_the_benchmark_does_not_run(tmp_path):
    with pytest.raises(ValidationError, match="reasoning_effort"):
        app.TextModelConfig(
            host="",
            port=0,
            name="policy_model",
            entrypoint="app.py",
            model="synthetic-policy",
            endpoint="http://synthetic.invalid",
            receipt_dir=str(tmp_path / "receipts"),
            reasoning_effort="low",
        )


def test_adapter_refuses_to_start_without_its_key(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNTHETIC_MISSING_KEY", raising=False)
    config = SimpleNamespace(
        model="synthetic-policy",
        endpoint="http://synthetic.invalid",
        api_key_env="SYNTHETIC_MISSING_KEY",
        receipt_dir=str(tmp_path / "receipts"),
    )
    # Construction must succeed so a dry run (which never serves) needs no secret.
    model = app.TextModel.model_construct(config=config)
    with pytest.raises(ValueError, match="SYNTHETIC_MISSING_KEY is not set"):
        model.setup_webserver()


def test_forwarding_the_effort_of_a_messages_request_is_refused(tmp_path):
    # The adapter builds each request from its own settings, so the forwarded effort would be dropped silently.
    with pytest.raises(ValueError, match="forward_anthropic_reasoning_effort is not supported"):
        app.TextModelConfig(
            host="",
            port=0,
            name="policy_model",
            entrypoint="app.py",
            endpoint="http://synthetic.invalid",
            model="synthetic-policy",
            receipt_dir=str(tmp_path / "receipts"),
            forward_anthropic_reasoning_effort=True,
        )
