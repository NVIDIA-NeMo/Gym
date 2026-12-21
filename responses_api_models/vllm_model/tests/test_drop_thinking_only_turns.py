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
"""``drop_thinking_only_turns`` on the model server: the option reaches the converter and needs thinking blocks."""

from typing import Any
from unittest.mock import MagicMock

from pytest import raises

from nemo_gym.client import ServerClient
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


def _config(**kwargs: Any) -> VLLMModelConfig:
    return VLLMModelConfig(
        host="0.0.0.0",
        port=8081,
        base_url="http://api.openai.com/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy_model",
        entrypoint="",
        name="policy",
        return_token_id_information=False,
        uses_reasoning_parser=True,
        **kwargs,
    )


def test_the_option_is_off_by_default_and_reaches_the_converter_when_set() -> None:
    client = MagicMock(spec=ServerClient, global_config_dict={})
    assert VLLMModel(config=_config(), server_client=client).get_converter().drop_thinking_only_turns is False
    server = VLLMModel(
        config=_config(preserve_thinking_blocks=True, drop_thinking_only_turns=True), server_client=client
    )
    converter = server.get_converter()
    assert converter.drop_thinking_only_turns is True
    assert converter.preserve_thinking_blocks is True


def test_the_option_needs_preserve_thinking_blocks() -> None:
    with raises(ValueError, match="drop_thinking_only_turns requires preserve_thinking_blocks=true"):
        _config(drop_thinking_only_turns=True)
