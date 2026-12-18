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
"""The Agentic-VBench entries' OpenClaw overlays are configurations the OpenClaw harness accepts.

A harness-suite test: importing the harness module from a core test would count the whole harness in the core
coverage total.
"""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from responses_api_agents.openclaw_agent.app import OpenClawAgentConfig
from responses_api_agents.openclaw_agent.setup_openclaw import DEFAULT_OPENCLAW_VERSION


ROOT = Path(__file__).resolve().parents[3]
SHIPPED = ROOT / "responses_api_agents/openclaw_agent/configs/openclaw_agent.yaml"
OVERLAYS = [
    ROOT / "environments/harbor/agentic_vbench/harbor_sandbox_openclaw.yaml",
    ROOT / "environments/harbor/agentic_vbench_train/harbor_train_openclaw.yaml",
]


def _harness_config(overlay: Path, **settings: int) -> OpenClawAgentConfig:
    merged = OmegaConf.merge(
        OmegaConf.load(SHIPPED), OmegaConf.load(overlay), {"policy_model_name": "policy", **settings}
    )
    block = OmegaConf.to_container(merged["openclaw_agent"]["responses_api_agents"]["openclaw_agent"], resolve=True)
    # The server's own keys, which the launcher fills in.
    return OpenClawAgentConfig(host="127.0.0.1", port=1, name="openclaw_agent", **block)


@pytest.mark.parametrize("overlay", OVERLAYS, ids=lambda path: path.name)
def test_the_overlay_over_the_shipped_config_is_an_openclaw_configuration_with_image_input(overlay: Path) -> None:
    config = _harness_config(overlay)
    # The prompt has no image, so only this key declares image input to the model.
    assert config.image_input is True
    assert config.openclaw_version == DEFAULT_OPENCLAW_VERSION
    # The benchmark overlay lets each task's own budget apply; the training overlay caps an episode at 1800 s.
    assert config.timeout == (10800 if overlay == OVERLAYS[0] else 1800)


def test_the_training_overlay_turns_capture_on_within_the_policy_budgets() -> None:
    config = _harness_config(OVERLAYS[1])
    assert config.token_id_capture is True
    assert (config.timeout, config.context_window, config.max_output_tokens) == (1800, 49152, 8192)
    tuned = _harness_config(OVERLAYS[1], agentic_vbench_context_tokens=65536, agentic_vbench_output_tokens=4096)
    assert (tuned.context_window, tuned.max_output_tokens) == (65536, 4096)
