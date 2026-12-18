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
"""The Agentic-VBench training entry's subagent overlay is a session configuration the OpenCode harness accepts.

A harness-suite test: importing the harness module from a core test would count the whole harness in the core
coverage total.
"""

from pathlib import Path

from omegaconf import OmegaConf

from responses_api_agents.opencode_agent.app import _configured_subagents, _session_opencode_config_error


ROOT = Path(__file__).resolve().parents[3]
OVERLAY = ROOT / "environments/harbor/agentic_vbench_train/subagents.yaml"


def _overlay_opencode_config() -> dict:
    overlay = OmegaConf.to_container(OmegaConf.load(OVERLAY), resolve=True)
    return overlay["opencode_agent"]["responses_api_agents"]["opencode_agent"]["opencode_config"]


def test_the_subagent_overlay_defines_one_report_only_analyst_the_session_accepts() -> None:
    config = _overlay_opencode_config()
    assert _session_opencode_config_error(config) is None
    assert _configured_subagents(config) == ["analyst"]
    analyst = config["agent"]["analyst"]
    assert analyst["mode"] == "subagent"
    assert analyst["steps"] == 10
    # Depth one: the analyst may not delegate; everything else it inherits from the session's permission profile.
    assert analyst["permission"] == {"task": "deny"}
    assert "/workspace/output" in analyst["description"] and "/workspace/output" in analyst["prompt"]
    assert "model" not in analyst
    # The built-in subagents are hidden so the task tool offers the analyst alone.
    assert config["agent"]["general"] == {"disable": True}
    assert config["agent"]["explore"] == {"disable": True}


def test_the_subagent_overlay_leaves_the_session_configuration_otherwise_alone() -> None:
    overlay = OmegaConf.to_container(OmegaConf.load(OVERLAY), resolve=True)
    assert set(overlay) == {"opencode_agent"}
    harness = overlay["opencode_agent"]["responses_api_agents"]["opencode_agent"]
    assert set(harness) == {"opencode_config"}
    assert set(harness["opencode_config"]) == {"agent"}
