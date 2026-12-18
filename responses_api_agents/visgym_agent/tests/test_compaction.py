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

from pathlib import Path

from responses_api_agents.visgym_agent.app import TextActionAgent, TextActionAgentConfig, TextActionAgentRunRequest
from responses_api_agents.visgym_agent.tests.visual_context_contract import VisualContextContract


class TestCompaction(VisualContextContract):
    agent_type = TextActionAgent
    config_type = TextActionAgentConfig
    request_type = TextActionAgentRunRequest
    component = "visgym_agent"
    overlay_path = Path(__file__).parents[1] / "configs/first_last_two.yaml"
