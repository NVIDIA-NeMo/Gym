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

import pytest

from responses_api_agents.conversational_tool_use_scenario_generation import assets


@pytest.fixture(autouse=True)
def prepared_scenario_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts_dir = tmp_path / "scenario_prompts"
    prompts_dir.mkdir()
    (prompts_dir / "scenario_system.txt").write_text(
        "Policy: {domain_policy}\nScope: {policy_scope_instruction}",
        encoding="utf-8",
    )
    (prompts_dir / "scenario_user.txt").write_text(
        "Please create {scenario_count} different customer scenarios using {scenarios_schema}",
        encoding="utf-8",
    )
    monkeypatch.setattr(assets, "PROMPTS_DIR", prompts_dir)
