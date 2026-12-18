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
"""Check component discovery without importing its runtime into the core suite."""

from pathlib import Path

from omegaconf import OmegaConf

from nemo_gym.cli import env


def test_agent_is_in_actual_all_components_discovery(monkeypatch):
    captured = []
    monkeypatch.setattr(env, "get_global_config_dict", lambda: OmegaConf.create({"setup_only": True}))
    monkeypatch.setattr(env, "_setup_all", lambda paths, *args: captured.extend(paths))
    env.test_all()
    assert Path("responses_api_agents/wildclawbench_agent") in captured
