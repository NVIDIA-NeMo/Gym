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
"""The configuration the harness conformance runner gives each episode."""

from pathlib import Path

import pytest
from scripts.harness_conformance.episode import _config
from scripts.harness_conformance.registry import HARNESSES

from nemo_gym.rollouts.model_calls import model_call_payloads_from_config


_PORTS = {"probe_agent": 1, "probe_environment": 2, "policy_model": 3, "probe_resources": 4}


@pytest.mark.parametrize("harness", sorted(HARNESSES))
def test_every_episode_keeps_model_call_requests_inline(tmp_path: Path, harness: str) -> None:
    """The summary-reuse and model-exchange checks read requests from the row, so the runner pins `inline` rather
    than inherit whatever default `model_call_payloads` has."""
    config = _config(harness, tmp_path, _PORTS, 30.0)

    assert config["model_call_payloads"] == "inline"
    assert model_call_payloads_from_config(config) == "inline"
