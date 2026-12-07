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
"""This adapter's benchmark profile, seeded through HLE's Environment Server."""

import pytest

from nemo_gym.config import get_first_server_config_dict
from tests.session_harness_profiles import (
    HLE_ENVIRONMENT,
    REQUIRED_SETTING_VALUES,
    check_hle_seed,
    compose_profile_on_hle,
)


@pytest.mark.parametrize("transports", [None, ["direct_http"]], ids=["as_shipped", "direct_http_granted"])
async def test_hle_seed_reaches_the_environment_workspace_unless_a_direct_http_grant_is_required(
    transports: list[str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    await check_hle_seed("openclaw_agent", transports, monkeypatch)


def test_profile_restricts_the_sandbox_to_the_model_server(monkeypatch: pytest.MonkeyPatch) -> None:
    # HLE grades what the model knows, so the profile keeps the harness from looking answers up.
    config = compose_profile_on_hle("openclaw_agent", monkeypatch)
    settings = get_first_server_config_dict(config, "hle_equivalence_llm_judge_openclaw_agent")
    owner = get_first_server_config_dict(config, HLE_ENVIRONMENT)
    assert owner.sandbox_config.network == "model_only"
    assert owner.sandbox_config.model_server == "policy_model"
    # OpenClaw cannot download its runtime through that policy, so the profile requires one in the image.
    assert settings.sandbox_runtime_dir == REQUIRED_SETTING_VALUES["sandbox_runtime_dir"]


def test_profile_accepts_an_uploaded_runtime_in_place_of_one_in_the_image(monkeypatch: pytest.MonkeyPatch) -> None:
    # Under the profile's own instance name, where a setting the profile does not list is accepted.
    agent = "++openclaw_agent.responses_api_agents.openclaw_agent"
    upload = (f"{agent}.sandbox_runtime_upload=true", f"{agent}.sandbox_runtime_dir=null")

    settings = get_first_server_config_dict(
        compose_profile_on_hle("openclaw_agent", monkeypatch, required=False, cli_args=upload),
        "hle_equivalence_llm_judge_openclaw_agent",
    )

    assert settings.sandbox_runtime_upload is True and settings.sandbox_runtime_dir is None
    # The profile still requires a value for sandbox_runtime_dir, so the upload setting alone is not enough.
    with pytest.raises(
        ValueError, match=r"required config value\(s\) are unset[\s\S]*openclaw_agent\.sandbox_runtime_dir"
    ):
        compose_profile_on_hle("openclaw_agent", monkeypatch, required=False, cli_args=upload[:1])
