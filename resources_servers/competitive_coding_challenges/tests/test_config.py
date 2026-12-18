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
"""The CCC config and the IOI benchmarks that inherit it verify every submission in a provider sandbox.

The configs are resolved through the real config parser, so a benchmark-level override that drops the
sandbox settings, or a default that no longer fits the sandbox, fails here rather than at server start.
"""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from resources_servers.competitive_coding_challenges.app import CompetitiveCodingChallengesResourcesServerConfig


REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATHS = {
    "competitive_coding_challenges_resources_server": REPO_ROOT
    / "resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml",
    "ioi_resources_server": REPO_ROOT / "benchmarks/ioi/config.yaml",
    "ioi26_resources_server": REPO_ROOT / "benchmarks/ioi26/config.yaml",
}


def _resolved_server_config(server_instance: str) -> dict:
    resolved = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                OmegaConf.load(CONFIG_PATHS[server_instance]),
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    server_config = resolved[server_instance].resources_servers.competitive_coding_challenges
    return OmegaConf.to_container(server_config, resolve=True)


@pytest.mark.parametrize("server_instance", list(CONFIG_PATHS))
def test_configs_verify_in_a_provider_sandbox(monkeypatch: pytest.MonkeyPatch, server_instance: str) -> None:
    monkeypatch.setenv("CCC_SANDBOX_IMAGE", "ccc-verifier:test")

    server_config = _resolved_server_config(server_instance)
    config = CompetitiveCodingChallengesResourcesServerConfig.model_validate(
        {**server_config, "host": "127.0.0.1", "port": 8080, "name": server_instance}
    )

    assert config.sandbox_provider == "sandbox"
    assert config.sandbox_config.image == "ccc-verifier:test"
    assert config.test_batch_size <= config.sandbox_config.resources.cpu


@pytest.mark.parametrize("server_instance", list(CONFIG_PATHS))
def test_configs_without_a_sandbox_image_fail_validation(
    monkeypatch: pytest.MonkeyPatch, server_instance: str
) -> None:
    monkeypatch.delenv("CCC_SANDBOX_IMAGE", raising=False)

    server_config = _resolved_server_config(server_instance)
    with pytest.raises(ValueError, match="sandbox_config.image is required"):
        CompetitiveCodingChallengesResourcesServerConfig.model_validate(
            {**server_config, "host": "127.0.0.1", "port": 8080, "name": server_instance}
        )
