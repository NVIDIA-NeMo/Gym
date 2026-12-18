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
"""BabyVision's Pi config is a configuration the Pi harness accepts, and the harness takes the benchmark's rows.

A harness-suite test: importing the harness module from a core test would count the whole harness in the core
coverage total.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.pi_agent.app import PiAgent, PiAgentConfig


ROOT = Path(__file__).resolve().parents[3]
AGENT = "visual_coding_pi_agent"


def test_the_benchmark_s_pi_agent_takes_its_rows() -> None:
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {
                    "config_paths": [str(ROOT / "benchmarks/babyvision_opencode/pi.yaml")],
                    # The deployment names the Pi runtime of its sandbox image.
                    AGENT: {"responses_api_agents": {"pi_agent": {"sandbox_runtime_dir": "/opt/pi-runtime"}}},
                },
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = config
    block = OmegaConf.to_container(config[AGENT]["responses_api_agents"]["pi_agent"], resolve=True)
    agent = PiAgent(config=PiAgentConfig(name=AGENT, **block), server_client=client)

    # The example rows that are BabyVision tasks in prepare.py's format stand in for the prepared file.
    examples = (ROOT / "resources_servers/visual_coding_opencode/data/example.jsonl").read_text().splitlines()[-2:]
    for line in examples:
        body = NeMoGymResponseCreateParamsNonStreaming.model_validate(json.loads(line)["responses_create_params"])
        _, media = agent._validate_request(body)
        # The row's image, which the agent writes into the sandbox and attaches.
        assert len(media) == 1
