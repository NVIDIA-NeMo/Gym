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
"""ViBench episodes with environment-owned build and browser grading workspaces."""

from fastapi import FastAPI

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.vibench.grading import VibenchGradingConfig, register_vibench_grading


class VibenchEnvironmentConfig(SingleAgentTurnLegacyEnvironmentServerConfig):
    grading: VibenchGradingConfig


class VibenchEnvironment(SingleAgentTurnLegacyEnvironmentServer):
    config: VibenchEnvironmentConfig

    def setup_webserver(self) -> FastAPI:
        return register_vibench_grading(super().setup_webserver(), self.config.grading, self.server_client)


if __name__ == "__main__":
    VibenchEnvironment.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = VibenchEnvironment.run_webserver()
