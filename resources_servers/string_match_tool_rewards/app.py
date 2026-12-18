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
"""Optional tool-reward schedule over the existing string_match verifier."""

from typing import ClassVar

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.opencode_multimodal_benchmarks.rewards import (
    ToolRewardEvidence,
    ToolRewardScoringConfig,
    ToolRewardVerifier,
    ToolRewardVerifyResponse,
)
from resources_servers.string_match.app import (
    StringMatchResourcesServer,
    StringMatchResourcesServerConfig,
    StringMatchVerifyRequest,
)


class ToolRewardConfig(ToolRewardScoringConfig, StringMatchResourcesServerConfig):
    pass


class ToolRewardVerifyRequest(ToolRewardEvidence, StringMatchVerifyRequest):
    pass


class ToolRewardServer(ToolRewardVerifier, StringMatchResourcesServer):
    config: ToolRewardConfig
    _answer_block_separator: ClassVar[str] = "\n"

    async def verify(self, body: ToolRewardVerifyRequest) -> ToolRewardVerifyResponse:
        return ToolRewardVerifyResponse.model_validate(await super().verify(body))


if __name__ == "__main__":
    ToolRewardServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ToolRewardServer.run_webserver()
