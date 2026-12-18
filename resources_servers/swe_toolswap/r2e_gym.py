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
"""SWE tool swap over the r2e_gym resources server (entrypoint ``r2e_gym.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.r2e_gym.app import (
    R2EGymResourcesServer,
    R2EGymResourcesServerConfig,
    R2EGymVerifyRequest,
    R2EGymVerifyResponse,
)
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    ToolCallCountFields,
    tool_call_count_fields,
)


class SweToolswapR2EGymConfig(SweToolswapConfigFields, R2EGymResourcesServerConfig):
    pass


class SweToolswapR2EGymVerifyResponse(ToolCallCountFields, R2EGymVerifyResponse):
    pass


class SweToolswapR2EGymResourcesServer(SweToolswapMixin, R2EGymResourcesServer):
    config: SweToolswapR2EGymConfig

    async def verify(self, request: Request, body: R2EGymVerifyRequest) -> SweToolswapR2EGymVerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapR2EGymVerifyResponse.model_validate(result.model_dump() | tool_call_count_fields(body))


if __name__ == "__main__":
    SweToolswapR2EGymResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapR2EGymResourcesServer.run_webserver()  # noqa: F401
