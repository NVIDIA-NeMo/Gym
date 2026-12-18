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
"""SWE tool swap over the swemer_oml resources server (entrypoint ``swemer_oml.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    ToolCallCountFields,
    tool_call_count_fields,
)
from resources_servers.swemer_oml.app import (
    SwemerOmlResourcesServer,
    SwemerOmlResourcesServerConfig,
    SwemerOmlVerifyRequest,
    SwemerOmlVerifyResponse,
)


class SweToolswapSwemerOmlConfig(SweToolswapConfigFields, SwemerOmlResourcesServerConfig):
    pass


class SweToolswapSwemerOmlVerifyResponse(ToolCallCountFields, SwemerOmlVerifyResponse):
    pass


class SweToolswapSwemerOmlResourcesServer(SweToolswapMixin, SwemerOmlResourcesServer):
    config: SweToolswapSwemerOmlConfig

    async def verify(self, request: Request, body: SwemerOmlVerifyRequest) -> SweToolswapSwemerOmlVerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapSwemerOmlVerifyResponse.model_validate(result.model_dump() | tool_call_count_fields(body))


if __name__ == "__main__":
    SweToolswapSwemerOmlResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapSwemerOmlResourcesServer.run_webserver()  # noqa: F401
