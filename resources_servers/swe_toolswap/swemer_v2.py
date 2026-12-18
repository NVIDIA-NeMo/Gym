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
"""SWE tool swap over the swemer_v2 resources server (entrypoint ``swemer_v2.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    ToolCallCountFields,
    tool_call_count_fields,
)
from resources_servers.swemer_v2.app import (
    SwemerV2ResourcesServer,
    SwemerV2ResourcesServerConfig,
    SwemerV2VerifyRequest,
    SwemerV2VerifyResponse,
)


class SweToolswapSwemerV2Config(SweToolswapConfigFields, SwemerV2ResourcesServerConfig):
    pass


class SweToolswapSwemerV2VerifyResponse(ToolCallCountFields, SwemerV2VerifyResponse):
    pass


class SweToolswapSwemerV2ResourcesServer(SweToolswapMixin, SwemerV2ResourcesServer):
    config: SweToolswapSwemerV2Config

    async def verify(self, request: Request, body: SwemerV2VerifyRequest) -> SweToolswapSwemerV2VerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapSwemerV2VerifyResponse.model_validate(result.model_dump() | tool_call_count_fields(body))


if __name__ == "__main__":
    SweToolswapSwemerV2ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapSwemerV2ResourcesServer.run_webserver()  # noqa: F401
