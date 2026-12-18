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
"""SWE tool swap over the swemer_v1 resources server (entrypoint ``swemer_v1.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    ToolCallCountFields,
    tool_call_count_fields,
)
from resources_servers.swemer_v1.app import (
    SwemerV1ResourcesServer,
    SwemerV1ResourcesServerConfig,
    SwemerV1VerifyRequest,
    SwemerV1VerifyResponse,
)


class SweToolswapSwemerV1Config(SweToolswapConfigFields, SwemerV1ResourcesServerConfig):
    pass


class SweToolswapSwemerV1VerifyResponse(ToolCallCountFields, SwemerV1VerifyResponse):
    pass


class SweToolswapSwemerV1ResourcesServer(SweToolswapMixin, SwemerV1ResourcesServer):
    config: SweToolswapSwemerV1Config

    async def verify(self, request: Request, body: SwemerV1VerifyRequest) -> SweToolswapSwemerV1VerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapSwemerV1VerifyResponse.model_validate(result.model_dump() | tool_call_count_fields(body))


if __name__ == "__main__":
    SweToolswapSwemerV1ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapSwemerV1ResourcesServer.run_webserver()  # noqa: F401
