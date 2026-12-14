# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE tool swap over the swemer_v2 resources server (entrypoint ``swemer_v2.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    UnofferedToolCallFields,
    unoffered_tool_call_fields,
)
from resources_servers.swemer_v2.app import (
    SwemerV2ResourcesServer,
    SwemerV2ResourcesServerConfig,
    SwemerV2VerifyRequest,
    SwemerV2VerifyResponse,
)


class SweToolswapSwemerV2Config(SweToolswapConfigFields, SwemerV2ResourcesServerConfig):
    pass


class SweToolswapSwemerV2VerifyResponse(UnofferedToolCallFields, SwemerV2VerifyResponse):
    pass


class SweToolswapSwemerV2ResourcesServer(SweToolswapMixin, SwemerV2ResourcesServer):
    config: SweToolswapSwemerV2Config

    async def verify(self, request: Request, body: SwemerV2VerifyRequest) -> SweToolswapSwemerV2VerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapSwemerV2VerifyResponse.model_validate(result.model_dump() | unoffered_tool_call_fields(body))


if __name__ == "__main__":
    SweToolswapSwemerV2ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapSwemerV2ResourcesServer.run_webserver()  # noqa: F401
