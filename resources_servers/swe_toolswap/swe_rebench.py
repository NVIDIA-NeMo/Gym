# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE tool swap over the swe_rebench resources server (entrypoint ``swe_rebench.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_rebench.app import (
    SWERebenchResourcesServer,
    SWERebenchResourcesServerConfig,
    SWERebenchVerifyRequest,
    SWERebenchVerifyResponse,
)
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    UnofferedToolCallFields,
    unoffered_tool_call_fields,
)


class SweToolswapSweRebenchConfig(SweToolswapConfigFields, SWERebenchResourcesServerConfig):
    pass


class SweToolswapSweRebenchVerifyResponse(UnofferedToolCallFields, SWERebenchVerifyResponse):
    pass


class SweToolswapSweRebenchResourcesServer(SweToolswapMixin, SWERebenchResourcesServer):
    config: SweToolswapSweRebenchConfig

    async def verify(self, request: Request, body: SWERebenchVerifyRequest) -> SweToolswapSweRebenchVerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapSweRebenchVerifyResponse.model_validate(
            result.model_dump() | unoffered_tool_call_fields(body)
        )


if __name__ == "__main__":
    SweToolswapSweRebenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapSweRebenchResourcesServer.run_webserver()  # noqa: F401
