# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE tool swap over the swemer_oml resources server (entrypoint ``swemer_oml.py``)."""

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapMixin,
    UnofferedToolCallFields,
    unoffered_tool_call_fields,
)
from resources_servers.swemer_oml.app import (
    SwemerOmlResourcesServer,
    SwemerOmlResourcesServerConfig,
    SwemerOmlVerifyRequest,
    SwemerOmlVerifyResponse,
)


class SweToolswapSwemerOmlConfig(SweToolswapConfigFields, SwemerOmlResourcesServerConfig):
    pass


class SweToolswapSwemerOmlVerifyResponse(UnofferedToolCallFields, SwemerOmlVerifyResponse):
    pass


class SweToolswapSwemerOmlResourcesServer(SweToolswapMixin, SwemerOmlResourcesServer):
    config: SweToolswapSwemerOmlConfig

    async def verify(self, request: Request, body: SwemerOmlVerifyRequest) -> SweToolswapSwemerOmlVerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapSwemerOmlVerifyResponse.model_validate(
            result.model_dump() | unoffered_tool_call_fields(body)
        )


if __name__ == "__main__":
    SweToolswapSwemerOmlResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapSwemerOmlResourcesServer.run_webserver()  # noqa: F401
