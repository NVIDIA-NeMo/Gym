# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWE tool swap over the scale_swe resources server (entrypoint ``scale_swe.py``).

scale_swe seeds both an agent's ``/run`` and an episode session in ``_seed_session`` and grades in
``_verify(session_id, body, *, resources_session)``, so this entry hooks those instead of ``SweToolswapMixin``'s.
"""

from typing import Any

from fastapi import Request

from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.scale_swe.app import (
    ScaleSWEResourcesServer,
    ScaleSWEResourcesServerConfig,
    ScaleSWEVerifyRequest,
    ScaleSWEVerifyResponse,
)
from resources_servers.swe_toolswap.app import (
    SweToolswapConfigFields,
    SweToolswapCore,
    UnofferedToolCallFields,
    toolswap_row_params,
    unoffered_tool_call_fields,
)


class SweToolswapScaleSWEConfig(SweToolswapConfigFields, ScaleSWEResourcesServerConfig):
    pass


class SweToolswapScaleSWEVerifyResponse(UnofferedToolCallFields, ScaleSWEVerifyResponse):
    pass


class SweToolswapScaleSWEResourcesServer(SweToolswapCore, ScaleSWEResourcesServer):
    config: SweToolswapScaleSWEConfig

    async def _seed_session(self, session_id: str, body: Any, *args: Any, **kwargs: Any) -> Any:
        params = toolswap_row_params(body)
        response = await super()._seed_session(session_id, body, *args, **kwargs)
        await self._start_toolswap_session(session_id, params, body.workdir)
        return response

    async def _verify(
        self, session_id: str, body: ScaleSWEVerifyRequest, *, resources_session: bool
    ) -> ScaleSWEVerifyResponse:
        session = self._toolswap_sessions.pop(session_id, None)  # the grade stops the task sandbox
        return self._toolswap_mask(
            session, await super()._verify(session_id, body, resources_session=resources_session)
        )

    async def verify(self, request: Request, body: ScaleSWEVerifyRequest) -> SweToolswapScaleSWEVerifyResponse:
        result = await super().verify(request, body)
        return SweToolswapScaleSWEVerifyResponse.model_validate(result.model_dump() | unoffered_tool_call_fields(body))


if __name__ == "__main__":
    SweToolswapScaleSWEResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SweToolswapScaleSWEResourcesServer.run_webserver()  # noqa: F401
