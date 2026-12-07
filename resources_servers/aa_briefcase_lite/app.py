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

"""AA-Briefcase-Lite uses the GDPVal workspace protocol and its own verifier."""

from typing import Any

from fastapi import HTTPException, Request, Response

from nemo_gym.server_runtime.workspace_sessions import forward_workspace_session
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.aa_briefcase_lite.models import AABriefcaseLiteVerifyRequest
from resources_servers.gdpval.app import GDPValResourcesServer


class AABriefcaseLiteResourcesServer(GDPValResourcesServer):
    async def web_search(self, body: Any) -> str:
        raise HTTPException(status_code=404, detail="AA-Briefcase-Lite offers no web tools")

    async def fetch_web_page(self, body: Any) -> str:
        raise HTTPException(status_code=404, detail="AA-Briefcase-Lite offers no web tools")

    async def verify(self, request: Request, body: AABriefcaseLiteVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    AABriefcaseLiteResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AABriefcaseLiteResourcesServer.run_webserver()
