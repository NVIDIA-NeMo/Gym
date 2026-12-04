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

"""SWE-bench Pro v2 public task protocol."""

from fastapi import Request, Response

from nemo_gym.server_runtime import ResourcesSeedSessionRequest
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swebench_pro.app import SWEBenchProResourcesServer
from resources_servers.swebench_pro.models import SWEBenchProV2SeedSessionRequest, SWEBenchProV2VerifyRequest


class SWEBenchProV2ResourcesServer(SWEBenchProResourcesServer):
    async def seed_session(
        self, request: Request, body: SWEBenchProV2SeedSessionRequest | ResourcesSeedSessionRequest
    ) -> Response:
        return await super().seed_session(request, body)

    async def verify(self, request: Request, body: SWEBenchProV2VerifyRequest) -> Response:
        return await super().verify(request, body)


if __name__ == "__main__":
    SWEBenchProV2ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SWEBenchProV2ResourcesServer.run_webserver()
