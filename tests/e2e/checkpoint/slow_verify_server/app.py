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
"""Resources server for the checkpoint e2e suite whose ``/verify`` blocks while a flag file exists.

Its ``/verify`` is a ``wait`` step; ``replay_verify_server`` is the same server declared ``replay``.
Every verification appends a line to the log file, so a test can tell whether a restore re-ran it.
"""

import asyncio
import os
from pathlib import Path

from nemo_gym.server_runtime.base_resources_server import BaseVerifyRequest, BaseVerifyResponse
from resources_servers.example_single_tool_call.app import SimpleWeatherResourcesServer


class SlowVerifyResourcesServer(SimpleWeatherResourcesServer):
    checkpoint_verify = "wait"

    async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
        with open(os.environ["SLOW_VERIFY_LOG"], "a") as log:
            log.write("verify\n")
        while Path(os.environ["SLOW_VERIFY_FLAG"]).exists():
            await asyncio.sleep(0.05)
        return await super().verify(body)


if __name__ == "__main__":
    SlowVerifyResourcesServer.run_webserver()
