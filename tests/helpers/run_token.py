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

"""A real reply to a call that carried the run's token, for tests of what a server keeps of a call that failed."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
from aiohttp import web

from nemo_gym.core.run_token import RUN_TOKEN_HEADER


@asynccontextmanager
async def reply_to_a_call_with_the_run_token(
    token: str, status: int, body: Any, *, path: str = "/v1/responses"
) -> AsyncIterator[aiohttp.ClientResponse]:
    """A real aiohttp reply with ``status`` and the JSON ``body`` to a POST to ``path`` that sent ``token`` as the
    run's token. Every ServerClient call sends it, so the reply's request headers hold it, as here."""

    async def answer(request: web.Request) -> web.Response:
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_post(path, answer)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0][:2]
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"http://{host}:{port}{path}", json={}, headers={RUN_TOKEN_HEADER: token}
            ) as reply:
                yield reply
    finally:
        await runner.cleanup()
