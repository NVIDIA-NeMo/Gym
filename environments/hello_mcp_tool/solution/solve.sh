#!/usr/bin/env bash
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
# The reference solution: `gym dataset validate` plays it with the oracle and expects reward 1.
# It does what the agent is asked to: call get_greeting over MCP, starting the server the way task.toml declares it,
# and save the greeting it returns. The image's python has the `mcp` package (environment/Dockerfile).
set -eu
python - <<'PY'
import asyncio
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server = StdioServerParameters(command="python", args=["/opt/hello-tools/server.py"])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool("get_greeting", {"name": "NeMo Gym"})
    if result.isError:
        raise SystemExit(f"get_greeting failed: {result.content}")
    Path("/workspace/tool-greeting.txt").write_text(result.content[0].text + "\n")


asyncio.run(main())
PY
