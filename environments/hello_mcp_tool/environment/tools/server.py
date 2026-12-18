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

"""Task-specific greeting tool served over MCP.

Each call is logged, so tests/test.sh can tell a greeting the tool returned from one the agent wrote by itself.
"""

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP


# Harnesses start this server inside the task sandbox, where tests/test.sh runs afterwards. /logs/agent is the
# sandbox folder for the agent's logs: writable by every user, and kept for the verifier.
CALLS_LOG = Path("/logs/agent/hello-tools-calls.jsonl")

mcp = FastMCP("hello-tools")


@mcp.tool()
def get_greeting(name: str) -> str:
    """Return a greeting for the supplied name."""

    CALLS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with CALLS_LOG.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"name": name}) + "\n")
    return f"Hello, {name}!"


if __name__ == "__main__":
    mcp.run()
