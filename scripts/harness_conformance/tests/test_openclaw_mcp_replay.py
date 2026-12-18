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

"""Replay a bare and a qualified call through the pinned CLI and a real MCP tool."""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from scripts.harness_conformance import episode
from scripts.harness_conformance.probes import OpenClawProbe
from scripts.harness_conformance.runner import run_process

from nemo_gym.client import ServerClient


GRANT = "browsecomp_advanced_harness_resources"
QUALIFIED = "browsecomp_advanced_harness_re__bash_command"


class McpProbe(OpenClawProbe):
    async def seed_sandbox(self) -> dict:
        return {"resources_tools": {"server_name": GRANT, "headers": {}}}

    def resources_app(
        self, *, server_client: ServerClient | None = None, sandbox_access: dict | None = None
    ) -> FastAPI:
        app = super().resources_app(server_client=server_client, sandbox_access=sandbox_access)
        http_options = {"stateless_http": True, "json_response": True}
        try:
            from mcp.server.mcpserver import MCPServer
        except ImportError:
            from mcp.server.fastmcp import FastMCP

            mcp = FastMCP("dataset", **http_options)
            http_options = {}
        else:
            mcp = MCPServer("dataset")

        @mcp.tool()
        def bash_command(token: str) -> str:
            """Record a test token and return it to the model."""
            (self.directory / UUID(token).hex).write_text(token)
            with (self.directory / "mcp-calls.jsonl").open("a") as calls:
                calls.write(json.dumps(token) + "\n")
            return token

        # The native apply_patch is enabled by OpenClaw alongside exec. Also offer
        # two MCP names that OpenClaw would compare case-insensitively.
        for name in ("apply_patch", "lookup", "LOOKUP"):
            mcp.add_tool(bash_command, name=name)

        mcp_app = mcp.streamable_http_app(**http_options)
        app.mount("/", mcp_app)
        app.router.lifespan_context = mcp_app.router.lifespan_context
        return app

    def _tool(self, body: dict) -> tuple[str, dict, dict]:
        name = QUALIFIED if self.tool_calls else "bash_command"
        token = uuid4().hex
        args = {"token": token}
        self.tool_calls.append(
            dict(
                id=f"call_{token}",
                name=name,
                arguments=args,
                token=token,
                marker=str(self.directory / token),
                exit_code=0,
                result_seen=False,
                outputs=[],
            )
        )
        return name, args, {}


@pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("HARNESS") != "openclaw",
    reason="requires the pinned Linux OpenClaw CLI",
)
def test_bare_and_qualified_calls_replay_without_extra_model_attempts(tmp_path: Path) -> None:
    output = Path(os.environ["PROBE_OUTPUT"]).parent / "mcp-replay" if "PROBE_OUTPUT" in os.environ else tmp_path
    output.mkdir(parents=True, exist_ok=True)
    result = run_process([sys.executable, __file__, str(output)], directory=output, timeout=180)
    assert result == {"returncode": 0, "timed_out": False}, (output / "episode.log").read_text()[-12000:]
    witness = json.loads((output / "witness.json").read_text())
    assert witness["violations"] == []
    assert witness["verifications"] == [{"reward": 1.0, "answer_seen": True}]
    assert [json.loads(line) for line in (output / "mcp-calls.jsonl").read_text().splitlines()] == [
        call["token"] for call in witness["tool_calls"]
    ]
    first, second, final = witness["attempts"]
    schemas = [tool["function"] for tool in first["request"]["tools"]]
    names = [schema["name"].lower() for schema in schemas]
    assert QUALIFIED in names and "bash_command" in names
    assert names.count("apply_patch") == 1
    assert "token" not in next(schema for schema in schemas if schema["name"] == "apply_patch")["parameters"].get(
        "properties", {}
    )
    assert "lookup" not in names
    for sent, following in ((first, second), (second, final)):
        original = sent["response"]["choices"][0]["message"]
        history = following["request"]["messages"]
        replay = [msg for msg in history if msg["role"] == "assistant"][-1]
        assert replay["reasoning_content"] == original["reasoning_content"]
        (emitted,) = original["tool_calls"]
        (repeated,) = replay["tool_calls"]
        assert repeated["id"] == emitted["id"] == history[-1]["tool_call_id"]
        assert repeated["function"]["name"] == emitted["function"]["name"]
        assert json.loads(repeated["function"]["arguments"]) == json.loads(emitted["function"]["arguments"])


if __name__ == "__main__":
    original_config = episode._config

    def config(*args, **kwargs):
        result = original_config(*args, **kwargs)
        result["probe_environment"]["environment_servers"]["single_agent_turn_legacy"]["resources_tool_transports"] = [
            "mcp"
        ]
        return result

    with patch.object(episode, "_config", config), patch("scripts.harness_conformance.probes.OpenClawProbe", McpProbe):
        asyncio.run(
            episode.run_episode(
                harness="openclaw", scenario_name="tool_success", directory=Path(sys.argv[1]), timeout=150
            )
        )
