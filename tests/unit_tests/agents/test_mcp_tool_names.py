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
"""Harness names of MCP tools resolve to the session's MCP server and the tool's own name."""

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from nemo_gym.agents.mcp_tool_names import MCPToolIdentity, MCPToolNaming, name_mcp_tool_calls
from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


CLAUDE_CODE = MCPToolNaming(prefix="mcp__", separator="__", unsafe=r"[^A-Za-z0-9_-]")
OPENCLAW = MCPToolNaming(separator="__")
# The naming of the Hermes release that issue 2668 reproduced with: one underscore everywhere.
OLD_HERMES = MCPToolNaming(prefix="mcp_", separator="_", unsafe=r"[^A-Za-z0-9_]")

SERVER = "workplace_assistant"
TOOL = "email_reply_email"


def _response(names: list[str]) -> NeMoGymResponse:
    calls = [
        {"type": "function_call", "name": name, "arguments": "{}", "call_id": f"c{i}"} for i, name in enumerate(names)
    ]
    message = {
        "type": "message",
        "id": "m",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "mcp_workplace_assistant_email_reply_email", "annotations": []}],
    }
    return NeMoGymResponse.model_validate(
        {
            "id": "resp_x",
            "created_at": 0.0,
            "model": "m",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [*calls, message],
        }
    )


@pytest.mark.parametrize(
    "naming, emitted",
    [
        (CLAUDE_CODE, "mcp__workplace_assistant__email_reply_email"),
        (OPENCLAW, "workplace_assistant__email_reply_email"),
        (OLD_HERMES, "mcp_workplace_assistant_email_reply_email"),
    ],
)
def test_each_naming_resolves_to_the_same_server_and_tool(naming: MCPToolNaming, emitted: str) -> None:
    identity = naming.resolve(emitted, [SERVER])
    assert identity == MCPToolIdentity(server=SERVER, tool=TOOL)
    assert identity.gym_name == "mcp__workplace_assistant__email_reply_email"


def test_underscores_resolve_by_the_configured_servers_not_by_position() -> None:
    # Every "_" is a place a pattern could cut this name; the session's servers decide.
    emitted = "mcp_workplace_assistant_email_reply_email"
    assert OLD_HERMES.resolve(emitted, ["workplace"]) == MCPToolIdentity("workplace", "assistant_email_reply_email")
    assert OLD_HERMES.resolve(emitted, ["workplace_assistant_email"]) == MCPToolIdentity(
        "workplace_assistant_email", "reply_email"
    )
    # A server whose name extends another's keeps its own tools, in either order.
    for servers in (["workplace", SERVER], [SERVER, "workplace"]):
        assert OLD_HERMES.resolve(emitted, servers) == MCPToolIdentity(SERVER, TOOL)
    assert OPENCLAW.resolve("store_b__append", ["store", "store_b"]) == MCPToolIdentity("store_b", "append")
    assert OPENCLAW.resolve("store__b__append", ["store", "store_b"]) == MCPToolIdentity("store", "b__append")
    # A tool name that holds the separator stays whole.
    assert CLAUDE_CODE.resolve("mcp__store__ns__tool", ["store"]) == MCPToolIdentity("store", "ns__tool")


def test_a_rewritten_server_name_resolves_to_the_configured_one() -> None:
    assert CLAUDE_CODE.resolve("mcp__my-store_v1__append", ["my-store.v1"]) == MCPToolIdentity("my-store.v1", "append")
    assert OLD_HERMES.resolve("mcp_my_store_v1_append", ["my-store.v1"]) == MCPToolIdentity("my-store.v1", "append")


@pytest.mark.parametrize(
    "naming, name",
    [
        (OPENCLAW, "exec"),
        (OPENCLAW, "sessions__list"),
        (OPENCLAW, "workplace_assistant__"),
        (OLD_HERMES, "terminal"),
        (OLD_HERMES, "mcp_other_get"),
        (CLAUDE_CODE, "Bash"),
        (CLAUDE_CODE, "mcp__other__get"),
        (CLAUDE_CODE, "workplace_assistant__email_reply_email"),
    ],
)
def test_tools_of_no_configured_server_do_not_resolve(naming: MCPToolNaming, name: str) -> None:
    assert naming.resolve(name, [SERVER]) is None
    assert naming.resolve(name, []) is None


def test_name_mcp_tool_calls_renames_only_resolved_function_calls() -> None:
    response = _response(["mcp_workplace_assistant_email_reply_email", "terminal", "mcp_other_get"])
    name_mcp_tool_calls(response.output, OLD_HERMES, [SERVER])
    assert [item.name for item in response.output if item.type == "function_call"] == [
        "mcp__workplace_assistant__email_reply_email",
        "terminal",
        "mcp_other_get",
    ]
    # Text that reads like a tool name is not a call.
    assert response.output[-1].content[0].text == "mcp_workplace_assistant_email_reply_email"

    untouched = _response(["workplace_assistant__email_reply_email"])
    name_mcp_tool_calls(untouched.output, OPENCLAW, [])
    assert untouched.output[0].name == "workplace_assistant__email_reply_email"


class _ReplyBody(BaseModel):
    email_id: str


class _Workplace(SimpleResourcesServer):
    """A verifier that compares tool names literally against its own vocabulary."""

    async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
        names = [item.name for item in body.response.output if item.type == "function_call"]
        return BaseVerifyResponse(**body.model_dump(), reward=float(names == [TOOL, "exec"]))

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post(f"/{TOOL}")
        async def email_reply_email(body: _ReplyBody, request: Request) -> dict[str, str]:
            return {"replied": body.email_id}

        return app


@pytest.mark.parametrize(
    "naming, emitted",
    [
        (CLAUDE_CODE, "mcp__workplace_assistant__email_reply_email"),
        (OPENCLAW, "workplace_assistant__email_reply_email"),
        (OLD_HERMES, "mcp_workplace_assistant_email_reply_email"),
    ],
)
def test_a_literal_verifier_scores_every_harness_naming_the_same(naming: MCPToolNaming, emitted: str) -> None:
    pytest.importorskip("mcp")
    from nemo_gym.server_runtime.mcp_auto_exposure import maybe_auto_expose

    config = BaseResourcesServerConfig(host="", port=0, entrypoint="", name=SERVER, expose_tools_over_mcp=True)
    server = _Workplace(config=config, server_client=MagicMock(spec=ServerClient))
    app = server.setup_webserver()
    maybe_auto_expose(server, app)

    def reward(client: TestClient, response: NeMoGymResponse) -> float:
        body = {
            "responses_create_params": {"input": [{"role": "user", "content": "x"}]},
            "response": response.model_dump(mode="json"),
        }
        verified = client.post("/verify", json=body)
        assert verified.status_code == 200, verified.text
        return verified.json()["reward"]

    as_emitted = _response([emitted, "exec"])
    named = _response([emitted, "exec"])
    name_mcp_tool_calls(named.output, naming, [SERVER])

    with TestClient(app) as client:
        assert reward(client, named) == 1.0
        # Without the adapter's renaming, only Claude Code's naming is one the resources server strips.
        assert reward(client, as_emitted) == (1.0 if naming is CLAUDE_CODE else 0.0)
