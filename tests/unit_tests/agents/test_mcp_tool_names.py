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

import json
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from nemo_gym.agents.mcp_tool_names import (
    MCPToolIdentity,
    MCPToolNaming,
    SessionMCPToolNames,
    record_mcp_tool_identities,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.mcp_tool_identities import (
    MCP_TOOL_IDENTITIES_METADATA_KEY,
    MCP_TOOL_NAME_PREFIXES_METADATA_KEY,
    match_mcp_tool_name,
    recorded_mcp_tool_identities,
    recorded_mcp_tool_name_prefixes,
    unresolved_mcp_tool_names,
)
from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)


CLAUDE_CODE = MCPToolNaming(prefix="mcp__", separator="__", unsafe=r"[^A-Za-z0-9_-]")
OPENCLAW = MCPToolNaming(separator="__", max_length=64)
OPENCODE = MCPToolNaming(separator="_", unsafe=r"[^a-zA-Z0-9_-]")
# The naming of the Hermes release that issue 2668 reproduced with: one underscore everywhere.
OLD_HERMES = MCPToolNaming(prefix="mcp_", separator="_", unsafe=r"[^A-Za-z0-9_]")

SERVER = "workplace_assistant"
TOOL = "email_reply_email"
EMITTED = [
    (CLAUDE_CODE, "mcp__workplace_assistant__email_reply_email"),
    (OPENCLAW, "workplace_assistant__email_reply_email"),
    (OPENCODE, "workplace_assistant_email_reply_email"),
    (OLD_HERMES, "mcp_workplace_assistant_email_reply_email"),
]


def _response(names: list[str], metadata: dict[str, str] | None = None) -> NeMoGymResponse:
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
            "metadata": metadata,
        }
    )


@pytest.mark.parametrize("naming, emitted", EMITTED)
def test_each_naming_resolves_to_the_same_server_and_tool(naming: MCPToolNaming, emitted: str) -> None:
    assert naming.resolve(emitted, [SERVER]) == MCPToolIdentity(server=SERVER, tool=TOOL)


def test_underscores_resolve_by_the_configured_servers_not_by_position() -> None:
    # Every "_" is a place a pattern could cut this name; the session's servers decide.
    emitted = "mcp_workplace_assistant_email_reply_email"
    assert OLD_HERMES.resolve(emitted, ["workplace"]) == MCPToolIdentity("workplace", "assistant_email_reply_email")
    assert OLD_HERMES.resolve(emitted, ["workplace_assistant_email"]) == MCPToolIdentity(
        "workplace_assistant_email", "reply_email"
    )
    # A server whose name extends another's keeps its own tools, in either order.
    for servers in (["store", "store_b"], ["store_b", "store"]):
        assert OPENCLAW.resolve("store_b__append", servers) == MCPToolIdentity("store_b", "append")
        assert OPENCLAW.resolve("store__b__append", servers) == MCPToolIdentity("store", "b__append")
    # A tool name that holds the separator stays whole.
    assert CLAUDE_CODE.resolve("mcp__store__ns__tool", ["store"]) == MCPToolIdentity("store", "ns__tool")


def test_a_rewritten_server_name_resolves_to_the_configured_one() -> None:
    assert CLAUDE_CODE.resolve("mcp__my-store_v1__append", ["my-store.v1"]) == MCPToolIdentity("my-store.v1", "append")
    assert OPENCODE.resolve("my-store_v1_append", ["my-store.v1"]) == MCPToolIdentity("my-store.v1", "append")


def test_a_name_two_servers_could_have_produced_is_not_resolved() -> None:
    # "company" serving "files_list" and "company_files" serving "list" share one name under a "_" separator.
    for servers in (["company", "company_files"], ["company_files", "company"]):
        assert OPENCODE.resolve("company_files_list", servers) is None
        assert OPENCODE.resolve("company_list", servers) == MCPToolIdentity("company", "list")
    # Two servers the harness writes alike: the answer must not depend on the order they were granted in.
    for servers in (["a.b", "a_b"], ["a_b", "a.b"]):
        assert CLAUDE_CODE.resolve("mcp__a_b__append", servers) is None


def test_a_name_the_harness_may_have_cut_is_not_resolved() -> None:
    assert OPENCLAW.resolve("store__" + "t" * 56, ["store"]) == MCPToolIdentity("store", "t" * 56)
    assert OPENCLAW.resolve("store__" + "t" * 57, ["store"]) is None


def test_written_servers_follows_the_harness_own_mapping() -> None:
    naming = MCPToolNaming(separator="__", written_servers=lambda servers: {s: s.upper() for s in servers})
    assert naming.resolve("STORE__append", ["store"]) == MCPToolIdentity("store", "append")
    assert naming.resolve("store__append", ["store"]) is None


@pytest.mark.parametrize(
    "naming, name",
    [
        (OPENCLAW, "exec"),
        (OPENCLAW, "sessions__list"),
        (OPENCLAW, "workplace_assistant__"),
        (OPENCODE, "bash"),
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


def test_recording_keeps_the_emitted_names_and_adds_their_identities() -> None:
    emitted = ["mcp_workplace_assistant_email_reply_email", "terminal", "mcp_other_get"]
    response = _response([*emitted, emitted[0]], metadata={"harness_execution": "sandbox"})
    record_mcp_tool_identities(response, OLD_HERMES, [SERVER])
    assert [item.name for item in response.output if item.type == "function_call"] == [*emitted, emitted[0]]
    assert response.metadata["harness_execution"] == "sandbox"
    assert json.loads(response.metadata[MCP_TOOL_IDENTITIES_METADATA_KEY]) == {emitted[0]: [SERVER, TOOL]}
    assert recorded_mcp_tool_identities(response) == {emitted[0]: (SERVER, TOOL)}
    # The record survives the JSON a rollout is stored as.
    stored = NeMoGymResponse.model_validate(response.model_dump(mode="json"))
    assert recorded_mcp_tool_identities(stored) == {emitted[0]: (SERVER, TOOL)}


def test_a_response_without_mcp_calls_records_no_identity() -> None:
    # A session with MCP servers records their prefixes alone; one without them leaves the response as it is.
    response = _response(["terminal"])
    record_mcp_tool_identities(response, OPENCLAW, [SERVER])
    assert list(response.metadata) == [MCP_TOOL_NAME_PREFIXES_METADATA_KEY]
    assert recorded_mcp_tool_identities(response) == {}

    response = _response(["workplace_assistant__email_reply_email"])
    record_mcp_tool_identities(response, OPENCLAW, [])
    assert response.metadata is None
    assert recorded_mcp_tool_identities(response) == {}


def test_names_of_the_sessions_servers_that_do_not_resolve_are_recorded_as_unresolved() -> None:
    """A verifier checking for the tool's own name misses these calls, so the response says which they are."""
    cut = "workplace_assistant__" + "t" * 43
    assert len(cut) == 64
    response = _response([cut, "workplace_assistant__email_reply_email", "exec", cut])
    record_mcp_tool_identities(response, OPENCLAW, [SERVER])
    assert unresolved_mcp_tool_names(response) == [cut]
    assert recorded_mcp_tool_identities(response) == {"workplace_assistant__email_reply_email": (SERVER, TOOL)}

    # Two servers whose prefixes both match: the tool lists, which the adapter does not have, would tell them apart.
    response = _response(["store_b_x", "terminal"])
    record_mcp_tool_identities(response, OPENCODE, ["store", "store_b"])
    assert unresolved_mcp_tool_names(response) == ["store_b_x"]
    assert recorded_mcp_tool_identities(response) == {}

    # The harness's own tools are not MCP tools, resolved or not.
    response = _response(["terminal", "read"])
    record_mcp_tool_identities(response, OPENCLAW, [SERVER])
    assert recorded_mcp_tool_identities(response) == {} and unresolved_mcp_tool_names(response) == []


@pytest.mark.parametrize("recorded", ["not json", "[]", '{"a": "b"}', '{"a": ["only-server"]}', '{"a": [1, 2]}'])
def test_a_malformed_record_is_ignored(recorded: str) -> None:
    assert recorded_mcp_tool_identities(_response(["a"], {MCP_TOOL_IDENTITIES_METADATA_KEY: recorded})) == {}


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


def _verify(response: NeMoGymResponse, *, server_name: str = SERVER) -> dict:
    pytest.importorskip("mcp")
    from nemo_gym.server_runtime.mcp_auto_exposure import maybe_auto_expose

    config = BaseResourcesServerConfig(host="", port=0, entrypoint="", name=server_name, expose_tools_over_mcp=True)
    server = _Workplace(config=config, server_client=MagicMock(spec=ServerClient))
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    body = {
        "responses_create_params": {"input": [{"role": "user", "content": "x"}]},
        "response": response.model_dump(mode="json"),
    }
    with TestClient(app) as client:
        verified = client.post("/verify", json=body)
    assert verified.status_code == 200, verified.text
    return verified.json()


@pytest.mark.parametrize("naming, emitted", EMITTED)
def test_a_literal_verifier_scores_every_harness_naming_and_the_rollout_keeps_it(
    naming: MCPToolNaming, emitted: str
) -> None:
    response = _response([emitted, "exec"])
    record_mcp_tool_identities(response, naming, [SERVER])

    verified = _verify(response)

    assert verified["reward"] == 1.0
    # What is stored is what the model emitted, with the record that lets a later reverify score it again.
    stored = NeMoGymResponse.model_validate(verified["response"])
    assert [item.name for item in stored.output if item.type == "function_call"] == [emitted, "exec"]
    assert recorded_mcp_tool_identities(stored) == {emitted: (SERVER, TOOL)}
    assert _verify(stored)["reward"] == 1.0


def test_a_recorded_identity_decides_even_when_the_server_name_was_rewritten() -> None:
    # OpenClaw writes "work.place" as "work-place"; no prefix of the emitted name is the server's own name.
    naming = MCPToolNaming(separator="__", written_servers=lambda servers: {s: s.replace(".", "-") for s in servers})
    response = _response([f"work-place__{TOOL}", "exec"])
    record_mcp_tool_identities(response, naming, ["work.place"])
    assert _verify(response, server_name="work.place")["reward"] == 1.0
    # Another server's tool is not this server's, whatever its name.
    assert _verify(response, server_name="other")["reward"] == 0.0


@pytest.mark.parametrize("naming, emitted", EMITTED)
def test_rollouts_stored_without_a_record_score_by_this_servers_own_alias(naming: MCPToolNaming, emitted: str) -> None:
    assert _verify(_response([emitted, "exec"]))["reward"] == 1.0


@pytest.mark.parametrize(
    "name",
    [
        "workplace_assistant__no_such_tool",
        "workplace_assistant_no_such_tool",
        "other__email_reply_email",
        "mcp_other_email_reply_email",
        "assistant_email_reply_email",
    ],
)
def test_an_unrecorded_name_is_an_alias_only_of_this_servers_own_tool(name: str) -> None:
    assert _verify(_response([name, "exec"]))["reward"] == 0.0


def _verified(name: str, tool_names: set[str], identities: dict, unresolved: tuple[str, ...] = ()) -> str:
    pytest.importorskip("mcp")
    from nemo_gym.server_runtime.mcp_auto_exposure import _verified_tool_name

    config = BaseResourcesServerConfig(host="", port=0, entrypoint="", name="store", expose_tools_over_mcp=True)
    server = _Workplace(config=config, server_client=MagicMock(spec=ServerClient))
    return _verified_tool_name(server, tool_names, identities, name, unresolved)


def test_verify_does_not_guess_at_a_name_the_adapter_left_unresolved() -> None:
    """`store_b_x` could be `b_x` of `store` or `x` of `store_b`; the rollout says it is unresolved, and so it stays."""
    assert _verified("store_b_x", {"b_x", "x"}, {}, unresolved=("store_b_x",)) == "store_b_x"
    # The same name with nothing recorded is an alias from a rollout stored before adapters kept a record.
    assert _verified("store_b_x", {"b_x", "x"}, {}) == "b_x"


def test_verify_keeps_a_harness_tool_whose_name_starts_like_this_server() -> None:
    """An adapter whose harness joins with `_` records `store_fetch` as `fetch` of `store`; `store` serves no `fetch`."""
    recorded = {"store_fetch": ("store", "fetch"), "store_append": ("store", "append")}
    assert _verified("store_fetch", {"append"}, recorded) == "store_fetch"
    assert _verified("store_append", {"append"}, recorded) == "append"


def test_reverifying_an_exported_trajectory_credits_only_this_servers_tool() -> None:
    """Two servers may serve a tool of one name; the export names both calls by it and keeps each server."""
    from nemo_gym.trajectory.atif_export import transcript_to_atif
    from nemo_gym.trajectory.atif_reverification import atif_trajectory_to_response, build_atif_verify_payload

    def exported(emitted: str, server: str) -> NeMoGymResponse:
        response = _response([emitted, "exec"])
        record_mcp_tool_identities(response, OPENCLAW, [server])
        output = [item.model_dump(mode="json") for item in response.output]
        output[2:2] = [{"type": "function_call_output", "call_id": f"c{i}", "output": "ok"} for i in range(2)]
        trajectory = transcript_to_atif(
            "x",
            output,
            session_id="s",
            agent_name="agent",
            agent_version="1",
            mcp_tool_identities=recorded_mcp_tool_identities(response),
        )
        assert trajectory.steps[1].tool_calls[0].function_name == TOOL
        rebuilt = atif_trajectory_to_response(trajectory)
        assert [item.name for item in rebuilt.output if item.type == "function_call"] == [emitted, "exec"]
        assert recorded_mcp_tool_identities(rebuilt) == {emitted: (server, TOOL)}
        # The task's own request metadata replaces the response's, and the record survives it.
        payload = build_atif_verify_payload(
            {"responses_create_params": {"input": "x", "metadata": {"run": "7"}}}, trajectory
        )
        assert payload["response"]["metadata"]["run"] == "7"
        assert recorded_mcp_tool_identities(payload["response"]) == {emitted: (server, TOOL)}
        return rebuilt

    own = exported(f"{SERVER}__{TOOL}", SERVER)
    foreign = exported(f"other__{TOOL}", "other")
    assert _verify(own)["reward"] == 1.0
    assert _verify(foreign)["reward"] == 0.0


def test_a_response_records_the_name_prefix_of_each_server_the_harness_ran_with() -> None:
    """A subagent's tool calls are in no response; the prefixes let a rollout's trajectory resolve their names."""
    response = _response(["exec"])
    record_mcp_tool_identities(response, OPENCLAW, [SERVER, "docs"])
    prefixes, max_length = recorded_mcp_tool_name_prefixes(response)
    assert prefixes == {f"{SERVER}__": SERVER, "docs__": "docs"} and max_length == 64
    assert recorded_mcp_tool_identities(response) == {} and unresolved_mcp_tool_names(response) == []
    assert match_mcp_tool_name("docs__find", prefixes, max_length) == (("docs", "find"), True)
    assert match_mcp_tool_name("exec", prefixes, max_length) == (None, False)
    assert match_mcp_tool_name("docs__" + "t" * 58, prefixes, max_length) == (None, True)
    # Two servers the harness writes alike share a prefix, which then names neither.
    alike = _response(["exec"])
    record_mcp_tool_identities(alike, OLD_HERMES, ["a.b", "a_b"])
    assert recorded_mcp_tool_name_prefixes(alike)[0] == {"mcp_a_b_": None}
    # A malformed record is ignored whole.
    assert recorded_mcp_tool_name_prefixes({"metadata": {"nemo_gym_mcp_tool_name_prefixes": "[1]"}}) == ({}, None)


def test_a_sessions_last_response_speaks_for_its_earlier_activations() -> None:
    """A rollout keeps the last response only; a server skipped in one activation changes what a prefix means."""

    def written(servers: list[str]) -> dict[str, str]:
        """Dots become dashes, and a name an earlier server already took is numbered."""
        names: dict[str, str] = {}
        for server in servers:
            base, name, n = server.replace(".", "-"), server.replace(".", "-"), 2
            while name in names.values():
                name, n = f"{base}-{n}", n + 1
            names[server] = name
        return names

    numbered = MCPToolNaming(separator="__", written_servers=written)
    session = SessionMCPToolNames()
    first = _response(["a-b__x", "docs__find"])
    record_mcp_tool_identities(first, numbered, ["a-b", "docs"], session=session)
    assert recorded_mcp_tool_identities(first) == {"a-b__x": ("a-b", "x"), "docs__find": ("docs", "find")}

    # The second activation also connected `a.b`, which the harness writes `a-b` and numbers `a-b` after it.
    last = _response(["a-b__x", "exec"])
    record_mcp_tool_identities(last, numbered, ["a.b", "a-b", "docs"], session=session)
    # The emitted name stood for `a-b` then and stands for `a.b` now: the session cannot say which call was which.
    assert recorded_mcp_tool_identities(last) == {"docs__find": ("docs", "find")}
    assert unresolved_mcp_tool_names(last) == ["a-b__x"]
    prefixes, _ = recorded_mcp_tool_name_prefixes(last)
    assert prefixes == {"a-b__": None, "docs__": "docs", "a-b-2__": "a-b"}
    assert match_mcp_tool_name("a-b__y", prefixes, None) == (None, True)
    assert match_mcp_tool_name("docs__read", prefixes, None) == (("docs", "read"), True)
