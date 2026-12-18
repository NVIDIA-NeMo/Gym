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
import asyncio
import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.sandbox import DirectSandboxConnection, SandboxAccess
from nemo_gym.server_runtime import (
    TOOL_ERROR_HEADER,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionResponse,
    ResourcesSessionLostError,
)
from resources_servers.r2e_gym import app as r2e_gym_app
from resources_servers.scale_swe import app as scale_swe_app
from resources_servers.swe_rebench import app as swe_rebench_app
from resources_servers.swe_toolswap import app as toolswap_app
from resources_servers.swe_toolswap import r2e_gym as toolswap_r2e_gym
from resources_servers.swe_toolswap import scale_swe as toolswap_scale_swe
from resources_servers.swe_toolswap import swe_rebench as toolswap_swe_rebench
from resources_servers.swe_toolswap import swemer_oml as toolswap_swemer_oml
from resources_servers.swe_toolswap import swemer_v1 as toolswap_swemer_v1
from resources_servers.swe_toolswap import swemer_v2 as toolswap_swemer_v2
from resources_servers.swe_toolswap.app import (
    BAD_ROW,
    REPLAY_MISMATCH,
    AsyncSandboxOps,
    SweToolswapConfigFields,
    SweToolswapMixin,
    ToolswapSession,
    count_tool_calls,
    takes_any_argument,
)
from resources_servers.swe_toolswap.harness_tools import MAX_FILE_BYTES, ToolError
from resources_servers.swemer_oml import app as swemer_oml_app
from resources_servers.swemer_v1 import app as swemer_v1_app
from resources_servers.swemer_v2 import app as swemer_v2_app


class FakeSandbox:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def exec(self, command, *, cwd=None, timeout_s=None):
        self.commands.append(command)
        return SimpleNamespace(stdout="hello\n", stderr="", return_code=0, error_type=None)


class FakeSweServer:
    """Stands in for an SWE resources server: owns the sandbox per session and grades with a fixed reward."""

    def __init__(self, reward: float = 1.0, mask: bool = False) -> None:
        self.config = SweToolswapConfigFields()
        self.reward, self.mask = reward, mask
        self._session_id_to_sandbox: dict[str, FakeSandbox] = {}
        self._task_sessions: dict[str, SimpleNamespace] = {}  # an Environment Server's seed record per session
        self.model_post_init(None)

    def model_post_init(self, context) -> None:
        pass

    async def _start_task_sandbox(self, session_id, body) -> str:
        self._session_id_to_sandbox[session_id] = FakeSandbox()
        return "/workspace/repo"

    def _forget_task_sandbox_state(self, session_id) -> None:
        pass

    async def _verify(self, request, body):
        return SimpleNamespace(reward=self.reward, mask_sample=self.mask, failure_kind=None, failure_reason=None)


class Server(SweToolswapMixin, FakeSweServer):
    pass


def tool(name: str, properties: dict | None, **extra) -> dict:
    parameters = {"type": "object"} if properties is None else {"type": "object", "properties": properties, **extra}
    return {"type": "function", "name": name, "parameters": parameters, "strict": False}


CLAUDE_TOOLS = [
    tool("Bash", {"command": {"type": "string"}}, required=["command"], additionalProperties=False),
    tool("Read", {"file_path": {"type": "string"}}),
    tool("Glob", None),
]


def toolswap(**plan) -> dict:
    return {"toolswap": json.dumps(plan)}


ROW = {  # Codex history, read-only: replay runs nothing
    "input": [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix it."},
        {"type": "function_call", "name": "exec_command", "arguments": '{"cmd": "ls"}', "call_id": "h1"},
        {"type": "function_call_output", "call_id": "h1", "output": "README.md\n"},
    ],
    "tools": CLAUDE_TOOLS,
    "metadata": toolswap(profile_a="codex", profile_b="claude_code"),
}


def replay_row(recorded_returncode: int) -> dict:
    """A mini-SWE history that ends after a shell write, recorded with ``recorded_returncode``."""
    output = json.dumps({"returncode": recorded_returncode, "output": ""})
    return ROW | {
        "input": ROW["input"][:2]
        + [
            {"type": "function_call", "name": "bash", "arguments": '{"command": "touch made.txt"}', "call_id": "h1"},
            {"type": "function_call_output", "call_id": "h1", "output": output},
        ],
        "metadata": toolswap(profile_a="mini_swe", profile_b="claude_code", replay=True),
    }


class FakeRequest:
    def __init__(self, session_id: str, body: dict | None = None) -> None:
        self.session = {SESSION_ID_KEY: session_id}
        self._body = json.dumps(body or {}).encode()

    async def body(self) -> bytes:
        return self._body


def seeded(server: Server, row: dict = ROW) -> Server:
    asyncio.run(server._start_task_sandbox("s1", SimpleNamespace(responses_create_params=row)))
    return server


def test_seed_keeps_b_tools_and_replays_nothing_for_a_read_only_history():
    server = seeded(Server())
    session = server._toolswap_sessions["s1"]
    assert (session.profile_b, session.offered, session.mask_reason) == ("claude_code", ["Bash", "Read", "Glob"], None)
    assert server._session_id_to_sandbox["s1"].commands == []


@pytest.mark.parametrize(
    ("metadata", "reason"),
    [
        (toolswap(profile_a="codex", profile_b="vim"), "metadata.toolswap.profile_b 'vim' is unknown"),
        (
            toolswap(profile_a="vim", profile_b="claude_code", replay=True),
            "metadata.toolswap.profile_a 'vim' is unknown",
        ),
        ({"toolswap": "{not json"}, "metadata.toolswap is not a JSON object"),
        ({"toolswap": "[1, 2]"}, "metadata.toolswap is not a JSON object"),
        ({}, "metadata.toolswap.profile_b None is unknown"),
        (toolswap(profile_b=[]), "metadata.toolswap.profile_b [] is unknown"),
        (toolswap(profile_b={}), "metadata.toolswap.profile_b {} is unknown"),
        (toolswap(profile_b=7), "metadata.toolswap.profile_b 7 is unknown"),
        (toolswap(profile_a=[], profile_b="claude_code", replay=True), "metadata.toolswap.profile_a [] is unknown"),
        (toolswap(profile_a={}, profile_b="claude_code", replay=True), "metadata.toolswap.profile_a {} is unknown"),
        (toolswap(profile_a=7, profile_b="claude_code", replay=True), "metadata.toolswap.profile_a 7 is unknown"),
    ],
)
def test_seed_masks_a_row_whose_toolswap_fields_cannot_be_used(metadata, reason):
    """Bad row data never fails the seed (that would fail the /run and the trainer's batch): the rollout is masked as
    a bad row. A profile that is not a string (a list, an object, a number) is bad row data too."""
    server = seeded(Server(reward=1.0), ROW | {"metadata": metadata})
    session = server._toolswap_sessions["s1"]
    assert session.mask_reason == reason and server._session_id_to_sandbox["s1"].commands == []
    if session.profile_b is None:  # no harness to answer with: every call gets a plain error and runs nothing
        reply = asyncio.run(server.run_tool("Bash", FakeRequest("s1", {"command": "ls"})))
        assert reply.headers[TOOL_ERROR_HEADER] == "true" and server._session_id_to_sandbox["s1"].commands == []
    result = verify(server, ["Bash"])
    assert (result.reward, result.mask_sample, result.failure_kind, result.failure_reason) == (
        1.0, True, BAD_ROW, reason,
    )  # fmt: skip


def test_environment_server_seed_reads_the_row_from_the_session_record():
    """The SWE server validates only an Environment Server seed's task_data into the task and keeps the seed request,
    with the row's responses_create_params, on the session's record."""
    server = Server()
    server._task_sessions["s1"] = SimpleNamespace(seed=SimpleNamespace(responses_create_params=ROW))
    asyncio.run(server._start_task_sandbox("s1", SimpleNamespace()))
    got, want = server._toolswap_sessions["s1"], seeded(Server())._toolswap_sessions["s1"]
    assert replace(got, workspace=None) == replace(want, workspace=None)  # a Workspace is per session


def test_seed_without_the_row_refuses_before_starting_a_sandbox():
    """A seed with no row (no seed record, no responses_create_params) is refused as a client error (HTTP 422)."""
    server = Server()
    with pytest.raises(ResourcesSeedRejectedError, match="responses_create_params") as refused:
        asyncio.run(server._start_task_sandbox("s1", SimpleNamespace()))
    assert refused.value.status_code == 422 and server._session_id_to_sandbox == {}


def history_row(arguments: str, recorded: str = "") -> dict:
    return ROW | {
        "input": ROW["input"][:2]
        + [
            {"type": "function_call", "name": "bash", "arguments": arguments, "call_id": "h1"},
            {"type": "function_call_output", "call_id": "h1", "output": recorded},
        ],
        "metadata": toolswap(profile_a="mini_swe", profile_b="claude_code", replay=True),
    }


@pytest.mark.parametrize("arguments", ['{"command": "touch x', '["touch", "x"]', '{"command": ["touch", "x"]}'])
def test_seed_masks_a_history_with_bad_arguments(arguments):
    server = seeded(Server(reward=1.0), history_row(arguments))
    assert "bad_arguments" in server._toolswap_sessions["s1"].mask_reason
    assert not any("touch" in c for c in server._session_id_to_sandbox["s1"].commands)
    assert verify(server, ["Bash"]).failure_kind == REPLAY_MISMATCH


def test_seed_masks_when_the_replay_itself_raises(monkeypatch):
    async def broken(*args, **kwargs):
        raise ConnectionError("sandbox gone")

    monkeypatch.setattr(toolswap_app, "replay", broken)
    server = seeded(Server(reward=0.0), replay_row(0))
    assert server._toolswap_sessions["s1"].mask_reason == "replaying harness A's calls failed: ConnectionError"
    assert verify(server, ["Bash"]).mask_sample


def test_seed_replays_a_shell_write_and_records_a_mismatch():
    matched = seeded(Server(), replay_row(0))
    assert matched._toolswap_sessions["s1"].mask_reason is None
    assert any("touch made.txt" in command for command in matched._session_id_to_sandbox["s1"].commands)
    mismatched = seeded(Server(), replay_row(1))._toolswap_sessions["s1"]  # the sandbox's touch exited 0
    assert mismatched.mask_reason == (
        "replaying harness A's calls did not reproduce their recorded results: 1 mismatches, first at call 0 "
        "(bash: status)"
    )


def test_tool_route_answers_an_unknown_name_with_b_error_and_runs_an_offered_one():
    server = seeded(Server())
    unknown = asyncio.run(server.run_tool("exec_command", FakeRequest("s1", {"cmd": "ls"})))
    assert unknown.body.decode() == "<tool_use_error>Error: No such tool available: exec_command</tool_use_error>"
    assert unknown.headers[TOOL_ERROR_HEADER] == "true"
    assert server._session_id_to_sandbox["s1"].commands == []
    extra = asyncio.run(server.run_tool("Bash", FakeRequest("s1", {"command": "ls", "workdir": "/x"})))
    assert extra.body.decode() == "<tool_use_error>unexpected parameter 'workdir'</tool_use_error>"
    assert server._session_id_to_sandbox["s1"].commands == []
    bad_type = asyncio.run(server.run_tool("Read", FakeRequest("s1", {"file_path": "a.py", "offset": "abc"})))
    assert bad_type.body.decode() == "<tool_use_error>parameter 'offset' must be integer, got string</tool_use_error>"
    ok = asyncio.run(server.run_tool("Bash", FakeRequest("s1", {"command": "echo hello"})))
    assert "hello" in ok.body.decode() and any("echo hello" in c for c in server._session_id_to_sandbox["s1"].commands)
    assert TOOL_ERROR_HEADER not in ok.headers
    with pytest.raises(ResourcesSessionLostError):
        asyncio.run(server.run_tool("Bash", FakeRequest("other", {"command": "ls"})))


def test_tool_route_answers_a_sandbox_failure_as_the_tools_error():
    server = seeded(Server())

    async def gone(command, *, cwd=None, timeout_s=None):
        raise ConnectionError("sandbox gone")

    server._session_id_to_sandbox["s1"].exec = gone
    reply = asyncio.run(server.run_tool("Bash", FakeRequest("s1", {"command": "ls"})))
    assert reply.status_code == 200 and reply.headers[TOOL_ERROR_HEADER] == "true"
    assert reply.body.decode() == "<tool_use_error>tool execution failed (ConnectionError)</tool_use_error>"


def verify(server: Server, names: list[str]):
    output = [{"type": "reasoning", "summary": []}] + [
        {"type": "function_call", "name": n, "arguments": "{}", "call_id": f"c{i}"} for i, n in enumerate(names)
    ]
    body = SimpleNamespace(responses_create_params=ROW, response=SimpleNamespace(output=output))
    return asyncio.run(server._verify(FakeRequest("s1"), body))


def test_verify_keeps_the_task_reward_when_calls_are_unknown():
    for names in (["Bash", "Read"], ["Bash", "exec_command"], ["read"]):
        result = verify(seeded(Server(reward=1.0)), names)
        assert (result.reward, result.mask_sample, result.failure_kind) == (1.0, False, None)


def test_failed_replay_masks_the_rollout_and_keeps_the_grade():
    result = verify(seeded(Server(reward=1.0), replay_row(1)), ["Bash"])
    assert (result.reward, result.mask_sample, result.failure_kind) == (1.0, True, REPLAY_MISMATCH)
    assert result.failure_reason.startswith("replaying harness A's calls did not reproduce")
    already_masked = verify(seeded(Server(reward=0.0, mask=True), replay_row(1)), ["Bash"])
    assert already_masked.failure_kind is None  # the grade's own mask and reason are kept


def function_call(call_id: str, name: str, arguments: str) -> dict:
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name, "arguments": arguments}


OUTPUT = [
    {"type": "reasoning", "id": "rs_0", "summary": []},
    function_call("c1", "Bash", '{"command": "ls"}'),
    function_call("c2", "exec_command", '{"cmd": "ls"}'),  # harness A's tool
    function_call("c3", "read", '{"file_path": "a.py"}'),  # case-only difference: an unknown tool
    function_call("c4", "Bash", '{"command": "ls", "workdir": "/x", "cwd": "/y"}'),
    function_call("c5", "Read", "not json"),  # malformed: the tool's own error, not counted
    function_call("c6", "Glob", '{"anything": 1}'),  # declares no properties: any argument is accepted
    {"type": "message", "id": "msg_7", "role": "assistant", "status": "completed",
     "content": [{"type": "output_text", "text": "Done.", "annotations": []}]},
]  # fmt: skip


def counts(output, tools) -> tuple[int, int, int]:
    fields = count_tool_calls(output, tools)
    return fields.tool_calls_total, fields.unknown_tool_calls_total, fields.unknown_argument_calls_total


def test_count_tool_calls_counts_calls_unknown_tools_and_unknown_arguments():
    # c2, c3: unknown tools; c4: two unknown arguments, one call; c5: malformed JSON; c6: Glob takes any argument
    assert counts(OUTPUT, CLAUDE_TOOLS) == (6, 2, 1)
    assert counts(OUTPUT, []) == (6, 6, 0)


def test_count_tool_calls_over_several_turns():
    output = [
        {"type": "reasoning", "id": "rs_0", "summary": []},
        function_call("c1", "Bash", '{"command": "ls"}'),
        {"type": "function_call_output", "call_id": "c1", "output": "a.py"},
        function_call("c2", "exec_command", '{"cmd": "ls"}'),  # two calls in one turn: one unknown
        function_call("c3", "Bash", '{"command": "ls"}'),
        {"type": "function_call_output", "call_id": "c2", "output": "error"},
        {"type": "function_call_output", "call_id": "c3", "output": "a.py"},
        function_call("c4", "Read", '{"file_path": "a.py", "offset": 1}'),  # Read declares only file_path
    ]
    assert counts(output, CLAUDE_TOOLS) == (4, 1, 1)


def test_count_tool_calls_matches_names_case_sensitively():
    lower = [tool("bash", {"command": {"type": "string"}})]
    calls = [function_call("c1", "Bash", '{"command": "ls"}'), function_call("c2", "bash", '{"command": "ls"}')]
    assert counts(calls, lower) == (2, 1, 0)
    assert counts(calls, CLAUDE_TOOLS) == (2, 1, 0)


def test_count_tool_calls_of_a_text_only_reply():
    assert count_tool_calls([OUTPUT[0], OUTPUT[-1]], CLAUDE_TOOLS).model_dump() == {
        "tool_calls_total": 0,
        "unknown_tool_calls_total": 0,
        "unknown_argument_calls_total": 0,
    }
    assert counts([], []) == (0, 0, 0)


PROPERTIES = {"path": {"type": "string"}}


@pytest.mark.parametrize(
    ("parameters", "counted"),
    [
        pytest.param({"type": "object", "properties": PROPERTIES}, True, id="properties"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": False}, True, id="additional_false"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": True}, False, id="additional_true"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": {"type": "string"}}, False, id="additional_schema"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": None}, False, id="additional_null"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": 0}, True, id="additional_zero"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": "false"}, True, id="additional_text_false"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": " False "}, True, id="additional_text_python_false"),
        pytest.param({"properties": PROPERTIES, "additionalProperties": "no"}, False, id="additional_text_other"),
        pytest.param({"properties": {}, "additionalProperties": False}, False, id="empty_properties_additional_false"),
        pytest.param({"type": "object", "properties": {}}, False, id="empty_properties"),
        pytest.param({"type": "object"}, False, id="no_properties"),
        pytest.param({"properties": [], "additionalProperties": False}, False, id="properties_not_an_object"),
        pytest.param(None, False, id="no_parameters"),
    ],
)  # fmt: skip
def test_unknown_arguments_count_only_for_a_closed_schema(parameters, counted):
    """A tool takes any argument name when its schema declares no properties or its additionalProperties is not false
    (read as the chat template prints it), as the trainer-side tool-call check reads the rendered tool list."""
    tools = [{"type": "function", "name": "read", "parameters": parameters}]
    calls = [function_call("c1", "read", '{"path": "a.py", "limit": 5}'), function_call("c2", "read", '{"path": "b"}')]
    assert counts(calls, tools) == (2, 0, int(counted))
    assert takes_any_argument(parameters or {}) is not counted


UNKNOWN_TOOL_REPLIES = {
    "claude_code": ([tool("Bash", {})], "<tool_use_error>Error: No such tool available: nope</tool_use_error>"),
    "codex": ([tool("exec_command", {})], "unsupported call: nope"),
    "kilocode": (
        [tool("bash", {}), tool("read", {})],
        "The arguments provided to the tool are invalid: "
        "Model tried to call unavailable tool 'nope'. Available tools: bash, read.",
    ),
    "pi": ([tool("read", {}), tool("bash", {})], "Tool nope not found"),
    "mini_swe": ([tool("bash", {})], "Tool call error:\n\n<error>\nUnknown tool 'nope'.\n</error>"),
    "hermes": ([tool("terminal", {})], "Tool 'nope' does not exist. Available tools: terminal"),
}


@pytest.mark.parametrize("profile_b", sorted(UNKNOWN_TOOL_REPLIES))
def test_tool_route_answers_an_unknown_name_with_each_profiles_own_text(profile_b):
    tools, reply = UNKNOWN_TOOL_REPLIES[profile_b]
    server = seeded(Server(), ROW | {"tools": tools, "metadata": toolswap(profile_b=profile_b)})
    assert asyncio.run(server.run_tool("nope", FakeRequest("s1", {"command": "ls"}))).body.decode() == reply
    assert server._session_id_to_sandbox["s1"].commands == []


def test_kilocode_repairs_a_case_only_mismatch_as_opencode_does():
    server = seeded(Server(), ROW | {"tools": [tool("bash", {})], "metadata": toolswap(profile_b="kilocode")})
    assert asyncio.run(server.run_tool("Bash", FakeRequest("s1", {"command": "echo hi"}))).body.decode() == "hello\n"
    assert any("echo hi" in c for c in server._session_id_to_sandbox["s1"].commands)


GRADE = {"evaluation_completed": True, "patch_applied": True, "test_results": {}, "test_output": "", "error": None,
         "eval_sandbox_start_time_taken": 0.0, "patch_verification_time_taken": 0.0}  # fmt: skip
ENTRIES = {  # entry: (base module, base server, its verify response, entry module, task fields)
    "r2e_gym": (r2e_gym_app, "R2EGym", toolswap_r2e_gym, "R2EGym",
                {"instance_id": "repo__0", "repo_name": "repo", "image_name": "image"}),
    "swemer_v1": (swemer_v1_app, "SwemerV1", toolswap_swemer_v1, "SwemerV1",
                  {"instance_id": "repo__1", "image_ref": "image", "test_framework": "pytest", "test_command": "pytest"}),
    "swe_rebench": (swe_rebench_app, "SWERebench", toolswap_swe_rebench, "SweRebench",
                    {"instance_id": "repo__2", "repo": "owner/repo", "base_commit": "abc", "image_name": "image"}),
    "swemer_v2": (swemer_v2_app, "SwemerV2", toolswap_swemer_v2, "SwemerV2",
                  {"instance_id": "repo__3", "image_ref": "image", "test_framework": "go", "test_command": "go test"}),
    "swemer_oml": (swemer_oml_app, "SwemerOml", toolswap_swemer_oml, "SwemerOml",
                   {"instance_id": "repo__4", "image_ref": "image", "test_sh": "", "config_json": "{}", "grade_py": ""}),
    "scale_swe": (scale_swe_app, "ScaleSWE", toolswap_scale_swe, "ScaleSWE",
                  {"instance_id": "repo__5", "workdir": "/workspace/repo", "image_url": "image"}),
}  # fmt: skip


@pytest.mark.parametrize(("entry", "resolved"), [(entry, n % 2 == 0) for n, entry in enumerate(ENTRIES)])
def test_entry_verify_route_returns_the_grade_and_the_tool_call_counts(monkeypatch, entry, resolved):
    """Through the server's own app: /verify still reaches verify, not the tool route, and its response keeps the
    grade (resolved or not) next to the new fields."""
    base_module, base_name, entry_module, entry_name, task = ENTRIES[entry]
    base = getattr(base_module, f"{base_name}ResourcesServer")
    response_model = getattr(base_module, f"{base_name}VerifyResponse")
    config_model = getattr(entry_module, f"SweToolswap{entry_name}Config")
    server_model = getattr(entry_module, f"SweToolswap{entry_name}ResourcesServer")

    async def grade(self, request, body):
        return response_model.model_validate(
            body.model_dump() | GRADE | {"reward": float(resolved), "resolved": resolved}
        )

    monkeypatch.setattr(base, "verify", grade)
    # a server may read the global config at start; without one it would parse pytest's own arguments.
    monkeypatch.setattr(base_module, "get_global_config_dict", dict)
    config = config_model(
        host="0.0.0.0", port=8080, entrypoint="", name="swe_toolswap", sandbox_provider="docker", sandbox_config={}
    )
    server = server_model(config=config, server_client=MagicMock(spec=ServerClient))
    body = task | {
        "responses_create_params": {"input": ROW["input"], "tools": CLAUDE_TOOLS},
        "response": {"id": "resp_1", "created_at": 0, "model": "", "object": "response", "output": OUTPUT,
                     "parallel_tool_calls": True, "tool_choice": "auto", "tools": CLAUDE_TOOLS},
    }  # fmt: skip
    reply = TestClient(server.setup_webserver()).post("/verify", json=body)
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert (result["reward"], result["resolved"], result["mask_sample"]) == (float(resolved), resolved, False)
    counted = ("tool_calls_total", "unknown_tool_calls_total", "unknown_argument_calls_total")
    assert tuple(result[key] for key in counted) == (6, 2, 1)


@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_seed_reply_lends_the_agent_no_sandbox(monkeypatch, entry):
    """simple_agent posts every tool call to this server, so an Environment Server's seed reply lends it no sandbox:
    a lent one would move the agent's loop into the sandbox."""
    base_module, base_name, entry_module, entry_name, _ = ENTRIES[entry]
    access = SandboxAccess(
        connection=DirectSandboxConnection(provider_config_ref="docker", descriptor={"sandbox_id": "sb-1"}),
        workdir="/workspace/repo",
    )

    async def lend(self, session_id, record):
        return ResourcesSeedSessionResponse(resources_session_id=session_id, sandbox_access=access)

    monkeypatch.setattr(getattr(base_module, f"{base_name}ResourcesServer"), "_task_sandbox_response", lend)
    monkeypatch.setattr(base_module, "get_global_config_dict", dict)
    config = getattr(entry_module, f"SweToolswap{entry_name}Config")(
        host="0.0.0.0", port=8080, entrypoint="", name="swe_toolswap", sandbox_provider="docker", sandbox_config={}
    )
    server = getattr(entry_module, f"SweToolswap{entry_name}ResourcesServer")(
        config=config, server_client=MagicMock(spec=ServerClient)
    )
    reply = asyncio.run(server._task_sandbox_response("s1", SimpleNamespace()))
    assert (reply.resources_session_id, reply.sandbox_access) == ("s1", None)


class ModeSandbox:
    """stat answers a file's mode (nothing for a missing file) or size; uploads and downloads are recorded."""

    def __init__(self, modes: dict[str, str], sizes: dict[str, int] | None = None) -> None:
        self.modes, self.sizes, self.commands, self.uploads = modes, sizes or {}, [], []

    async def exec(self, command, *, cwd=None, timeout_s=None):
        self.commands.append(command)
        mode, size = re.search(r"stat -L -c %a ([^\s;]+)", command), re.search(r"stat -L -c %s ([^\s;]+)", command)
        if mode:
            out = self.modes.get(mode.group(1), "")
        else:
            out = str(self.sizes[size.group(1)]) if size and size.group(1) in self.sizes else ""
        return SimpleNamespace(stdout=out, stderr="", return_code=0, error_type=None)

    async def upload(self, local, remote):
        self.uploads.append(remote)

    async def download(self, remote, local):
        Path(local).write_bytes(b"x" * self.sizes[remote])


def test_write_keeps_the_file_mode_and_new_files_get_0644():
    sandbox = ModeSandbox({"/repo/run.sh": "755"})
    ops = AsyncSandboxOps(sandbox)
    asyncio.run(ops.write_bytes("/repo/run.sh", b"echo\n"))
    asyncio.run(ops.write_bytes("/repo/new.py", b"x = 1\n"))
    assert sandbox.uploads == ["/repo/run.sh", "/repo/new.py"]
    assert [c for c in sandbox.commands if c.startswith("chmod")] == [
        "chmod 755 /repo/run.sh",
        "chmod 644 /repo/new.py",
    ]


def test_run_drops_the_runtimes_exit_status_note_but_keeps_the_commands_own_stderr():
    sandbox = ModeSandbox({})
    outcomes = iter([("exit status 2", 2), ("boom\nexit status 2", 2), ("exit status 2", 0)])

    async def exec_(command, *, cwd=None, timeout_s=None):
        stderr, code = next(outcomes)
        return SimpleNamespace(stdout="out\n", stderr=stderr, return_code=code, error_type=None)

    sandbox.exec = exec_
    ops = AsyncSandboxOps(sandbox)
    assert [asyncio.run(ops.run("x", cwd=None, timeout_s=1)).stderr for _ in range(3)] == [
        "",
        "boom\nexit status 2",
        "exit status 2",
    ]


def test_read_refuses_a_large_file_before_downloading_it_and_reports_sandbox_failures():
    sandbox = ModeSandbox({}, sizes={"/repo/small.txt": 3, "/repo/big.bin": MAX_FILE_BYTES + 1})
    ops = AsyncSandboxOps(sandbox)
    assert asyncio.run(ops.read_bytes("/repo/small.txt")) == b"xxx"
    assert asyncio.run(ops.read_bytes("/repo/none.txt")) is None
    with pytest.raises(ToolError, match="over the"):
        asyncio.run(ops.read_bytes("/repo/big.bin"))

    async def timed_out(command, *, cwd=None, timeout_s=None):
        return SimpleNamespace(stdout="", stderr="", return_code=-1, error_type="timeout")

    sandbox.exec = timed_out
    with pytest.raises(ToolError, match="cannot read /repo/small.txt: timeout"):
        asyncio.run(ops.read_bytes("/repo/small.txt"))
    with pytest.raises(ToolError, match="cannot write /repo/small.txt: timeout"):
        asyncio.run(ops.write_bytes("/repo/small.txt", b"y"))


class LocalFiles:
    """A sandbox on the local file system: bash for commands, file copies for uploads and downloads."""

    async def exec(self, command, *, cwd=None, timeout_s=None):
        done = subprocess.run(["bash", "-c", command], cwd=cwd, capture_output=True, text=True)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode, error_type=None)

    async def upload(self, local, remote):
        shutil.copyfile(local, remote)

    async def download(self, remote, local):
        shutil.copyfile(remote, local)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_symlink_keeps_its_targets_mode_and_its_targets_size_is_checked(tmp_path):
    """chmod follows a link, so the mode kept is the target's (not the link's 0777); the size read is the target's."""
    target, link = tmp_path / "run.sh", tmp_path / "link.sh"
    target.write_text("echo\n")
    target.chmod(0o755)
    link.symlink_to(target)
    ops = AsyncSandboxOps(LocalFiles())
    asyncio.run(ops.write_bytes(str(link), b"echo hi\n"))
    assert target.read_text() == "echo hi\n" and target.stat().st_mode & 0o777 == 0o755
    big, big_link = tmp_path / "big.bin", tmp_path / "big_link"
    with open(big, "wb") as file:
        file.truncate(MAX_FILE_BYTES + 1)
    big_link.symlink_to(big)
    with pytest.raises(ToolError, match="over the"):
        asyncio.run(ops.read_bytes(str(big_link)))


def test_scale_swe_keeps_the_mask_for_a_verify_retried_before_the_sandbox_stopped(monkeypatch):
    """A verify that fails while the task sandbox still runs keeps the session, so its retry is masked too; once the
    grade stopped the sandbox the session is dropped."""
    monkeypatch.setattr(scale_swe_app, "get_global_config_dict", dict)
    config = toolswap_scale_swe.SweToolswapScaleSWEConfig(
        host="0.0.0.0", port=8080, entrypoint="", name="swe_toolswap", sandbox_provider="docker", sandbox_config={}
    )
    server = toolswap_scale_swe.SweToolswapScaleSWEResourcesServer(
        config=config, server_client=MagicMock(spec=ServerClient)
    )
    server._session_id_to_sandbox["s1"] = MagicMock()
    server._toolswap_sessions["s1"] = ToolswapSession("claude_code", MagicMock(), [], {}, mask_reason="replay failed")
    outcomes = iter([ConnectionError("provider"), "graded"])

    async def grade(self, session_id, body, *, resources_session):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        self._session_id_to_sandbox.pop(session_id)  # the grade stops the task sandbox
        return SimpleNamespace(reward=1.0, mask_sample=False, failure_kind=None, failure_reason=None)

    monkeypatch.setattr(scale_swe_app.ScaleSWEResourcesServer, "_verify", grade)
    with pytest.raises(ConnectionError):
        asyncio.run(server._verify("s1", SimpleNamespace(), resources_session=False))
    result = asyncio.run(server._verify("s1", SimpleNamespace(), resources_session=False))
    assert (result.mask_sample, result.failure_kind, result.failure_reason) == (True, REPLAY_MISMATCH, "replay failed")
    assert server._toolswap_sessions == {}
