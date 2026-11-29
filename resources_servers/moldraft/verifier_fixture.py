# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-memory sandboxes for the verifier fixture and the tests: nothing runs, on the host or in a sandbox.

``ScriptedSandboxes`` keeps each sandbox's files in memory and answers every command with ``reply``. The fixture's
grading sandbox writes the verdict the case names, so the cases check what the server does with a verdict, a
timeout and a missing answer. The released verifier itself runs only in real grading sandboxes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import shlex
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from pydantic import Field, JsonValue

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.sandbox import SandboxCapabilities, SandboxExecResult, SandboxHandle, SandboxSpec, SandboxStatus
from nemo_gym.server_runtime import OwnedSandboxes


if TYPE_CHECKING:
    from resources_servers.moldraft.app import MolDraftResourcesServer, MolDraftVerifyRequest, MolDraftVerifyResponse

FIXTURE_DATA_DIR = Path(__file__).parent / "tests" / "fixtures" / "moldraft_data"
FIXTURE_CASES_PATH = Path(__file__).parent / "tests" / "verifier_cases.jsonl"
FIXTURE_SESSION = "fixture-session"
Reply = Callable[[dict[str, bytes], str], tuple[str, int]]


class ScriptedSandboxes:
    """A provider whose sandboxes hold files in memory and answer commands with ``reply(files, command)``.

    ``[ -f PATH ]`` and the server's bounded read (``[ -f PATH ] && head -c N -- PATH | base64 -w0 || echo -``) are
    answered from the files, the read with at most N bytes as ``head -c`` would. ``specs`` and ``commands`` record
    what the server asked for, and ``closed`` the sandboxes it stopped.
    """

    name = "scripted"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network"}))

    def __init__(self, reply: Reply | None = None) -> None:
        self.reply: Reply = reply or (lambda files, command: ("", 0))
        self.files: dict[str, dict[str, bytes]] = {}
        self.specs: dict[str, SandboxSpec] = {}
        self.commands: list[tuple[str, str]] = []
        self.closed: list[str] = []

    def network_options(self, rule: str, hosts: Sequence[str], provider_options: Mapping[str, Any]) -> dict[str, Any]:
        return {**provider_options, "network_policy": {"defaultAction": "deny", "egress": list(hosts)}}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        sandbox_id = f"scripted-{len(self.specs) + 1}"
        self.specs[sandbox_id], self.files[sandbox_id] = spec, {}
        return SandboxHandle(sandbox_id=sandbox_id, provider_name=self.name, raw=None)

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: Any) -> SandboxExecResult:
        files = self.files[handle.sandbox_id]
        self.commands.append((handle.sandbox_id, command))
        words = shlex.split(command)
        if words[:2] == ["[", "-f"]:
            if len(words) == 4:
                return SandboxExecResult(stdout="", stderr=None, return_code=0 if words[2] in files else 1)
            assert words[4:7] == ["&&", "head", "-c"], command
            data = files.get(words[2])
            encoded = "-" if data is None else base64.b64encode(data[: int(words[7])]).decode()
            return SandboxExecResult(stdout=f"{encoded}\n", stderr=None, return_code=0)
        stdout, return_code = self.reply(files, command)
        return SandboxExecResult(stdout=stdout, stderr=None, return_code=return_code)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        self.files[handle.sandbox_id][target_path] = Path(source_path).read_bytes()

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        raise AssertionError("the server reads sandbox files only through its bounded read")

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.STOPPED if handle.sandbox_id in self.closed else SandboxStatus.RUNNING

    async def close(self, handle: SandboxHandle) -> None:
        self.closed.append(handle.sandbox_id)

    async def aclose(self) -> None:
        pass


def grader_reply(verdict: Mapping[str, JsonValue] | None, exit_code: int = 0) -> Reply:
    """A grading command that writes ``verdict`` (none when it is None) and exits with ``exit_code``."""

    def reply(files: dict[str, bytes], command: str) -> tuple[str, int]:
        if "grade_answer.py" in command and verdict is not None:
            files["/workspace/verdict.json"] = json.dumps(verdict).encode()
        return "", exit_code

    return reply


def scripted_server(provider: ScriptedSandboxes, **overrides: Any) -> MolDraftResourcesServer:
    """A server whose sandboxes are ``provider``'s, on the fixture's data directory."""
    from resources_servers.moldraft.app import MolDraftResourcesServer, MolDraftResourcesServerConfig
    from resources_servers.moldraft.cases import PINNED_SHA256

    sandbox = {"network": "no_network", "ttl_s": 600}
    pins = {name: hashlib.sha256((FIXTURE_DATA_DIR / name).read_bytes()).hexdigest() for name in PINNED_SHA256}
    config = MolDraftResourcesServerConfig(
        **{
            "host": "127.0.0.1",
            "port": 9000,
            "name": "moldraft",
            "entrypoint": "app.py",
            "image": "moldraft-fixture",
            "data_dir": str(FIXTURE_DATA_DIR),
            "source_sha256": pins,
            "agent_sandbox": sandbox,
            "grader_sandbox": sandbox,
            **overrides,
        }
    )
    server = MolDraftResourcesServer.model_construct(
        config=config, server_client=SimpleNamespace(global_config_dict={})
    )
    server._owned_sandboxes["sandbox_provider"] = OwnedSandboxes(
        provider, state_dir=None, server_name="moldraft", global_config={}
    )
    return server


def create_fixture_server() -> MolDraftResourcesServer:
    return scripted_server(ScriptedSandboxes())


async def invoke_fixture(server: MolDraftResourcesServer, body: Any) -> MolDraftVerifyResponse:
    """Seed the case, leave its answer in the agent sandbox, script the grading sandbox, then verify."""
    from resources_servers.moldraft.app import MolDraftSeedRequest

    request = SimpleNamespace(session={SESSION_ID_KEY: FIXTURE_SESSION})
    task = body.verifier_metadata.model_dump()
    await server.seed_session(MolDraftSeedRequest(verifier_metadata=task), request=request)
    provider = server.sandboxes.provider
    provider.reply = grader_reply(body.verdict, body.grader_exit_code)
    if body.answer_xyz is not None:
        agent = server.sandboxes.get(f"{FIXTURE_SESSION}/agent")
        provider.files[agent.sandbox_id]["/workspace/answer.xyz"] = body.answer_xyz.encode()
    return await server.verify(request, body)


def fixture_request_model() -> type[MolDraftVerifyRequest]:
    from resources_servers.moldraft.app import MolDraftVerifyRequest

    class MolDraftFixtureRequest(MolDraftVerifyRequest):
        answer_xyz: str | None = Field(default=None, exclude=True)
        verdict: dict[str, JsonValue] | None = Field(default=None, exclude=True)
        grader_exit_code: int = Field(default=0, exclude=True)

    return MolDraftFixtureRequest
