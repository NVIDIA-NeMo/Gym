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
"""Check the pinned non-TTY CLI's process identity, forced termination and returned reasoning."""

import asyncio
import json
import os
import shutil
import signal
import sys
from pathlib import Path

import pytest
from aiohttp import web
from fastapi import Request

from nemo_gym.agents import HARNESS_RUNNER_SCRIPT, SUPERVISOR_SCRIPT, shell_assignments
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.openclaw_agent.app import parse_openclaw_session, parse_openclaw_session_events
from responses_api_agents.openclaw_agent.observability import discover_openclaw_session_tree
from responses_api_agents.openclaw_agent.setup_openclaw import DEFAULT_OPENCLAW_VERSION
from responses_api_agents.openclaw_agent.tests.test_sandbox import seed, setup, staged  # noqa: F401


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision required")
async def test_pinned_non_tty_cli_stays_in_supervised_group_and_stops(setup, tmp_path: Path) -> None:
    entrypoint = os.environ.get("GYM_TEST_OPENCLAW_ENTRYPOINT")
    node = os.environ.get("GYM_TEST_OPENCLAW_NODE") or shutil.which("node")
    if entrypoint is None or node is None:
        pytest.skip("Set GYM_TEST_OPENCLAW_ENTRYPOINT and GYM_TEST_OPENCLAW_NODE to the pinned runtime")
    assert json.loads(Path(entrypoint).with_name("package.json").read_text())["version"] == DEFAULT_OPENCLAW_VERSION
    requested = asyncio.Event()
    release = asyncio.Event()
    returned_reasoning: list[str | None] = []

    async def hold_model_call(request: web.Request) -> web.Response:
        body = await request.json()
        if not any(message["role"] == "tool" for message in body["messages"]):
            tool = {
                "index": 0,
                "id": "call_read_input",
                "type": "function",
                "function": {"name": "read", "arguments": json.dumps({"path": str(workdir / "input.txt")})},
            }
            deltas = [
                ({"role": "assistant", "reasoning_content": "Read the input file first."}, None),
                ({"tool_calls": [tool]}, "tool_calls"),
            ]
            chunks = [
                {"id": "chatcmpl-first", "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
                for delta, finish_reason in deltas
            ]
            events = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return web.Response(text=f"{events}data: [DONE]\n\n", content_type="text/event-stream")
        returned_reasoning.extend(
            message.get("reasoning_content") for message in body["messages"] if message["role"] == "assistant"
        )
        requested.set()
        await release.wait()
        return web.json_response({"error": "test finished"}, status=503)

    app = web.Application()
    app.router.add_post("/{path:.*}", hold_model_call)
    runner = web.AppRunner(app)
    try:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        agent, sandbox = setup
        agent.config.openclaw_version = DEFAULT_OPENCLAW_VERSION
        # At the default thinking level the CLI keeps a reply's reasoning only with this compat flag.
        agent.config.model_compat = {"requiresReasoningContentOnAssistantMessages": True}
        agent.server_client._build_server_base_url.return_value = f"http://127.0.0.1:{runner.addresses[0][1]}"
        directory = tmp_path / "session"
        (directory / "home/.openclaw").mkdir(parents=True)
        workdir = tmp_path / "task"
        workdir.mkdir()
        (workdir / "input.txt").write_text("retained after stop")
        request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "openclaw-smoke-a2"}})
        body = seed()
        body.sandbox_access.workdir = str(workdir)
        sandbox.expected_workdir = str(workdir)
        await agent.seed_agent_session(request, body)
        state = agent._session_records[body.agent_session_id].state
        # Move the staged plugin with the session so the fake launch can activate its replay policy.
        sandbox.files = {
            path.replace(f"{state.session.session_dir}/", f"{directory}/", 1): contents
            for path, contents in sandbox.files.items()
        }
        state.session.session_dir = str(directory)
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="Wait for the model response."))
        payload = staged(sandbox)
        payload["command"][:2] = [node, entrypoint]
        identities = directory / "node-identities.jsonl"
        preload = directory / "identity.cjs"
        preload.write_text(
            "const fs=require('node:fs');"
            "const stat=fs.readFileSync('/proc/self/stat','utf8').split(') ').pop().split(' ');"
            f"fs.appendFileSync({json.dumps(str(identities))},JSON.stringify({{pid:process.pid,pgid:Number(stat[2])}})+'\\n');"
        )
        payload["env"]["NODE_OPTIONS"] = f"--require={preload}"
        payload["env"]["NODE_COMPILE_CACHE"] = str(directory / "compile-cache")
        payload["env"]["HOME"] = str(tmp_path / "task-home")
        (directory / "home/.openclaw/openclaw.json").write_text(
            sandbox.files[f"{directory}/home/.openclaw/openclaw.json"]
        )
        shutil.copytree(Path(__file__).parents[1] / "provider_plugin", directory / "provider_plugin")
        (directory / "prompt.txt").write_text(payload.pop("prompt"))
        (directory / "params.sh").write_text(shell_assignments(payload))
        process = await asyncio.create_subprocess_exec(
            "bash",
            str(SUPERVISOR_SCRIPT),
            "--timeout",
            "90",
            "--cleanup-timeout",
            "1",
            "--receipt",
            str(directory / "cleanup.json"),
            "--stop-file",
            str(directory / "stop.request"),
            "--",
            "bash",
            str(HARNESS_RUNNER_SCRIPT),
            str(directory / "params.sh"),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            # A real model HTTP request proves the CLI completed startup. Holding its
            # response makes the forced-stop check independent of model throughput.
            await asyncio.wait_for(requested.wait(), 60)
            # The request after the tool call returns the first reply's reasoning in its own field.
            assert returned_reasoning == ["Read the input file first."]
            worker = json.loads((directory / "runtime.json").read_text())["pid"]
            observed = [json.loads(line) for line in identities.read_text().splitlines()]
            assert observed
            assert all(item["pgid"] == worker for item in observed), observed
            (directory / "stop.request").touch()
            process.send_signal(signal.SIGTERM)
            stdout, stderr = await asyncio.wait_for(process.communicate(), 15)
            assert process.returncode == 0, (stdout, stderr)
            receipt = json.loads((directory / "cleanup.json").read_text())
            assert receipt["cleanup_confirmed"] is True
            assert receipt["timed_out"] is False
            # The worker stopped during the second model call. Read the first tool exchange from SQLite.
            export = await asyncio.create_subprocess_exec(
                node,
                str(Path(__file__).resolve().parents[1] / "export_sessions.mjs"),
                entrypoint,
                str(directory / "home/.openclaw"),
                str(tmp_path / "transcripts"),
                directory.name,
            )
            try:
                assert await asyncio.wait_for(export.wait(), 30) == 0
            finally:
                if export.returncode is None:
                    export.kill()
                    await export.wait()
            transcript = tmp_path / "transcripts/main/sessions" / f"{directory.name}.jsonl"
            items = parse_openclaw_session(transcript.read_text())
            call, result = (item for item in items if item.type in {"function_call", "function_call_output"})
            assert call.name == "read" and call.call_id == result.call_id
            assert json.loads(call.arguments) == {"path": str(workdir / "input.txt")}
            assert "retained after stop" in result.output
            # The host path exports every agent, without a selected id and with an unrelated HOME, then reads
            # the session tree from the exported index by the transcript header id.
            host_export = await asyncio.create_subprocess_exec(
                node,
                str(Path(__file__).resolve().parents[1] / "export_sessions.mjs"),
                entrypoint,
                str(directory / "home/.openclaw"),
                str(tmp_path / "host-transcripts"),
                env={"PATH": os.environ["PATH"], "HOME": str(tmp_path / "unrelated-home")},
            )
            try:
                assert await asyncio.wait_for(host_export.wait(), 30) == 0
            finally:
                if host_export.returncode is None:
                    host_export.kill()
                    await host_export.wait()
            exported = tmp_path / "host-transcripts/main/sessions" / f"{directory.name}.jsonl"
            assert exported.read_text() == transcript.read_text()
            header = next(e for e in parse_openclaw_session_events(exported.read_text()) if e.get("type") == "session")
            assert header["id"] == directory.name
            tree, tree_gaps = discover_openclaw_session_tree(tmp_path / "host-transcripts", header["id"])
            assert [(key, parent) for key, parent, *_ in tree] == [(f"agent:main:explicit:{directory.name}", None)]
            assert tree_gaps == []
            for item in observed:
                stat = Path(f"/proc/{item['pid']}/stat")
                assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
        finally:
            (directory / "stop.request").touch()
            if process.returncode is None:
                process.send_signal(signal.SIGTERM)
            try:
                if process.returncode is None:
                    await asyncio.wait_for(process.communicate(), 15)
            finally:
                # Stop this test's worker group before awaiting pipe EOF on failure.
                # Killing only the supervisor could leave inherited output pipes open.
                runtime = directory / "runtime.json"
                if runtime.exists():
                    try:
                        os.killpg(json.loads(runtime.read_text())["pid"], signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                # Failure-path cleanup is limited to node PIDs recorded by this test.
                if identities.exists():
                    for line in identities.read_text().splitlines():
                        try:
                            os.kill(json.loads(line)["pid"], signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                if process.returncode is None:
                    process.kill()
                await asyncio.wait_for(process.communicate(), 5)
    finally:
        release.set()
        await runner.cleanup()
