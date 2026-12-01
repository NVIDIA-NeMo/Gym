# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise replay through the pinned CLI, its real exec tool, and its provider serializer."""

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest
from aiohttp import web

from responses_api_agents.openclaw_agent.setup_openclaw import DEFAULT_OPENCLAW_VERSION
from responses_api_agents.openclaw_agent.tests.test_provider_plugin import PLUGIN


async def test_pinned_cli_replays_model_whitespace_and_bash_without_changing_execution(tmp_path):
    entrypoint = os.environ.get("GYM_TEST_OPENCLAW_ENTRYPOINT")
    node = os.environ.get("GYM_TEST_OPENCLAW_NODE") or shutil.which("node")
    if not entrypoint or not node:
        pytest.skip("Set GYM_TEST_OPENCLAW_ENTRYPOINT and GYM_TEST_OPENCLAW_NODE to the pinned runtime")
    assert json.loads(Path(entrypoint).with_name("package.json").read_text())["version"] == DEFAULT_OPENCLAW_VERSION
    requests = []
    replies = [("bash", "\n\n"), ("exec", "\t \n"), ("bash", "Running the next command.")]

    async def model_reply(request):
        body = await request.json()
        requests.append(body)
        index = len(requests) - 1
        if index < len(replies):
            name, content = replies[index]
            arguments = json.dumps({"command": f"printf replay-evidence-{index}"})
            deltas = [
                {"role": "assistant", "content": content},
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call.replay:{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments[:12]},
                        }
                    ]
                },
                {"tool_calls": [{"index": 0, "function": {"arguments": arguments[12:]}}]},
            ]
            finish = "tool_calls"
        else:
            deltas, finish = [{"role": "assistant", "content": "Completed all three commands."}], "stop"
        chunks = [
            {"id": f"chatcmpl-replay-{index}", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            for delta in deltas
        ]
        chunks.append(
            {"id": f"chatcmpl-replay-{index}", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        )
        return web.Response(
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
            content_type="text/event-stream",
        )

    app = web.Application()
    app.router.add_post("/{path:.*}", model_reply)
    runner = web.AppRunner(app)
    process = None
    try:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        state = tmp_path / "state"
        state.mkdir()
        workspace = tmp_path / "task"
        workspace.mkdir()
        config = {
            "agents": {
                "defaults": {
                    "workspace": str(workspace),
                    "skipBootstrap": True,
                    "skills": [],
                    "model": {"primary": "nemo/replay-test"},
                    "sandbox": {"mode": "off"},
                }
            },
            "memory": {"search": {"enabled": False}},
            "tools": {
                "allow": ["exec"],
                "toolSearch": False,
                "exec": {"host": "gateway", "security": "full", "ask": "off"},
            },
            "models": {
                "providers": {
                    "nemo": {
                        "api": "openai-completions",
                        "baseUrl": f"http://127.0.0.1:{runner.addresses[0][1]}/v1",
                        "apiKey": "EMPTY",  # pragma: allowlist secret
                        "models": [
                            {
                                "id": "replay-test",
                                "name": "replay-test",
                                "api": "openai-completions",
                                "reasoning": True,
                                "input": ["text"],
                                "contextWindow": 32768,
                                "maxTokens": 1024,
                            }
                        ],
                    }
                }
            },
            "plugins": {
                "enabled": True,
                "allow": ["nemo-gym"],
                "load": {"paths": [str(PLUGIN)]},
                "entries": {"nemo-gym": {"enabled": True}},
            },
        }
        config_path = state / "openclaw.json"
        config_path.write_text(json.dumps(config))
        process = await asyncio.create_subprocess_exec(
            node,
            entrypoint,
            "agent",
            "--local",
            "--json",
            "--agent",
            "main",
            "--session-id",
            "replay-regression",
            "--thinking",
            "off",
            "--model",
            "nemo/replay-test",
            "--message",
            "Run the requested commands, then report completion.",
            "--timeout",
            "60",
            cwd=workspace,
            env={
                **os.environ,
                "OPENCLAW_STATE_DIR": str(state),
                "OPENCLAW_CONFIG_PATH": str(config_path),
                "NEMO_GYM_OPENCLAW_REPLAY_RECEIPT": str(state / "policy.ready"),
                "OPENCLAW_TELEMETRY": "0",
                "CLAWHUB_DISABLE_TELEMETRY": "1",
                "OPENCLAW_EXEC_SHELL_SNAPSHOT": "0",
                "OPENCLAW_NO_RESPAWN": "1",
            },
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), 90)
        assert process.returncode == 0, (stdout.decode(errors="replace"), stderr.decode(errors="replace"))
        (tmp_path / "model-requests.json").write_text(json.dumps(requests, indent=2))
        assert len(requests) == 4
        for replay in requests[1:]:
            assistants = [message for message in replay["messages"] if message.get("tool_calls")]
            results = [message for message in replay["messages"] if message["role"] == "tool"]
            assert len(assistants) == len(results)
            for index, (assistant, result) in enumerate(zip(assistants, results)):
                name, content = replies[index]
                assert {"content": assistant.get("content"), "tool_calls": assistant["tool_calls"]} == {
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"call.replay:{index}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(
                                    {"command": f"printf replay-evidence-{index}"}, separators=(",", ":")
                                ),
                            },
                        }
                    ],
                }
                assert result["tool_call_id"] == f"call.replay:{index}"
                assert result["content"] == f"replay-evidence-{index}"
        assert "Completed all three commands." in stdout.decode(errors="replace")
    finally:
        if process and process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.communicate(), 10)
        await runner.cleanup()
