# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check tool replay, final response identity and proactive compaction with the pinned CLI."""

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest
from aiohttp import web

from responses_api_agents.openclaw_agent.app import (
    _retained_model_response_id,
    parse_openclaw_session,
    parse_openclaw_session_events,
)
from responses_api_agents.openclaw_agent.setup_openclaw import DEFAULT_OPENCLAW_VERSION
from responses_api_agents.openclaw_agent.tests.test_app import _make_agent
from responses_api_agents.openclaw_agent.tests.test_provider_plugin import PLUGIN


@pytest.mark.parametrize(
    ("mode", "enabled", "expect_summary"),
    [(None, None, False), (None, False, False), ("default", None, True), ("default", False, False)],
)
async def test_pinned_cli_replay_and_proactive_compaction(
    tmp_path: Path, mode: str | None, enabled: bool | None, expect_summary: bool
) -> None:
    workspace = tmp_path / "task"
    workspace.mkdir()
    entrypoint = os.environ.get("GYM_TEST_OPENCLAW_ENTRYPOINT")
    node = os.environ.get("GYM_TEST_OPENCLAW_NODE") or shutil.which("node")
    if not entrypoint or not node:
        pytest.skip("Set GYM_TEST_OPENCLAW_ENTRYPOINT and GYM_TEST_OPENCLAW_NODE to the pinned runtime")
    assert json.loads(Path(entrypoint).with_name("package.json").read_text())["version"] == DEFAULT_OPENCLAW_VERSION
    requests = []
    replies = [("bash", "\n\n"), ("exec", "\t \n"), ("bash", "Running the next command.")]
    # Pad the tool history so there are entries to summarize outside keepRecentTokens.
    commands = [f"printf replay-evidence-{i} | tee command-{i}.txt # " + "x" * 8000 for i in range(len(replies))]

    async def model_reply(request: web.Request) -> web.Response:
        body = await request.json()
        requests.append(body)
        index = len(requests) - 1
        if index < len(replies):
            name, content = replies[index]
            arguments = json.dumps({"command": commands[index]})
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
        elif index == len(replies):
            deltas, finish = [{"role": "assistant", "content": "Completed all three commands."}], "stop"
        else:
            deltas, finish = [{"role": "assistant", "content": "Summary of the command history."}], "stop"
        chunks = [
            {"id": f"chatcmpl-replay-{index}", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            for delta in deltas
        ]
        chunks.append(
            {"id": f"chatcmpl-replay-{index}", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
        )
        if index == len(replies):
            # Cross the pinned CLI's 24,576-token threshold only after the task answer.
            chunks.append(
                {
                    "id": f"chatcmpl-replay-{index}",
                    "choices": [],
                    "usage": {"prompt_tokens": 27000, "completion_tokens": 8, "total_tokens": 27008},
                }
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
        config = {
            "agents": {
                "defaults": {
                    "workspace": str(workspace),
                    "skipBootstrap": True,
                    "skills": [],
                    "model": {"primary": "nemo/replay-test"},
                    "sandbox": {"mode": "off"},
                    "compaction": {"keepRecentTokens": 1024},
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
                                "compat": {"supportsUsageInStreaming": True},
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
        agent = _make_agent(
            openclaw_version=DEFAULT_OPENCLAW_VERSION, compaction_mode=mode, compaction_enabled=enabled
        )
        config = agent._build_openclaw_config(config)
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
        (tmp_path / "stdout.log").write_bytes(stdout)
        (tmp_path / "stderr.log").write_bytes(stderr)
        (tmp_path / "model-requests.json").write_text(json.dumps(requests, indent=2))
        assert process.returncode == 0, (stdout.decode(errors="replace"), stderr.decode(errors="replace"))
        assert (state / "policy.ready").read_text() == "nemo-gym-replay-v1\n"
        for index in range(len(replies)):
            evidence = workspace / f"command-{index}.txt"
            assert evidence.read_text() == f"replay-evidence-{index}"
        assert len(requests) == 4 + int(expect_summary)
        if expect_summary:
            assert "context summarization" in requests[4]["messages"][0]["content"].lower()
        for expected_calls, replay in enumerate(requests[1:4], start=1):
            assistants = [message for message in replay["messages"] if message.get("tool_calls")]
            results = [message for message in replay["messages"] if message["role"] == "tool"]
            assert len(assistants) == len(results) == expected_calls
            for index, (assistant, result) in enumerate(zip(assistants, results)):
                _, content = replies[index]
                assert {"content": assistant.get("content"), "tool_calls": assistant["tool_calls"]} == {
                    "content": content if content.strip() else None,
                    "tool_calls": [
                        {
                            "id": f"call.replay:{index}",
                            "type": "function",
                            "function": {
                                "name": "exec",
                                "arguments": json.dumps(
                                    {"command": commands[index]},
                                    separators=(",", ":"),
                                ),
                            },
                        }
                    ],
                }
                assert result["tool_call_id"] == f"call.replay:{index}"
                assert result["content"] == f"replay-evidence-{index}"
        # Use the adapter's actual SQLite exporter and transcript projection.
        destination = tmp_path / "exported"
        process = await asyncio.create_subprocess_exec(
            node,
            str(PLUGIN.parent / "export_sessions.mjs"),
            entrypoint,
            str(state),
            str(destination),
            "replay-regression",
            env={**os.environ, "OPENCLAW_STATE_DIR": str(state), "OPENCLAW_CONFIG_PATH": str(config_path)},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        exported_stdout, exported_stderr = await asyncio.wait_for(process.communicate(), 30)
        assert process.returncode == 0, (
            exported_stdout.decode(errors="replace"),
            exported_stderr.decode(errors="replace"),
        )
        transcript = destination / "main/sessions/replay-regression.jsonl"
        items = parse_openclaw_session(transcript.read_text())
        from nemo_gym.config import ModelServerRef
        from nemo_gym.trajectory import ToolCallObservation
        from responses_api_agents.openclaw_agent.observability import build_openclaw_observations

        observations = build_openclaw_observations(
            "replay-regression",
            items,
            parse_openclaw_session_events(transcript.read_text()),
            transcript_available=True,
            model_ref=ModelServerRef(type="responses_api_models", name="policy"),
            agent_instance="openclaw.test",
        )
        tools = [record for record in observations.records if isinstance(record, ToolCallObservation)]
        assert [t.model_call_ref.response_id for t in tools] == [f"chatcmpl-replay-{i}" for i in range(3)]
        assert len({t.span_id for t in tools}) == 3
        assert all(t.timings[0].clock_domain and t.timings[0].duration_source == "reported" for t in tools)
        assert (
            _retained_model_response_id(
                parse_openclaw_session_events(transcript.read_text()),
                items,
                session_id="replay-regression",
                include_reasoning=False,
            )
            == "chatcmpl-replay-3"
        )
        assert [item.name for item in items if item.type == "function_call"] == ["exec"] * 3
        assert [item.output for item in items if item.type == "function_call_output"] == [
            f"replay-evidence-{index}" for index in range(3)
        ]
        assert "Completed all three commands." in stdout.decode(errors="replace")
    finally:
        if process and process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.communicate(), 10)
        await runner.cleanup()
