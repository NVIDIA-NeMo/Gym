# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymResponseFunctionToolCall,
)
from responses_api_agents.simple_strands_agent.app import (
    SimpleStrandsAgent,
    SimpleStrandsAgentConfig,
    SimpleStrandsAgentRunRequest,
    _extract_instruction,
    trajectory_to_output_items,
)


def test_extract_instruction() -> None:
    instruction, system = _extract_instruction(
        [
            NeMoGymEasyInputMessage(role="system", content="Be precise"),
            NeMoGymEasyInputMessage(role="developer", content="Use tools"),
            NeMoGymEasyInputMessage(role="user", content="Old task"),
            {"role": "assistant", "content": "Previous answer"},
            NeMoGymEasyInputMessage(role="user", content="Solve this"),
        ]
    )
    assert instruction == "User: Old task\n\nAssistant: Previous answer\n\nUser: Solve this"
    assert system == "Be precise\n\nUse tools"


def test_extract_single_turn_instruction_unchanged() -> None:
    instruction, system = _extract_instruction([NeMoGymEasyInputMessage(role="user", content="Solve this")])
    assert instruction == "Solve this"
    assert system is None


def test_trajectory_preserves_reasoning_and_tools() -> None:
    messages = [
        {"role": "user", "content": [{"text": "Solve"}]},
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "I should calculate."}}},
                {
                    "toolUse": {
                        "toolUseId": "call-1",
                        "name": "bash",
                        "input": {"command": "printf 42"},
                    }
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call-1",
                        "status": "success",
                        "content": [{"text": "42"}],
                    }
                }
            ],
        },
        {"role": "assistant", "content": [{"text": "\\boxed{42}"}]},
    ]
    output = trajectory_to_output_items(messages)

    assert [item.type for item in output] == [
        "reasoning",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert isinstance(output[1], NeMoGymResponseFunctionToolCall)
    assert output[2].output == "42"
    assert output[3].content[0].text == "\\boxed{42}"


@pytest.mark.asyncio
async def test_run_skips_verification() -> None:
    config = SimpleStrandsAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="simple_strands_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy"),
        resources_server=ResourcesServerRef(type="resources_servers", name="reasoning_gym"),
        skip_verification=True,
        skip_verification_reward=0.25,
    )
    client = MagicMock(spec=ServerClient)
    seed_response = AsyncMock(cookies={"session": "seeded"})
    seed_response.headers = {"x-ng-checkpoint-resources-session-id": "strands-session"}
    agent_response = AsyncMock(cookies={"session": "agent"})
    agent_response.read.return_value = json.dumps(
        {
            "id": "response_id",
            "created_at": 1,
            "model": "model",
            "object": "response",
            "status": "incomplete",
            "output": [
                {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "", "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    ).encode()
    close_response = AsyncMock(ok=True)
    client.post = AsyncMock(side_effect=[seed_response, agent_response, close_response])
    agent = SimpleStrandsAgent(config=config, server_client=client)

    result = await agent.run(
        SimpleNamespace(cookies={}),
        SimpleStrandsAgentRunRequest(responses_create_params={"input": []}),
    )

    assert result.reward == 0.25
    # An iteration-limited run ends with an empty message but did not finish naturally.
    assert result.finished_naturally is False
    assert result.model_extra["verification_skipped"] is True
    assert [call.kwargs["url_path"] for call in client.post.call_args_list] == [
        "/seed_session",
        "/v1/responses",
        "/close_session",
    ]
    close_call = client.post.call_args_list[-1].kwargs
    assert close_call["server_name"] == "reasoning_gym"
    assert close_call["cookies"] == {"session": "seeded"}
    assert close_call["json"]["resources_session_id"] == "strands-session"


@pytest.mark.asyncio
async def test_run_ssa_raises_on_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Process:
        pid = 123
        returncode = 1

        async def communicate(self, input=None):
            return b"", b"failed"

    async def create_subprocess_exec(*args, **kwargs):
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess_exec)
    agent = SimpleNamespace(config=SimpleNamespace(timeout=1))
    with pytest.raises(RuntimeError, match="SSA failed: failed"):
        await SimpleStrandsAgent._run_ssa(agent, {}, tmp_path)


@pytest.mark.asyncio
async def test_run_ssa_raises_on_missing_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Process:
        pid = 123
        returncode = 0

        async def communicate(self, input=None):
            return b"", b""

    async def create_subprocess_exec(*args, **kwargs):
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess_exec)
    agent = SimpleNamespace(config=SimpleNamespace(timeout=1))
    with pytest.raises(RuntimeError, match="SSA did not produce a result"):
        await SimpleStrandsAgent._run_ssa(agent, {}, tmp_path)


@pytest.mark.asyncio
async def test_run_ssa_terminates_on_cancellation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Process:
        pid = 123
        returncode = None

        def __init__(self):
            self.started = asyncio.Event()
            self.stopped = asyncio.Event()

        async def communicate(self, input=None):
            self.started.set()
            await self.stopped.wait()
            return b"", b""

    process = Process()

    async def create_subprocess_exec(*args, **kwargs):
        return process

    def killpg(pid, sig):
        process.returncode = -sig
        process.stopped.set()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess_exec)
    monkeypatch.setattr("responses_api_agents.simple_strands_agent.app.os.killpg", killpg)
    agent = SimpleNamespace(
        config=SimpleNamespace(timeout=60),
        _terminate_process=SimpleStrandsAgent._terminate_process,
    )
    task = asyncio.create_task(SimpleStrandsAgent._run_ssa(agent, {}, tmp_path))
    await process.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode == -signal.SIGTERM


def _strands_agent(*, skip_verification: bool = True, skip_verification_reward: float = 0.25) -> SimpleStrandsAgent:
    config = SimpleStrandsAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="simple_strands_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy"),
        resources_server=ResourcesServerRef(type="resources_servers", name="reasoning_gym"),
        skip_verification=skip_verification,
        skip_verification_reward=skip_verification_reward,
    )
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"observability_enabled": True}
    return SimpleStrandsAgent(config=config, server_client=client)


def _strands_response_bytes(text: str) -> bytes:
    return json.dumps(
        {
            "id": f"resp-{text}",
            "created_at": 1,
            "model": "model",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    ).encode()


@pytest.mark.asyncio
async def test_run_skip_verification_closes_seeded_session_and_keeps_concurrent_session_open() -> None:
    agent = _strands_agent(skip_verification=True, skip_verification_reward=0.6)
    open_sessions: dict[str, str] = {}
    closes: list[dict] = []
    next_id = 0
    both_seeded = asyncio.Event()
    second_waiting = asyncio.Event()
    release_second = asyncio.Event()

    async def post(*, server_name, url_path, json=None, cookies=None, **kwargs):
        nonlocal next_id
        if url_path == "/seed_session":
            next_id += 1
            sid = f"strands-sid-{next_id}"
            cookie_val = f"strands-cookie-{next_id}"
            open_sessions[sid] = cookie_val
            if len(open_sessions) == 2:
                both_seeded.set()
            resp = AsyncMock(ok=True, cookies={"resources_session": cookie_val})
            resp.headers = {"x-ng-checkpoint-resources-session-id": sid}
            resp.read.return_value = b"{}"
            return resp
        if url_path.endswith("/v1/responses"):
            await both_seeded.wait()
            if "/2-0/" in url_path:
                second_waiting.set()
                await release_second.wait()
            resp = AsyncMock(ok=True, cookies={"agent_session": "agent-only"})
            resp.read.return_value = _strands_response_bytes(url_path)
            return resp
        if url_path == "/close_session":
            closes.append({"server_name": server_name, "json": json, "cookies": dict(cookies or {})})
            sid = json["resources_session_id"]
            assert open_sessions.get(sid) == (cookies or {}).get("resources_session")
            del open_sessions[sid]
            resp = AsyncMock(ok=True)
            resp.read.return_value = b"{}"
            return resp
        raise AssertionError(f"Unexpected path {url_path}")

    agent.server_client.post = AsyncMock(side_effect=post)
    body_1 = SimpleStrandsAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "a"}, "_ng_task_index": 1, "_ng_rollout_index": 0}
    )
    body_2 = SimpleStrandsAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "b"}, "_ng_task_index": 2, "_ng_rollout_index": 0}
    )

    task_1 = asyncio.create_task(agent.run(SimpleNamespace(cookies={}), body_1))
    task_2 = asyncio.create_task(agent.run(SimpleNamespace(cookies={}), body_2))

    await asyncio.wait_for(second_waiting.wait(), timeout=5)
    result_1 = await asyncio.wait_for(task_1, timeout=5)

    assert result_1.reward == 0.6
    assert result_1.model_extra["verification_skipped"] is True
    assert result_1.response.output[0].content[0].text == "/ng-rollout/1-0/v1/responses"
    assert len(closes) == 1
    assert closes[0]["json"]["episode_id"] == {"rollout_id": "1-0", "attempt": 0}
    assert len(open_sessions) == 1
    assert closes[0]["json"]["resources_session_id"] not in open_sessions

    release_second.set()
    result_2 = await asyncio.wait_for(task_2, timeout=5)

    assert result_2.reward == 0.6
    assert result_2.model_extra["verification_skipped"] is True
    assert result_2.response.output[0].content[0].text == "/ng-rollout/2-0/v1/responses"
    assert open_sessions == {}
    assert len(closes) == 2
    assert closes[1]["json"]["episode_id"] == {"rollout_id": "2-0", "attempt": 0}
    assert closes[0]["json"]["resources_session_id"] != closes[1]["json"]["resources_session_id"]
    assert closes[0]["cookies"] != closes[1]["cookies"]


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_verification", [True, False])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_run_closes_seeded_session_on_error_and_cancellation(
    skip_verification: bool, error_type: type[BaseException], close_fails: bool
) -> None:
    agent = _strands_agent(skip_verification=skip_verification)
    closes: list[dict] = []
    started = asyncio.Event()

    async def post(*, server_name, url_path, json=None, cookies=None, **kwargs):
        if url_path == "/seed_session":
            resp = AsyncMock(ok=True, cookies={"session": "seeded-strands"})
            resp.headers = {"x-ng-checkpoint-resources-session-id": "sid-strands-err"}
            resp.read.return_value = b"{}"
            return resp
        if url_path.endswith("/v1/responses"):
            if error_type is asyncio.CancelledError:
                started.set()
                await asyncio.Event().wait()
            raise RuntimeError("strands failure")
        if url_path == "/close_session":
            closes.append({"json": json, "cookies": dict(cookies or {})})
            if close_fails:
                raise ConnectionError("close error")
            return AsyncMock(ok=True)
        raise AssertionError(f"Unexpected path {url_path}")

    agent.server_client.post = AsyncMock(side_effect=post)
    body = SimpleStrandsAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "a"}, "_ng_task_index": 4, "_ng_rollout_index": 1}
    )

    if error_type is asyncio.CancelledError:
        task = asyncio.create_task(agent.run(SimpleNamespace(cookies={}), body))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="strands failure"):
            await agent.run(SimpleNamespace(cookies={}), body)

    assert closes == [
        {
            "json": {"resources_session_id": "sid-strands-err", "episode_id": {"rollout_id": "4-1", "attempt": 0}},
            "cookies": {"session": "seeded-strands"},
        }
    ]


@pytest.mark.asyncio
async def test_run_does_not_close_session_when_seed_fails() -> None:
    agent = _strands_agent(skip_verification=True)
    calls: list[str] = []

    async def post(*, url_path, **kwargs):
        calls.append(url_path)
        raise RuntimeError("seed boom")

    agent.server_client.post = AsyncMock(side_effect=post)
    body = SimpleStrandsAgentRunRequest.model_validate({"responses_create_params": {"input": "a"}})

    with pytest.raises(RuntimeError, match="seed boom"):
        await agent.run(SimpleNamespace(cookies={}), body)

    assert calls == ["/seed_session"]
