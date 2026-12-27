# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import threading
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from responses_api_agents.osworld_agent import client as osworld_client
from responses_api_agents.osworld_agent.agent_contract import OSWorldPolicyConfig
from responses_api_agents.osworld_agent.delegation import DelegationResult, OSWorldDelegate
from responses_api_agents.osworld_agent.harness_mcp import create_app, load_agent_config
from responses_api_agents.osworld_agent.super35_protocol import SUPER35_TOOLS


_CLICK = (
    "Click the corner.\n<tool_call><function=exec_py>"
    "<parameter=code_block>pyautogui.click(1.0, 1.0)</parameter></function></tool_call>"
)
_DONE = "Finish.\n<tool_call><function=computer.terminate><parameter=status>success</parameter></function></tool_call>"
_FAIL = _DONE.replace("success", "failure")


def _with_answer(reply: str, answer: str) -> str:
    return reply.replace("</function>", f"<parameter=answer>{answer}</parameter></function>")


class Desktop:
    """A live desktop with no lifecycle methods. Each action changes the next screenshot."""

    def __init__(self) -> None:
        self.commands: list[str] = []
        self.result: object = {"status": "success", "returncode": 0, "output": "private feedback"}

    def get_screenshot(self) -> bytes:
        image = Image.new("RGB", (80, 60), (len(self.commands), 0, 0))
        buffer = BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()

    def execute_python_command(self, command: str) -> object:
        self.commands.append(command)
        return self.result


def _delegate(desktop: Desktop, model, *, steps: int = 4, timeout: float = 10) -> OSWorldDelegate:
    return OSWorldDelegate(
        desktop,
        model="specialist",
        messages_model_fn=model,
        policy=load_agent_config(max_steps=steps, image_block_k=2, image_boundary_s=1),
        timeout_seconds=timeout,
    )


def _rpc(client: TestClient, method: str, **params: object) -> dict:
    response = client.post(
        "/mcp",
        headers={"Accept": "application/json, text/event-stream"},
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
    )
    response.raise_for_status()
    return response.json()["result"]


def test_mcp_delegates_goals_and_keeps_history_in_the_specialist() -> None:
    desktop = Desktop()
    replies = iter([_CLICK, _CLICK, _with_answer(_DONE, "File opened."), _with_answer(_FAIL, "File is read-only.")])
    prompts = []

    def model(messages: list[dict], payload: dict) -> dict:
        prompts.append(messages)
        return {"content": next(replies), "reasoning_content": "private reasoning", "finish_reason": "stop"}

    with TestClient(create_app(_delegate(desktop, model)), base_url="http://127.0.0.1:8767") as client:
        (tool,) = _rpc(client, "tools/list")["tools"]
        assert tool["name"] == "osworld_run"
        assert list(tool["inputSchema"]["properties"]) == ["goal"]
        assert tool["inputSchema"]["required"] == ["goal"]
        for goal in ["   ", "x" * 8193]:
            assert _rpc(client, "tools/call", name="osworld_run", arguments={"goal": goal})["isError"]
        first = _rpc(client, "tools/call", name="osworld_run", arguments={"goal": "Open the file"})
        second = _rpc(client, "tools/call", name="osworld_run", arguments={"goal": "Edit the file"})

    for result, status, steps, answer in (
        (first, "done", 3, "File opened."),
        (second, "failed", 1, "File is read-only."),
    ):
        assert result["structuredContent"] == {
            "status": status,
            "steps": steps,
            "answer": answer,
            "stop_reason": None,
            "verification": "unverified",
        }
        assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    assert "private" not in json.dumps([first, second])
    assert "image_url" not in json.dumps([first, second])
    assert desktop.commands == ["pyautogui.click(79, 59)"] * 2
    assert len(prompts) == 4
    assert "private feedback" in prompts[1][-1]["content"][0]["text"]
    assert "private reasoning" in json.dumps(prompts[1])
    # At K=2, S=1 the third turn keeps the first and current images.
    assert json.dumps(prompts[2]).count("data:image/") == 2
    assert "[Image omitted for text cleaning]" in json.dumps(prompts[2])
    assert len(prompts[3]) == 2
    assert "Edit the file" in json.dumps(prompts[3])
    assert "Open the file" not in json.dumps(prompts[3])
    assert prompts[3][1]["content"][1] == prompts[2][-1]["content"][1]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [(_CLICK, "step_limit"), ("malformed", "agent_stopped"), (_FAIL, "failed"), (_DONE, "done")],
)
async def test_stopping_conditions(reply: str, expected: str) -> None:
    desktop = Desktop()
    delegate = _delegate(desktop, lambda *_: {"content": reply}, steps=1)
    result = await delegate.run_on_session("Open the file")
    assert result.status == expected
    assert result.steps == 1
    assert len(desktop.commands) == int(reply == _CLICK)


async def test_only_the_selected_terminal_action_can_return_an_answer() -> None:
    desktop = Desktop()
    replies = iter([_CLICK + _with_answer(_DONE, "private ignored action"), _DONE])

    def model(*_args):
        return {"content": next(replies), "reasoning_content": "private reasoning"}

    result = await _delegate(desktop, model).run_on_session("Click once")
    assert result == DelegationResult(status="done", steps=2, answer=None)
    assert desktop.commands == ["pyautogui.click(79, 59)"]


async def test_rejected_termination_exposes_only_the_stop_code() -> None:
    reply = _with_answer(_DONE.replace("success", "unknown"), "private parser input")
    delegate = _delegate(Desktop(), lambda *_: {"content": reply})
    result = await delegate.run_on_session("Read the document")
    assert result == DelegationResult(status="agent_stopped", steps=1, stop_reason="model_response_unparseable")
    assert "private" not in result.model_dump_json()


async def test_forced_failure_at_the_budget_is_not_a_specialist_answer() -> None:
    policy = load_agent_config(max_steps=1)
    policy.agent_kwargs["unterminated_episode_policy"] = "fail"
    delegate = OSWorldDelegate(
        Desktop(),
        model="specialist",
        messages_model_fn=lambda *_: {"content": _CLICK},
        policy=policy,
        timeout_seconds=10,
    )
    assert await delegate.run_on_session("Click once") == DelegationResult(status="step_limit", steps=1)


async def test_lost_execution_reply_is_not_retried() -> None:
    desktop = Desktop()
    desktop.result = None
    delegate = _delegate(desktop, lambda *_: {"content": _CLICK})
    assert await delegate.run_on_session("Click once") == DelegationResult(status="desktop_error", steps=1)
    assert len(desktop.commands) == 1


async def test_rejects_concurrent_writer_and_drops_a_late_prediction() -> None:
    started = threading.Event()
    release = threading.Event()
    desktop = Desktop()

    def model(*_args: object) -> dict:
        started.set()
        release.wait(timeout=5)
        return {"content": _CLICK}

    delegate = _delegate(desktop, model, timeout=0.1)
    task = asyncio.create_task(delegate.run_on_session("First"))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        assert await delegate.run_on_session("Concurrent") == DelegationResult(status="busy", steps=0)
        await asyncio.sleep(0.15)
    finally:
        release.set()
    assert await task == DelegationResult(status="timeout", steps=1)
    assert desktop.commands == []


async def test_rollout_and_delegation_share_the_same_desktop_steps(monkeypatch, tmp_path) -> None:
    """Same inputs and replies must yield the same observations, decisions and execution feedback."""
    owner_events = []
    owned = Desktop()
    attached = Desktop()

    class TaskEnv:
        def __init__(self, **_kwargs):
            self.controller = owned

        def reset(self, task_config):
            owner_events.append("reset")

        def _get_obs(self):
            return {"screenshot": self.controller.get_screenshot()}

        def step(self, action, delay):
            if action not in {"DONE", "FAIL", "WAIT"}:
                self.controller.execute_python_command(action)
            return self._get_obs(), 0.0, action in {"DONE", "FAIL"}, {}

        def evaluate(self):
            owner_events.append("evaluate")
            return 1.0

        def close(self):
            owner_events.append("close")

    load = osworld_client.load_attr
    monkeypatch.setattr(osworld_client, "load_attr", lambda path: TaskEnv if path == "test.TaskEnv" else load(path))
    monkeypatch.setenv("OSWORLD_COLD_BOOT_MIN_PNG_BYTES", "1")
    prompts = []
    replies = iter([_CLICK, _CLICK, _DONE] * 2)
    payloads = []

    def model(messages, payload):
        prompts.append(messages)
        payloads.append(payload)
        return {"content": next(replies), "finish_reason": "stop"}

    goal = "Click the corner twice"
    policy = load_agent_config(max_steps=4, image_block_k=2, image_boundary_s=1)
    resolved = policy.resolve(None, screen_size=(80, 60))
    rollout = osworld_client.run_osworld_task(
        {"id": "shared", "instruction": goal},
        model_fn=lambda *_: pytest.fail("unexpected text policy"),
        messages_model_fn=model,
        policy_model_name="specialist",
        runner_name=policy.runner_name,
        env_class_path="test.TaskEnv",
        agent_class_path=policy.agent_class_path,
        agent_kwargs=resolved.agent_kwargs,
        history_policy=resolved.history_policy.to_config(),
        model_protocol_id=resolved.model_protocol_id,
        agent_contract=resolved.contract,
        policy_max_tokens=policy.max_tokens,
        policy_temperature=policy.temperature,
        policy_top_p=policy.top_p,
        screen_size=(80, 60),
        cache_dir=str(tmp_path),
        max_steps=policy.max_steps,
    )
    assert rollout.error is None
    assert rollout.evaluation_completed and rollout.score == 1
    assert rollout.episode_end == "done"
    records = []
    delegated = await _delegate(attached, model).run_on_session(goal, on_step=records.append)
    assert delegated == DelegationResult(status="done", steps=3)
    assert owner_events == ["reset", "evaluate", "close"]
    assert owned.commands == attached.commands == ["pyautogui.click(79, 59)"] * 2
    assert len(prompts) == 6 and prompts[:3] == prompts[3:]
    for gym, mcp in zip(payloads[:3], payloads[3:], strict=True):
        # Gym also logs the task identity locally. The transport never forwards those two fields.
        assert gym == {
            **mcp,
            "_osworld_log_context": {**mcp["_osworld_log_context"], "adapter": "gym", "task_id": "shared"},
        }
    assert "private feedback" in json.dumps(prompts[1])
    assert "[Image omitted for text cleaning]" in json.dumps(prompts[2])
    assert len(rollout.steps) == len(records) == 3
    assert records == rollout.steps
    assert all(record.info["agent"]["model_calls"] for record in records)


async def test_model_timeout_is_private_and_leaves_the_desktop_available() -> None:
    desktop = Desktop()
    replies = iter([osworld_client.OSWorldModelTimeoutError("private endpoint"), _DONE])

    def model(*_args):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return {"content": reply}

    delegate = _delegate(desktop, model)
    assert await delegate.run_on_session("First") == DelegationResult(
        status="timeout", steps=1, stop_reason="model_timeout"
    )
    assert await delegate.run_on_session("Next") == DelegationResult(status="done", steps=1)
    assert desktop.commands == []


async def test_policy_overlay_switches_protocol_without_changing_the_tool(tmp_path) -> None:
    profile = tmp_path / "super35.yaml"
    profile.write_text(
        "osworld_simple_agent:\n  responses_api_agents:\n    osworld_agent:\n      runner_name: nemotron_super35_agent\n"
    )
    desktop = Desktop()
    payloads = []
    replies = iter([_CLICK.replace("1.0, 1.0", "0.5, 0.25"), _with_answer(_DONE, "Clicked.")])

    def model(messages, payload):
        payloads.append(payload)
        return {"content": next(replies), "finish_reason": "stop"}

    policy = load_agent_config(profile)
    delegate = OSWorldDelegate(desktop, model="specialist", messages_model_fn=model, policy=policy, timeout_seconds=10)
    assert await delegate.run_on_session("Click once") == DelegationResult(status="done", steps=2, answer="Clicked.")
    assert payloads[0]["tools"] == list(SUPER35_TOOLS)
    assert desktop.commands == ["exec('pyautogui.click(40, 15)')"]
    with pytest.raises(ValueError, match="canonical_harness"):
        load_agent_config(profile, image_block_k=2)


def test_delegation_checks_policy_contract_and_guest_compatibility() -> None:
    def create(policy):
        return OSWorldDelegate(
            Desktop(), model="specialist", messages_model_fn=lambda *_: None, policy=policy, timeout_seconds=10
        )

    policy = load_agent_config()
    policy.agent_kwargs_by_rollout_purpose = {"training": {"parse_retries": 1}}
    with pytest.raises(ValueError, match="contracts differ"):
        create(policy)
    with pytest.raises(ValueError, match="screenshot/pyautogui"):
        create(OSWorldPolicyConfig(runner_name="prompt_agent"))
    with pytest.raises(ValueError, match="image_block_k"):
        create(load_agent_config(image_block_k=1, image_boundary_s=2))


def test_mcp_profile_cannot_override_desktop_lifecycle(tmp_path) -> None:
    profile = tmp_path / "bad.yaml"
    profile.write_text(
        "osworld_simple_agent:\n  responses_api_agents:\n    osworld_agent:\n      provider_name: docker\n"
    )
    with pytest.raises(ValueError, match="provider_name"):
        load_agent_config(profile)
