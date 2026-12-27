# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a desktop subgoal against the guest that the episode already owns."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from io import BytesIO
from typing import Literal, Protocol

import anyio
from PIL import Image
from pydantic import BaseModel

from responses_api_agents.osworld_agent.adapter_agents import MODEL_FAILURE_OUTCOMES
from responses_api_agents.osworld_agent.agent_contract import OSWorldPolicyConfig, RolloutPurpose
from responses_api_agents.osworld_agent.client import DesktopLoop, MessagesModelFn, StepRecord, build_protocol_agent
from responses_api_agents.osworld_agent.rollout_outcome import CONTEXT_LIMIT_STOP_REASON
from responses_api_agents.osworld_agent.runner_registry import MODEL_PROTOCOL_RUNNER_KINDS


_LOG = logging.getLogger(__name__)
_PUBLIC_STOP_REASONS = frozenset(
    {*MODEL_FAILURE_OUTCOMES.values(), CONTEXT_LIMIT_STOP_REASON, "model_response_invalid"}
)


class DesktopController(Protocol):
    """The subset of OSWorld's PythonController available during delegation."""

    def get_screenshot(self) -> bytes | None: ...

    def execute_python_command(self, command: str) -> object: ...


class DelegationResult(BaseModel):
    """What the specialist reported. Only the episode verifier can assign a score."""

    status: Literal["done", "failed", "agent_stopped", "step_limit", "timeout", "busy", "desktop_error"]
    steps: int
    answer: str | None = None
    stop_reason: str | None = None
    verification: Literal["unverified"] = "unverified"


class OSWorldDelegate:
    """Serialize goals on one live desktop. Each goal gets its own model history."""

    def __init__(
        self,
        controller: DesktopController,
        *,
        model: str,
        messages_model_fn: MessagesModelFn,
        policy: OSWorldPolicyConfig,
        timeout_seconds: float,
        rollout_purpose: RolloutPurpose | None = None,
    ) -> None:
        if policy.max_steps < 1 or timeout_seconds <= 0 or policy.sleep_after_execution < 0:
            raise ValueError("Step and time limits must be positive and the action delay nonnegative")
        # Validate both profiles before serving any tool calls. The actual screen size
        # is read from the live guest when a goal starts.
        policy.validate_parity()
        runner = policy.resolve_runner(rollout_purpose)
        if (
            runner.kind not in MODEL_PROTOCOL_RUNNER_KINDS
            or runner.observation_type != "screenshot"
            or runner.action_space != "pyautogui"
            or policy.env_class_path is not None
        ):
            raise ValueError("A live guest requires a screenshot/pyautogui model-protocol runner and no env override")
        self._controller = controller
        self._timeout_seconds = timeout_seconds
        self._lock = anyio.Lock()
        self._policy = policy
        self._purpose = rollout_purpose
        self._model = model
        self._messages_model_fn = messages_model_fn

    def _observe(self) -> tuple[dict, tuple[int, int]]:
        anyio.from_thread.check_cancelled()
        screenshot = self._controller.get_screenshot()
        if not screenshot:
            raise RuntimeError("No guest screenshot")
        with Image.open(BytesIO(screenshot)) as image:
            return {"screenshot": screenshot}, image.size

    def _drive(self, goal: str, loop: DesktopLoop) -> None:
        """Adapt the live guest to the same step interface as DesktopEnv."""
        obs, screen_size = self._observe()
        policy = self._policy
        resolved = policy.resolve(self._purpose, screen_size=screen_size)

        def call_model(messages: list[dict], payload: dict) -> object:
            anyio.from_thread.check_cancelled()
            return self._messages_model_fn(messages, payload)

        agent, _ = build_protocol_agent(
            resolved.runner_spec,
            messages_model_fn=call_model,
            model=self._model,
            max_steps=policy.max_steps,
            max_tokens=policy.max_tokens,
            top_p=policy.top_p,
            temperature=policy.temperature,
            screen_size=screen_size,
            max_trajectory_length=policy.max_trajectory_length,
            history_policy=resolved.history_policy.to_config() if resolved.history_policy else None,
            model_protocol_id=resolved.model_protocol_id,
            agent_contract=resolved.contract,
        )
        record_execution_result = getattr(agent, "record_execution_result", None)

        def step(action: str, delay: float) -> tuple:
            nonlocal obs
            # A synchronous prediction can outlive cancellation. Never execute its late reply.
            anyio.from_thread.check_cancelled()
            if action in {"DONE", "FAIL"}:
                return obs, 0.0, True, {}
            if action != "WAIT":
                result = self._controller.execute_python_command(action)
                if result is None:
                    # A lost reply leaves the action's outcome unknown. Do not replay it.
                    raise RuntimeError("Missing execution reply")
                if callable(record_execution_result):
                    record_execution_result(action, result)
            time.sleep(delay)
            obs, agent.screen_size = self._observe()
            return obs, 0.0, False, {}

        loop.run(
            instruction=goal,
            obs=obs,
            predict=lambda current: agent.predict(goal, current),
            step=step,
            max_steps=policy.max_steps,
            sleep_after_execution=policy.sleep_after_execution,
            runner_spec=resolved.runner_spec,
            python_execution=agent.model_protocol.python_execution,
        )

    async def run_on_session(
        self, goal: str, *, on_step: Callable[[StepRecord], None] | None = None
    ) -> DelegationResult:
        """Run on the current desktop. An optional in-process observer receives private steps on the worker thread."""
        try:
            self._lock.acquire_nowait()
        except anyio.WouldBlock:
            return DelegationResult(status="busy", steps=0)

        loop = DesktopLoop(on_step=on_step)
        try:
            with anyio.fail_after(self._timeout_seconds):
                # Keep the lock until in-flight synchronous guest work has stopped.
                await anyio.to_thread.run_sync(self._drive, goal, loop)
                await anyio.lowlevel.checkpoint()
            steps = loop.step_count
            info = loop.last_step.info.get("agent", {}) if loop.last_step else {}
            if loop.operation_failure_reason in {"model_timeout", "action_timeout"}:
                return DelegationResult(status="timeout", steps=steps, stop_reason=loop.operation_failure_reason)
            if loop.timed_out:
                return DelegationResult(status="timeout", steps=steps)
            if loop.agent_forced_terminal == "max_steps":
                return DelegationResult(status="step_limit", steps=steps)
            # Only expose known outcome codes. Parser errors and exceptions may contain raw model or guest data.
            reason = loop.agent_stop_reason or loop.agent_forced_terminal
            if info.get("termination_source") == "parser_error":
                reason = MODEL_FAILURE_OUTCOMES["unparseable"]
            if reason:
                if reason == "context_limit":
                    reason = CONTEXT_LIMIT_STOP_REASON
                if reason not in _PUBLIC_STOP_REASONS:
                    reason = None
                return DelegationResult(status="agent_stopped", steps=steps, stop_reason=reason)
            if loop.error:
                return DelegationResult(status="desktop_error", steps=steps)
            if loop.agent_terminal_action in {"DONE", "FAIL"}:
                # Only the selected terminal action can supply an answer. Never fall back to the transcript.
                answer = info.get("answer")
                return DelegationResult(
                    status="done" if loop.agent_terminal_action == "DONE" else "failed",
                    steps=steps,
                    answer=answer if isinstance(answer, str) and answer.strip() else None,
                )
            return DelegationResult(status="step_limit", steps=steps)
        except TimeoutError:
            return DelegationResult(status="timeout", steps=loop.step_count)
        except Exception as exc:
            # Controller errors and model payloads can contain private desktop data.
            _LOG.error("OSWorld delegation failed after %d predictions (%s)", loop.step_count, type(exc).__name__)
            return DelegationResult(status="desktop_error", steps=loop.step_count)
        finally:
            self._lock.release()
