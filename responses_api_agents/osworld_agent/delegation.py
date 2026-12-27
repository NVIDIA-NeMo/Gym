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

from responses_api_agents.osworld_agent.canonical_agent import CanonicalNemotronAgent
from responses_api_agents.osworld_agent.client import DesktopLoop, MessagesModelFn, StepRecord


_LOG = logging.getLogger(__name__)


class DesktopController(Protocol):
    """The subset of OSWorld's PythonController available during delegation."""

    def get_screenshot(self) -> bytes | None: ...

    def execute_python_command(self, command: str) -> object: ...


class DelegationResult(BaseModel):
    """What the specialist reported. Only the episode verifier can assign a score."""

    status: Literal["done", "failed", "agent_stopped", "step_limit", "timeout", "busy", "desktop_error"]
    steps: int


class OSWorldDelegate:
    """Serialize goals on one live desktop. Each goal gets its own model history."""

    def __init__(
        self,
        controller: DesktopController,
        *,
        model: str,
        messages_model_fn: MessagesModelFn,
        max_steps: int,
        timeout_seconds: float,
        image_block_k: int,
        image_boundary_s: int,
    ) -> None:
        if max_steps < 1 or timeout_seconds <= 0:
            raise ValueError("Step and time limits must be positive")
        self._controller = controller
        self._timeout_seconds = timeout_seconds
        self._lock = anyio.Lock()
        self._agent = CanonicalNemotronAgent(
            model=model,
            max_steps=max_steps,
            assistant_history_replay="raw_full",
            context_overflow_policy="stop",
            legacy_response_parser=True,
            canonical_harness={
                "execution_feedback": True,
                "image_block_k": image_block_k,
                "image_boundary_s": image_boundary_s,
            },
        )

        def call_llm(payload: dict, _model: str | None = None) -> object:
            anyio.from_thread.check_cancelled()
            return messages_model_fn(payload["messages"], payload)

        self._agent.call_llm = call_llm

    def _observe(self) -> dict:
        anyio.from_thread.check_cancelled()
        screenshot = self._controller.get_screenshot()
        if not screenshot:
            raise RuntimeError("No guest screenshot")
        # The parser projects normalized coordinates onto the current screen.
        with Image.open(BytesIO(screenshot)) as image:
            self._agent.screen_size = image.size
        return {"screenshot": screenshot}

    def _drive(self, goal: str, loop: DesktopLoop) -> None:
        """Adapt the live guest to the same step interface as DesktopEnv."""
        obs = self._observe()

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
                self._agent.record_execution_result(action, result)
            time.sleep(delay)
            obs = self._observe()
            return obs, 0.0, False, {}

        loop.run(
            instruction=goal,
            obs=obs,
            predict=lambda current: self._agent.predict(goal, current),
            step=step,
            max_steps=self._agent.max_steps,
            sleep_after_execution=0.5,
            python_execution=self._agent.model_protocol.python_execution,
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
            if loop.timed_out or loop.operation_failure_reason in {"model_timeout", "action_timeout"}:
                return DelegationResult(status="timeout", steps=steps)
            if loop.agent_stop_reason or info.get("termination_source") == "parser_error":
                return DelegationResult(status="agent_stopped", steps=steps)
            if loop.error:
                return DelegationResult(status="desktop_error", steps=steps)
            if loop.agent_terminal_action == "DONE":
                return DelegationResult(status="done", steps=steps)
            if loop.agent_terminal_action == "FAIL":
                return DelegationResult(status="failed", steps=steps)
            return DelegationResult(status="step_limit", steps=steps)
        except TimeoutError:
            return DelegationResult(status="timeout", steps=loop.step_count)
        except Exception as exc:
            # Controller errors and model payloads can contain private desktop data.
            _LOG.error("OSWorld delegation failed after %d predictions (%s)", loop.step_count, type(exc).__name__)
            return DelegationResult(status="desktop_error", steps=loop.step_count)
        finally:
            self._agent.reset()
            self._lock.release()
