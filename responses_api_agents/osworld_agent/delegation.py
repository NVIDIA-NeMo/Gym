# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a desktop subgoal against the guest that the episode already owns."""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Literal, Protocol

import anyio
from PIL import Image
from pydantic import BaseModel

from responses_api_agents.osworld_agent.canonical_agent import CanonicalNemotronAgent
from responses_api_agents.osworld_agent.client import MessagesModelFn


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

    async def run_on_session(self, goal: str) -> DelegationResult:
        """Work on the current desktop without resetting, evaluating or releasing it."""
        try:
            self._lock.acquire_nowait()
        except anyio.WouldBlock:
            return DelegationResult(status="busy", steps=0)

        steps = 0
        try:
            with anyio.fail_after(self._timeout_seconds):
                agent = self._agent
                for _ in range(agent.max_steps):
                    screenshot = await anyio.to_thread.run_sync(self._controller.get_screenshot)
                    if not screenshot:
                        return DelegationResult(status="desktop_error", steps=steps)
                    # The parser projects normalized coordinates onto the current screen.
                    with Image.open(BytesIO(screenshot)) as image:
                        agent.screen_size = image.size
                    steps += 1
                    _, actions, info = await anyio.to_thread.run_sync(agent.predict, goal, {"screenshot": screenshot})
                    # A synchronous prediction can outlive cancellation. Never execute its late reply.
                    await anyio.lowlevel.checkpoint()
                    if info.get("stop_rollout") or info.get("termination_source") == "parser_error":
                        return DelegationResult(status="agent_stopped", steps=steps)
                    for action in actions:
                        if action in {"DONE", "FAIL"}:
                            return DelegationResult(status="done" if action == "DONE" else "failed", steps=steps)
                        if action != "WAIT":
                            result = await anyio.to_thread.run_sync(self._controller.execute_python_command, action)
                            if result is None:
                                # A lost reply leaves the action's outcome unknown. Do not replay it.
                                return DelegationResult(status="desktop_error", steps=steps)
                            agent.record_execution_result(action, result)
                        await anyio.sleep(0.5)
                return DelegationResult(status="step_limit", steps=steps)
        except TimeoutError:
            return DelegationResult(status="timeout", steps=steps)
        except Exception as exc:
            # Controller errors and model payloads can contain private desktop data.
            _LOG.error("OSWorld delegation failed after %d predictions (%s)", steps, type(exc).__name__)
            return DelegationResult(status="desktop_error", steps=steps)
        finally:
            self._agent.reset()
            self._lock.release()
