# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWE-AGENT-DEADLINE] setup_scripts/patch_openhands_agent_deadline.py."""

import asyncio
import importlib.util
import json
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from responses_api_agents.swe_agents.app import _classify_agent_error, _read_agent_soft_stop


_SCRIPT = Path(__file__).parents[1] / "setup_scripts" / "patch_openhands_agent_deadline.py"
_spec = importlib.util.spec_from_file_location("patch_openhands_agent_deadline", _SCRIPT)
patch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(patch)

# [CUSTOM-SWE-AGENT-BUDGET] RUN_INFER below as patched by the 2026-12-11 version of the patch.
_V1_PATCHED = Path(__file__).parent / "data" / "run_infer_patched_agent_deadline_2026-12-11.py.txt"

# The parts of OpenHands' run_infer.py (fork 87fbbca) that the patch edits.
RUN_INFER = (
    "import asyncio\n"
    "\n"
    "def process_instance(\n"
    "    instance,\n"
    "):\n"
    "    try:\n"
    "        start_time = time.perf_counter()\n" + patch.OLD_RUN + "\n"
    "        return_val = complete_runtime_fn(runtime, instance)\n"
    "    finally:\n"
    "        runtime.close()\n"
)


def test_patch_is_idempotent_and_parses(tmp_path: Path) -> None:
    target = tmp_path / "evaluation" / "benchmarks" / "swe_bench" / "run_infer.py"
    target.parent.mkdir(parents=True)
    target.write_text(RUN_INFER)

    assert patch.patch_file(target)
    patched = target.read_text()
    assert patch.MARKER in patched
    assert "agent_deadline.stop()" in patched
    compile(patched, str(target), "exec")

    assert patch.patch_file(target)
    assert target.read_text() == patched


def test_patch_refuses_unknown_text(tmp_path: Path) -> None:
    target = tmp_path / "run_infer.py"
    target.write_text("def process_instance(\n):\n    pass\n")
    assert not patch.patch_file(target)
    assert "_AgentDeadline" not in target.read_text()


def test_patch_upgrades_an_earlier_version(tmp_path: Path) -> None:
    # [CUSTOM-SWE-AGENT-BUDGET] app.py re-runs the patch on existing setups, which may carry the
    # 2026-12-11 version: it must be replaced, not skipped.
    target = tmp_path / "run_infer.py"
    target.write_text(_V1_PATCHED.read_text())
    assert "CUSTOM-SWE-AGENT-DEADLINE 2026-12-11" in target.read_text()

    assert patch.patch_file(target)
    assert target.read_text() == patch.patch_text(RUN_INFER)
    assert "CUSTOM-SWE-AGENT-DEADLINE 2026-12-11" not in target.read_text()
    assert patch._revert_earlier_version(target.read_text()) == RUN_INFER


def test_patch_refuses_an_earlier_version_it_cannot_find(tmp_path: Path) -> None:
    target = tmp_path / "run_infer.py"
    damaged = _V1_PATCHED.read_text().replace("Stop the agent at", "Stopping the agent at")
    target.write_text(damaged)
    assert not patch.patch_file(target)
    assert target.read_text() == damaged


def test_deadline_error_is_classified_as_wall_clock_timeout() -> None:
    assert _classify_agent_error(patch.AGENT_DEADLINE_ERROR_TEXT) == "wall_clock_timeout"


def test_setup_overrun_error_is_classified_as_setup_overrun() -> None:
    assert _classify_agent_error(patch.AGENT_SETUP_OVERRUN_ERROR_TEXT) == "setup_overrun"


@pytest.fixture
def agent_deadline_cls(monkeypatch):
    """_AgentDeadline from the patch, run against stand-ins for the OpenHands modules it imports."""
    schema = types.ModuleType("openhands.core.schema")
    schema.AgentState = types.SimpleNamespace(STOPPED="stopped")
    events = types.ModuleType("openhands.events")
    events.EventSource = types.SimpleNamespace(ENVIRONMENT="environment")
    action = types.ModuleType("openhands.events.action")
    action.ChangeAgentStateAction = lambda state: ("change_agent_state", state)
    for name, module in {
        "openhands": types.ModuleType("openhands"),
        "openhands.core": types.ModuleType("openhands.core"),
        "openhands.core.schema": schema,
        "openhands.events": events,
        "openhands.events.action": action,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    namespace = {"os": os, "time": time, "logger": logging.getLogger("test"), "Runtime": object}
    exec(patch.HELPER, namespace)
    monkeypatch.setattr(namespace["_AgentDeadline"], "RESEND_SECONDS", 0.01)
    return namespace["_AgentDeadline"]


class _Runtime:
    def __init__(self) -> None:
        self.events = []
        self.sent = threading.Event()
        self.event_stream = self

    def add_event(self, event, source) -> None:
        self.events.append((event, source))
        self.sent.set()


def test_deadline_sends_stopped_until_stopped(agent_deadline_cls, monkeypatch) -> None:
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE", str(time.time() + 0.05))
    runtime = _Runtime()
    deadline = agent_deadline_cls(runtime)
    assert runtime.sent.wait(5)
    time.sleep(0.05)
    deadline.stop()
    deadline._thread.join(5)

    assert deadline.reached
    assert len(runtime.events) >= 2  # re-sent until run_controller returns
    assert set(runtime.events) == {(("change_agent_state", "stopped"), "environment")}


def test_no_stop_before_the_deadline(agent_deadline_cls, monkeypatch) -> None:
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE", str(time.time() + 60))
    runtime = _Runtime()
    deadline = agent_deadline_cls(runtime)
    deadline.stop()
    deadline._thread.join(5)

    assert not deadline.reached
    assert runtime.events == []


def test_no_deadline_without_the_variables(agent_deadline_cls, monkeypatch, tmp_path) -> None:
    for name in ("NEMO_GYM_AGENT_DEADLINE", "NEMO_GYM_AGENT_BUDGET_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE_STATE_FPATH", str(tmp_path / "state.json"))
    deadline = agent_deadline_cls(_Runtime())
    assert not deadline._thread.is_alive()
    deadline.stop()
    assert not deadline.reached
    assert not (tmp_path / "state.json").exists()


# [CUSTOM-SWE-AGENT-BUDGET] The budget counts from when the agent starts, capped at the latest stop.


def _start(agent_deadline_cls, monkeypatch, tmp_path, budget: float, cap_in: float):
    monkeypatch.setenv("NEMO_GYM_AGENT_BUDGET_SECONDS", str(budget))
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE", str(time.time() + cap_in))
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE_STATE_FPATH", str(tmp_path / "state.json"))
    runtime = _Runtime()
    return agent_deadline_cls(runtime), runtime


def _state(tmp_path) -> dict:
    return json.loads((tmp_path / "state.json").read_text())


def test_agent_is_stopped_once_its_budget_is_spent(agent_deadline_cls, monkeypatch, tmp_path) -> None:
    deadline, runtime = _start(agent_deadline_cls, monkeypatch, tmp_path, budget=0.05, cap_in=60)
    assert runtime.sent.wait(5)
    deadline.stop()

    assert deadline.reached and not deadline.capped
    state = _state(tmp_path)
    assert state["capped"] is False
    assert state["stopped_at"] >= state["agent_started_at"] + 0.05
    assert state["deadline"] == pytest.approx(state["agent_started_at"] + 0.05)
    assert _read_agent_soft_stop(tmp_path / "state.json") == "budget"


def test_cap_before_the_end_of_the_budget_is_a_setup_overrun(agent_deadline_cls, monkeypatch, tmp_path) -> None:
    deadline, runtime = _start(agent_deadline_cls, monkeypatch, tmp_path, budget=60, cap_in=0.05)
    assert runtime.sent.wait(5)
    deadline.stop()

    assert deadline.reached and deadline.capped
    assert _state(tmp_path)["capped"] is True
    assert _read_agent_soft_stop(tmp_path / "state.json") == "setup_overrun"


def test_state_is_written_when_the_agent_starts(agent_deadline_cls, monkeypatch, tmp_path) -> None:
    # Read by swe_agents even if the hard timeout kills the run before the deadline fires.
    deadline, runtime = _start(agent_deadline_cls, monkeypatch, tmp_path, budget=60, cap_in=120)
    state = _state(tmp_path)
    deadline.stop()

    assert not deadline.reached and runtime.events == []
    assert state["stopped_at"] is None and state["capped"] is False
    assert _read_agent_soft_stop(tmp_path / "state.json") is None


def test_unreadable_state_means_no_soft_stop(tmp_path) -> None:
    assert _read_agent_soft_stop(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{not json")
    assert _read_agent_soft_stop(tmp_path / "bad.json") is None


@pytest.mark.parametrize(
    "budget, cap_in, expected_error",
    [(0.05, 60, patch.AGENT_DEADLINE_ERROR_TEXT), (60, 0.05, patch.AGENT_SETUP_OVERRUN_ERROR_TEXT), (60, 120, None)],
)
def test_patched_run_records_why_the_agent_was_stopped(
    agent_deadline_cls, monkeypatch, tmp_path, budget, cap_in, expected_error
) -> None:
    """Runs the patched process_instance of RUN_INFER, with a controller that runs until STOPPED."""
    monkeypatch.setenv("NEMO_GYM_AGENT_BUDGET_SECONDS", str(budget))
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE", str(time.time() + cap_in))
    state = types.SimpleNamespace(last_error=None)
    runtime = _Runtime()

    async def run_controller(**kwargs):
        # Stops at the first STOPPED, or after 0.5 s if none arrives.
        for _ in range(50):
            if runtime.events:
                break
            await asyncio.sleep(0.01)
        return state

    namespace = {
        "os": os,
        "time": time,
        "logger": logging.getLogger("test"),
        "Runtime": object,
        "run_controller": run_controller,
        "runtime": types.SimpleNamespace(event_stream=runtime, close=lambda: None),
        "config": None,
        "message_action": None,
        "metadata": types.SimpleNamespace(agent_class="CodeActAgent"),
        "AGENT_CLS_TO_FAKE_USER_RESPONSE_FN": {"CodeActAgent": None},
        "replay_events": None,
        "complete_runtime_fn": lambda runtime, instance: {"git_patch": ""},
    }
    namespace["_AgentDeadline"] = agent_deadline_cls
    exec(patch.patch_text(RUN_INFER).replace("class _AgentDeadline", "class _UnusedAgentDeadline"), namespace)
    namespace["process_instance"](None)
    assert state.last_error == expected_error
