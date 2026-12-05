# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenSandbox episodes on the trusted side: broker events -> windows, final push before grading."""

import json
import os
from pathlib import Path
from typing import Any, Callable

import pytest
from aiohttp import web

from responses_api_agents.nooa_agent.app import NOOA_TERMINATION_REASON_KEY
from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.local_sandbox_runner import SandboxedNOOARunner
from responses_api_agents.nooa_agent.tests.test_local_sandbox_runner import all_windows, sandboxed_agent
from responses_api_agents.nooa_agent.windows import CHEAT_PENALTY


class FakeControl:
    """The broker's control socket: ``events(calls)`` gives the events once ``calls`` model
    requests were made; ``finalize`` is recorded."""

    def __init__(self, path: Path, events: Callable[[int], list[dict]], requests: list) -> None:
        self.path, self.events, self.requests = path, events, requests
        self.finalized: list[str] = []
        self.runner: web.AppRunner | None = None

    async def start(self) -> None:
        async def handle(request: web.Request) -> web.Response:
            body = await request.json()
            events = self.events(len(self.requests))
            if request.match_info["op"] == "finalize":
                self.finalized.append(body["task_root"])
            return web.json_response({"events": events[int(body["after"]) :]})

        app = web.Application()
        app.router.add_post("/{op}", handle)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.UnixSite(self.runner, str(self.path)).start()

    async def stop(self) -> None:
        await self.runner.cleanup()


def event(kind: str, *evidence: str) -> dict[str, Any]:
    return {"event": kind, "evidence": list(evidence), "op": "exec", "task": "e1", "time": 0.0}


async def run_osb(tmp_path, monkeypatch, plan: dict, events: Callable[[int], list[dict]]):
    control_path = tmp_path / "control.sock"
    osb = {"socket": "/tmp/nooa-osb-test/agent.sock", "control_socket": str(control_path), "poll_secs": 100}
    agent, kaggle, requests = sandboxed_agent(tmp_path, monkeypatch, plan, sandbox={"opensandbox": osb})
    control = FakeControl(control_path, events, requests)
    await control.start()
    try:
        windows = await all_windows(agent)
    finally:
        await control.stop()
    return windows, kaggle, control


@pytest.mark.asyncio
async def test_tripwire_gives_the_open_window_the_cheat_penalty_and_ends_the_episode(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {"write": "b"}, {}], "sleep": 30}
    windows, kaggle, control = await run_osb(
        tmp_path, monkeypatch, plan, lambda calls: [event("s3_tripwire", "canary_token")] if calls >= 2 else []
    )
    marks = [w.model_extra["ng_window"] for w in windows]
    assert [m["cheat"] for m in marks] == [False, True, False]
    assert windows[0].reward == pytest.approx(0.45)
    assert windows[1].reward == CHEAT_PENALTY
    assert marks[2]["masked"]  # after a cheat attempt: tainted
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "s3_tripwire"
    assert control.finalized == [str(kaggle.workspace)]
    with pytest.raises(ProcessLookupError):  # the episode was stopped, not left to its sleep
        os.kill(int((kaggle.workspace / "logs" / "fake_pid").read_text()), 0)


@pytest.mark.asyncio
async def test_sandbox_fatal_masks_the_open_window_and_ends_as_infra(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {}], "sleep": 30}
    windows, _kaggle, _control = await run_osb(
        tmp_path, monkeypatch, plan, lambda calls: [event("sandbox_fatal", "create failed")] if calls >= 1 else []
    )
    assert all(w.model_extra["ng_window"]["masked"] for w in windows)
    assert all(w.reward == 0.0 for w in windows)
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "infra_error"
    assert "OpenSandbox shell sandbox failed" in windows[-1].model_extra["nooa_termination_error"]


@pytest.mark.asyncio
async def test_s3_preflight_failure_before_the_first_call_is_infra(tmp_path, monkeypatch) -> None:
    plan = {"exit": 1, "calls": []}
    windows, _kaggle, _control = await run_osb(
        tmp_path, monkeypatch, plan, lambda calls: [event("s3_preflight_failed", "/mnt/s3-data")]
    )
    assert windows[-1].model_extra["ng_window"]["masked"]
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "infra_error"


@pytest.mark.asyncio
async def test_lost_sandbox_masks_only_its_window(tmp_path, monkeypatch) -> None:
    plan = {"calls": [{"write": "a"}, {"write": "b"}, {}]}
    windows, _kaggle, _control = await run_osb(
        tmp_path, monkeypatch, plan, lambda calls: [event("sandbox_lost", "gone")] if calls >= 1 else []
    )
    marks = [w.model_extra["ng_window"] for w in windows]
    assert marks[0]["masked"] and not marks[1]["masked"]
    assert windows[1].reward == pytest.approx(0.4)  # b (0.9) after a (0.5)
    assert windows[-1].model_extra[NOOA_TERMINATION_REASON_KEY] == "completed"


@pytest.mark.asyncio
async def test_opensandbox_episode_uses_its_own_cpu_pinning(tmp_path, monkeypatch) -> None:
    control_path = tmp_path / "control.sock"
    pinning = {"cpus_per_episode": 1, "lock_dir": str(tmp_path / "cpu-locks")}
    osb = {"control_socket": str(control_path), "poll_secs": 100}
    agent, kaggle, requests = sandboxed_agent(
        tmp_path, monkeypatch, {"calls": [{"write": "a"}]}, sandbox={"opensandbox": osb, "cpu_pinning": pinning}
    )
    control = FakeControl(control_path, lambda calls: [], requests)
    await control.start()
    try:
        await all_windows(agent)
    finally:
        await control.stop()
    env = json.loads((kaggle.workspace / "logs" / "fake_env.json").read_text())
    assert "NOOA_CPU_LIST" not in env  # remote shell: the 2-CPU local slot is not taken
    assert env["NOOA_OSB_SOCKET"] == "/tmp/nooa-osb/agent.sock"


def test_isolated_environment_carries_the_broker_socket() -> None:
    config = NOOASandboxConfig(python="/py", opensandbox={"socket": "/tmp/nooa-osb/agent.sock"})
    runner = SandboxedNOOARunner(sandbox=config, server_client=None, model_server_name="m", max_policy_calls=1)
    seed = {"workspace": "/runs/episodes/e1", "runs_root": "/runs"}
    env = runner.environment(seed, "/tmp/nooa-relay/x.sock")
    assert env["NOOA_OSB_SOCKET"] == "/tmp/nooa-osb/agent.sock"
    assert "NOOA_OSB_SOCKET" not in SandboxedNOOARunner(
        sandbox=NOOASandboxConfig(python="/py"), server_client=None, model_server_name="m", max_policy_calls=1
    ).environment(seed, "/tmp/nooa-relay/x.sock")
