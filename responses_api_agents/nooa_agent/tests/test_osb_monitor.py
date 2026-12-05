# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Broker event polling backs off while the broker does not answer."""

import pytest

from responses_api_agents.nooa_agent import osb_monitor


@pytest.mark.asyncio
async def test_failed_polls_back_off_with_jitter_and_reset_on_success(monkeypatch) -> None:
    monitor = osb_monitor.OsbMonitor("/nonexistent.sock", "/runs/g/e1", None)
    outcomes = iter([False, False, False, False, False, True])
    sleeps: list[float] = []

    async def poll() -> bool:
        return next(outcomes)

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 6:
            monitor.stop.set()

    monkeypatch.setattr(monitor, "poll", poll)
    monkeypatch.setattr(osb_monitor.asyncio, "sleep", sleep)
    monkeypatch.setattr(osb_monitor.random, "uniform", lambda low, high: high)
    await monitor.watch(2.0)
    assert sleeps == [4.0, 8.0, 16.0, 30.0, 30.0, 2.0]


@pytest.mark.asyncio
async def test_poll_reports_an_unreachable_broker_as_failed(tmp_path) -> None:
    monitor = osb_monitor.OsbMonitor(str(tmp_path / "missing.sock"), "/runs/g/e1", None)
    assert await monitor.poll() is False
