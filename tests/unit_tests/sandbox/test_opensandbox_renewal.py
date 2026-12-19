# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Accelerated outages exercise confirmed-expiration and bounded-recovery contracts."""

import asyncio
import time

import pytest

from nemo_gym.sandbox.providers.opensandbox.provider import OpenSandboxCreateConfig
from nemo_gym.utils.sandbox_renewal import renew_until_cancelled


class RenewalFaults:
    def __init__(self, *, outage=21600, ttl=28800, ambiguous=False, read_outage=False):
        self.now = 0.0
        self.expires = float(ttl)
        self.ttl = ttl
        self.outage = outage
        self.ambiguous = ambiguous
        self.read_outage = read_outage
        self.attempts = []
        self.recovered = False

    async def sleep(self, seconds):
        if self.recovered:
            raise asyncio.CancelledError
        self.now += seconds

    async def renew(self):
        self.attempts.append(self.now)
        if self.now < self.outage and not self.ambiguous:
            raise ConnectionError("injected unavailable sandbox API")
        self.expires = self.now + self.ttl
        if self.ambiguous:
            raise TimeoutError("injected lost write acknowledgement")

    async def expiration(self):
        if self.read_outage and self.attempts and self.now < self.outage:
            raise ConnectionError("injected unavailable readback")
        if self.attempts and self.expires > self.ttl:
            self.recovered = True
        return self.expires

    async def run(self, recovery=21600):
        await renew_until_cancelled(
            renew=self.renew,
            expiration=self.expiration,
            retryable=lambda e: isinstance(e, (TimeoutError, ConnectionError)),
            interval_s=1800,
            recovery_s=recovery,
            clock=lambda: self.now,
            wall_clock=lambda: self.now,
            sleep=self.sleep,
        )


@pytest.mark.parametrize("read_outage", [False, True])
async def test_six_hour_outage_recovers_before_confirmed_expiration(read_outage):
    faults = RenewalFaults(read_outage=read_outage)
    with pytest.raises(asyncio.CancelledError):
        await faults.run()
    assert faults.recovered
    assert 21600 <= faults.now < 21660
    assert faults.expires == faults.now + 28800
    assert len(faults.attempts) > 300


async def test_lost_write_acknowledgement_requires_readback_not_replay():
    faults = RenewalFaults(ambiguous=True)
    with pytest.raises(asyncio.CancelledError):
        await faults.run()
    assert faults.attempts == [1800]
    assert faults.recovered


@pytest.mark.parametrize("ttl,recovery,deadline", [(28800, 21600, 23400), (7200, 21600, 7140)])
async def test_stops_at_earlier_recovery_or_confirmed_expiration(ttl, recovery, deadline):
    faults = RenewalFaults(outage=999999, ttl=ttl)
    with pytest.raises(TimeoutError, match="recovery exhausted"):
        await faults.run(recovery)
    assert faults.now == deadline
    assert max(faults.attempts) < deadline
    assert not faults.recovered


async def test_success_without_extended_expiration_is_not_recovery():
    faults = RenewalFaults()

    async def no_extension():
        faults.attempts.append(faults.now)

    faults.renew = no_extension
    with pytest.raises(TimeoutError, match="recovery exhausted"):
        await faults.run(100)
    assert faults.now == 1900
    assert not faults.recovered


async def test_permanent_rejection_is_terminal():
    faults = RenewalFaults()

    async def rejected():
        raise PermissionError("denied")

    faults.renew = rejected
    with pytest.raises(PermissionError):
        await faults.run()
    assert faults.now == 1800


async def test_invalid_initial_expiration_is_terminal():
    faults = RenewalFaults(ttl=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        await faults.run()
    assert not faults.attempts


async def test_shortened_server_expiration_is_terminal():
    faults = RenewalFaults()

    async def shortened():
        faults.expires = 2000

    faults.renew = shortened
    with pytest.raises(ValueError, match="moved backwards"):
        await faults.run()
    assert faults.now == 1800


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_recovery_configuration(value):
    with pytest.raises(ValueError, match="renew_recovery_s"):
        OpenSandboxCreateConfig(renew_interval_s=1800, renew_recovery_s=value)


def test_recovery_requires_enabled_renewal():
    with pytest.raises(ValueError, match="requires renew_interval_s"):
        OpenSandboxCreateConfig(renew_recovery_s=21600)


def test_recovery_does_not_replace_lease_policy():
    with pytest.raises(ValueError, match="cannot be combined"):
        OpenSandboxCreateConfig(renew_interval_s=300, renew_ttl_s=1200, renew_recovery_s=21600)


async def test_interval_callback_accounts_for_setup_and_retry_jitter():
    faults = RenewalFaults(outage=10)
    intervals = []

    def next_interval():
        intervals.append(faults.now)
        return 0 if len(intervals) == 1 else 100

    with pytest.raises(asyncio.CancelledError):
        await renew_until_cancelled(
            renew=faults.renew,
            expiration=faults.expiration,
            retryable=lambda exc: isinstance(exc, ConnectionError),
            interval_s=100,
            recovery_s=60,
            next_interval=next_interval,
            retry_jitter=lambda delay: delay * 0.5,
            clock=lambda: faults.now,
            wall_clock=lambda: faults.now,
            sleep=faults.sleep,
        )
    assert faults.attempts == [0, 2.5, 7.5, 17.5]
    assert intervals == [0, 17.5]


async def test_stuck_renewal_cannot_run_past_confirmed_expiration():
    expires = time.time() + 0.1
    attempts = []

    async def renew():
        attempts.append(time.monotonic())
        await asyncio.Event().wait()

    async def expiration():
        return expires

    with pytest.raises(TimeoutError, match="recovery exhausted"):
        await asyncio.wait_for(
            renew_until_cancelled(
                renew=renew,
                expiration=expiration,
                retryable=lambda exc: isinstance(exc, TimeoutError),
                interval_s=0.01,
                recovery_s=10,
                margin_s=0,
            ),
            timeout=1,
        )
    assert len(attempts) == 1
