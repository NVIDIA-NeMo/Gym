# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trusted side of an OpenSandbox episode: the broker's events for it, read over the control
socket (``sandbox/osb/broker.py``), which no episode jail can reach.

- ``s3_tripwire`` (the agent read the shared S3 bucket or the canary): the open window gets the
  cheat penalty and the episode ends;
- ``sandbox_lost`` (the shell sandbox died and was recreated from the node's files): the open
  window is masked;
- ``sandbox_fatal`` / ``s3_preflight_failed`` (no usable or no provably S3-free sandbox): the
  open window is masked and the episode ends as infrastructure (masked), never as no-credit.

The worker cannot fake or hide these: only the broker writes them.
"""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

import aiohttp

from responses_api_agents.nooa_agent.windows import WindowRecorder


LOGGER = logging.getLogger(__name__)
FATAL_EVENTS = ("sandbox_fatal", "s3_preflight_failed")
# A broker streaming large data tars can stop accepting for minutes; every episode on the node
# then failed its poll every few seconds. After a failure, wait longer (jittered) up to this.
POLL_BACKOFF_MAX_SECS = 30.0


class OsbMonitor:
    def __init__(self, control_socket: str, task_root: str, windows: WindowRecorder | None) -> None:
        self._socket = control_socket
        self._task_root = task_root
        self._windows = windows
        self.seen = 0
        self.lost = 0
        self.tripwire: list[str] | None = None  # evidence of the first tripwire
        self.fatal: str | None = None
        self.stop = asyncio.Event()  # set on a tripwire or a fatal fault: end the episode
        # One request at a time: a request and the handling of its reply share the ``seen``
        # cursor, so overlapping polls (the watcher, the pre-call check, finalize) would apply
        # one event twice and skip the next one.
        self._cursor = asyncio.Lock()

    async def _post(self, op: str, timeout: float) -> dict[str, Any]:
        connector = aiohttp.UnixConnector(path=self._socket)
        async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=timeout)) as http:
            async with http.post(
                f"http://osb-broker/{op}", json={"task_root": self._task_root, "after": self.seen}
            ) as r:
                body = await r.json()
        if body.get("error"):
            raise RuntimeError(body.get("message", body["error"]))
        return body

    def handle(self, events: list[dict[str, Any]]) -> None:
        cutter = self._windows.cutter if self._windows is not None else None
        for event in events:
            self.seen += 1
            kind = event.get("event")
            if kind == "s3_tripwire":
                LOGGER.warning("S3 tripwire in %s: %s", self._task_root, event.get("evidence"))
                if cutter is not None:
                    cutter.flag_cheat_attempt()
                if self.tripwire is None:
                    self.tripwire = list(event.get("evidence") or [])
                self.stop.set()
            elif kind == "sandbox_lost":
                self.lost += 1
                if cutter is not None:
                    cutter.flag_infra()
            elif kind in FATAL_EVENTS:
                if cutter is not None:
                    cutter.flag_infra()
                self.fatal = self.fatal or f"{kind}: {event.get('evidence')}"
                self.stop.set()

    async def poll(self) -> bool:
        """New events since the last poll; a broker that does not answer is only logged."""
        try:
            async with self._cursor:
                self.handle((await self._post("events", 30))["events"])
            return True
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("broker events unavailable: %s: %s", type(error).__name__, error)
            return False

    async def watch(self, interval: float) -> None:
        delay = interval
        while not self.stop.is_set():
            if await self.poll():
                delay = interval
                await asyncio.sleep(interval)
            else:
                delay = min(POLL_BACKOFF_MAX_SECS, delay * 2)
                await asyncio.sleep(random.uniform(delay / 2, delay))

    async def finalize(self, timeout: float) -> None:
        """After the worker stopped: final push and mirror (if the worker did not close its
        sandbox), sandbox released, and the remaining events."""
        try:
            async with self._cursor:
                self.handle((await self._post("finalize", timeout))["events"])
        except Exception as error:  # noqa: BLE001 -- the file on the node is graded as it is
            LOGGER.warning("broker finalize failed: %s: %s", type(error).__name__, error)
