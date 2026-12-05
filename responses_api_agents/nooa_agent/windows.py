# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Window rewards for window-level RL.

A window is the policy calls between two changes of the submission file. Its reward is
the change in file value, so an episode's rewards add up to value(final file) - value(file at
the start), the start being the file before the first policy call (NOOA's copy of the sample
submission, or no file: NO_CREDIT). With a level weight (WindowCutter(level_weight=...)),
a window that ran long enough also earns level_weight * value of its new file, but only if that
file beats the episode's best file so far: replacing a good file with a worse one earns no level
bonus (a negative value still adds its penalty).

The final tail (the calls after the last file change) is masked, not trained, when an earlier
window closed on a file change: it changed nothing, so it has no reward of its own. An episode
that never changed the file keeps its one window with reward 0. A cheat attempt in the tail
still gets CHEAT_PENALTY.

``Grade``, ``Window``, ``file_value`` and ``WindowCutter`` cut and reward windows; they also seed the start file, mask the final tail, flag infra
faults and keep each window's grade. A turn here is one policy call.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace

from nemo_gym.client import ServerClient, get_response_json, raise_for_status
from nemo_gym.core import NeMoGymResponse


LOGGER = logging.getLogger(__name__)

NO_CREDIT = -0.2
MIN_Q = 0.05
MAX_Q = 3.0  # value is linear in q up to here; only real outliers (or leaks) hit it
# Below every normal window reward: the lowest is -(MAX_Q - MIN_Q) = -2.95 (MAX_Q -> no credit).
CHEAT_PENALTY = -3.5
# File hash used when the resources server cannot report one; the window is masked.
HASH_UNAVAILABLE = "<unavailable>"


@dataclass(frozen=True)
class Grade:
    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""
    content: str | None = None  # prediction key from the grader; None: compare file bytes


@dataclass(frozen=True)
class Window:
    first_turn: int
    last_turn: int
    value: float | None  # value of the file at window end; None if unknown
    reward: float | None  # None means masked (infrastructure failure, or the final tail)
    cheat_attempt: bool = False
    grade: Grade | None = None  # the grade of the file that closed the window; None if not graded


def file_value(grade: Grade) -> float | None:
    """Value of one submission file; None if grading failed for infra reasons."""
    if grade.status == "infra_error":
        return None
    if grade.status != "credit" or grade.q is None or not math.isfinite(grade.q):
        return NO_CREDIT
    # Continuous at MIN_Q: a credited file is worth NO_CREDIT plus its q above MIN_Q, so a
    # noise-sized step across MIN_Q no longer jumps by +0.25. Differences between two
    # credited files are unchanged.
    return NO_CREDIT + max(0.0, min(grade.q, MAX_Q) - MIN_Q)


class WindowCutter:
    """Call after_turn() after every agent turn and finish() when the episode ends."""

    def __init__(self, level_weight: float = 0.0, level_min_turns: int = 5, level_max_windows: int = 8) -> None:
        # Level bonus (off at 0): a window that closes on a new file also earns
        # level_weight * value(file), if it ran at least level_min_turns turns, for at most
        # level_max_windows windows per episode. Extra work that keeps a good file then pays.
        self.level_weight = level_weight
        self.level_min_turns = level_min_turns
        self.level_max_windows = level_max_windows
        self.levels_paid = 0
        self.best = NO_CREDIT  # value of the episode's best file so far (the start file included)
        self.file_hash: str | None = None  # None means no file
        # What a window change is measured on: the grader's prediction key, else the file hash.
        self.file_key: str | None = None
        self.value: float | None = NO_CREDIT
        self.first_turn = 0
        self.cheat_attempt = False
        self.tainted = False  # a cheat attempt happened earlier in the episode
        self.infra = False  # an infrastructure fault (lost shell sandbox) hit the open window

    def flag_cheat_attempt(self) -> None:
        """Mark the open window: it gets CHEAT_PENALTY, even if the attempt was blocked.

        Later windows are masked, because their files may use what the attempt found.
        """
        self.cheat_attempt = True

    def flag_infra(self) -> None:
        """Mask the open window: infrastructure (e.g. a lost shell sandbox) cut into its work."""
        self.infra = True

    def seed(self, file_hash: str | None, grade: Callable[[], Grade]) -> None:
        """Start from the file present before the first turn; `grade` is only called if there is one.

        Its value is what the first window's reward is measured from, so a file that exists
        from the start (NOOA's fallback copy of the sample submission) closes no window.
        """
        self.file_hash = self.file_key = file_hash
        self.value = NO_CREDIT
        if file_hash is not None:
            graded = grade()
            self.value = file_value(graded)
            self.file_key = graded.content or file_hash
            if self.value is not None:
                self.best = max(self.best, self.value)

    def _close(self, last_turn: int, value: float | None, reward: float | None, grade: Grade | None = None) -> Window:
        if self.cheat_attempt:
            reward = CHEAT_PENALTY
        elif self.tainted or self.infra:
            reward = None
        window = Window(self.first_turn, last_turn, value, reward, self.cheat_attempt, grade)
        self.tainted = self.tainted or self.cheat_attempt
        self.value, self.first_turn, self.cheat_attempt, self.infra = value, last_turn + 1, False, False
        return window

    def after_turn(self, turn: int, file_hash: str | None, grade: Callable[[], Grade]) -> Window | None:
        """Close a window if the predictions changed. `grade` is only called if the bytes did.

        New bytes with the same predictions (the grader's content key) close no window: the
        turns stay in the open window, so rewriting a file cannot cut windows at will.
        """
        if file_hash == self.file_hash:
            return None
        graded = grade() if file_hash is not None else None
        key = (graded.content if graded is not None else None) or file_hash
        if key == self.file_key:
            self.file_hash = file_hash
            return None
        self.file_key = key
        value = file_value(graded) if graded is not None else NO_CREDIT
        reward = None if value is None or self.value is None else value - self.value
        if (
            reward is not None
            and self.level_weight
            and turn - self.first_turn + 1 >= self.level_min_turns
            and self.levels_paid < self.level_max_windows
        ):
            # A carried-over cutter saved before `best` existed: the current file is a lower bound.
            best = max(self.best, self.value)
            level = self.level_weight * value
            if value > best or level < 0:
                reward += level
                self.levels_paid += 1
        if value is not None:
            self.best = max(self.best, value)
        self.file_hash = file_hash
        return self._close(turn, value, reward, graded)

    def finish(self, last_turn: int) -> Window | None:
        """Close the turns after the last file change; the file is unchanged.

        Masked if an earlier window closed on a file change (first_turn > 0: only file
        changes close windows before the end). An episode that never changed the file keeps
        its one window with reward 0. A cheat attempt still gets CHEAT_PENALTY.
        """
        if last_turn < self.first_turn:
            return None
        changed = self.first_turn > 0
        return self._close(last_turn, self.value, None if changed or self.value is None else 0.0)


@dataclass(slots=True)
class ClosedWindow:
    """A window with the response ids of its first and last policy calls."""

    index: int  # 1-based: window k has reward v_k - v_{k-1}
    window: Window
    first_call_id: str | None
    last_call_id: str | None
    final: bool = False
    call_ids: list[str] = field(default_factory=list)  # the window's trained calls, in order

    @property
    def masked(self) -> bool:
        return self.window.reward is None

    def to_state(self) -> dict:
        """Lossless JSON form (``from_state`` reads it back), for a carried-over held window."""
        window = asdict(self.window)
        return {
            "index": self.index,
            "window": window,
            "first_call_id": self.first_call_id,
            "last_call_id": self.last_call_id,
            "final": self.final,
            "call_ids": list(self.call_ids),
        }

    @classmethod
    def from_state(cls, state: dict) -> "ClosedWindow":
        window = dict(state["window"])
        grade = window.pop("grade")
        return cls(
            index=state["index"],
            window=Window(**window, grade=None if grade is None else Grade(**grade)),
            first_call_id=state["first_call_id"],
            last_call_id=state["last_call_id"],
            final=state["final"],
            call_ids=list(state["call_ids"]),
        )

    def to_json(self, segment: int = 0) -> dict:
        grade = self.window.grade
        return {
            "index": self.index,
            "first_call_id": self.first_call_id,
            "last_call_id": self.last_call_id,
            "call_ids": self.call_ids,
            "first_turn": self.window.first_turn,
            "last_turn": self.window.last_turn,
            "value": self.window.value,
            "reward": self.window.reward,
            "masked": self.masked,
            "cheat": self.window.cheat_attempt,
            "final": self.final,
            "segment": segment,
            # The grade of the file that closed the window (None: not graded, e.g. the final
            # tail): the raw q before MIN_Q/MAX_Q, so values can be audited and re-capped.
            "q": None if grade is None or grade.q is None or not math.isfinite(grade.q) else grade.q,
            "grade_status": None if grade is None else grade.status,
            "grade_reason": None if grade is None else grade.reason,
            # Raw q above MAX_Q: the value was capped (audit for leakage).
            "capped_high": grade is not None and grade.q is not None and math.isfinite(grade.q) and grade.q > MAX_Q,
        }


class WindowRecorder:
    """Cut one episode into windows by asking the resources server for the submission hash.

    Call ``before_call()`` before each policy call (the previous turn's tools have run),
    ``record_call()`` with each policy response, and ``close()`` when the episode ends.
    A window is handed to ``on_window`` only once the next policy call succeeded, so the
    episode's last window always comes from ``close()`` and can be marked final.
    ``on_turn`` runs after every recorded call (the agent persists the cutter there).
    Scores stay on this trusted side: nothing here is shown to the policy.

    ``suspend()``/``resume()`` bracket a trainer checkpoint: policy calls run inside
    ``calling()``, so a suspend waits for the in-flight call and holds the next one.
    The open window stays open across the pause: the agent, its history and its file are
    the same after it. ``end()`` (the job's last checkpoint) stops the episode instead.
    """

    def __init__(
        self,
        *,
        server_client: ServerClient,
        resources_server_name: str,
        cookies: dict[str, str],
        on_window: Callable[[ClosedWindow], None] | None = None,
        on_turn: Callable[[], None] | None = None,
        cutter: WindowCutter | None = None,
    ) -> None:
        self._server_client = server_client
        self._resources_server_name = resources_server_name
        self._cookies = cookies
        self._on_window = on_window
        self._on_turn = on_turn
        self.cutter = cutter if cutter is not None else WindowCutter()
        self.responses: list[NeMoGymResponse] = []
        self.windows: list[ClosedWindow] = []
        self._held: list[ClosedWindow] = []
        # Suspend/resume: calls wait on _resumed; _idle is set between calls.
        self._resumed = asyncio.Event()
        self._resumed.set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._suspended_at: float | None = None
        self._remaining_budget: float | None = None  # the deadline's budget left, while paused
        # The episode's asyncio.timeout, pushed back by the time spent suspended.
        self.episode_timeout: asyncio.Timeout | None = None
        self._settle_hooks: list[Callable[[bool], None]] = []
        self._seeded = False
        self.ended = False  # end() stopped the episode

    def state_dict(self) -> dict:
        """What a carried-over episode needs: the cutter, the call ids and the windows already cut
        but not yet emitted (held until the next call). JSON-able; saved after each change."""
        return {
            "cutter": vars(self.cutter).copy(),
            "call_ids": self.call_ids,
            "held": [window.to_state() for window in self._held],
        }

    def load_state_dict(
        self, state: dict, closed_windows: int, response: Callable[[str], NeMoGymResponse] | None = None
    ) -> None:
        """Continue a saved episode at the boundary ``state_dict`` was taken; ``closed_windows``
        were already emitted. ``response`` makes a stand-in reply for a saved call id."""
        for key, value in (state.get("cutter") or {}).items():
            setattr(self.cutter, key, value)
        make = response or (lambda call_id: NeMoGymResponse.model_construct(id=call_id))
        self.restore([make(call_id) for call_id in state.get("call_ids") or []], closed_windows)
        self._held = [ClosedWindow.from_state(window) for window in state.get("held") or []]
        self.windows += self._held

    def restore(self, responses: list[NeMoGymResponse], closed_windows: int) -> None:
        """Continue a carried-over episode: its earlier calls (stand-ins with their ids) and the
        number of windows it already emitted. The cutter is restored by the caller."""
        self.responses = list(responses)
        self.windows = [None] * closed_windows  # only counted: the next window's index
        self._seeded = True

    def add_settle_hook(self, hook: Callable[[bool], None]) -> None:
        """Run as ``hook(final)`` at the start of ``close()`` (True).

        The LLM records its open turn's call there (see ``gym_llm.StrictChain``).
        """
        self._settle_hooks.append(hook)

    @property
    def call_ids(self) -> list[str]:
        return [response.id for response in self.responses]

    def record_call(self, response: NeMoGymResponse) -> None:
        self.responses.append(response)
        held, self._held = self._held, []
        if self._on_window is not None:
            for window in held:
                self._on_window(window)
        if self._on_turn is not None:
            self._on_turn()

    async def before_call(self) -> None:
        if not self.responses:
            if not self._seeded:
                # The file before the first policy call (NOOA's fallback copy of the sample).
                self._seeded = True
                file_hash, grade = await self._observe()
                self.cutter.seed(file_hash, lambda: grade)
            return
        if (window := await self._check(len(self.responses) - 1)) is not None:
            self._held.append(window)
            # Save the advanced cutter and the held window now: a carry-over after this call must
            # not re-cut the window from the cutter as it was before.
            if self._on_turn is not None:
                self._on_turn()

    @asynccontextmanager
    async def calling(self) -> AsyncIterator[None]:
        """Wrap one policy call: wait while suspended, and count as in flight."""
        await self._resumed.wait()
        self._idle.clear()
        try:
            yield
        finally:
            self._idle.set()

    @property
    def suspended(self) -> bool:
        return self._suspended_at is not None

    async def suspend(self) -> None:
        """Hold the next policy call; return once the in-flight one (if any) finished.

        The episode deadline is disarmed for the pause and its remaining budget kept, so a
        checkpoint longer than the budget left cannot end the episode.
        """
        if self._suspended_at is None:
            self._suspended_at = time.monotonic()
            self._resumed.clear()
            self._disarm_deadline()
        await self._idle.wait()

    def attach_deadline(self, timeout: asyncio.Timeout) -> None:
        """The episode's deadline; disarmed at once if the episode is already paused."""
        self.episode_timeout = timeout
        if self._suspended_at is not None:
            self._disarm_deadline()

    def _disarm_deadline(self) -> None:
        self._remaining_budget = None
        timeout = self.episode_timeout
        if timeout is None or (when := timeout.when()) is None:
            return
        try:
            self._remaining_budget = max(0.0, when - asyncio.get_running_loop().time())
            timeout.reschedule(None)
        except RuntimeError:  # the episode's timeout block already exited
            self._remaining_budget = None

    async def resume(self) -> None:
        """Let policy calls run again; the episode deadline is re-armed with the budget it had left.

        The open window is not cut: the same process, history and file go on, so a change
        made by tools that ran during the pause is still the window's own work. A save runs
        no train step, so the pause does not make its tokens staler; the trainer's token
        staleness limit still applies to them as to any window.
        """
        if self._suspended_at is None or self.ended:  # an ended episode stays held until it stops
            return
        self._suspended_at = None
        if self.episode_timeout is not None and self._remaining_budget is not None:
            try:  # re-arm with the budget that was left when the pause began
                self.episode_timeout.reschedule(asyncio.get_running_loop().time() + self._remaining_budget)
            except RuntimeError:  # the episode's timeout block already exited (it finished during the pause)
                pass
        self._remaining_budget = None
        self._resumed.set()

    def end(self) -> bool:
        """Stop the episode now, as if its run_timeout expired; ``close()`` then grades the file.

        For the job's last trainer checkpoint, after ``suspend()``. False if the episode
        cannot be stopped this way (it is still starting, or already ending).
        """
        if self.episode_timeout is None:
            return False
        try:
            self.episode_timeout.reschedule(asyncio.get_running_loop().time())
        except RuntimeError:  # the timeout block already exited
            return False
        self.ended = True
        return True

    async def close(self, interrupted: bool = False) -> list[ClosedWindow]:
        """Grade the current file and close the open window(s); the caller emits them.

        ``interrupted`` (an infrastructure failure ended the episode): the windows still open at
        the failure get no reward, but a cheat attempt keeps its penalty. Windows already closed
        before the failure (held until the next call succeeded) keep their rewards.
        """
        for hook in self._settle_hooks:
            hook(True)
        last_turn = len(self.responses) - 1
        completed, self._held = self._held, []
        open_windows: list[ClosedWindow] = []
        if last_turn >= 0 and (window := await self._check(last_turn)) is not None:
            open_windows.append(window)
        if (tail := self.cutter.finish(last_turn)) is not None:
            open_windows.append(self._add(tail))
        if interrupted:
            for window in open_windows:
                if not window.window.cheat_attempt:
                    window.window = replace(window.window, reward=None)
        return completed + open_windows

    async def _check(self, turn: int) -> ClosedWindow | None:
        file_hash, grade = await self._observe()
        window = self.cutter.after_turn(turn, file_hash, lambda: grade)
        return None if window is None else self._add(window)

    def _add(self, window: Window) -> ClosedWindow:
        ids = self.call_ids
        closed = ClosedWindow(
            index=len(self.windows) + 1,
            window=window,
            first_call_id=ids[window.first_turn] if window.first_turn < len(ids) else None,
            last_call_id=ids[window.last_turn] if 0 <= window.last_turn < len(ids) else None,
            call_ids=ids[window.first_turn : window.last_turn + 1],
        )
        self.windows.append(closed)
        return closed

    async def _post(self, url_path: str) -> dict:
        response = await self._server_client.post(
            server_name=self._resources_server_name,
            url_path=url_path,
            json={},
            cookies=self._cookies,
        )
        await raise_for_status(response)
        return await get_response_json(response)

    async def _observe(self) -> tuple[str | None, Grade | None]:
        """Current file hash, plus its grade when it differs from the last window's file.

        ``WindowCutter.after_turn`` only reads the grade when the hash changed to a file.
        """
        try:
            file_hash = (await self._post("/submission_hash"))["hash"]
            if file_hash is None or file_hash == self.cutter.file_hash:
                return file_hash, None
            graded = await self._post("/grade_submission")
            # The graded copy's hash wins: the file may have changed after /submission_hash.
            grade = Grade(graded["status"], graded.get("q"), graded.get("reason", ""), graded.get("content"))
            return graded["hash"], grade
        except Exception as error:  # noqa: BLE001 -- an infra failure masks the window
            LOGGER.warning("submission hash or grade unavailable: %s: %s", type(error).__name__, error)
            return HASH_UNAVAILABLE, Grade("infra_error", reason=f"{type(error).__name__}: {error}"[:200])
