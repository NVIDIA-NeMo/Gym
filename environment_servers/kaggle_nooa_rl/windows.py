# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Window rewards: cut one episode into windows at changes of its submission file.

A window is the policy calls between two changes of the submission file. Its reward is the change in file value,
so an episode's rewards add up to value(final file) - value(start file), the start file being the one present
before the first policy call (no file: NO_CREDIT). With a level weight, a window that ran long enough also earns
``level_weight * value`` of its new file, but only when that file beats the episode's best file so far; a negative
value still adds its penalty.

The final tail (the calls after the last file change) is masked when an earlier window closed on a file change: it
changed nothing, so it has no reward of its own. An episode that never changed the file keeps its one window with
reward 0. A cheat attempt in the tail still gets CHEAT_PENALTY. A turn here is one policy call.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass


NO_CREDIT = -0.2
MIN_Q = 0.05
# Value is linear in q up to here; only real outliers (or leaks) reach it.
MAX_Q = 3.0
# Below every normal window reward: the lowest is -(MAX_Q - MIN_Q) = -2.95.
CHEAT_PENALTY = -3.5


@dataclass(frozen=True)
class Grade:
    """A grade of one submission file from the resources server's /grade_submission."""

    status: str  # "credit", "no_credit" or "infra_error"
    q: float | None = None
    reason: str = ""
    # The grader's prediction key; None compares file bytes.
    content: str | None = None


@dataclass(frozen=True)
class Window:
    first_turn: int
    last_turn: int
    # Value of the file at the window's end; None if unknown.
    value: float | None
    # None masks the window: an infrastructure failure, or the final tail.
    reward: float | None
    cheat_attempt: bool = False
    # The grade of the file that closed the window; None if not graded.
    grade: Grade | None = None


def file_value(grade: Grade) -> float | None:
    """Value of one submission file; None when grading failed for infrastructure reasons."""
    if grade.status == "infra_error":
        return None
    if grade.status != "credit" or grade.q is None or not math.isfinite(grade.q):
        return NO_CREDIT
    # Continuous at MIN_Q: a credited file is worth NO_CREDIT plus its q above MIN_Q.
    return NO_CREDIT + max(0.0, min(grade.q, MAX_Q) - MIN_Q)


class WindowCutter:
    """Call ``seed()`` with the start file, ``after_turn()`` at each observed file and ``finish()`` at the end."""

    def __init__(self, *, level_weight: float = 0.0, level_min_turns: int = 5, level_max_windows: int = 8) -> None:
        # Level bonus (off at 0): a window that closes on a new best file also earns level_weight * value(file), if
        # it ran at least level_min_turns turns, for at most level_max_windows windows per episode.
        self.level_weight = level_weight
        self.level_min_turns = level_min_turns
        self.level_max_windows = level_max_windows
        self.levels_paid = 0
        # Value of the episode's best file so far, the start file included.
        self.best = NO_CREDIT
        # None means no file.
        self.file_hash: str | None = None
        # What a window change is measured on: the grader's prediction key, else the file hash.
        self.file_key: str | None = None
        self.value: float | None = NO_CREDIT
        self.first_turn = 0
        self.cheat_attempt = False
        # A cheat attempt happened earlier in the episode.
        self.tainted = False
        # An infrastructure fault hit the open window.
        self.infra = False

    def flag_cheat_attempt(self) -> None:
        """Give the open window CHEAT_PENALTY, even if the attempt was blocked; later windows are masked."""
        self.cheat_attempt = True

    def flag_infra(self) -> None:
        """Mask the open window: infrastructure cut into its work."""
        self.infra = True

    def seed(self, file_hash: str | None, grade: Callable[[], Grade]) -> None:
        """Start from the file present before the first turn; ``grade`` is only called if there is one.

        Its value is what the first window's reward is measured from, so a file that exists from the start (a
        copy of the sample submission) closes no window.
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
        """Close a window if the predictions changed. ``grade`` is only called if the bytes did.

        New bytes with the same predictions (the grader's content key) close no window: the turns stay in the open
        window, so rewriting a file cannot cut windows at will.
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
            level = self.level_weight * value
            if value > self.best or level < 0:
                reward += level
                self.levels_paid += 1
        if value is not None:
            self.best = max(self.best, value)
        self.file_hash = file_hash
        return self._close(turn, value, reward, graded)

    def finish(self, last_turn: int) -> Window | None:
        """Close the turns after the last file change; the file is unchanged.

        Masked if an earlier window closed on a file change. An episode that never changed the file keeps its one
        window with reward 0. A cheat attempt still gets CHEAT_PENALTY.
        """
        if last_turn < self.first_turn:
            return None
        changed = self.first_turn > 0
        return self._close(last_turn, self.value, None if changed or self.value is None else 0.0)
