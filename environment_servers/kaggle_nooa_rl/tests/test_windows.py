# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Window rewards: cutting one episode at changes of its submission file."""

import pytest

from environment_servers.kaggle_nooa_rl.windows import (
    CHEAT_PENALTY,
    MAX_Q,
    MIN_Q,
    NO_CREDIT,
    Grade,
    Window,
    WindowCutter,
    file_value,
)


def credit(q: float) -> Grade:
    return Grade("credit", q)


def run(turns: list[tuple[str | None, Grade | None]], cutter: WindowCutter | None = None) -> list[Window]:
    """Each turn gives (file hash after the turn, grade if the file changed)."""
    cutter, windows = cutter or WindowCutter(), []
    for turn, (file_hash, grade) in enumerate(turns):
        window = cutter.after_turn(turn, file_hash, lambda grade=grade: grade)
        windows += [window] if window else []
    last = cutter.finish(len(turns) - 1)
    return windows + ([last] if last else [])


def rounded(windows: list[Window]) -> list[float | None]:
    return [None if window.reward is None else round(window.reward, 6) for window in windows]


def test_file_values() -> None:
    # NO_CREDIT plus q above MIN_Q: continuous at MIN_Q, linear in q up to the cap.
    assert file_value(credit(0.6)) == pytest.approx(0.35)
    assert file_value(credit(2.5)) == pytest.approx(2.25)
    assert file_value(credit(7.0)) == pytest.approx(NO_CREDIT + MAX_Q - MIN_Q) == pytest.approx(2.75)
    assert file_value(credit(0.05)) == NO_CREDIT
    assert file_value(credit(0.06)) == pytest.approx(NO_CREDIT + 0.01)
    assert file_value(credit(-1.0)) == NO_CREDIT
    assert file_value(credit(float("nan"))) == NO_CREDIT
    assert file_value(Grade("no_credit", reason="wrong ids")) == NO_CREDIT
    assert file_value(Grade("infra_error")) is None


def test_example_episode() -> None:
    turns = [(None, None)] * 6 + [("a", credit(0.30))]
    turns += [("a", None)] * 7 + [("b", credit(0.55))]
    turns += [("b", None)] * 4 + [("c", Grade("no_credit", reason="wrong ids"))]
    turns += [("c", None)] * 2 + [("d", credit(0.60))]
    turns += [("d", None)] * 3
    windows = run(turns)
    assert [(w.first_turn, w.last_turn) for w in windows] == [(0, 6), (7, 14), (15, 19), (20, 22), (23, 25)]
    assert rounded(windows) == [0.25, 0.25, -0.5, 0.55, None]  # the unchanged tail is masked
    assert sum(rounded(windows)[:-1]) == pytest.approx(file_value(credit(0.60)) - NO_CREDIT)


def test_level_bonus_pays_long_enough_windows_up_to_a_cap() -> None:
    turns = [(None, None)] * 6 + [("a", credit(0.30))]  # 7 turns, value 0.05
    turns += [("a", None)] * 7 + [("b", credit(0.55))]  # 8 turns, value 0.30
    turns += [("b", None)] * 4 + [("c", Grade("no_credit", reason="wrong ids"))]  # 5 turns, -0.2
    turns += [("c", None)] * 2 + [("d", credit(0.60))]  # 3 turns: too short for the bonus
    turns += [("d", None)] * 3
    assert rounded(run(turns, WindowCutter(level_weight=1.0))) == [0.3, 0.55, -0.7, 0.55, None]
    assert rounded(run(turns, WindowCutter(level_weight=1.0, level_max_windows=2))) == [0.3, 0.55, -0.5, 0.55, None]
    assert rounded(run(turns, WindowCutter(level_weight=0.5))) == [0.275, 0.4, -0.6, 0.55, None]
    assert rounded(run(turns, WindowCutter(level_weight=0.0))) == [0.25, 0.25, -0.5, 0.55, None]


def test_level_bonus_only_for_a_new_best_file() -> None:
    turns = [(None, None)] * 5 + [("a", credit(0.85))]  # value 0.60: new best, bonus
    turns += [("a", None)] * 5 + [("b", credit(0.65))]  # value 0.40: worse than the best, no bonus
    turns += [("b", None)] * 5 + [("c", credit(0.85))]  # back to 0.60: not above the best, no bonus
    turns += [("c", None)] * 5 + [("d", credit(0.95))]  # value 0.70: new best, bonus
    turns += [("d", None)] * 2
    assert rounded(run(turns, WindowCutter(level_weight=1.0))) == [1.4, -0.2, 0.2, 0.8, None]


def test_no_file_and_deleted_file() -> None:
    assert [(w.first_turn, w.last_turn, w.reward) for w in run([(None, None)] * 5)] == [(0, 4, 0.0)]
    assert rounded(run([("a", credit(0.4)), (None, None)])) == [0.35, -0.35]


def test_infra_error_masks_until_value_is_known() -> None:
    turns = [("a", credit(0.4)), ("b", Grade("infra_error")), ("c", credit(0.7)), ("d", credit(0.9))]
    assert rounded(run(turns)) == [0.35, None, None, 0.2]
    assert rounded(run([("a", Grade("infra_error")), ("a", None)])) == [None, None]


def test_flag_infra_masks_the_open_window_only() -> None:
    cutter = WindowCutter()
    cutter.flag_infra()
    masked = cutter.after_turn(0, "a", lambda: credit(0.4))
    after = cutter.after_turn(1, "b", lambda: credit(0.6))
    assert (masked.reward, round(after.reward, 6)) == (None, 0.2)


def test_cheat_attempt_penalizes_its_window_and_masks_later() -> None:
    cutter = WindowCutter()
    first = cutter.after_turn(0, "a", lambda: credit(0.4))
    cutter.flag_cheat_attempt()
    cheat = cutter.after_turn(1, "b", lambda: credit(1.0))
    last = cutter.finish(2)
    assert first.reward == pytest.approx(0.35)
    assert (cheat.reward, cheat.cheat_attempt) == (CHEAT_PENALTY, True)
    assert (last.reward, last.cheat_attempt) == (None, False)


def test_cheat_penalty_is_below_the_largest_normal_drop() -> None:
    cutter = WindowCutter()
    cutter.after_turn(0, "a", lambda: credit(9.0))
    drop = cutter.after_turn(1, None, lambda: credit(0.0))  # the capped file is deleted
    assert drop.reward == pytest.approx(MIN_Q - MAX_Q) == pytest.approx(-2.95)
    assert CHEAT_PENALTY < drop.reward


def test_change_on_last_turn_leaves_no_empty_window() -> None:
    assert len(run([(None, None), ("a", credit(0.5))])) == 1


def test_final_tail_is_masked_but_a_cheat_attempt_in_it_is_penalized() -> None:
    cutter = WindowCutter()
    cutter.after_turn(0, "a", lambda: credit(0.4))
    assert cutter.finish(2).reward is None
    cheating = WindowCutter()
    cheating.after_turn(0, "a", lambda: credit(0.4))
    cheating.flag_cheat_attempt()
    tail = cheating.finish(2)
    assert (tail.reward, tail.cheat_attempt) == (CHEAT_PENALTY, True)


def test_seeded_file_closes_no_window_and_is_the_first_baseline() -> None:
    cutter = WindowCutter()
    cutter.seed("sample", lambda: Grade("no_credit", reason="constant prediction"))
    assert cutter.after_turn(0, "sample", lambda: credit(0.9)) is None
    first = cutter.after_turn(1, "a", lambda: credit(0.4))
    assert (first.first_turn, first.last_turn, round(first.reward, 6)) == (0, 1, 0.35)
    credited = WindowCutter()
    credited.seed("sample", lambda: credit(0.3))
    assert round(credited.after_turn(0, "a", lambda: credit(0.4)).reward, 6) == 0.1


def test_tail_is_masked_only_after_an_earlier_file_change() -> None:
    unchanged = WindowCutter()
    unchanged.seed("sample", lambda: Grade("no_credit"))
    assert unchanged.finish(4).reward == 0.0
    changed = WindowCutter()
    changed.seed("sample", lambda: Grade("no_credit"))
    changed.after_turn(1, "a", lambda: credit(0.4))
    assert changed.finish(4).reward is None


def test_same_predictions_in_new_bytes_close_no_window() -> None:
    def keyed(q: float, key: str) -> Grade:
        return Grade("credit", q, "", key)

    cutter = WindowCutter()
    first = cutter.after_turn(0, "bytes-1", lambda: keyed(0.4, "k1"))
    assert cutter.after_turn(1, "bytes-2", lambda: keyed(0.4, "k1")) is None  # reformatted
    assert cutter.after_turn(2, "bytes-2", lambda: pytest.fail("bytes unchanged: no grading")) is None
    second = cutter.after_turn(3, "bytes-3", lambda: keyed(0.6, "k2"))
    assert (first.reward, (second.first_turn, second.last_turn)) == (pytest.approx(0.35), (1, 3))
    assert second.reward == pytest.approx(0.2)
    # Without a key (unreadable file), the bytes decide.
    plain = WindowCutter()
    plain.after_turn(0, "x", lambda: Grade("no_credit", reason="unreadable csv"))
    assert plain.after_turn(1, "y", lambda: Grade("no_credit", reason="unreadable csv")) is not None
