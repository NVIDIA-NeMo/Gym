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
"""Window cutting and the per-call window hook in GymResponsesLLM."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.core import NeMoGymResponseFunctionToolCall
from responses_api_agents.nooa_agent.gym_llm import GymResponsesLLM, RolloutLLMState
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response
from responses_api_agents.nooa_agent.tests.window_rl_helpers import FakeHTTPResponse
from responses_api_agents.nooa_agent.windows import (
    CHEAT_PENALTY,
    MAX_Q,
    MIN_Q,
    NO_CREDIT,
    ClosedWindow,
    Grade,
    Window,
    WindowCutter,
    WindowRecorder,
    file_value,
)


_HISTORIES: dict[int, list] = {}


async def solve(llm: GymResponsesLLM) -> None:
    """One NOOA turn: the task, then every earlier reply and its tool's output (one strict chain)."""
    messages = _HISTORIES.setdefault(id(llm), [{"role": "user", "content": "solve"}])
    reply = await llm.acall(list(messages))
    messages += [reply, *({"role": "tool", "tool_call_id": call.id, "content": "ok"} for call in reply.tool_calls)]


def credit(q: float) -> Grade:
    return Grade("credit", q)


def run(turns: list[tuple[str | None, Grade | None]], cutter: WindowCutter | None = None) -> list:
    """Each turn gives (file hash after the turn, grade if the file changed)."""
    cutter, windows = cutter or WindowCutter(), []
    for turn, (file_hash, grade) in enumerate(turns):
        window = cutter.after_turn(turn, file_hash, lambda grade=grade: grade)
        windows += [window] if window else []
    last = cutter.finish(len(turns) - 1)
    return windows + ([last] if last else [])


def rounded(windows: list) -> list[float | None]:
    return [None if window.reward is None else round(window.reward, 6) for window in windows]


def test_file_values() -> None:
    # NO_CREDIT plus q above MIN_Q: continuous at MIN_Q, linear in q up to the cap.
    assert file_value(credit(0.6)) == pytest.approx(0.35)
    assert file_value(credit(2.5)) == pytest.approx(2.25)
    assert file_value(credit(7.0)) == pytest.approx(NO_CREDIT + MAX_Q - MIN_Q) == pytest.approx(2.75)
    assert file_value(credit(0.05)) == NO_CREDIT
    assert file_value(credit(0.06)) == pytest.approx(NO_CREDIT + 0.01)  # no jump at MIN_Q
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
    # Change plus value of the new file; the short window keeps only its change.
    assert rounded(run(turns, WindowCutter(level_weight=1.0))) == [0.3, 0.55, -0.7, 0.55, None]
    # Only the first two long windows get the bonus.
    assert rounded(run(turns, WindowCutter(level_weight=1.0, level_max_windows=2))) == [0.3, 0.55, -0.5, 0.55, None]
    # Weight scales only the level part; weight 0 is the plain change.
    assert rounded(run(turns, WindowCutter(level_weight=0.5))) == [0.275, 0.4, -0.6, 0.55, None]
    assert rounded(run(turns, WindowCutter(level_weight=0.0))) == [0.25, 0.25, -0.5, 0.55, None]


def test_level_bonus_only_for_a_new_best_file() -> None:
    turns = [(None, None)] * 5 + [("a", credit(0.85))]  # value 0.60: new best, bonus
    turns += [("a", None)] * 5 + [("b", credit(0.65))]  # value 0.40: worse than the best, no bonus
    turns += [("b", None)] * 5 + [("c", credit(0.85))]  # back to 0.60: not above the best, no bonus
    turns += [("c", None)] * 5 + [("d", credit(0.95))]  # value 0.70: new best, bonus
    turns += [("d", None)] * 2
    assert rounded(run(turns, WindowCutter(level_weight=1.0))) == [1.4, -0.2, 0.2, 0.8, None]
    # A carried-over cutter without `best` (saved before it existed) still pays no bonus for a worse file.
    cutter = WindowCutter(level_weight=1.0)
    cutter.after_turn(5, "a", lambda: credit(0.85))
    cutter.best = NO_CREDIT  # what a restore leaves when the saved state has no `best`
    assert round(cutter.after_turn(11, "b", lambda: credit(0.65)).reward, 6) == -0.2


@pytest.mark.asyncio
async def test_resume_after_the_episode_timeout_finished() -> None:
    """resume_all after a save: an episode that finished during the pause must not raise."""
    recorder = WindowRecorder(server_client=MagicMock(), resources_server_name="r", cookies={})
    async with asyncio.timeout(3600) as timeout:
        recorder.episode_timeout = timeout
    await recorder.suspend()
    await recorder.resume()  # was: RuntimeError('Cannot change state of finished Timeout')
    assert not recorder.suspended


def test_no_file_and_deleted_file() -> None:
    assert [(w.first_turn, w.last_turn, w.reward) for w in run([(None, None)] * 5)] == [(0, 4, 0.0)]
    assert rounded(run([("a", credit(0.4)), (None, None)])) == [0.35, -0.35]


def test_infra_error_masks_until_value_is_known() -> None:
    turns = [("a", credit(0.4)), ("b", Grade("infra_error")), ("c", credit(0.7)), ("d", credit(0.9))]
    assert rounded(run(turns)) == [0.35, None, None, 0.2]
    assert rounded(run([("a", Grade("infra_error")), ("a", None)])) == [None, None]


def test_cheat_attempt_penalizes_its_window_and_masks_later() -> None:
    cutter = WindowCutter()
    first = cutter.after_turn(0, "a", lambda: credit(0.4))
    cutter.flag_cheat_attempt()
    cheat = cutter.after_turn(1, "b", lambda: credit(1.0))
    last = cutter.finish(2)
    assert first.reward == pytest.approx(0.35)
    assert (cheat.reward, cheat.cheat_attempt) == (CHEAT_PENALTY, True)
    assert (last.reward, last.cheat_attempt) == (None, False)
    assert CHEAT_PENALTY < NO_CREDIT - MAX_Q


def test_cheat_penalty_is_below_the_largest_normal_drop() -> None:
    cutter = WindowCutter()
    cutter.after_turn(0, "a", lambda: credit(9.0))
    drop = cutter.after_turn(1, None, lambda: credit(0.0))  # the capped file is deleted
    assert drop.reward == pytest.approx(MIN_Q - MAX_Q) == pytest.approx(-2.95)
    assert CHEAT_PENALTY == -3.5 and CHEAT_PENALTY < drop.reward


def test_change_on_last_turn_leaves_no_empty_window() -> None:
    assert len(run([(None, None), ("a", credit(0.5))])) == 1


class FakeResources:
    """The resources server's submission routes over an in-memory file."""

    def __init__(self, grades: dict[str, float] | None = None) -> None:
        self.file: str | None = None
        self.grades = grades or {}
        self.pending: str | None = None  # written by the tools of the latest policy call
        self.paths: list[str] = []
        self.fail = False

    def respond(self, url_path: str) -> FakeHTTPResponse:
        self.paths.append(url_path)
        if self.pending is not None:
            self.file, self.pending = self.pending, None
        if self.fail:
            return FakeHTTPResponse({"error": "down"}, status=503)
        if url_path == "/submission_hash":
            return FakeHTTPResponse({"hash": self.file})
        assert url_path == "/grade_submission"
        q = self.grades[self.file]
        return FakeHTTPResponse({"hash": self.file, "status": "credit", "q": q, "reason": ""})


def llm_with_windows(resources: FakeResources, writes: dict[int, str]) -> tuple[GymResponsesLLM, WindowRecorder, list]:
    """A policy whose call n's tools write ``writes[n]`` to the submission file."""
    emitted: list = []
    calls = 0

    async def post(*, server_name: str, url_path: str, **_: Any) -> FakeHTTPResponse:
        nonlocal calls
        if server_name == "resources":
            return resources.respond(url_path)
        calls += 1
        resources.pending = writes.get(calls)
        output = NeMoGymResponseFunctionToolCall(
            id=f"fc-{calls}", call_id=f"call-{calls}", name="execute_python", arguments="{}"
        )
        return FakeHTTPResponse(model_response(output, response_id=f"response-{calls}"))

    client = MagicMock()
    client.post = AsyncMock(side_effect=post)
    recorder = WindowRecorder(
        server_client=client, resources_server_name="resources", cookies={}, on_window=emitted.append
    )
    llm = GymResponsesLLM(
        server_client=client,
        model_server_name="policy",
        model_url_path="/v1/responses",
        state=RolloutLLMState(max_policy_calls=10),
        cookies={},
        windows=recorder,
    )
    return llm, recorder, emitted


@pytest.mark.asyncio
async def test_three_file_changes_give_three_windows_with_their_last_calls() -> None:
    resources = FakeResources({"a": 0.30, "b": 0.55, "c": 0.60})
    # The tools of calls 2, 4 and 6 write the file; call 6 is the last, so close() finds "c".
    llm, recorder, emitted = llm_with_windows(resources, {2: "a", 4: "b", 6: "c"})
    for _ in range(6):
        await solve(llm)
    closed = await recorder.close()

    windows = emitted + closed
    assert [(w.index, w.first_call_id, w.last_call_id) for w in windows] == [
        (1, "response-1", "response-2"),
        (2, "response-3", "response-4"),
        (3, "response-5", "response-6"),
    ]
    assert rounded([w.window for w in windows]) == [0.25, 0.25, 0.05]
    assert [round(w.window.value, 6) for w in windows] == [0.05, 0.30, 0.35]
    # Grading is only asked for when the hash changed.
    assert resources.paths.count("/grade_submission") == 3
    assert resources.paths.count("/submission_hash") == 7  # once before the first call, then after each


@pytest.mark.asyncio
async def test_unchanged_tail_is_masked() -> None:
    resources = FakeResources({"a": 0.5})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a"})
    for _ in range(3):
        await solve(llm)
    closed = await recorder.close()
    assert [(w.first_call_id, w.last_call_id, w.window.reward, w.masked) for w in emitted + closed] == [
        ("response-1", "response-1", pytest.approx(0.45), False),
        ("response-2", "response-3", None, True),
    ]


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
    # A sample that grades with credit is the baseline too.
    credited = WindowCutter()
    credited.seed("sample", lambda: credit(0.3))
    assert round(credited.after_turn(0, "a", lambda: credit(0.4)).reward, 6) == 0.1


@pytest.mark.asyncio
async def test_file_present_before_the_first_call_gives_no_one_call_window() -> None:
    """NOOA copies the sample submission before its first call: it seeds the cutter."""
    resources = FakeResources({"sample": -1.0, "a": 0.5})
    resources.file = "sample"
    llm, recorder, emitted = llm_with_windows(resources, {3: "a"})
    for _ in range(4):
        await solve(llm)
    closed = await recorder.close()
    windows = emitted + closed
    assert [(w.index, w.first_call_id, w.last_call_id) for w in windows] == [
        (1, "response-1", "response-3"),
        (2, "response-4", "response-4"),
    ]
    assert rounded([w.window for w in windows]) == [0.45, None]  # value(0.5) - NO_CREDIT (the sample's value)
    assert resources.paths.count("/grade_submission") == 2  # the sample once, then "a"


@pytest.mark.asyncio
async def test_episode_that_never_changes_the_file_keeps_one_zero_window() -> None:
    """The start file (the sample) is never replaced: one trained window with reward 0."""
    resources = FakeResources({"sample": -1.0})
    resources.file = "sample"
    llm, recorder, emitted = llm_with_windows(resources, {})
    for _ in range(3):
        await solve(llm)
    closed = await recorder.close()
    assert [(w.index, w.first_call_id, w.last_call_id, w.window.reward, w.masked) for w in emitted + closed] == [
        (1, "response-1", "response-3", 0.0, False)
    ]


def test_tail_is_masked_only_after_an_earlier_file_change() -> None:
    unchanged = WindowCutter()
    unchanged.seed("sample", lambda: Grade("no_credit"))
    assert unchanged.finish(4).reward == 0.0
    changed = WindowCutter()
    changed.seed("sample", lambda: Grade("no_credit"))
    changed.after_turn(1, "a", lambda: credit(0.4))
    assert changed.finish(4).reward is None


@pytest.mark.asyncio
async def test_window_records_the_raw_grade() -> None:
    resources = FakeResources({"a": 2.0, "b": 4.0})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a", 2: "b"})
    for _ in range(3):
        await solve(llm)
    closed = await recorder.close()
    first, capped, tail = (w.to_json() for w in emitted + closed)
    assert (first["value"], first["q"], first["grade_status"], first["capped_high"]) == (
        pytest.approx(1.75),
        2.0,
        "credit",
        False,
    )
    assert (capped["value"], capped["q"], capped["grade_reason"], capped["capped_high"]) == (
        pytest.approx(NO_CREDIT + MAX_Q - MIN_Q),
        4.0,
        "",
        True,
    )
    assert (tail["q"], tail["grade_status"], tail["grade_reason"], tail["capped_high"]) == (None, None, None, False)
    nan = ClosedWindow(1, Window(0, 0, NO_CREDIT, 0.0, grade=Grade("credit", float("nan"))), None, None)
    assert nan.to_json()["q"] is None  # JSON has no NaN


@pytest.mark.asyncio
async def test_unavailable_resources_mask_the_window() -> None:
    resources = FakeResources({"a": 0.5})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a"})
    await solve(llm)
    resources.fail = True
    await solve(llm)
    resources.fail = False
    closed = await recorder.close()
    assert [w.masked for w in emitted] == [True]
    # The value after an infra error is unknown, so the next window is masked too.
    assert [w.masked for w in closed] == [True]


def test_same_predictions_in_new_bytes_close_no_window() -> None:
    """A rewrite with the same prediction key keeps the window open; a new key closes it."""

    def keyed(q: float, key: str) -> Grade:
        return Grade("credit", q, "", key)

    cutter = WindowCutter()
    first = cutter.after_turn(0, "bytes-1", lambda: keyed(0.4, "k1"))
    assert cutter.after_turn(1, "bytes-2", lambda: keyed(0.4, "k1")) is None  # reformatted
    assert cutter.file_hash == "bytes-2"
    assert cutter.after_turn(2, "bytes-2", lambda: pytest.fail("bytes unchanged: no grading")) is None
    second = cutter.after_turn(3, "bytes-3", lambda: keyed(0.6, "k2"))
    assert (first.reward, (second.first_turn, second.last_turn)) == (pytest.approx(0.35), (1, 3))
    assert second.reward == pytest.approx(0.2)
    # Without a key (unreadable file), the bytes decide, as before.
    plain = WindowCutter()
    plain.after_turn(0, "x", lambda: Grade("no_credit", reason="unreadable csv"))
    assert plain.after_turn(1, "y", lambda: Grade("no_credit", reason="unreadable csv")) is not None
