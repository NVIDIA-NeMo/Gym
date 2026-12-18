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
"""Reward parity, response ownership, and retention behavior for compact cohorts."""

import asyncio
import gc
import weakref
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

import resources_servers.genrm_compare.app as genrm
from nemo_gym.core import TOKEN_METADATA_FIELDS, NeMoGymResponse, NgFailureEvent
from resources_servers.genrm_compare.tests.support import request_with_session
from resources_servers.genrm_compare.tests.test_cohort_lifecycle import comparison_result, member
from resources_servers.genrm_compare.utils import extract_from_response_obj


def training_member(index, *, group="group", attempt=0):
    request = member(index, group=group, attempt=attempt)
    response = request.response.model_dump()
    response["output"] = [
        {
            "id": f"r{index}",
            "type": "reasoning",
            "summary": [
                {"type": "summary_text", "text": "reason " * (index + 1)},
            ],
            "prompt_token_ids": [10, 11],
            "generation_token_ids": [20, 21],
            "generation_log_probs": [-0.1, -0.2],
            "routed_experts": [[[1, 2]], [[3, 4]]],
        },
        {
            "id": f"m{index}",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {"type": "output_text", "text": "# Answer\n" + "**yes** " * (index + 1), "annotations": []},
                {"type": "output_text", "text": " another part", "annotations": []},
                {"type": "refusal", "refusal": "ignored by scoring"},
            ],
            "prompt_token_ids": [30, 31],
            "generation_token_ids": list(range(1024)),
            "generation_log_probs": [-0.3] * 1024,
            "routed_experts": [[[1, 2], [3, 4]]] * 1024,
        },
        {
            "id": f"call{index}",
            "type": "function_call",
            "call_id": f"c{index}",
            "name": "ignored_tool",
            "arguments": '{"x": 1}',
        },
    ]
    request.response = NeMoGymResponse.model_validate(response)
    request.principle = "Prefer concise, correct answers."
    return request


@pytest.mark.parametrize("strategy", ["circular", "all_pairs"])
@pytest.mark.parametrize("judges", [1, 3])
@pytest.mark.parametrize(
    "adjustment",
    [
        None,
        "reasoning_bonus",
        "answer_bonus",
        "group_reasoning_length_penalty_coeff",
        "group_answer_length_penalty_coeff",
        "group_style_penalty_coeff",
        "all",
    ],
)
async def test_compact_cohort_preserves_all_scoring_inputs_and_response_echo(server, strategy, judges, adjustment):
    server.config.num_rollouts_per_prompt = 16
    server.config.comparison_strategy = strategy
    server.config.num_judges_per_comparison = judges
    server.config.use_principle = True
    fields = [
        "reasoning_bonus",
        "answer_bonus",
        "group_reasoning_length_penalty_coeff",
        "group_answer_length_penalty_coeff",
        "group_style_penalty_coeff",
    ]
    for field in fields:
        setattr(server.config, field, 0.4 if adjustment in (field, "all") else 0)
    requests = [training_member(i) for i in range(16)]
    raw = [body.response.model_dump() for body in requests]
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    reference = await server._run_compare([{"role": "user", "content": "2+2?"}], raw, principle=requests[0].principle)
    if adjustment is not None:
        assert reference[0] != [3.0] * 16
    actual_collect = server._collect_comparisons
    collected = []

    async def collect(**kwargs):
        compact = kwargs["response_objs"]
        assert kwargs["conversation_history"] == [{"role": "user", "content": "2+2?"}]
        assert kwargs["principle"] == requests[0].principle
        assert [extract_from_response_obj(obj) for obj in compact] == [extract_from_response_obj(obj) for obj in raw]
        for response in compact:
            assert all(TOKEN_METADATA_FIELDS.isdisjoint(item) for item in response["output"])
        result = await actual_collect(**kwargs)
        collected.append(result)
        return result

    server._collect_comparisons = collect
    tasks = {i: asyncio.create_task(server.verify(request_with_session(), requests[i])) for i in reversed(range(16))}
    results = await asyncio.gather(*(tasks[i] for i in range(16)))
    [(raw_results, metadata)] = collected
    assert [result[:3] for result in raw_results] == reference[2] and metadata == reference[3]
    assert [r.reward for r in results] == reference[0]
    assert [r.response.model_dump() for r in results] == raw
    assert all(c.conversation_history == [] and c.principle is None for c in server._verify_cohorts.values())


@pytest.mark.parametrize("size", [2, 16])
async def test_only_new_members_are_compacted_and_history_is_converted_once(server, monkeypatch, size):
    server.config.num_rollouts_per_prompt = size
    # Preparing 16 large rollouts (dumps, hashes and garbage collection) can take over a second on a busy runner,
    # so the fixture's 1 s cohort deadlines must not decide this test.
    server.config.cohort_collection_timeout_s = 30.0
    server.config.cohort_evaluation_timeout_s = 30.0
    requests = [training_member(i) for i in range(size)]
    started, release = asyncio.Event(), asyncio.Event()
    dump_modes, compact_ids = [], []
    original_dump = NeMoGymResponse.model_dump
    original_compact = server._comparison_response
    original_history = genrm._input_to_conversation_history
    history_calls = []

    def dump(self, **kwargs):
        dump_modes.append(kwargs.get("mode", "python"))
        return original_dump(self, **kwargs)

    def history(messages):
        history_calls.append(messages)
        return original_history(messages)

    def compact(response):
        compact_ids.append(response.id)
        return original_compact(response)

    async def judge(*args, **kwargs):
        started.set()
        await release.wait()
        return comparison_result(3.0, 3.0, 3.5)

    monkeypatch.setattr(NeMoGymResponse, "model_dump", dump)
    monkeypatch.setattr(server, "_comparison_response", compact)
    monkeypatch.setattr(genrm, "_input_to_conversation_history", history)
    server._run_single_comparison = judge
    tasks = [asyncio.create_task(server.verify(request_with_session(), body)) for body in requests]
    await asyncio.wait_for(started.wait(), 10)
    duplicate = asyncio.create_task(server.verify(request_with_session(), requests[0]))
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks, duplicate), 10)
    await server.verify(request_with_session(), requests[0])
    assert dump_modes == ["json"] * (size + 2)
    assert compact_ids == [r.response.id for r in requests]
    assert len(history_calls) == 1


async def test_training_token_change_still_conflicts_with_identical_text(server):
    requests = [training_member(i) for i in range(2)]
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    await asyncio.gather(*(server.verify(request_with_session(), body) for body in requests))
    changed = requests[0].model_copy(deep=True)
    changed.response.output[1].generation_token_ids[0] = 999
    with pytest.raises(HTTPException) as error:
        await server.verify(request_with_session(), changed)
    assert error.value.status_code == 409
    assert (await server.verify(request_with_session(), requests[0])).reward == 3.0


async def test_disconnected_request_can_be_freed_while_its_compact_answer_waits(server):
    request = training_member(0)
    body_ref, response_ref = weakref.ref(request), weakref.ref(request.response)
    task = asyncio.create_task(server.verify(request_with_session(), request))
    await asyncio.sleep(0)
    cohort = next(iter(server._verify_cohorts.values()))
    assert len(cohort.members) == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    del task, request
    await asyncio.sleep(0)
    gc.collect()
    assert body_ref() is None and response_ref() is None
    assert cohort.members[0].response_obj is not None
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    results = await asyncio.gather(
        server.verify(request_with_session(), training_member(0)),
        server.verify(request_with_session(), training_member(1)),
    )
    assert [r.reward for r in results] == [3.0, 3.0]


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(genrm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


async def complete(server, group):
    return await asyncio.gather(*(server.verify(request_with_session(), member(i, group=group)) for i in range(2)))


async def test_replay_refreshes_watermark_but_not_terminal_expiry(server, clock):
    server.config.cohort_result_ttl_s = 10
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    await complete(server, "a")
    clock[0] = 101
    await complete(server, "b")
    clock[0] = 109
    assert (await server.verify(request_with_session(), member(0, group="a"))).reward == 3
    clock[0] = 110.5
    server._prune_terminal_cohorts()
    assert [c.group_id for c in server._verify_cohorts.values()] == ["b"]
    assert set(server._latest_group_attempts) == {"b", "a"}
    clock[0] = 111.5
    server._prune_terminal_cohorts()
    assert not server._verify_cohorts
    assert list(server._latest_group_attempts) == ["a"]


async def test_count_eviction_uses_completion_order_and_ignores_active_attempts(server, clock):
    server.config.cohort_result_ttl_s = None
    server.config.max_terminal_cohorts = 1
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    a = asyncio.create_task(server.verify(request_with_session(), member(0, group="a")))
    await asyncio.sleep(0)
    clock[0] = 101
    await complete(server, "b")
    clock[0] = 102
    await complete(server, "c")
    server._prune_terminal_cohorts()
    assert set(server._latest_group_attempts) == {"a", "c"}
    assert (await server.verify(request_with_session(), member(0, group="c"))).reward == 3
    await server.verify(request_with_session(), member(1, group="a"))
    await a
    server._prune_terminal_cohorts()
    assert [c.group_id for c in server._verify_cohorts.values()] == ["a"]


async def test_expired_active_watermark_does_not_block_expiry_of_later_completed_group(server, clock):
    server.config.cohort_result_ttl_s = 10
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    active = asyncio.create_task(server.verify(request_with_session(), member(0, group="active")))
    await asyncio.sleep(0)
    clock[0] = 101
    await complete(server, "done")
    clock[0] = 112
    server._prune_terminal_cohorts()
    assert list(server._latest_group_attempts) == ["active"]
    assert [c.group_id for c in server._verify_cohorts.values()] == ["active"]
    active.cancel()
    await asyncio.gather(active, return_exceptions=True)


@pytest.mark.parametrize("expired", [False, True])
def test_pruning_all_active_watermarks_does_not_scan_or_evict_them(server, clock, expired):
    class NoScanOrder(OrderedDict):
        def items(self):
            raise AssertionError("scanned watermarks when none can be removed")

    server.config.max_terminal_cohorts = 4096
    server.config.cohort_result_ttl_s = 10
    for i in range(4097):
        key = str(i)
        cohort = genrm._CohortState(prompt_digest="prompt", key=key, group_id=key)
        server._verify_cohorts[key] = cohort
        server._latest_group_attempts[key] = genrm._GroupAttemptWatermark(0, "prompt", key)
    if expired:
        clock[0] += 11
    server._latest_group_attempts = NoScanOrder(server._latest_group_attempts)
    server._prune_terminal_cohorts()
    assert len(server._verify_cohorts) == 4097
    assert len(server._latest_group_attempts) == 4097
    server._verify_cohorts.clear()
    server._latest_group_attempts.clear()


def assert_cohort_indices_match(server):
    cohorts = server._verify_cohorts
    assert server._terminal_cohorts == {
        key: cohort for key, cohort in cohorts.items() if cohort.phase in ("completed", "failed")
    }
    for cohort in cohorts.values():
        if cohort.group_id is not None and cohort.phase in ("collecting", "evaluating"):
            assert server._latest_group_attempts[cohort.group_id].latest_attempt == cohort.group_attempt
            assert cohort.group_id not in server._idle_groups
    assert set(server._idle_groups) == {
        group
        for group in server._latest_group_attempts
        if not any(c.group_id == group and c.phase in ("collecting", "evaluating") for c in cohorts.values())
    }
    # Records kept for open sessions, and restore marks, end with the record they belong to.
    assert set(server._kept_cohorts) <= set(server._terminal_cohorts)
    assert set(server._kept_groups) <= set(server._idle_groups)
    assert server._restored_watermarks <= set(server._latest_group_attempts)


async def test_all_indices_retire_superseded_expired_and_legacy_groups(server, clock):
    server.config.cohort_result_ttl_s = 10
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    old = asyncio.create_task(server.verify(request_with_session(), member(0, group="replace")))
    await asyncio.sleep(0)
    assert_cohort_indices_match(server)
    clock[0] += 1
    await complete(server, "complete")
    assert_cohort_indices_match(server)

    clock[0] += 1
    replacement = asyncio.create_task(server.verify(request_with_session(), member(0, group="replace", attempt=1)))
    await asyncio.sleep(0)
    with pytest.raises(HTTPException):
        await old
    assert_cohort_indices_match(server)
    await server.verify(request_with_session(), member(1, group="replace", attempt=1))
    await replacement
    assert_cohort_indices_match(server)

    clock[0] += 1
    expiring = asyncio.create_task(server.verify(request_with_session(), member(0, group="expire")))
    await asyncio.sleep(0)
    cohort = server._verify_cohorts[server._group_cohort_key("expire", 0)]
    await server._expire_collecting_cohort(cohort.key, cohort, 0)
    with pytest.raises(HTTPException):
        await expiring
    assert_cohort_indices_match(server)

    # Successful legacy groups leave neither a live record nor a terminal record.
    await complete(server, None)
    assert_cohort_indices_match(server)
    clock[0] += 11
    server._prune_terminal_cohorts()
    assert not server._verify_cohorts
    assert not server._terminal_cohorts
    assert not server._latest_group_attempts


async def test_attempt_bump_refreshes_watermark_order_for_expiry(server, clock):
    server.config.cohort_result_ttl_s = 10
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    await complete(server, "a")
    clock[0] = 101
    await complete(server, "b")
    clock[0] = 109
    first = asyncio.create_task(server.verify(request_with_session(), member(0, group="a", attempt=1)))
    await asyncio.sleep(0)
    clock[0] = 112
    server._prune_terminal_cohorts()
    assert list(server._latest_group_attempts) == ["a"]
    assert [(c.group_id, c.group_attempt) for c in server._verify_cohorts.values()] == [("a", 1)]
    assert_cohort_indices_match(server)
    await server.verify(request_with_session(), member(1, group="a", attempt=1))
    await first


async def test_new_attempt_retires_completed_record_and_owns_active_watermark(server):
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))
    await complete(server, "a")
    completed = next(iter(server._verify_cohorts.values()))
    first = asyncio.create_task(server.verify(request_with_session(), member(0, group="a", attempt=1)))
    await asyncio.sleep(0)
    assert completed.phase == "completed" and completed.results[0]["reward"] == completed.results[1]["reward"] == 3.0
    assert completed.key not in server._verify_cohorts
    assert completed.key not in server._terminal_cohorts
    with pytest.raises(HTTPException) as error:
        await server.verify(request_with_session(), member(0, group="a"))
    assert error.value.status_code == 409
    active = server._verify_cohorts[server._group_cohort_key("a", 1)]
    assert active is not completed and active.group_attempt == 1
    assert_cohort_indices_match(server)
    await server.verify(request_with_session(), member(1, group="a", attempt=1))
    await first
    assert_cohort_indices_match(server)


@pytest.mark.parametrize("contract", ["fixed_baseline", "rubric_mean"])
@pytest.mark.parametrize("old_phase", ["collecting", "completed"])
async def test_new_attempt_supersedes_cohorts_whose_key_extends_the_group_key(server, contract, old_phase):
    """Fixed-baseline and rubric cohorts add their contract to the group key; supersession must still find them."""
    if contract == "fixed_baseline":
        server.config.comparison_mode = "fixed_baseline"
    else:
        server.config.score_source = "rubric_mean"
    server._run_single_comparison = AsyncMock(return_value=comparison_result(3.0, 3.0, 3.5))

    def request(index, attempt):
        body = member(index, attempt=attempt)
        if contract == "fixed_baseline":
            body.responses_create_params.metadata = {"baseline_response": "4"}
        else:
            body.expected_rubric_ids = (1, 2)
        return body

    old = asyncio.create_task(server.verify(request_with_session(), request(0, attempt=0)))
    await asyncio.sleep(0)
    [old_cohort] = server._verify_cohorts.values()
    assert old_cohort.key != server._group_cohort_key("group", 0)
    if old_phase == "completed":
        await server.verify(request_with_session(), request(1, attempt=0))
        await old
    replacement = asyncio.create_task(server.verify(request_with_session(), request(0, attempt=1)))
    if old_phase == "collecting":
        # Well before the collection deadline, which a missed supersession would wait out.
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(old, 0.5)
        assert error.value.status_code == 503 and "superseded by attempt 1" in error.value.detail
    else:
        await asyncio.sleep(0)
    assert old_cohort.key not in server._verify_cohorts
    assert old_cohort.key not in server._terminal_cohorts
    assert_cohort_indices_match(server)
    await server.verify(request_with_session(), request(1, attempt=1))
    await replacement
    assert_cohort_indices_match(server)


@pytest.mark.parametrize("conversion,existing_peer", [("response", False), ("history", False), ("response", True)])
async def test_conversion_failure_fails_identified_group_and_releases_peers(
    server, monkeypatch, caplog, conversion, existing_peer
):
    peer = asyncio.create_task(server.verify(request_with_session(), member(0))) if existing_peer else None
    if peer is not None:
        await asyncio.sleep(0)

    def fail(*args):
        raise ValueError("bad request conversion")

    if conversion == "response":
        monkeypatch.setattr(server, "_comparison_response", fail)
    else:
        monkeypatch.setattr(genrm, "_input_to_conversation_history", fail)
    with pytest.raises(HTTPException) as error:
        await server.verify(request_with_session(), member(1 if existing_peer else 0))
    assert error.value.status_code == 503 and "bad request conversion" in error.value.detail
    # The traceback of a malformed direct Python input is logged.
    [record] = [r for r in caplog.records if "input conversion failed for" in r.getMessage()]
    assert record.exc_info is not None and "bad request conversion" in str(record.exc_info[1])
    if peer is not None:
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(peer, 0.5)
        assert error.value.status_code == 503
    cohort = next(iter(server._verify_cohorts.values()))
    assert cohort.phase == "failed" and all(not m.waiters for m in cohort.members.values())
    assert_cohort_indices_match(server)
    assert cohort.collection_timeout_task is None and cohort.evaluation_task is None


@pytest.mark.parametrize("conversion,existing_peer", [("history", False), ("response", False), ("response", True)])
async def test_conversion_failure_preserves_cause_for_every_member(server, monkeypatch, conversion, existing_peer):
    """The failing request and an already-waiting peer receive the same structured failure cause."""
    cause = NgFailureEvent(
        boundary="model", failure_kind="provider_unavailable", failure_reason="conversion", operation="model_request"
    )
    peer = asyncio.create_task(server.verify(request_with_session(), member(0))) if existing_peer else None
    if peer is not None:
        await asyncio.sleep(0)

    def fail(*args):
        raise ValueError("bad request conversion") from cause

    if conversion == "history":
        monkeypatch.setattr(genrm, "_input_to_conversation_history", fail)
    else:
        monkeypatch.setattr(server, "_comparison_response", fail)
    with pytest.raises(HTTPException) as refused:
        await server.verify(request_with_session(), member(1 if existing_peer else 0))
    failures = [refused.value]
    if peer is not None:
        with pytest.raises(HTTPException) as peer_refused:
            await asyncio.wait_for(peer, 0.5)
        failures.append(peer_refused.value)

    for failure in failures:
        assert failure.status_code == 503
        assert isinstance(failure.__cause__, NgFailureEvent)
        assert failure.__cause__.event == cause.event
    [cohort] = server._verify_cohorts.values()
    assert cohort.failure_report.failure_id == cause.event_id
    assert cohort.failure_report.events == {cause.event_id: cause.event}


def test_pruning_retained_records_does_not_scan_the_full_registry(server, clock):
    class NoScanDict(dict):
        def items(self):
            raise AssertionError("scanned all cohorts")

        def values(self):
            raise AssertionError("scanned all cohorts")

    class CountedOrder(OrderedDict):
        visited = 0

        def items(self):
            for item in super().items():
                self.visited += 1
                yield item

    for i in range(1024):
        key = str(i)
        cohort = genrm._CohortState(prompt_digest="prompt", key=key, group_id=key, phase="completed")
        server._verify_cohorts[key] = cohort
        server._latest_group_attempts[key] = genrm._GroupAttemptWatermark(0, "prompt", key)
        server._record_terminal_cohort(cohort)
    original = server._verify_cohorts
    server._verify_cohorts = NoScanDict(original)
    watermarks = CountedOrder(server._idle_groups)
    server._idle_groups = watermarks
    try:
        server._prune_terminal_cohorts()
        assert len(server._verify_cohorts) == 1024
        assert len(server._terminal_cohorts) == 1024
        assert watermarks.visited == 1
    finally:
        server._verify_cohorts = original


@pytest.mark.parametrize("strategy", ["circular", "all_pairs"])
@pytest.mark.parametrize("judges", [1, 3])
async def test_every_required_comparison_finishes_before_publish_without_blocking_other_groups(
    server, strategy, judges
):
    server.config.num_rollouts_per_prompt = 4
    server.config.comparison_strategy = strategy
    server.config.num_judges_per_comparison = judges
    # The slow group is held open until release; the fixture's 1 s cohort deadlines must not fail it first.
    server.config.cohort_collection_timeout_s = 30.0
    server.config.cohort_evaluation_timeout_s = 30.0
    expected = (4 if strategy == "circular" else 6) * judges
    completed = {"slow": 0, "fast": 0}
    release, ready = asyncio.Event(), asyncio.Event()

    async def judge(history, first, second, pair_idx, **kwargs):
        group = extract_from_response_obj(first)[1]
        if group == "slow" and pair_idx == (0, 1):
            await release.wait()
        completed[group] += 1
        if completed["slow"] == expected - judges:
            ready.set()
        return comparison_result(3.0, 3.0, 3.5)

    def request(i, group):
        body = training_member(i, group=group)
        body.response.output[1].content = body.response.output[1].content[:1]
        body.response.output[1].content[0].text = group
        return body

    server._run_single_comparison = judge
    slow = [asyncio.create_task(server.verify(request_with_session(), request(i, "slow"))) for i in range(4)]
    try:
        await asyncio.wait_for(ready.wait(), 10)
        assert all(not t.done() for t in slow)
        fast = await asyncio.wait_for(
            asyncio.gather(*(server.verify(request_with_session(), request(i, "fast")) for i in range(4))), 10
        )
        assert [r.reward for r in fast] == [3.0] * 4
        assert all(not t.done() for t in slow)
        release.set()
        result = await asyncio.wait_for(asyncio.gather(*slow), 10)
        assert [r.reward for r in result] == [3.0] * 4
        assert completed == {"slow": expected, "fast": expected}
    finally:
        release.set()
        for task in slow:
            task.cancel()
        await asyncio.gather(*slow, return_exceptions=True)
