# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A checkpoint must not lose a finished cohort that only some of its members have recorded."""

import asyncio
import hashlib
import json
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException
from omegaconf import DictConfig
from pytest import approx

import resources_servers.genrm_compare.app as genrm
from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import (
    CHECKPOINT_CLOSE_FOLLOWS_HEADER,
    CheckpointRequest,
    ResourcesParticipant,
    next_attempt,
)
from nemo_gym.verification import JudgeError
from resources_servers.genrm_compare.tests.support import request_with_session
from resources_servers.genrm_compare.tests.test_cohort_storage import assert_cohort_indices_match


def comparison_result(score_1=4.0, score_2=2.0, ranking=1.0):
    scores = (score_1, score_2, ranking)
    return (*scores, *scores, -1.0, -1.0, -1.0, 0.0, 0.0)


def member_0_wins(*_args, pair_idx, **_kwargs):
    """Member 0 scores higher in either order, so the members finish with different rewards and a mix-up shows."""
    return comparison_result(5.0, 1.0) if pair_idx[0] == 0 else comparison_result(1.0, 5.0)


def member(index, *, group="group", attempt=0, answer=None):
    return genrm.GenRMCompareVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "2+2?"}]),
        response=NeMoGymResponse(
            id=answer or f"answer-{index}",
            created_at=0.0,
            model="test",
            tools=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            output=[],
            object="response",
        ),
        group_id=group,
        group_attempt=attempt,
        rollout_index=index,
    )


EPISODES = [EpisodeId(rollout_id=f"group_g{index}") for index in range(2)]
SESSIONS = [f"session-{index}" for index in range(2)]
CHECKPOINT = CheckpointRequest(checkpoint_id="c1", deadline_ts=time.time() + 3600)


def participant_server(config, *, judge=None) -> tuple[genrm.GenRMCompareResourcesServer, ResourcesParticipant]:
    """A server behind the real resources participant, so sessions bind and restore as they do in Gym."""
    server = genrm.GenRMCompareResourcesServer.model_construct(config=config, server_client=MagicMock())
    participant = ResourcesParticipant(server, "exported", verify_step_type="replay")
    server._checkpoint = participant
    server._run_single_comparison = judge or AsyncMock(return_value=comparison_result())
    return server, participant


def seeded(config, *, judge=None) -> tuple[genrm.GenRMCompareResourcesServer, ResourcesParticipant]:
    server, participant = participant_server(config, judge=judge)
    for session_id, episode_id in zip(SESSIONS, EPISODES):
        participant.seeded(session_id, episode_id)
    return server, participant


async def verify_as(server, session_id: str, body):
    return await server.verify(request_with_session(session_id), body)


async def until(condition, timeout: float = 2) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0)


def count_wait_open(participant) -> dict[str, int]:
    """Count the waits for admission to reopen, so a test sees a held outcome actually reach the hold."""
    counts = {"entered": 0}
    wait_open = participant.wait_open

    async def counting_wait_open() -> None:
        counts["entered"] += 1
        await wait_open()

    participant.wait_open = counting_wait_open
    return counts


async def finish_cohort(server) -> list:
    """Verify both members; member 0 then records its outcome and closes, member 1 has not recorded its own."""
    outcomes = await asyncio.gather(
        *(verify_as(server, SESSIONS[index], member(index)) for index in range(2)), return_exceptions=True
    )
    server._checkpoint.ended(SESSIONS[0])
    return outcomes


async def restore(config, records, *, judge=None):
    server, participant = participant_server(config, judge=judge)
    await participant.install(records, [record.episode_id for record in records])
    return server, participant


async def test_a_member_that_has_not_recorded_its_reward_gets_it_back_after_a_restore(config):
    server, participant = seeded(config, judge=AsyncMock(side_effect=member_0_wins))
    outcomes = await finish_cohort(server)
    assert outcomes[0].reward != outcomes[1].reward
    records = await participant.export(None, checkpoint_id="c")
    assert [record.session_id for record in records] == [SESSIONS[1]]
    await server.aclose()

    restored, _ = await restore(config, records)
    replayed = await asyncio.wait_for(verify_as(restored, SESSIONS[1], member(1)), timeout=0.5)

    assert replayed.reward == outcomes[1].reward
    # Answered from the restored cohort: no sibling had to verify again, and the judge did not run.
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


async def test_explicit_defaults_preserve_digest_and_saved_coefficient_echo(config):
    config = config.model_copy(
        update={
            "group_answer_length_penalty_coeff": 0.06,
            "group_reasoning_length_penalty_coeff": 0.06,
        }
    )
    server, participant = seeded(config)
    explicit = member(1).model_copy(
        update={
            "group_answer_length_penalty_coeff": 0.06,
            "group_reasoning_length_penalty_coeff": 0.06,
        }
    )
    static, scored = await asyncio.gather(
        verify_as(server, SESSIONS[0], member(0)), verify_as(server, SESSIONS[1], explicit)
    )
    answer_field = "group_answer_length_penalty_coeff"
    reasoning_field = "group_reasoning_length_penalty_coeff"
    assert answer_field not in static.model_dump()
    assert scored.group_answer_length_penalty_coeff == scored.group_reasoning_length_penalty_coeff == 0.06
    states = await server.export_session_states(SESSIONS, checkpoint_id="c")
    assert states[SESSIONS[1]]["prompt_digest"] == genrm.get_prompt_key_from_input(
        explicit.responses_create_params.input
    )
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    restored, _ = await restore(config, records)
    replay = await verify_as(restored, SESSIONS[1], explicit)
    assert replay.reward == scored.reward
    assert replay.group_answer_length_penalty_coeff == replay.group_reasoning_length_penalty_coeff == 0.06
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()

    for state in states.values():
        state["result"].pop(answer_field)
        state["result"].pop(reasoning_field)
    historical, _ = participant_server(config)
    await historical.restore_session_states(states)
    with pytest.raises(HTTPException, match="did not record applied length coefficients") as error:
        await verify_as(historical, SESSIONS[1], explicit)
    assert error.value.status_code == 409
    static_replay = await verify_as(historical, SESSIONS[1], member(1))
    assert static_replay.reward == scored.reward
    assert answer_field not in static_replay.model_dump()
    historical._run_single_comparison.assert_not_awaited()
    await historical.aclose()


async def test_unfinished_cohort_replays_with_its_length_coefficients(config):
    field = "group_answer_length_penalty_coeff"
    bodies = [member(index).model_copy(update={field: 0.12}) for index in range(2)]
    server, participant = seeded(config)
    waiter = asyncio.create_task(verify_as(server, SESSIONS[0], bodies[0]))
    try:
        await until(lambda: any(cohort.members for cohort in server._verify_cohorts.values()))
        records = await participant.export(None, checkpoint_id="c")
        assert [record.state for record in records] == [{}, {}]
    finally:
        await server.aclose()
        await asyncio.gather(waiter, return_exceptions=True)

    restored, _ = await restore(config, records)
    try:
        async with asyncio.timeout(2):
            scores = await asyncio.gather(
                *(verify_as(restored, session, body) for session, body in zip(SESSIONS, bodies))
            )
        assert all(score.group_answer_length_penalty_coeff == 0.12 for score in scores)
        conflicting = bodies[1].model_copy(update={field: 0.0})
        with pytest.raises(HTTPException, match="length coefficients") as error:
            await verify_as(restored, SESSIONS[1], conflicting)
        assert error.value.status_code == 409
    finally:
        await restored.aclose()


@pytest.mark.parametrize("recorded_before_checkpoint", [[0], []], ids=["member_1_open", "both_open"])
async def test_a_restored_cohort_survives_another_checkpoint_before_its_members_replay(
    config, recorded_before_checkpoint
):
    """Each member gets back its own outcome, not a sibling's, after two checkpoint-crash-restore cycles."""
    server, participant = seeded(config, judge=AsyncMock(side_effect=member_0_wins))
    outcomes = await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    assert outcomes[0].reward != outcomes[1].reward
    for index in recorded_before_checkpoint:
        participant.ended(SESSIONS[index])
    checkpoint_a = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    restored, restored_participant = await restore(config, checkpoint_a)
    # Checkpoint B lands before the open members replay their verification.
    checkpoint_b = await restored_participant.export(None, checkpoint_id="c")
    assert [record.state for record in checkpoint_b] == [record.state for record in checkpoint_a]
    await restored.aclose()

    again, _ = await restore(config, checkpoint_b)
    open_members = [index for index in range(2) if index not in recorded_before_checkpoint]
    for index in open_members:
        replayed = await asyncio.wait_for(verify_as(again, SESSIONS[index], member(index)), timeout=0.5)
        assert replayed.reward == outcomes[index].reward
    again._run_single_comparison.assert_not_awaited()
    await again.aclose()


async def test_a_member_that_has_not_recorded_its_judge_failure_gets_it_back_after_a_restore(config):
    """A judge failure reaches callers as a masked row they record, so it must survive a crash like a reward."""
    server, participant = seeded(config, judge=AsyncMock(side_effect=JudgeError("judge is down")))
    outcomes = await finish_cohort(server)
    assert all(isinstance(outcome, JudgeError) for outcome in outcomes)
    records = await participant.export(None, checkpoint_id="c")
    assert records[0].state["judge_failure"] == str(outcomes[1])
    await server.aclose()

    restored, _ = await restore(config, records)
    with pytest.raises(JudgeError, match="judge is down"):
        await asyncio.wait_for(verify_as(restored, SESSIONS[1], member(1)), timeout=0.5)
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


async def test_members_masked_alone_get_their_judge_failure_back_after_a_restore(config):
    """A failed comparison masks its two members; a restore keeps them masked, with its cause, and their siblings
    scored."""
    from nemo_gym.core import NgFailureEvent, RequestFailureLog

    config.num_rollouts_per_prompt = 4
    sessions = [f"session-{index}" for index in range(4)]
    event = NgFailureEvent(boundary="model", failure_kind="provider_unavailable", failure_reason="synthetic")

    def judge(*_args, pair_idx, **_kwargs):
        if pair_idx == (0, 1):
            raise JudgeError("judge is down for one pair") from event
        return comparison_result(5.0, 1.0)

    async def observed(target, index):
        with RequestFailureLog.capture() as log:
            try:
                return await verify_as(target, sessions[index], member(index)), log.reply_report(None)
            except JudgeError as error:
                return error, log.reply_report(error)

    server, participant = participant_server(config, judge=AsyncMock(side_effect=judge))
    for index, session_id in enumerate(sessions):
        participant.seeded(session_id, EpisodeId(rollout_id=f"group_g{index}"))
    outcomes, reports = zip(*await asyncio.gather(*(observed(server, index) for index in range(4))))
    assert [isinstance(outcome, JudgeError) for outcome in outcomes] == [True, True, False, False]
    assert all(outcome.genrm_failed_comparison_rate_per_group == approx(1 / 4) for outcome in outcomes[2:])
    # The masked members fail with the judge failure as their cause; their scored siblings only observed it.
    assert [report.failure_id for report in reports] == [event.event_id, event.event_id, None, None]
    assert all(event.event_id in report.events for report in reports)
    participant.ended(sessions[0])
    records = await participant.export(None, checkpoint_id="c")
    states = {record.session_id: record.state for record in records}
    assert states[sessions[1]]["masked_alone"] is True
    assert states[sessions[1]]["judge_failure"] == str(outcomes[1])
    for index in (2, 3):
        assert "masked_alone" not in states[sessions[index]]
        assert states[sessions[index]]["result"]["reward"] == outcomes[index].reward
    await server.aclose()

    restored, _ = await restore(config, records)
    replayed, report = await asyncio.wait_for(observed(restored, 1), timeout=0.5)
    assert isinstance(replayed, JudgeError) and "rollout_index=1 lost a comparison" in str(replayed)
    assert report.model_dump(mode="json") == reports[1].model_dump(mode="json")
    for index in (2, 3):
        replayed = await asyncio.wait_for(verify_as(restored, sessions[index], member(index)), timeout=0.5)
        assert replayed.reward == outcomes[index].reward
    # A changed answer: the restored member masked alone gets its judge failure back, and a scored member refuses it.
    with pytest.raises(JudgeError, match="rollout_index=1 lost a comparison"):
        await verify_as(restored, sessions[1], member(1, answer="a regenerated answer"))
    with pytest.raises(HTTPException) as refused:
        await verify_as(restored, sessions[2], member(2, answer="a regenerated answer"))
    assert refused.value.status_code == 409
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


@pytest.mark.parametrize("judge_fails", [False, True], ids=["reward", "judge_failure"])
async def test_outcomes_are_held_while_a_checkpoint_is_open(config, judge_fails):
    """An outcome published after this server exported would let one member record it while its siblings could not."""
    judge = AsyncMock(side_effect=JudgeError("judge is down")) if judge_fails else None
    server, participant = seeded(config, judge=judge)
    counts = count_wait_open(participant)
    await participant.close_admission(CHECKPOINT)
    members = [asyncio.create_task(verify_as(server, SESSIONS[index], member(index))) for index in range(2)]
    await until(lambda: counts["entered"] == 1)

    # The judge ran, but no member has its outcome, and the export holds none.
    assert not any(task.done() for task in members)
    assert [record.state for record in await participant.export(None, checkpoint_id="c")] == [{}, {}]

    await participant.open_admission()
    outcomes = await asyncio.wait_for(asyncio.gather(*members, return_exceptions=True), timeout=0.5)
    if judge_fails:
        assert all(isinstance(outcome, JudgeError) for outcome in outcomes)
    else:
        assert all(outcome.reward == 3.0 for outcome in outcomes)
    await server.aclose()


async def test_a_session_whose_cohort_has_no_outcome_yet_exports_nothing(config):
    server, participant = seeded(config)
    waiting = asyncio.create_task(verify_as(server, SESSIONS[0], member(0)))
    await until(lambda: server._session_members)

    assert [record.state for record in await participant.export(None, checkpoint_id="c")] == [{}, {}]
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    await server.aclose()


@pytest.mark.parametrize("how", ["failed_restore", "left_out_of_commit"])
async def test_a_restored_cohort_nothing_continues_from_is_dropped(config, how):
    """The rollout starts over from its input under the same group attempt; a leftover cohort would refuse it."""
    server, participant = seeded(config)
    await finish_cohort(server)
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    restored, restored_participant = await restore(config, records)
    replacement = next_attempt(EPISODES[1])
    if how == "failed_restore":
        await restored_participant.mark_retired([replacement])
        await restored_participant.retire(replacement)
    else:
        await restored_participant.delete_restored(replacement)
    assert restored._verify_cohorts == {}
    assert restored._terminal_cohorts == {} and restored._idle_groups == {}
    assert restored._latest_group_attempts == {}
    assert restored._session_members == {}

    # Both members regenerate and re-form the group, as they would on a process with no restored cohort.
    rewards = await asyncio.wait_for(
        asyncio.gather(
            *(verify_as(restored, f"fresh-{index}", member(index, answer=f"new-{index}")) for index in range(2))
        ),
        timeout=0.5,
    )
    assert all(reward.reward == 3.0 for reward in rewards)
    await restored.aclose()


async def test_a_restored_cohort_pruned_before_its_retire_lets_the_group_re_form(config):
    """A failed restore marks its sessions retired before it frees them. A prune in between drops the restored
    cohort first; it must take the restored watermark too, or the restarted rollouts are refused."""
    config = config.model_copy(update={"max_terminal_cohorts": 1, "cohort_result_ttl_s": None})
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    restored, restored_participant = await restore(config, records)
    replacements = [next_attempt(episode) for episode in EPISODES]
    await restored_participant.mark_retired(replacements)
    # A failed group without an ID adds a second result; the attempt-record order stays within the limit.
    restored.config.cohort_collection_timeout_s = 0.01
    with pytest.raises(genrm.HTTPException, match="did not collect"):
        await verify_as(restored, "legacy", member(0, group=None))
    restored._prune_terminal_cohorts()
    # The prune reached the restored cohort before its retire did.
    assert "group_id::group::group_attempt::0" not in restored._verify_cohorts
    for replacement in replacements:
        await restored_participant.retire(replacement)
    assert restored._latest_group_attempts == {} and restored._idle_groups == {}

    restored.config.cohort_collection_timeout_s = 1.0
    rewards = await asyncio.wait_for(
        asyncio.gather(
            *(verify_as(restored, f"fresh-{index}", member(index, answer=f"new-{index}")) for index in range(2))
        ),
        timeout=0.5,
    )
    assert all(reward.reward == 3.0 for reward in rewards)
    await restored.aclose()


async def test_a_restored_attempt_record_evicted_before_its_cohort_takes_its_restore_mark(config, monkeypatch):
    """Attempt records and results have separate retention orders, so a restored group's record can go first."""
    config = config.model_copy(
        update={"max_terminal_cohorts": 1, "cohort_result_ttl_s": 10.0, "cohort_collection_timeout_s": 0.01}
    )
    server, participant = seeded(config)
    await finish_cohort(server)
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    now = [100.0]
    monkeypatch.setattr(genrm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    restored, restored_participant = await restore(config, records)
    assert restored._restored_watermarks == {"group"}
    # A failed cohort without a group ID adds a second result but no attempt record.
    now[0] = 101.0
    with pytest.raises(genrm.HTTPException, match="did not collect"):
        await verify_as(restored, "no-group", member(0, group=None))
    now[0] = 102.0
    # Over the result limit: the restored result is kept for its open session and its retention restarts.
    restored._prune_terminal_cohorts()
    restored_participant.ended(SESSIONS[1])
    now[0] = 111.0
    restored._prune_terminal_cohorts()
    assert "group" not in restored._latest_group_attempts
    assert "group_id::group::group_attempt::0" in restored._verify_cohorts
    assert_cohort_indices_match(restored)
    now[0] = 113.0
    restored._prune_terminal_cohorts()
    assert restored._verify_cohorts == {} and restored._restored_watermarks == set()
    await restored.aclose()


async def test_replayed_restored_group_refuses_finished_attempt_after_result_expiry(config, monkeypatch):
    """A replay consumes the restore mark, so expiring its result keeps the refreshed attempt record."""
    config = config.model_copy(update={"cohort_result_ttl_s": 10.0, "cohort_collection_timeout_s": 0.01})
    server, participant = seeded(config)
    await finish_cohort(server)
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    now = [100.0]
    monkeypatch.setattr(genrm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    restored, restored_participant = await restore(config, records)
    try:
        now[0] = 105.0
        replay = await verify_as(restored, SESSIONS[1], member(1))
        assert replay.reward == 3.0
        restored_participant.ended(SESSIONS[1])
        # The result expires while the attempt record refreshed by the replay is still retained.
        now[0] = 111.0
        restored._prune_terminal_cohorts()
        assert restored._verify_cohorts == {}

        with pytest.raises(genrm.HTTPException) as refused:
            await verify_as(restored, "stray", member(0))
        assert refused.value.status_code == 409 and "already finished" in refused.value.detail
        assert restored._verify_cohorts == {}
        restored._run_single_comparison.assert_not_awaited()
    finally:
        await restored.aclose()


async def finished_states(config, attempt: int) -> dict:
    """Export a finished group attempt whose members verified in separate sessions."""
    server, participant = participant_server(config)
    sessions = [f"attempt-{attempt}-{index}" for index in range(2)]
    for index, session_id in enumerate(sessions):
        participant.seeded(session_id, EpisodeId(rollout_id=f"{session_id}_g{index}"))
    await asyncio.gather(
        *(verify_as(server, session_id, member(i, attempt=attempt)) for i, session_id in enumerate(sessions))
    )
    states = await server.export_session_states(sessions, checkpoint_id="c")
    await server.aclose()
    return states


async def test_retiring_a_restored_attempt_lets_it_re_form_while_an_older_attempt_is_still_restored(config):
    """A result whose attempt record was evicted stays replayable, so a checkpoint can hold two attempts of a group.
    Retiring the newer one must drop the record that names it, or its restarted rollouts are refused."""
    restored, _ = participant_server(config)
    await restored.restore_session_states(await finished_states(config, 0) | await finished_states(config, 1))
    for index in range(2):
        await restored.retire_session_state(f"attempt-1-{index}")
    assert restored._latest_group_attempts == {} and restored._restored_watermarks == set()
    assert_cohort_indices_match(restored)
    rewards = await asyncio.wait_for(
        asyncio.gather(
            *(
                verify_as(restored, f"fresh-{index}", member(index, attempt=1, answer=f"new-{index}"))
                for index in range(2)
            )
        ),
        timeout=0.5,
    )
    assert all(reward.reward == 3.0 for reward in rewards)
    await restored.aclose()


@pytest.mark.parametrize("restore_order", [(0, 1), (1, 0)])
async def test_retiring_an_older_restored_attempt_keeps_the_newer_attempts_record(config, restore_order):
    """Retiring an older attempt must keep the newer record, so an old rollout is immediately refused."""
    restored, _ = participant_server(config)
    states = {}
    for attempt in restore_order:
        states.update(await finished_states(config, attempt))
    await restored.restore_session_states(states)
    for index in range(2):
        await restored.retire_session_state(f"attempt-0-{index}")
    assert restored._latest_group_attempts["group"].latest_attempt == 1
    assert restored._restored_watermarks == {"group"}
    assert_cohort_indices_match(restored)
    with pytest.raises(genrm.HTTPException) as refused:
        await asyncio.wait_for(verify_as(restored, "restart", member(0, attempt=0, answer="new")), timeout=0.5)
    assert refused.value.status_code == 409 and "superseded" in refused.value.detail
    replay = await asyncio.wait_for(verify_as(restored, "attempt-1-0", member(0, attempt=1)), timeout=0.5)
    assert replay.reward == states["attempt-1-0"]["result"]["reward"]
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


async def test_a_restored_cohort_stays_once_a_member_has_replayed(config):
    sessions = ["s0", "s1", "s2"]
    config3 = config.model_copy(update={"num_rollouts_per_prompt": 3})
    server, participant = participant_server(config3, judge=AsyncMock(return_value=comparison_result()))
    episodes = [EpisodeId(rollout_id=f"group_g{index}") for index in range(3)]
    for session_id, episode_id in zip(sessions, episodes):
        participant.seeded(session_id, episode_id)
    await asyncio.gather(*(verify_as(server, sessions[index], member(index)) for index in range(3)))
    participant.ended("s0")
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    restored, restored_participant = await restore(config3, records)
    # Member 1 replays and continues; member 2's restored session is then left out of a commit.
    await verify_as(restored, "s1", member(1))
    await restored_participant.delete_restored(next_attempt(episodes[2]))
    [cohort] = restored._verify_cohorts.values()
    assert set(cohort.members) == {1}

    # Retiring the member that replayed keeps it: it continued from the cohort.
    await restored_participant.mark_retired([next_attempt(episodes[1])])
    await restored_participant.retire(next_attempt(episodes[1]))
    assert list(restored._verify_cohorts.values()) == [cohort]
    assert set(cohort.members) == {1}
    await restored.aclose()


async def test_a_restore_that_names_a_cohort_inconsistently_installs_nothing(config):
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()
    records[1] = records[1].model_copy(update={"state": {**records[1].state, "group_attempt": 1}})

    restored, restored_participant = participant_server(config)
    with pytest.raises(ValueError, match="inconsistently"):
        await restored_participant.install(records, [record.episode_id for record in records])
    assert restored._verify_cohorts == {}
    assert restored._latest_group_attempts == {}
    assert restored._session_members == {}
    await restored.aclose()


async def test_a_restore_whose_sessions_disagree_on_a_member_installs_nothing(config):
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()
    # A second session claims member 1 with another response.
    impostor = records[1].model_copy(
        update={"session_id": "impostor", "state": {**records[1].state, "response_digest": "0" * 64}}
    )

    restored, restored_participant = participant_server(config)
    with pytest.raises(ValueError, match="disagree"):
        await restored_participant.install([*records, impostor], [record.episode_id for record in records])
    assert restored._verify_cohorts == {}
    assert restored._session_members == {}
    await restored.aclose()


async def test_a_restore_refuses_digests_saved_under_another_scheme(config):
    """A digest from another serialization would refuse every exact replay; refuse the saved state instead."""
    server, participant = seeded(config)
    await finish_cohort(server)
    records = await participant.export(None, checkpoint_id="c")
    assert records[0].state["response_digest_scheme"] == genrm.RESPONSE_DIGEST_SCHEME
    await server.aclose()
    records[0] = records[0].model_copy(update={"state": {**records[0].state, "response_digest_scheme": "sha1-repr"}})

    restored, restored_participant = participant_server(config)
    with pytest.raises(ValueError, match="response_digest_scheme"):
        await restored_participant.install(records, [record.episode_id for record in records])
    assert restored._verify_cohorts == {}
    await restored.aclose()


@pytest.mark.parametrize("checkpoints", [1, 2])
async def test_a_member_saved_under_the_previous_digest_scheme_is_compared_under_it(config, checkpoints):
    """A checkpoint written before the current digest still restores. The member keeps its saved scheme through later
    checkpoints, so its exact replay gets the saved reward and a changed answer is still refused."""
    answers = [member(index, answer=f"réponse-{index}") for index in range(2)]
    server, participant = seeded(config, judge=AsyncMock(side_effect=member_0_wins))
    outcomes = await asyncio.gather(*(verify_as(server, SESSIONS[index], answers[index]) for index in range(2)))
    participant.ended(SESSIONS[0])
    [record] = await participant.export(None, checkpoint_id="c1")
    await server.aclose()
    # Serialized as main did before the scheme names existed, independently of the server's own helper.
    saved_bytes = json.dumps(
        answers[1].response.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    previous_digest = hashlib.sha256(saved_bytes.encode("utf-8")).hexdigest()
    # Non-ASCII text serializes differently under the two schemes, so a comparison under the wrong one refuses.
    assert previous_digest != record.state["response_digest"]
    previous_state = {
        **record.state,
        "response_digest": previous_digest,
        "response_digest_scheme": genrm.PREVIOUS_RESPONSE_DIGEST_SCHEME,
    }
    records = [record.model_copy(update={"state": previous_state})]
    for checkpoint_index in range(1, checkpoints):
        restored, restored_participant = await restore(config, records)
        # Another checkpoint lands before the member replays.
        records = await restored_participant.export(None, checkpoint_id=f"c{checkpoint_index + 1}")
        assert [saved.state for saved in records] == [previous_state]
        await restored.aclose()

    restored, restored_participant = await restore(config, records)
    with pytest.raises(genrm.HTTPException) as error:
        await verify_as(restored, SESSIONS[1], member(1, answer="a different answer"))
    assert error.value.status_code == 409
    replayed = await asyncio.wait_for(verify_as(restored, SESSIONS[1], answers[1]), timeout=0.5)
    assert replayed.reward == outcomes[1].reward
    # The replayed member still exports its saved scheme until its caller closes the session.
    assert [saved.state for saved in await restored_participant.export(None, checkpoint_id=f"c{checkpoints + 1}")] == [
        previous_state
    ]
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


async def test_a_restored_cohort_refuses_an_older_attempt_of_its_group(config):
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index, attempt=1)) for index in range(2)))
    participant.ended(SESSIONS[0])
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()

    restored, _ = await restore(config, records)
    with pytest.raises(genrm.HTTPException, match="superseded"):
        await verify_as(restored, "other", member(0, attempt=0))
    await restored.aclose()


async def test_member_records_end_with_their_sessions_and_the_server(config):
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    assert set(server._session_members) == set(SESSIONS)

    await participant.mark_retired([EPISODES[0]])
    await participant.retire(EPISODES[0])
    assert set(server._session_members) == {SESSIONS[1]}

    await server.aclose()
    assert server._session_members == {}


async def test_a_cohort_without_a_group_id_records_no_members(config):
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index, group=None)) for index in range(2)))
    assert server._session_members == {}
    await server.aclose()


async def test_member_records_end_with_their_pruned_cohort(config):
    config = config.model_copy(update={"cohort_result_ttl_s": 0.01})
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    assert set(server._session_members) == set(SESSIONS)
    # Both members recorded their outcomes and closed their sessions, so nothing needs the cohort any more.
    for session_id in SESSIONS:
        participant.ended(session_id)

    # The next cohort's verification prunes the expired one, and its member records go with it.
    await asyncio.sleep(0.02)
    pending = asyncio.create_task(verify_as(server, "later", member(0, group="later")))
    await until(lambda: "later" in server._session_members)
    assert set(server._session_members) == {"later"}
    pending.cancel()
    await asyncio.gather(pending, return_exceptions=True)
    await server.aclose()


async def test_member_records_end_with_their_cohort_evicted_by_count(config):
    config = config.model_copy(update={"max_terminal_cohorts": 1})
    server, participant = participant_server(config)
    for group in ("a", "b"):
        sessions = [f"{group}{index}" for index in range(2)]
        for index, session_id in enumerate(sessions):
            participant.seeded(session_id, EpisodeId(rollout_id=f"{group}_g{index}"))
        await asyncio.gather(*(verify_as(server, sessions[index], member(index, group=group)) for index in range(2)))
        # Both members recorded their outcomes and closed their sessions, so nothing needs the cohort any more.
        for session_id in sessions:
            participant.ended(session_id)

    server._prune_terminal_cohorts()
    assert [cohort.group_id for cohort in server._verify_cohorts.values()] == ["b"]
    assert set(server._session_members) == {"b0", "b1"}
    await server.aclose()


async def test_a_superseded_cohort_takes_its_member_records_with_it(config):
    """A newer attempt replaces the whole group, so the older attempt's outcome is neither exported nor replayed."""
    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[index], member(index)) for index in range(2)))
    replacement = asyncio.create_task(verify_as(server, "replacement", member(0, attempt=1, answer="new-0")))
    await until(lambda: "replacement" in server._session_members)

    assert set(server._session_members) == {"replacement"}
    assert [record.state for record in await participant.export(None, checkpoint_id="c")] == [{}, {}]
    replacement.cancel()
    await asyncio.gather(replacement, return_exceptions=True)
    await server.aclose()


@pytest.mark.parametrize("judge_fails", [False, True], ids=["reward", "judge_failure"])
@pytest.mark.parametrize("pruned_by", ["count", "age"])
async def test_pruning_keeps_an_outcome_an_open_session_still_needs(config, pruned_by, judge_fails):
    """A member that has not recorded its outcome replays after a restore; an evicted cohort would leave it waiting
    for a sibling that already finished, until the collection timeout."""
    limit = {"max_terminal_cohorts": 1} if pruned_by == "count" else {"cohort_result_ttl_s": 0.01}
    config = config.model_copy(update=limit)
    judge = AsyncMock(side_effect=JudgeError("judge is down") if judge_fails else member_0_wins)
    groups = ["a", "b"]
    server, participant = participant_server(config, judge=judge)
    for group in groups:
        for index in range(2):
            participant.seeded(f"{group}{index}", EpisodeId(rollout_id=f"{group}_g{index}"))
    outcomes = {}
    for group in groups:
        results = await asyncio.gather(
            *(verify_as(server, f"{group}{index}", member(index, group=group)) for index in range(2)),
            return_exceptions=True,
        )
        outcomes[group] = results[1]
        # Member 0 recorded its outcome; member 1 has not.
        participant.ended(f"{group}0")
        if pruned_by == "age":
            await asyncio.sleep(0.02)
    records = await participant.export(None, checkpoint_id="c")
    assert sorted(record.session_id for record in records) == ["a1", "b1"]
    assert all(record.state for record in records)
    await server.aclose()

    restored, restored_participant = await restore(config, records)
    if pruned_by == "age":
        await asyncio.sleep(0.02)
    for group in groups:
        # Each replay prunes first; the other group's cohort, and its own, are past the limit.
        replay = asyncio.wait_for(verify_as(restored, f"{group}1", member(1, group=group)), timeout=0.5)
        if judge_fails:
            with pytest.raises(JudgeError, match="judge is down"):
                await replay
        else:
            assert (await replay).reward == outcomes[group].reward
    restored._run_single_comparison.assert_not_awaited()
    # A kept cohort keeps its group's attempt watermark, so the group still refuses older attempts.
    restored._prune_terminal_cohorts()
    assert set(restored._latest_group_attempts) == set(groups)

    # Once the members close their sessions, the cohorts are ordinary tombstones again.
    for group in groups:
        restored_participant.ended(f"{group}1")
    if pruned_by == "age":
        await asyncio.sleep(0.02)
    restored._prune_terminal_cohorts()
    assert len(restored._verify_cohorts) == (1 if pruned_by == "count" else 0)
    # Restored groups joined the attempt-record order too, so their watermarks are evicted the same way.
    assert len(restored._latest_group_attempts) == (1 if pruned_by == "count" else 0)
    await restored.aclose()


@pytest.mark.parametrize("pruned_at", [111.0, 106.0], ids=["expired", "over_count"])
async def test_an_outcome_kept_for_an_open_session_does_not_evict_another_groups_result(
    config, monkeypatch, pruned_at
):
    """A kept record must not use the allowance for other finished groups: an exact retry of a group evicted in its
    place would start a new cohort and wait for members that already finished, until the collection timeout."""
    now = [100.0]
    monkeypatch.setattr(genrm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    config = config.model_copy(update={"max_terminal_cohorts": 1, "cohort_result_ttl_s": 10.0})
    server, participant = participant_server(config, judge=AsyncMock(side_effect=member_0_wins))
    for group in ("a", "b"):
        for index in range(2):
            participant.seeded(f"{group}{index}", EpisodeId(rollout_id=f"{group}_g{index}"))
    await asyncio.gather(*(verify_as(server, f"a{index}", member(index, group="a")) for index in range(2)))
    # a1 has not recorded its outcome, so group a is kept for it.
    participant.ended("a0")
    now[0] = 105.0
    outcomes = await asyncio.gather(*(verify_as(server, f"b{index}", member(index, group="b")) for index in range(2)))
    for index in range(2):
        participant.ended(f"b{index}")
    judged = server._run_single_comparison.await_count

    # Group a is past its retention time or over the count limit; group b is within both.
    now[0] = pruned_at
    server._prune_terminal_cohorts()
    assert {cohort.group_id for cohort in server._verify_cohorts.values()} == {"a", "b"}
    assert set(server._latest_group_attempts) == {"a", "b"}
    retry = await asyncio.wait_for(verify_as(server, "b0", member(0, group="b")), timeout=0.5)
    assert retry.reward == outcomes[0].reward
    assert server._run_single_comparison.await_count == judged

    # Once a1 closes its session, group a counts toward the limit again.
    participant.ended("a1")
    server._prune_terminal_cohorts()
    assert not server._kept_cohorts and not server._kept_groups
    assert len(server._verify_cohorts) == len(server._latest_group_attempts) == 1
    await server.aclose()


async def kept_groups(config, monkeypatch, groups: list[str]):
    """Finish each group with member 1's session still open, then prune so each group's records are kept for it."""
    now = [100.0]
    monkeypatch.setattr(genrm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    config = config.model_copy(update={"max_terminal_cohorts": 1, "cohort_result_ttl_s": 10.0})
    server, participant = participant_server(config, judge=AsyncMock(side_effect=member_0_wins))
    for group in groups:
        for index in range(2):
            participant.seeded(f"{group}{index}", EpisodeId(rollout_id=f"{group}_g{index}"))
        await asyncio.gather(*(verify_as(server, f"{group}{index}", member(index, group=group)) for index in range(2)))
        participant.ended(f"{group}0")
    now[0] = 111.0
    server._prune_terminal_cohorts()
    assert set(server._kept_cohorts) == {server._group_cohort_key(group, 0) for group in groups}
    assert set(server._kept_groups) == set(groups)
    return server, participant, now


@pytest.mark.parametrize("released_by", ["new_attempt", "close"])
async def test_kept_records_end_with_their_group(config, monkeypatch, released_by):
    """A newer attempt drops the kept result and starts its group again, and a close drops everything. A kept entry
    left behind would make the next prune look up a record that no longer exists."""
    server, participant, _ = await kept_groups(config, monkeypatch, ["a"])
    if released_by == "close":
        await server.aclose()
    else:
        participant.seeded("a-retry", EpisodeId(rollout_id="a_g0"))
        pending = asyncio.create_task(verify_as(server, "a-retry", member(0, group="a", attempt=1)))
        await asyncio.sleep(0)
        server._prune_terminal_cohorts()
        assert_cohort_indices_match(server)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await server.aclose()
    assert not server._kept_cohorts and not server._kept_groups


async def test_kept_records_behind_the_first_are_evicted_once_their_sessions_close(config, monkeypatch):
    """Each prune checks again only the first kept record of each order; later ones are evicted as candidates."""
    server, participant, now = await kept_groups(config, monkeypatch, ["a", "b"])
    for group in ("a", "b"):
        participant.ended(f"{group}1")
    now[0] = 200.0
    for _ in range(2):
        server._prune_terminal_cohorts()
        assert_cohort_indices_match(server)
    assert server._verify_cohorts == {} and server._latest_group_attempts == {}
    await server.aclose()


@pytest.mark.parametrize("judge_fails", [False, True], ids=["reward", "judge_failure"])
async def test_an_outcome_stays_held_when_a_checkpoint_closes_admission_again_before_publication(config, judge_fails):
    """Admission can reopen and close again while the outcome waits for the cohort lock; the check under it holds."""
    judge = AsyncMock(side_effect=JudgeError("judge is down")) if judge_fails else None
    server, participant = seeded(config, judge=judge)
    counts = count_wait_open(participant)
    await participant.close_admission(CHECKPOINT)
    members = [asyncio.create_task(verify_as(server, SESSIONS[index], member(index))) for index in range(2)]
    await until(lambda: counts["entered"] == 1)
    [cohort] = server._verify_cohorts.values()

    async with cohort.lock:
        await participant.open_admission()
        # The held outcome wakes and waits for the lock; a new checkpoint closes admission meanwhile.
        for _ in range(5):
            await asyncio.sleep(0)
        await participant.close_admission(CHECKPOINT)
    await until(lambda: counts["entered"] == 2)
    assert not any(task.done() for task in members)

    await participant.open_admission()
    outcomes = await asyncio.wait_for(asyncio.gather(*members, return_exceptions=True), timeout=0.5)
    assert all(isinstance(outcome, JudgeError) for outcome in outcomes) == judge_fails
    await server.aclose()


AUTH = {"authorization": "Bearer t"}


def http_server(config, *, judge_fails: bool):
    """A server behind its real app, with checkpointing on, so requests pass the checkpoint middleware."""
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = DictConfig({"checkpoint": {"enabled": True, "control_auth_token": "t"}})
    server = genrm.GenRMCompareResourcesServer(config=config, server_client=server_client)
    if judge_fails:
        server._run_single_comparison = AsyncMock(side_effect=JudgeError("judge is down"))
    else:
        server._run_single_comparison = AsyncMock(side_effect=member_0_wins)
    return server, httpx.ASGITransport(app=server.setup_webserver())


def control(checkpoint_id: str, **extra) -> dict:
    return {"checkpoint_id": checkpoint_id, "deadline_ts": time.time() + 10, **extra}


def body_json(index: int) -> dict:
    return member(index).model_dump(mode="json", by_alias=True)


def outcome(response: httpx.Response) -> object:
    assert response.status_code == 200, response.text
    row = response.json()
    return ("masked", row["failure_kind"]) if row.get("mask_sample") else row["reward"]


async def commit(client: httpx.AsyncClient, checkpoint_id: str) -> str:
    directory = tempfile.mkdtemp()
    for route, body in (
        ("prepare", control(checkpoint_id)),
        ("commit", control(checkpoint_id, checkpoint_dir=directory)),
    ):
        (await client.post(f"/ng-control/v1/checkpoint/{route}", json=body, headers=AUTH)).raise_for_status()
    return directory


async def restore_and_resume(client: httpx.AsyncClient, directory: str, scope: list[dict]) -> None:
    restored = await client.post(
        "/ng-control/v1/checkpoint/restore",
        json=control("restore", checkpoint_dir=directory, episode_ids=scope),
        headers=AUTH,
    )
    restored.raise_for_status()
    (await client.post("/ng-control/v1/checkpoint/resume", json=control("restore"), headers=AUTH)).raise_for_status()


@pytest.mark.parametrize("checkpoints", [1, 2])
@pytest.mark.parametrize("judge_fails", [False, True], ids=["reward", "judge_failure"])
async def test_a_replay_through_the_checkpoint_control_plane_gets_the_recorded_outcome(
    config, judge_fails, checkpoints
):
    """Member 0 recorded its outcome; member 1, whose caller closes its session later, replays after the crash."""
    server, transport = http_server(config, judge_fails=judge_fails)
    clients = [httpx.AsyncClient(transport=transport, base_url="http://genrm") for _ in range(3)]
    async with clients[0], clients[1], clients[2]:
        for index in range(2):
            seed = await clients[index].post(
                f"/ng-rollout/g{index}/seed_session", json={"responses_create_params": {"input": "hi"}}
            )
            seed.raise_for_status()
        replies = await asyncio.gather(
            clients[0].post("/ng-rollout/g0/verify", json=body_json(0)),
            clients[1].post(
                "/ng-rollout/g1/verify", json=body_json(1), headers={CHECKPOINT_CLOSE_FOLLOWS_HEADER: "1"}
            ),
        )
        recorded = outcome(replies[1])
        assert recorded != outcome(replies[0]) or judge_fails
        directory = await commit(clients[2], "save-a")
        cookies = dict(clients[1].cookies)
    await server.aclose()

    attempt = 0
    for _ in range(checkpoints):
        server, transport = http_server(config, judge_fails=judge_fails)
        control_client = httpx.AsyncClient(transport=transport, base_url="http://genrm")
        async with control_client:
            await restore_and_resume(control_client, directory, [{"rollout_id": "g1", "attempt": attempt}])
            attempt += 1
            if attempt < checkpoints:
                # Another checkpoint and crash before member 1 replays.
                directory = await commit(control_client, f"save-{attempt}")
                await server.aclose()

    replay = httpx.AsyncClient(transport=transport, base_url="http://genrm", cookies=cookies)
    async with replay:
        # Without the saved outcome, this would wait for member 0 until the collection timeout.
        response = await asyncio.wait_for(
            replay.post(f"/ng-rollout/g1-a{attempt}/verify", json=body_json(1)), timeout=0.5
        )
    assert outcome(response) == recorded
    server._run_single_comparison.assert_not_awaited()
    await server.aclose()


@pytest.mark.parametrize("owner", ["task", "server"])
async def test_owner_cancellation_preserves_already_observed_cohort_events(config, owner):
    from nemo_gym.core import NgFailureEvent, RequestFailureLog, observe_failure

    entered = asyncio.Event()
    events = []

    async def judging(*args, **kwargs):
        event = NgFailureEvent(
            boundary="model",
            failure_kind="provider_unavailable",
            failure_reason="synthetic recovered judge event",
            operation="model_request",
        )
        events.append(event.event_id)
        observe_failure(event)
        entered.set()
        await asyncio.Event().wait()

    server, _ = seeded(config, judge=AsyncMock(side_effect=judging))

    async def observed(index):
        with RequestFailureLog.capture() as log:
            try:
                value = await verify_as(server, SESSIONS[index], member(index))
                return value, log.reply_report(None)
            except Exception as error:
                return error, log.reply_report(error)

    tasks = [asyncio.create_task(observed(i)) for i in range(2)]
    await entered.wait()
    cohort = next(iter(server._verify_cohorts.values()))
    if owner == "task":
        cohort.evaluation_task.cancel()
    else:
        await server.aclose()
    results = await asyncio.wait_for(asyncio.gather(*tasks), 1)
    assert events
    assert all(isinstance(value, Exception) for value, _ in results)
    for _, report in results:
        assert set(events) <= set(report.events)
        assert report.failure_id is None  # Cancellation does not turn an earlier recovered failure into its cause.
    await server.aclose()


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("digest_scheme", [genrm.RESPONSE_DIGEST_SCHEME, genrm.PREVIOUS_RESPONSE_DIGEST_SCHEME])
async def test_finished_cohort_checkpoint_preserves_exact_report_without_rejudging(config, fails, digest_scheme):
    from nemo_gym.core import NgFailureEvent, RequestFailureLog, observe_failure

    events = []
    answers = [member(index, answer=f"réponse-{index}") for index in range(2)]

    async def judging(*args, **kwargs):
        event = NgFailureEvent(
            boundary="model",
            failure_kind="provider_unavailable",
            failure_reason="synthetic judge event",
            operation="model_request",
        )
        events.append(event.event_id)
        observe_failure(event)
        if fails:
            raise JudgeError("judge is down") from event
        return comparison_result()

    server, participant = seeded(config, judge=AsyncMock(side_effect=judging))

    async def observed(target, index):
        with RequestFailureLog.capture() as log:
            try:
                value = await verify_as(target, SESSIONS[index], answers[index])
                return value, log.reply_report(None)
            except JudgeError as error:
                return error, log.reply_report(error)

    results = await asyncio.gather(*(observed(server, i) for i in range(2)))
    for _, report in results:
        assert set(events) <= set(report.events)
        assert (report.failure_id in events) if fails else report.failure_id is None
    participant.ended(SESSIONS[0])
    records = await participant.export(None, checkpoint_id="c")
    saved = records[0].state["failure_report"]
    assert set(events) <= set(saved["events"])
    await server.aclose()
    if digest_scheme == genrm.PREVIOUS_RESPONSE_DIGEST_SCHEME:
        # Independently reproduce the earlier serialization, retaining its observed failure report.
        saved_bytes = json.dumps(
            answers[1].response.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        previous_digest = hashlib.sha256(saved_bytes.encode("utf-8")).hexdigest()
        assert previous_digest != records[0].state["response_digest"]
        records[0].state.update(response_digest=previous_digest, response_digest_scheme=digest_scheme)
    restored, restored_participant = await restore(config, records)
    # A checkpoint before replay must retain both the saved digest scheme and the complete report.
    assert [record.state for record in await restored_participant.export(None, checkpoint_id="c")] == [
        record.state for record in records
    ]
    replay, report = await observed(restored, 1)
    assert report.model_dump(mode="json") == results[1][1].model_dump(mode="json")
    if fails:
        assert isinstance(replay, JudgeError)
    else:
        assert replay.reward == results[1][0].reward
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


async def test_old_checkpoint_has_explicitly_missing_observation_coverage(config):
    from nemo_gym.core import RequestFailureLog

    server, participant = seeded(config)
    await finish_cohort(server)
    records = await participant.export(None, checkpoint_id="c")
    records[0].state.pop("failure_report")
    await server.aclose()
    restored, _ = await restore(config, records)
    with RequestFailureLog.capture() as log:
        replayed = await verify_as(restored, SESSIONS[1], member(1))
        assert replayed.reward == 3
        assert log.reply_report(None).omitted is True
    restored._run_single_comparison.assert_not_awaited()
    await restored.aclose()


async def test_restore_rejects_inconsistent_reports_before_installing_any_member(config):
    from nemo_gym.core import NgFailureEvent, failure_report_for

    server, participant = seeded(config)
    await asyncio.gather(*(verify_as(server, SESSIONS[i], member(i)) for i in range(2)))
    records = await participant.export(None, checkpoint_id="c")
    await server.aclose()
    event = NgFailureEvent(boundary="model", failure_kind="provider_unavailable", failure_reason="synthetic")
    report = failure_report_for(event).model_copy(update={"failure_id": None}).model_dump(mode="json")
    records[0].state["failure_report"] = report
    restored, _ = participant_server(config)
    with pytest.raises(ValueError, match="different failure report"):
        await restored.restore_session_states({record.session_id: record.state for record in records})
    assert restored._verify_cohorts == {} and restored._session_members == {}
    await restored.aclose()


async def test_completed_checkpoint_cannot_select_a_failure(config):
    from nemo_gym.core import NgFailureEvent, failure_report_for

    server, participant = seeded(config)
    await finish_cohort(server)
    record = (await participant.export(None, checkpoint_id="c"))[0]
    await server.aclose()
    event = NgFailureEvent(boundary="model", failure_kind="provider_unavailable", failure_reason="synthetic")
    record.state["failure_report"] = failure_report_for(event).model_dump(mode="json")
    restored, _ = participant_server(config)
    with pytest.raises(ValueError, match="completed GenRM member cannot select"):
        await restored.restore_session_states({record.session_id: record.state})
    assert restored._verify_cohorts == {}
    await restored.aclose()
