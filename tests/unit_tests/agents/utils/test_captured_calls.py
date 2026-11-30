# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from nemo_gym.agents.utils.captured_calls import CapturedModelCalls
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.models.token_capture.lineage import FileLineageStore
from nemo_gym.trajectory.trajectory_record import ModelCallRef, TrajectoryRecord, TrajectoryTurn
from tests.unit_tests.agents.utils.test_terminal_response import POLICY, client, commit


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
async def test_native_item_and_tool_ids_survive_commit_and_reopened_manifest(tmp_path, monkeypatch, mode):
    payload = await commit(
        FileLineageStore(tmp_path),
        mode=mode,
        kind="output",
        output_items=[
            {"type": "reasoning", "id": "reason-id", "summary": [{"type": "summary_text", "text": "reason"}]},
            {"type": "function_call", "id": "item-id", "call_id": "tool-id", "name": "check", "arguments": "{}"},
        ],
    )
    reopened = await FileLineageStore(tmp_path).manifest("rollout-1")
    assert reopened == payload
    captured = await CapturedModelCalls.read(
        server_client=client(payload, monkeypatch),
        capture_key="rollout-1",
        model_ref=POLICY,
    )
    refs = [
        captured.resolve(model_ref=POLICY, identity=identity, kind=kind, request_session_id="root")
        for kind, identity in [("item", "reason-id"), ("item", "item-id"), ("tool", "tool-id")]
    ]
    assert all(ref == refs[0] for ref in refs)
    assert refs[0].response_id == "served-root"
    assert refs[0].model_call_id == "c1"
    assert captured.resolve(model_ref=POLICY, identity="tool-id", kind="tool", request_session_id="child") is None
    assert (
        captured.resolve(
            model_ref=ModelServerRef(type="responses_api_models", name="other"), identity="tool-id", kind="tool"
        )
        is None
    )


@pytest.mark.parametrize(
    "damage",
    [None, "unknown", "conflict", "duplicate_turn", "duplicate_call", "model", "owner", "attempt"],
)
async def test_qualification_keeps_exact_refs_and_exposes_ambiguity(tmp_path, monkeypatch, damage):
    payload = await commit(FileLineageStore(tmp_path), mode="fingerprint", kind="assistant")
    before = deepcopy(payload)
    if damage == "duplicate_call":
        payload["records"].append(deepcopy(payload["records"][0]))
    captured = await CapturedModelCalls.read(
        server_client=client(payload, monkeypatch),
        capture_key="rollout-1",
        model_ref=POLICY,
    )
    ref = ModelCallRef(model_ref=POLICY, response_id="served-root")
    turn = TrajectoryTurn(
        invocation_id="root",
        task_id="task",
        rollout_id="rollout-1",
        turn_no=1,
        timestamp=1,
        step_count=1,
        answer="rewritten answer",
        model_calls=[ref],
    )
    if damage == "unknown":
        ref.response_id = "foreign-response"
    elif damage == "conflict":
        ref.model_call_id = "different-call"
    elif damage == "model":
        ref.model_ref = ModelServerRef(type="responses_api_models", name="other")
    elif damage == "owner":
        turn.model_calls = []
        turn.source_model_ref = POLICY
        turn.source_message_id = "saved-assistant"
        turn.invocation_id = "child"
    turns = [turn]
    if damage == "duplicate_turn":
        turns.append(turn.model_copy(update={"turn_no": 2}))
    if damage == "attempt":
        turn.rollout_id = "foreign-attempt"
    result = captured.qualify(
        TrajectoryRecord(
            task_id="task",
            rollout_id="foreign-attempt" if damage == "attempt" else "rollout-1",
            turns=turns,
        )
    )
    assert result.turns[0].answer == "rewritten answer"
    if damage is None:
        assert result.turns[0].model_calls[0].model_call_id == "c1"
        assert not result.gaps
        assert payload == before
    else:
        assert all(not item.model_calls for item in result.turns)
        assert any(gap.code == "turn_model_call_unavailable" for gap in result.gaps)


async def test_close_attempt_is_independent_of_stale_trajectory(tmp_path, monkeypatch):
    from nemo_gym.agents.utils.captured_calls import qualify_captured_trajectory
    from tests.helpers.single_agent_turn import _graded_trajectory

    payload = await commit(FileLineageStore(tmp_path), mode="fingerprint", kind="assistant")
    serving_client = client(payload, monkeypatch)
    stale = TrajectoryRecord(
        task_id="task",
        rollout_id="old-attempt",
        turns=[
            TrajectoryTurn(
                invocation_id="root",
                task_id="task",
                rollout_id="old-attempt",
                turn_no=1,
                timestamp=0.0,
                step_count=1,
                answer="same answer",
                model_calls=[ModelCallRef(model_ref=POLICY, response_id="served-root")],
            )
        ],
    )
    qualified = await qualify_captured_trajectory(
        server_client=serving_client,
        model_ref=POLICY,
        capture_key="rollout-1",
        trajectory=stale,
    )
    serving_client.request.assert_not_awaited()
    assert not qualified.turns[0].model_calls
    assert qualified.gaps[-1].code == "turn_attempt_mismatch"
    graded = await _graded_trajectory(qualified, capture_key="rollout-1")
    assert not graded["ng_trajectory"]["turns"][0]["model_calls"]
