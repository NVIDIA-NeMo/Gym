# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from nemo_gym.agents.utils.captured_calls import CapturedModelCalls
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.models.token_capture.lineage import FileLineageStore
from nemo_gym.models.token_capture.staging.records import RolloutManifest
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


@pytest.mark.parametrize("kind", ["message", "item", "tool"])
async def test_alias_occurs_once_across_eligible_records(tmp_path, kind):
    ledger = FileLineageStore(tmp_path)
    for call_id, count in [("first", 2), ("second", 1)]:
        if kind == "tool":
            items = [
                {"type": "function_call", "id": f"{call_id}-{i}", "call_id": "alias", "name": "f", "arguments": "{}"}
                for i in range(count)
            ]
        else:
            items = [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "alias",
                    "content": [{"type": "output_text", "text": "x"}],
                }
                for _ in range(count)
            ]
        await commit(
            ledger, mode="fingerprint", kind="output", call_id=call_id, response_id=f"r-{call_id}", output_items=items
        )
    records = RolloutManifest.model_validate(await ledger.manifest("rollout-1")).records

    def resolve(first):
        return CapturedModelCalls("rollout-1", (first, records[1])).resolve(
            model_ref=POLICY, identity="alias", kind=kind, request_session_id="root"
        )

    assert resolve(records[0]) is None
    for changes in ({"client_session_id": "other"}, {"response_status": "failed"}, {"source_capture_key": "foreign"}):
        assert resolve(records[0].model_copy(update=changes)).model_call_id == "second"


@pytest.mark.parametrize("owner", ["other-rollout", "rollout-1-a2", "bad/owner"])
async def test_reject_foreign_future_or_invalid_staging_owner(tmp_path, owner):
    payload = await commit(FileLineageStore(tmp_path), mode="fingerprint", kind="assistant")
    record = RolloutManifest.model_validate(payload).records[0].model_copy(update={"source_capture_key": owner})
    captured = CapturedModelCalls("rollout-1-a1", (record,))
    assert captured.resolve(model_ref=POLICY, identity=record.response_id, kind="response") is None


@pytest.mark.parametrize("continued", [False, True])
async def test_restored_close_qualifies_old_and_current_attempts(tmp_path, monkeypatch, continued):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nemo_gym.core.episode_types import EpisodeId
    from nemo_gym.models._checkpoint import export_model_records, import_model_records
    from responses_api_agents.opencode_agent.app import _parse_opencode_session, _restored_trajectory
    from responses_api_agents.opencode_agent.sandbox import OpenCodeSandboxSession
    from responses_api_agents.opencode_agent.tests.test_app import _make_agent, _session_db
    from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed
    from tests.helpers.single_agent_turn import _graded_trajectory
    from tests.unit_tests.agents.utils.test_terminal_response import Response

    agent = _make_agent(model_server=POLICY, return_session_trajectory=False)
    episode = EpisodeId(rollout_id="rollout-1")
    key = "rollout-1-a1"
    ledger = FileLineageStore(tmp_path / "ledger")
    await commit(ledger, mode="source_history", kind="assistant", assistant_id="m0")
    import_model_records(ledger, export_model_records(ledger, [episode], [], {}))
    messages = [("assistant", [{"type": "step-start"}, {"type": "text", "text": "before"}, {"type": "step-finish"}])]
    if continued:
        await commit(
            ledger,
            mode="source_history",
            kind="assistant",
            capture_key=key,
            call_id="next",
            response_id="next-reply",
            assistant_id="m1",
        )
        messages.append(
            ("assistant", [{"type": "step-start"}, {"type": "text", "text": "after"}, {"type": "step-finish"}])
        )
    original = TrajectoryRecord(task_id="task", rollout_id=episode.capture_key)
    observations = _parse_opencode_session(_session_db(tmp_path, messages), "root", original, model_ref=POLICY)
    restored = _restored_trajectory(original.model_dump(mode="json"), key)
    manifest = await ledger.manifest(key)
    assert manifest["records"][0]["source_capture_key"] == episode.capture_key
    monkeypatch.setenv("NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN", "test")
    agent.server_client.global_config_dict = {
        "token_id_capture": {"enabled": True, "all_agents": True, "external_staging": True, "rebuild_response": False}
    }
    agent.server_client.request = AsyncMock(return_value=Response(manifest))
    state = OpenCodeSandboxSession(
        request=seed().model_copy(update={"episode_id": EpisodeId.from_capture_key(key)}),
        session=SimpleNamespace() if continued else None,
        runtime=None,
        trajectory=restored,
        observations=observations,
    )
    state.close = AsyncMock()
    receipt = await agent._close_agent_session_state(state)
    graded = await _graded_trajectory(receipt.trajectory)
    expected = ["c1", "next"] if continued else ["c1"]
    assert [turn["model_calls"][0]["model_call_id"] for turn in graded["ng_trajectory"]["turns"]] == expected
    assert agent.server_client.request.await_count == 1
