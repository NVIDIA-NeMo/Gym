# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from nemo_gym.agents import CapturedModelCalls
from nemo_gym.models.token_capture import FileLineageStore
from nemo_gym.models.token_capture.staging import CallRecord
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.codex_agent.observability import codex_kept_trajectory
from tests.helpers.single_agent_turn import _graded_trajectory
from tests.unit_tests.agents.utils.test_terminal_response import POLICY, commit


@pytest.mark.parametrize("files_reversed", [False, True])
@pytest.mark.parametrize("damage", [None, "missing", "duplicate", "scope", "stale_cli"])
async def test_native_membership_and_proxy_delivery_preserve_foreground_order(tmp_path, files_reversed, damage):
    ledger = FileLineageStore(tmp_path)
    items = {
        "before": {
            "type": "function_call",
            "id": "fc-before",
            "call_id": "spawn",
            "name": "spawn_agent",
            "arguments": "{}",
        },
        "child": {
            "type": "message",
            "role": "assistant",
            "id": "msg-child",
            "content": [{"type": "output_text", "text": "child"}],
        },
        "final": {
            "type": "message",
            "role": "assistant",
            "id": "msg-final",
            "content": [{"type": "output_text", "text": "final"}],
        },
    }
    attempts = []
    for index, (name, item) in enumerate(items.items(), 1):
        owner = "rollout-1.child" if name == "child" else "rollout-1"
        await commit(
            ledger,
            mode="fingerprint",
            kind="output",
            call_id=name,
            response_id=f"reply-{name}",
            session_id=owner,
            output_items=[item],
        )
        attempts.append(
            {"status": 200, "output_item_delivery": {"model_call_id": name, "invocation_id": owner, "ordinal": index}}
        )
    # A served retry not retained by Codex must not become a selected turn.
    await commit(ledger, mode="fingerprint", kind="output", call_id="retry", response_id="reply-retry")
    attempts.insert(
        0,
        {
            "status": 200,
            "output_item_delivery": {"model_call_id": "retry", "invocation_id": "rollout-1", "ordinal": 4},
        },
    )
    if damage == "missing":
        attempts.pop(2)
    elif damage == "duplicate":
        attempts.append(attempts[2])
    elif damage == "scope":
        attempts[2]["output_item_delivery"]["invocation_id"] = "foreign"

    def session(identity, payloads, parent=None):
        source = {"subagent": {"thread_spawn": {"parent_thread_id": parent}}} if parent else "exec"
        return [
            {"type": "session_meta", "payload": {"id": identity, "source": source}},
            *({"type": "response_item", "payload": payload} for payload in payloads),
        ]

    files = [session("root", [items["before"], items["final"]]), session("child", [items["child"]], "root")]
    if files_reversed:
        files.reverse()
    transcript = "\n".join(json.dumps(row) for file in files for row in file)
    manifest = await ledger.manifest("rollout-1")
    captured = CapturedModelCalls("rollout-1", tuple(CallRecord.model_validate(row) for row in manifest["records"]))
    trajectory = codex_kept_trajectory(
        transcript,
        task_id="task",
        capture_key="rollout-1",
        model_ref=POLICY,
        observations=AgentObservationBundle(source="codex"),
        captured=captured,
        rendered_messages=[] if damage == "stale_cli" else ["final"],
        model_attempts=attempts,
    )
    result = await _graded_trajectory(captured.qualify(trajectory))
    turns = result["ng_trajectory"]["turns"]
    selected = [turn["model_calls"][0]["model_call_id"] for turn in turns if turn["model_calls"]]
    if damage is None:
        assert selected == ["before", "child", "final"]
        assert not result["ng_trajectory"]["gaps"]
    elif damage == "stale_cli":
        assert not turns
    else:
        assert len(turns) == 3 and any(not turn["model_calls"] for turn in turns)
    assert "retry" not in selected


@pytest.mark.parametrize(
    "action",
    [
        {
            "type": "local_shell_call",
            "id": "action",
            "call_id": "shell",
            "action": {"type": "exec", "command": ["pwd"], "env": {}},
        },
        {
            "type": "tool_search_call",
            "id": "action",
            "call_id": "search",
            "execution": "server",
            "arguments": {"query": "file"},
        },
        {"type": "image_generation_call", "id": "action", "result": "image"},
    ],
)
@pytest.mark.parametrize("witness", ["complete", "missing", "unknown"])
async def test_kept_action_precedes_final_or_stays_unresolved(tmp_path, action, witness):
    final = {
        "type": "message",
        "role": "assistant",
        "id": "answer",
        "content": [{"type": "output_text", "text": "done"}],
    }
    ledger = FileLineageStore(tmp_path)
    deliveries = []
    for ordinal, (name, item) in enumerate([("first", action), ("last", final)], 1):
        await commit(
            ledger,
            mode="fingerprint",
            kind="output",
            call_id=name,
            response_id=f"r-{name}",
            session_id="rollout-1",
            output_items=[item | {"status": "completed"}],
        )
        deliveries.append(
            {
                "status": 200,
                "output_item_delivery": {"model_call_id": name, "ordinal": ordinal, "invocation_id": "rollout-1"},
            }
        )
    saved = dict(action)
    if witness == "missing":
        saved.pop("id")
        saved.pop("call_id", None)
    elif witness == "unknown":
        saved["type"] = "unknown_action"
    items = [
        {"type": "message", "role": "user", "content": []},
        saved,
        {"type": "function_call_output", "call_id": "output", "output": "ok"},
        {"type": "compaction_summary", "id": "helper"},
        final,
    ]
    events = [{"type": "session_meta", "payload": {"id": "root", "source": "exec"}}]
    events.extend({"type": "response_item", "payload": item} for item in items)
    manifest = await ledger.manifest("rollout-1")
    captured = CapturedModelCalls("rollout-1", tuple(CallRecord.model_validate(row) for row in manifest["records"]))
    trajectory = codex_kept_trajectory(
        "\n".join(map(json.dumps, events)),
        task_id="task",
        capture_key="rollout-1",
        model_ref=POLICY,
        observations=AgentObservationBundle(source="codex"),
        captured=captured,
        rendered_messages=["done"],
        model_attempts=deliveries,
    )
    result = await _graded_trajectory(captured.qualify(trajectory))
    turns = result["ng_trajectory"]["turns"]
    assert len(turns) == 2
    assert [turn["model_calls"][0]["model_call_id"] for turn in turns if turn["model_calls"]] == (
        ["first", "last"] if witness == "complete" else ["last"]
    )
