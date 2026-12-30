# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymEasyInputMessage, NeMoGymFunctionCallOutput, NeMoGymResponseFunctionToolCall
from nemo_gym.rollouts import enrich_run_result
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ToolCallObservation,
)
from responses_api_agents.openclaw_agent.observability import (
    build_openclaw_observation_tree,
    build_openclaw_observations,
    discover_openclaw_session_tree,
)


def _records(bundle, record_type):
    return [record for record in bundle.records if isinstance(record, record_type)]


def _session(path: Path, session_id: str, text: str = "done") -> None:
    path.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": session_id}),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
                    },
                    ensure_ascii=False,
                ),
            ]
        )
    )


def test_discovers_cross_agent_session_tree(tmp_path: Path) -> None:
    main = tmp_path / "main" / "sessions"
    worker = tmp_path / "worker" / "sessions"
    main.mkdir(parents=True)
    worker.mkdir(parents=True)
    _session(main / "root.jsonl", "root")
    _session(main / "child.jsonl", "child")
    _session(worker / "grandchild.jsonl", "grandchild", text="first\u2028second")
    (main / "sessions.json").write_text(
        json.dumps(
            {
                "agent:main:main": {"sessionId": "root"},
                "agent:main:subagent:child": {"sessionId": "child", "spawnedBy": "agent:main:main"},
            }
        )
    )
    (worker / "sessions.json").write_text(
        json.dumps(
            {
                "agent:worker:subagent:grandchild": {
                    "sessionId": "grandchild",
                    "parentSessionKey": "agent:main:subagent:child",
                }
            }
        )
    )

    sessions, gaps = discover_openclaw_session_tree(tmp_path, "root")

    assert [(item[0], item[1]) for item in sessions] == [
        ("agent:main:main", None),
        ("agent:main:subagent:child", "agent:main:main"),
        ("agent:worker:subagent:grandchild", "agent:main:subagent:child"),
    ]
    assert gaps == []

    assert sessions[2][2][-1]["message"]["content"][0]["text"] == "first\u2028second"

    bundle = build_openclaw_observation_tree(
        (
            (invocation_id, parent_id, [NeMoGymEasyInputMessage(role="user", content=invocation_id)], events)
            for invocation_id, parent_id, events in sessions
        )
    )
    assert [item.parent_invocation_id for item in _records(bundle, AgentInvocation)] == [
        None,
        "agent:main:main",
        "agent:main:subagent:child",
    ]
    assert "subagent_hierarchy_unavailable" not in {gap.code for gap in bundle.gaps}


@pytest.mark.parametrize("key", ["child", "other"])
def test_child_tools_link_only_to_an_explicit_spawn_receipt(key):
    def session(name, parent, tool, details):
        conversation = [NeMoGymResponseFunctionToolCall(arguments="{}", call_id="same", name=tool)]
        events = [
            {
                "type": "message",
                "id": name,
                "message": {"role": "toolResult", "toolCallId": "same", "details": details},
            }
        ]
        return name, parent, conversation, events

    bundle = build_openclaw_observation_tree(
        [
            session("root", None, "sessions_spawn", {"status": "accepted", "childSessionKey": key}),
            session("child", "root", "exec", {"exitCode": 1}),
        ],
        agent_instance="openclaw.test",
    )
    spawn, child = _records(bundle, ToolCallObservation)
    assert child.status == "failed"
    assert spawn.span_id and child.parent_span_id == (spawn.span_id if key == "child" else None)
    assert any(g.code == "subagent_spawn_tool_unavailable" for g in bundle.gaps) == (key != "child")


def test_missing_child_transcript_is_explicit(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "main" / "sessions"
    sessions_dir.mkdir(parents=True)
    _session(sessions_dir / "root.jsonl", "root")
    (sessions_dir / "sessions.json").write_text(
        json.dumps(
            {
                "root-key": {"sessionId": "root"},
                "child-key": {"sessionId": "deleted", "spawnedBy": "root-key"},
            }
        )
    )

    sessions, gaps = discover_openclaw_session_tree(tmp_path, "root")

    assert [item[0] for item in sessions] == ["root-key", "child-key"]
    assert {(gap.code, gap.invocation_id) for gap in gaps} >= {
        ("agent_transcript_unavailable", "child-key"),
        ("subagent_hierarchy_incomplete", None),
    }


def test_conflicting_parent_is_reported_once_across_tree_passes(tmp_path: Path) -> None:
    sessions_dir = tmp_path / "main" / "sessions"
    sessions_dir.mkdir(parents=True)
    _session(sessions_dir / "root.jsonl", "root")
    _session(sessions_dir / "child.jsonl", "child")
    (sessions_dir / "sessions.json").write_text(
        json.dumps(
            {
                "root-key": {"sessionId": "root"},
                "ambiguous-key": {
                    "sessionId": "ambiguous",
                    "spawnedBy": "root-key",
                    "parentSessionKey": "child-key",
                },
                "child-key": {"sessionId": "child", "spawnedBy": "root-key"},
            }
        )
    )

    _, gaps = discover_openclaw_session_tree(tmp_path, "root")

    ambiguous = [gap for gap in gaps if gap.code == "subagent_parent_ambiguous"]
    assert [(gap.invocation_id, gap.detail) for gap in ambiguous] == [("ambiguous-key", None)]


def test_tree_reports_missing_invocation(monkeypatch) -> None:
    monkeypatch.setattr(
        "responses_api_agents.openclaw_agent.observability.build_openclaw_observations",
        lambda *args, **kwargs: AgentObservationBundle(source="openclaw"),
    )

    bundle = build_openclaw_observation_tree([("session-1", None, [], [])])

    assert [(gap.code, gap.invocation_id) for gap in bundle.gaps] == [("agent_invocation_unavailable", "session-1")]


def test_three_duplicate_session_keys_are_reported_without_crashing(tmp_path: Path) -> None:
    for agent in ("one", "two", "three"):
        sessions_dir = tmp_path / agent / "sessions"
        sessions_dir.mkdir(parents=True)
        (sessions_dir / "sessions.json").write_text(json.dumps({"duplicate": {"sessionId": agent}}))

    sessions, gaps = discover_openclaw_session_tree(tmp_path, "one")

    assert sessions == []
    assert "agent_session_identity_ambiguous" in {gap.code for gap in gaps}


def test_session_file_cannot_escape_the_session_archive(tmp_path: Path) -> None:
    agents_root = tmp_path / "agents"
    sessions_dir = agents_root / "main" / "sessions"
    sessions_dir.mkdir(parents=True)
    outside = tmp_path / "outside-session.jsonl"
    _session(outside, "root", "secret")
    (sessions_dir / outside.name).symlink_to(outside)
    (sessions_dir / "sessions.json").write_text(
        json.dumps({"root-key": {"sessionId": "root", "sessionFile": str(outside)}})
    )

    sessions, gaps = discover_openclaw_session_tree(agents_root, "root")

    assert sessions == [("root-key", None, [])]
    assert "agent_transcript_unavailable" in {gap.code for gap in gaps}


def test_builds_root_observation_and_reports_missing_tool_timing() -> None:
    model_ref = ModelServerRef(type="responses_api_models", name="policy")
    bundle = build_openclaw_observations(
        "session-1",
        [
            NeMoGymResponseFunctionToolCall(
                arguments='{"query":"AAPL"}',
                call_id="call-1",
                name="web_search",
                id="call-1",
                status="completed",
            ),
            NeMoGymFunctionCallOutput(call_id="call-1", output="result", status="completed"),
        ],
        [
            {
                "type": "message",
                "message": {"role": "assistant", "responseId": "response-1"},
            }
        ],
        transcript_available=True,
        model_ref=model_ref,
    )

    [invocation] = _records(bundle, AgentInvocation)
    assert invocation.invocation_id == "session-1"
    assert invocation.conversation
    assert invocation.model_calls[0].response_id == "response-1"
    assert invocation.model_calls[0].model_ref == model_ref
    assert _records(bundle, ToolCallObservation) == []
    assert {gap.code for gap in bundle.gaps} == {
        "subagent_hierarchy_unavailable",
        "tool_timing_unavailable",
    }


def test_marks_missing_transcript() -> None:
    bundle = build_openclaw_observations(
        "fallback",
        [],
        [],
        transcript_available=False,
    )

    assert "agent_transcript_unavailable" in {gap.code for gap in bundle.gaps}


def test_duplicate_tool_ids_are_ambiguous_and_do_not_imply_success() -> None:
    bundle = build_openclaw_observations(
        "session-1",
        [
            NeMoGymResponseFunctionToolCall(arguments="{}", call_id="duplicate", name="tool"),
            NeMoGymResponseFunctionToolCall(arguments="{}", call_id="duplicate", name="tool"),
            NeMoGymFunctionCallOutput(call_id="duplicate", output="result", status="completed"),
        ],
        [],
        transcript_available=True,
    )

    assert _records(bundle, ToolCallObservation) == []
    assert "tool_call_identity_ambiguous" in {gap.code for gap in bundle.gaps}


@pytest.mark.parametrize("schema_version", ["1.0", "2.0"])
async def test_model_reply_time_is_not_reported_as_tool_time(schema_version) -> None:
    # OpenClaw stamps an assistant message before it sends the model request.
    events = [
        {
            "type": "message",
            "id": "m0",
            "message": {
                "role": "assistant",
                "responseId": "response",
                "timestamp": 1000,
                "content": [{"type": "toolCall", "id": "call", "name": "read"}],
            },
        },
        {
            "type": "message",
            "id": "m1",
            "message": {"role": "toolResult", "toolCallId": "call", "timestamp": 1040, "isError": False},
        },
    ]
    bundle = build_openclaw_observations(
        "root",
        [
            NeMoGymResponseFunctionToolCall(arguments="{}", call_id="call", name="read"),
            NeMoGymFunctionCallOutput(call_id="call", output="text", status="completed"),
        ],
        events,
        model_ref=ModelServerRef(type="responses_api_models", name="policy"),
        agent_instance="openclaw.test",
        transcript_available=True,
    )
    result = {"ng_agent_observations": bundle.model_dump(mode="json")}
    await enrich_run_result(
        {"task_id": "task", "_ng_rollout_id": "0-0-a1"},
        result,
        capture_dirs=[],
        observability_enabled=True,
        trajectory_schema_version=schema_version,
    )
    (tool,) = result["ng_trajectory"]["tool_calls"]
    assert tool["status"] == "completed"
    assert not tool.get("timings")
    assert all(tool.get(field) is None for field in ("started_at", "completed_at", "duration_ms"))
    timing_gaps = [gap for gap in result["ng_trajectory"]["gaps"] if gap["code"] == "tool_timing_unavailable"]
    assert "call" in {gap["detail"] for gap in timing_gaps}


@pytest.mark.parametrize(
    ("is_error", "details", "status"),
    [
        (True, {"status": "failed", "exitCode": None, "timedOut": True}, "timeout"),
        (True, {"status": "failed", "exitCode": 1, "timedOut": False}, "failed"),
        # A tool may put any JSON value in its own `status` field.
        (True, {"status": {"code": 500}}, "failed"),
        (False, {"status": ["queued"]}, "completed"),
    ],
)
def test_tool_status_reads_the_result_details_of_any_tool(is_error, details, status) -> None:
    bundle = build_openclaw_observations(
        "root",
        [
            NeMoGymResponseFunctionToolCall(arguments="{}", call_id="call", name="exec"),
            NeMoGymFunctionCallOutput(call_id="call", output="text", status="completed"),
        ],
        [
            {
                "type": "message",
                "id": "result",
                "message": {"role": "toolResult", "toolCallId": "call", "isError": is_error, "details": details},
            }
        ],
        transcript_available=True,
    )
    (tool,) = _records(bundle, ToolCallObservation)
    assert tool.status == status


def test_retry_reusing_call_id_requires_a_new_request_and_a_distinct_result() -> None:
    model = ModelServerRef(type="responses_api_models", name="policy")
    conversation = []
    events = []
    for turn, status in enumerate(("failed", "completed")):
        conversation.append(NeMoGymResponseFunctionToolCall(arguments="{}", call_id="reused", name="exec"))
        events.extend(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "responseId": f"r{turn}",
                        "timestamp": 1 + turn,
                        "content": [{"type": "toolCall", "id": "reused", "name": "exec"}],
                    },
                },
                {
                    "type": "message",
                    "id": f"result-{turn}",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": "reused",
                        "timestamp": 1.5 + turn,
                        "details": {"status": status, "durationMs": 500},
                    },
                },
            ]
        )
    bundle = build_openclaw_observations(
        "root", conversation, events, model_ref=model, agent_instance="openclaw.test", transcript_available=True
    )
    first, retry = _records(bundle, ToolCallObservation)
    assert first.span_id != retry.span_id
    assert (first.status, retry.status) == ("failed", "completed")
    assert [t.model_call_ref.response_id for t in (first, retry)] == ["r0", "r1"]
    assert first.timings[0].duration_ms == 500
    assert first.timings[0].duration_source == "reported"
    assert not any(g.code.startswith("tool_") for g in bundle.gaps)


def test_extracts_parallel_tool_intervals_and_compaction() -> None:
    conversation = [
        NeMoGymResponseFunctionToolCall(arguments="{}", call_id="call-1", name="tool"),
        NeMoGymFunctionCallOutput(call_id="call-1", output="result", status="completed"),
        NeMoGymResponseFunctionToolCall(arguments="{}", call_id="call-2", name="tool"),
        NeMoGymFunctionCallOutput(call_id="call-2", output="error", status="completed"),
    ]
    events = [
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "call-1",
                "timestamp": 1_750_000_002_000,
                "details": {"durationMs": 1000, "status": "completed"},
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "call-2",
                "timestamp": 1_750_000_002_500,
                "details": {"durationMs": 1000, "status": "failed"},
                "isError": True,
            },
        },
        {
            "type": "compaction",
            "timestamp": "2025-06-15T15:06:43Z",
            "summary": "condensed context",
            "firstKeptEntryId": "entry-7",
            "tokensBefore": 120_000,
        },
    ]

    bundle = build_openclaw_observations("session-1", conversation, events, transcript_available=True)

    first, second = _records(bundle, ToolCallObservation)
    a, b = first.timings[0], second.timings[0]
    assert a.started_at < b.started_at < a.completed_at < b.completed_at
    assert a.duration_ms == b.duration_ms == 1000
    assert a.duration_source == b.duration_source == "reported"
    assert a.boundary == b.boundary == "transcript"
    assert first.status == "completed"
    assert second.status == "failed"
    [compaction] = _records(bundle, ContextCompactionObservation)
    assert compaction.summary == "condensed context"
    assert compaction.first_kept_item_id == "entry-7"
    assert compaction.tokens_before == 120_000
    assert {"compaction_tokens_after_unavailable", "compaction_model_call_boundary_unavailable"} <= {
        gap.code for gap in bundle.gaps
    }


def test_reports_intra_session_branching() -> None:
    events = [
        {"type": "message", "id": "first", "parentId": "root", "message": {"role": "assistant", "content": []}},
        {"type": "message", "id": "second", "parentId": "root", "message": {"role": "assistant", "content": []}},
    ]

    bundle = build_openclaw_observations("session-1", [], events, transcript_available=True)

    assert "agent_conversation_branching_unavailable" in {gap.code for gap in bundle.gaps}


def _time_split(observations) -> tuple:
    """The run-health timeouts section's policy, tool and untracked shares for a 100-second timed-out rollout whose
    only model call ran for its first 40 seconds, with these observations attached as collection attaches them."""
    from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
    from nemo_gym.rollouts import ELAPSED_S_KEY, read_rollout_timing, summarize_timeouts
    from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record

    started = 1_000_000.0
    call = {
        "model_ref": {"type": "responses_api_models", "name": "policy_model"},
        "started_at": started,
        "completed_at": started + 40,
        "latency_total_ms": 40_000,
        "tokens_out": 100,
    }
    row = {
        "agent_timed_out": True,
        ELAPSED_S_KEY: 100.0,
        "reward": 0.0,
        "ng_model_call_capture": {"calls": [call]},
        "ng_agent_observations": observations.model_dump(mode="json"),
    }
    _attach_trajectory_record({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}, row)
    split = summarize_timeouts([read_rollout_timing(row)]).model_dump()["time_split"]
    return split["policy_model"], split["tool"], split["untracked"]


def test_a_rollout_without_its_transcript_leaves_tool_time_unknown() -> None:
    """OpenClaw reports an empty history with `agent_transcript_unavailable`: that is not an empty tool history."""
    assert _time_split(build_openclaw_observations("0-0", [], [], transcript_available=False)) == (0.4, None, None)


@pytest.mark.parametrize(
    "log,reason,expected",
    [
        (
            "embedded run auto-compaction complete: runId=run reason=overflow compactionCount=1 willRetry=true",
            None,
            "automatic",
        ),
        ("embedded run auto-compaction start: runId=run reason=overflow", None, None),
        ("[agent/embedded] auto-compaction succeeded for nemo/model; retrying prompt", None, "automatic"),
        ("[agent/embedded] context overflow detected; attempting auto-compaction for nemo/model", None, None),
        (
            "embedded run auto-compaction complete: runId=run reason=overflow compactionCount=2 willRetry=true",
            None,
            None,
        ),
        (
            "embedded run auto-compaction complete: runId=run reason=overflow compactionCount=1 willRetry=true",
            "manual",
            "manual",
        ),
    ],
)
def test_compaction_trigger_requires_completed_runtime_evidence(log, reason, expected):
    bundle = build_openclaw_observations(
        "session",
        [],
        [
            {"type": "compaction", "summary": "summary", "reason": reason},
        ],
        transcript_available=True,
        runtime_log=log,
    )
    assert _records(bundle, ContextCompactionObservation)[0].trigger == expected


@pytest.mark.parametrize(
    "mutation", [None, "other_owner", "ambiguous", "partial_summary", "after_event", "partial_usage"]
)
def test_compaction_joins_only_unique_owned_summary_calls(mutation):
    from nemo_gym.trajectory import ModelCallRecord
    from responses_api_agents.openclaw_agent.observability import reconcile_openclaw_calls

    bundle = build_openclaw_observations(
        "session",
        [],
        [
            {
                "type": "compaction",
                "timestamp": 2,
                "summary": "No prior history.\n\n---\n\n**Turn Context (split turn):**\n\nfull summary",
            },
        ],
        transcript_available=True,
    )
    helper = ModelCallRecord(
        model_call_id="summary-call",
        client_session_id="session",
        call_index=0,
        response_id="summary-response",
        model_ref=ModelServerRef(type="responses_api_models", name="model"),
        request={"messages": []},
        response={"choices": [{"message": {"content": "full summary"}}]},
        status_code=200,
        completed_at=1.5,
        tokens_in=7,
        tokens_out=2,
        tokens_total=9,
        cached_tokens=1,
        tokens_reasoning=0,
    )
    failed = helper.model_copy(
        update={
            "model_call_id": "overflow",
            "call_index": 1,
            "response_id": None,
            "status_code": 400,
            "response": {"error": {}},
            "tokens_in": None,
            "tokens_out": None,
            "tokens_total": None,
        }
    )
    calls = [helper, failed]
    if mutation == "other_owner":
        helper.client_session_id = "another-session"
    elif mutation == "ambiguous":
        calls.append(helper.model_copy(update={"model_call_id": "duplicate", "call_index": 2}))
    elif mutation == "partial_summary":
        helper.response["choices"][0]["message"]["content"] = "summary"
    elif mutation == "after_event":
        helper.completed_at = 3
    elif mutation == "partial_usage":
        failed.tokens_in = 3
    result, usage = reconcile_openclaw_calls(bundle, calls)
    event = _records(result, ContextCompactionObservation)[0]
    assert bool(event.model_calls) is (mutation in (None, "partial_usage"))
    assert failed.tokens_out is None  # Reconciliation must not invent error usage.
    if mutation == "partial_usage":
        assert usage.input_tokens == 10 and usage.output_tokens == 2 and usage.total_tokens == 12
    if mutation is None:
        assert event.model_calls[0].model_call_id == "summary-call"
        assert usage.input_tokens == 7 and usage.output_tokens == 2 and usage.total_tokens == 9
        assert usage.input_tokens_details.cached_tokens is None
        assert any(g.code == "model_call_usage_unavailable" for g in result.gaps)
        again, _ = reconcile_openclaw_calls(result, calls)
        assert len(_records(again, ContextCompactionObservation)[0].model_calls) == 1


@pytest.mark.parametrize("exit_code,expected", [(0, "completed"), (7, "failed"), (None, "completed")])
def test_exec_nonzero_exit_is_a_failed_tool(exit_code, expected):
    conversation = [
        NeMoGymResponseFunctionToolCall(arguments="{}", call_id="call", name="exec"),
        NeMoGymFunctionCallOutput(call_id="call", output="output", status="completed"),
    ]
    events = [
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "call",
                "isError": False,
                "details": {"status": "completed", "exitCode": exit_code},
            },
        }
    ]
    bundle = build_openclaw_observations("session", conversation, events, transcript_available=True)
    assert _records(bundle, ToolCallObservation)[0].status == expected


@pytest.mark.parametrize("mutation", [None, "duplicate_history", "partial_history", "other_owner"])
def test_safeguard_retains_history_and_split_turn_helpers(mutation):
    from nemo_gym.trajectory import ModelCallRecord
    from responses_api_agents.openclaw_agent.observability import reconcile_openclaw_calls

    history, turn = "Complete history summary", "Complete turn summary"
    bundle = build_openclaw_observations(
        "session",
        [],
        [{"type": "compaction", "timestamp": 3, "summary": history + "\n\n**Turn Context (split turn):**\n\n" + turn}],
        transcript_available=True,
    )
    calls = [
        ModelCallRecord(
            model_call_id=f"helper-{i}",
            response_id=f"response-{i}",
            client_session_id="session",
            call_index=i,
            model_ref=ModelServerRef(type="responses_api_models", name="model"),
            request={"messages": []},
            response={"choices": [{"message": {"content": text}}]},
            status_code=200,
            completed_at=1 + i,
            tokens_in=5,
            tokens_out=2,
            tokens_total=7,
        )
        for i, text in enumerate((history, turn))
    ]
    if mutation == "duplicate_history":
        calls.append(calls[0].model_copy(update={"model_call_id": "duplicate"}))
    elif mutation == "partial_history":
        calls[0].response["choices"][0]["message"]["content"] = "history summary"
    elif mutation == "other_owner":
        calls[0].client_session_id = "another-session"
    result, usage = reconcile_openclaw_calls(bundle, calls)
    event = _records(result, ContextCompactionObservation)[0]
    assert {ref.model_call_id for ref in event.model_calls} == (
        {"helper-0", "helper-1"} if mutation is None else set() if mutation == "duplicate_history" else {"helper-1"}
    )
    if mutation is None:
        assert usage.total_tokens == 14
