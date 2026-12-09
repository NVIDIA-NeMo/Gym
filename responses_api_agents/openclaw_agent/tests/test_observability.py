# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymEasyInputMessage, NeMoGymFunctionCallOutput, NeMoGymResponseFunctionToolCall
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
    assert first.started_at < second.started_at < first.completed_at < second.completed_at
    assert first.duration_ms == second.duration_ms == 1000
    assert first.timing_source == second.timing_source == "artifact"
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


def _subagent_tree(*, spawn_result: bool = True) -> list[tuple[str, str | None, list, list[dict]]]:
    """A root session that starts one sub-agent with ``sessions_spawn``, and that sub-agent's session."""
    child = "agent:main:subagent:child"
    accepted = json.dumps({"status": "accepted", "childSessionKey": child}, indent=2)
    root_events = [
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "responseId": "root-response",
                "content": [{"type": "toolCall", "id": "spawn-1", "name": "sessions_spawn", "arguments": {}}],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "spawn-1",
                "content": [{"type": "text", "text": accepted if spawn_result else "spawn failed"}],
            },
        },
    ]
    child_events = [
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "responseId": "child-response",
                "content": [{"type": "text", "text": "PONG"}],
            },
        }
    ]
    return [("root", None, [], root_events), (child, "root", [], child_events)]


@pytest.mark.parametrize("spawn_result", [True, False])
def test_a_sub_agent_names_the_spawn_call_its_parent_transcript_records(spawn_result) -> None:
    bundle = build_openclaw_observation_tree(_subagent_tree(spawn_result=spawn_result))

    child = _records(bundle, AgentInvocation)[1]
    assert child.parent_invocation_id == "root"
    gaps = [(gap.code, gap.invocation_id) for gap in bundle.gaps if gap.code == "subagent_spawn_tool_unavailable"]
    if spawn_result:
        assert child.spawned_by_tool_call_id == "spawn-1"
        assert gaps == []
    else:
        assert child.spawned_by_tool_call_id is None
        assert gaps == [("subagent_spawn_tool_unavailable", "agent:main:subagent:child")]


def test_captured_calls_of_a_session_tree_are_owned_by_the_session_that_made_them() -> None:
    from nemo_gym.trajectory import ModelCallRecord
    from responses_api_agents.openclaw_agent.observability import reconcile_openclaw_calls

    model = ModelServerRef(type="responses_api_models", name="model")
    bundle = build_openclaw_observation_tree(_subagent_tree(), model_ref=model, capture_correlated=True)

    def captured(call_id: str, response_id: str | None, tokens: int) -> ModelCallRecord:
        # Every call of the tree carries the root session's ID: sub-agents use the root's model provider.
        return ModelCallRecord(
            model_call_id=call_id,
            client_session_id="root",
            call_index=0,
            response_id=response_id,
            model_ref=model,
            status_code=200,
            tokens_in=tokens,
            tokens_out=1,
            tokens_total=tokens + 1,
        )

    calls = [
        captured("root-call", "root-response", 10),
        captured("child-call", "child-response", 20),
        captured("unnamed-call", None, 40),
    ]

    result, usage = reconcile_openclaw_calls(bundle, calls)

    root, child = _records(result, AgentInvocation)
    # A call no transcript names stays with the root session.
    assert [call.model_call_id for call in root.model_calls] == ["root-call", "unnamed-call"]
    assert [call.model_call_id for call in child.model_calls] == ["child-call"]
    assert not {gap.code for gap in result.gaps} & {"model_call_reference_conflict", "model_call_reference_unmatched"}
    # Usage counts the sub-agent's call.
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (70, 3, 73)
    assert calls[1].client_session_id == "root"


def test_a_sub_agent_missing_from_the_store_keeps_its_invocation_parent_and_spawn_call() -> None:
    # `sessions_spawn(cleanup="delete")` removes the sub-agent's session when it ends; the parent's transcript still
    # holds the accepted spawn.
    root_only = _subagent_tree()[:1]

    bundle = build_openclaw_observation_tree(root_only)

    root, child = _records(bundle, AgentInvocation)
    assert root.invocation_id == "root"
    assert child.invocation_id == "agent:main:subagent:child"
    assert (child.parent_invocation_id, child.spawned_by_tool_call_id) == ("root", "spawn-1")
    assert child.conversation == [] and child.model_calls == []
    assert {gap.code for gap in bundle.gaps if gap.invocation_id == child.invocation_id} == {
        "agent_transcript_unavailable",
        "model_call_usage_unavailable",
        "model_call_ownership_unavailable",
    }
    # A sub-agent that is in the store is not reported a second time.
    assert len(_records(build_openclaw_observation_tree(_subagent_tree()), AgentInvocation)) == 2


def test_a_forked_sub_agent_keeps_inherited_messages_but_not_the_model_calls_they_name() -> None:
    from nemo_gym.trajectory import ModelCallRecord
    from responses_api_agents.openclaw_agent.app import openclaw_session_conversation
    from responses_api_agents.openclaw_agent.observability import reconcile_openclaw_calls

    model = ModelServerRef(type="responses_api_models", name="model")
    (root_id, _, _, root_events), (child_id, parent_id, _, child_events) = _subagent_tree()
    # `sessions_spawn(context="fork")` starts the sub-agent's transcript with a copy of its parent's messages.
    forked_events = [root_events[0], *child_events]
    bundle = build_openclaw_observation_tree(
        [
            (root_id, None, openclaw_session_conversation(root_events), root_events),
            (child_id, parent_id, openclaw_session_conversation(forked_events), forked_events),
        ],
        model_ref=model,
        capture_correlated=True,
    )

    root, child = _records(bundle, AgentInvocation)
    assert [call.response_id for call in root.model_calls] == ["root-response"]
    assert [call.response_id for call in child.model_calls] == ["child-response"]
    # The inherited `sessions_spawn` call is still part of what the sub-agent saw.
    assert [item.type for item in child.conversation] == ["function_call", "message"]

    calls = [
        ModelCallRecord(
            model_call_id=f"{name}-call",
            client_session_id="root",
            call_index=index,
            response_id=f"{name}-response",
            model_ref=model,
            status_code=200,
        )
        for index, name in enumerate(["root", "child"])
    ]
    result, _ = reconcile_openclaw_calls(bundle, calls)
    root, child = _records(result, AgentInvocation)
    assert [call.model_call_id for call in root.model_calls] == ["root-call"]
    assert [call.model_call_id for call in child.model_calls] == ["child-call"]
    assert not {gap.code for gap in result.gaps} & {"model_call_reference_conflict", "model_call_reference_unmatched"}


def _spawn_events(call_id: str, entry: int, result: dict, *, tool: str = "sessions_spawn") -> list[dict]:
    """A tool call and its result, as two transcript entries with IDs."""
    return [
        {
            "type": "message",
            "id": f"entry-{entry}",
            "message": {
                "role": "assistant",
                "responseId": f"response-{call_id}",
                "content": [{"type": "toolCall", "id": call_id, "name": tool, "arguments": {}}],
            },
        },
        {
            "type": "message",
            "id": f"entry-{entry + 1}",
            "message": {
                "role": "toolResult",
                "toolCallId": call_id,
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
            },
        },
    ]


def _fork_header(inherited_through: str) -> dict:
    """The transcript header of a forked session: ``inheritedThrough`` names the last entry it copied."""
    return {"type": "session", "id": "fork-session", "inheritedThrough": [inherited_through]}


def _linked(events: list[dict]) -> list[dict]:
    """Give each entry its predecessor as parent, as OpenClaw links the entries of one conversation path."""
    return [
        {**event, "parentId": previous.get("id") if previous else None}
        for previous, event in zip([None, *events], events)
    ]


def test_a_fork_does_not_repeat_the_spawns_and_tool_executions_its_transcript_inherits() -> None:
    from responses_api_agents.openclaw_agent.app import openclaw_session_conversation

    # The root spawned a sub-agent with `cleanup="delete"`, which has left the store, then one with
    # `context="fork"`, whose transcript starts with the root's entries up to its own spawn call.
    removed = _spawn_events("spawn-1", 1, {"status": "accepted", "childSessionKey": "removed"})
    forked = _spawn_events("spawn-2", 3, {"status": "accepted", "childSessionKey": "fork"})
    root_events = _linked([*removed, *forked])
    fork_events = [
        _fork_header("entry-3"),
        *_linked(
            [
                *removed,
                forked[0],
                {
                    "type": "message",
                    "id": "entry-5",
                    "message": {
                        "role": "assistant",
                        "responseId": "fork-response",
                        "content": [{"type": "text", "text": "x"}],
                    },
                },
            ]
        ),
    ]

    bundle = build_openclaw_observation_tree(
        [
            ("root", None, openclaw_session_conversation(root_events), root_events),
            ("fork", "root", openclaw_session_conversation(fork_events), fork_events),
        ]
    )

    # Each invocation is reported once, so the bundle is one a rollout can store.
    AgentObservationBundle.model_validate(bundle.model_dump())
    assert [
        (record.invocation_id, record.parent_invocation_id, record.spawned_by_tool_call_id)
        for record in _records(bundle, AgentInvocation)
    ] == [("root", None, None), ("fork", "root", "spawn-2"), ("removed", "root", "spawn-1")]
    assert [(tool.invocation_id, tool.tool_call_id) for tool in _records(bundle, ToolCallObservation)] == [
        ("root", "spawn-1"),
        ("root", "spawn-2"),
    ]
    # The inherited calls and result are still part of what the fork saw, and none of them is reported as a gap.
    fork = _records(bundle, AgentInvocation)[1]
    assert [item.type for item in fork.conversation] == [
        "function_call",
        "function_call_output",
        "function_call",
        "message",
    ]
    assert not [gap for gap in bundle.gaps if gap.invocation_id == "fork" and gap.code.startswith("tool_")]


@pytest.mark.parametrize("root_readable", [False, True])
def test_a_fork_reports_only_what_its_own_entries_record(root_readable) -> None:
    from responses_api_agents.openclaw_agent.app import openclaw_session_conversation

    model = ModelServerRef(type="responses_api_models", name="model")
    # The root ran a command, spawned a sub-agent with `cleanup="delete"`, which has left the store, compacted its
    # context and spawned a fork, whose transcript starts with a copy of those entries.
    root_events = _linked(
        [
            *_spawn_events("exec-1", 1, {"status": "completed"}, tool="exec"),
            *_spawn_events("spawn-1", 3, {"status": "accepted", "childSessionKey": "removed"}),
            {"type": "compaction", "id": "entry-5", "summary": "so far", "tokensBefore": 9, "tokensAfter": 3},
            *_spawn_events("spawn-2", 6, {"status": "accepted", "childSessionKey": "fork"}),
        ]
    )
    fork_events = [
        _fork_header("entry-6"),
        *_linked(
            [
                *root_events[:6],
                {
                    "type": "message",
                    "id": "entry-8",
                    "message": {
                        "role": "assistant",
                        "responseId": "fork-response",
                        "content": [{"type": "text", "text": "x"}],
                    },
                },
            ]
        ),
    ]
    # With an unreadable root transcript, the fork's header is all that says which entries are copies.
    root_events = root_events if root_readable else []

    bundle = build_openclaw_observation_tree(
        [
            ("root", None, openclaw_session_conversation(root_events), root_events),
            ("fork", "root", openclaw_session_conversation(fork_events), fork_events),
        ],
        model_ref=model,
    )

    AgentObservationBundle.model_validate(bundle.model_dump())
    invocations = {record.invocation_id: record for record in _records(bundle, AgentInvocation)}
    fork = invocations["fork"]
    assert [call.response_id for call in fork.model_calls] == ["fork-response"]
    # The copied entries are still part of what the fork saw.
    assert [item.type for item in fork.conversation][:2] == ["function_call", "function_call_output"]
    assert not [gap for gap in bundle.gaps if gap.invocation_id == "fork" and gap.code.startswith("tool_")]
    # The removed sub-agent is the root's, also when only the fork's copy of the spawn result is left.
    removed = invocations["removed"]
    assert (removed.parent_invocation_id, removed.spawned_by_tool_call_id) == ("root", "spawn-1")
    root_calls = [call.response_id for call in invocations["root"].model_calls]
    tools = [(tool.invocation_id, tool.tool_call_id) for tool in _records(bundle, ToolCallObservation)]
    compactions = [record.invocation_id for record in _records(bundle, ContextCompactionObservation)]
    if root_readable:
        assert root_calls == ["response-exec-1", "response-spawn-1", "response-spawn-2"]
        assert tools == [("root", "exec-1"), ("root", "spawn-1"), ("root", "spawn-2")]
        assert compactions == ["root"]
    else:
        assert (root_calls, tools, compactions) == ([], [], [])


@pytest.mark.parametrize("child_ran", [False, True])
def test_a_failed_spawn_whose_reserved_session_stays_in_the_store_reports_no_sub_agent(child_ran) -> None:
    # OpenClaw wrote the sub-agent's session before the spawn failed, and could not remove it afterwards.
    failed = {"status": "error", "childSessionKey": "reserved", "error": "could not prepare the fork"}
    root_events = _spawn_events("spawn-1", 1, failed)
    child_events = [{"type": "session", "id": "reserved-session"}]
    if child_ran:
        child_events.append(
            {
                "type": "message",
                "id": "entry-9",
                "message": {"role": "assistant", "responseId": "child-response", "content": []},
            }
        )

    bundle = build_openclaw_observation_tree([("root", None, [], root_events), ("reserved", "root", [], child_events)])

    invocations = _records(bundle, AgentInvocation)
    if child_ran:
        # Its own transcript shows that it ran, whatever the spawn result says.
        assert [(record.invocation_id, record.spawned_by_tool_call_id) for record in invocations] == [
            ("root", None),
            ("reserved", "spawn-1"),
        ]
    else:
        assert [record.invocation_id for record in invocations] == ["root"]
        assert not [gap for gap in bundle.gaps if gap.invocation_id == "reserved"]


@pytest.mark.parametrize(
    ("tool", "result"),
    [
        # A spawn that failed after OpenClaw reserved the sub-agent's session key.
        ("sessions_spawn", {"status": "error", "childSessionKey": "never-ran", "error": "could not fork"}),
        # Another tool whose output is JSON with the same field.
        ("exec", {"status": "accepted", "childSessionKey": "never-ran"}),
    ],
)
def test_only_an_accepted_sessions_spawn_result_reports_a_sub_agent_missing_from_the_store(tool, result) -> None:
    events = _spawn_events("call-1", 1, result, tool=tool)

    bundle = build_openclaw_observation_tree([("root", None, [], events)])

    assert [record.invocation_id for record in _records(bundle, AgentInvocation)] == ["root"]
    assert not [gap for gap in bundle.gaps if gap.invocation_id == "never-ran"]


def test_a_captured_usage_total_keeps_the_usage_gap_of_a_sub_agent_missing_from_the_store() -> None:
    from nemo_gym.trajectory import ModelCallRecord, ObservationGap
    from responses_api_agents.openclaw_agent.observability import reconcile_openclaw_calls

    model = ModelServerRef(type="responses_api_models", name="model")
    bundle = build_openclaw_observation_tree(_subagent_tree()[:1], model_ref=model, capture_correlated=True)
    # The rollout's own gap, as the transcript's usage counters leave it.
    bundle.gaps.append(ObservationGap(code="model_call_usage_unavailable", detail="Incomplete usage counters"))
    calls = [
        ModelCallRecord(
            model_call_id=f"{name}-call",
            client_session_id="root",
            call_index=index,
            response_id=f"{name}-response",
            model_ref=model,
            status_code=200,
            tokens_in=2,
            tokens_out=1,
            tokens_total=3,
        )
        for index, name in enumerate(["root", "removed-child"])
    ]

    result, usage = reconcile_openclaw_calls(bundle, calls)

    # Capture measured both calls, so the rollout's total is known; the removed sub-agent's share of it is not.
    assert usage.total_tokens == 6
    assert [(gap.invocation_id, gap.detail) for gap in result.gaps if gap.code == "model_call_usage_unavailable"] == [
        ("agent:main:subagent:child", "sessions_spawn accepted it; its session was not found")
    ]
