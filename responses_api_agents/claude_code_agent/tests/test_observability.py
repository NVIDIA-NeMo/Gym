# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models import (
    BaseResponsesAPIModelConfig,
    CaptureStore,
    ModelCallCaptureConfig,
    SimpleResponsesAPIModel,
    install_model_call_capture,
    start_model_execution,
)
from nemo_gym.rollouts import (
    await_model_call_capture_quiescence,
    merge_model_call_capture_into_record,
    read_model_call_records,
)
from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRecord,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
    join_agent_model_calls,
)
from responses_api_agents.claude_code_agent.app import ClaudeCodeAgent, ClaudeCodeAgentConfig
from responses_api_agents.claude_code_agent.observability import (
    associate_claude_code_compaction_calls,
    associate_claude_code_error_calls,
    captured_claude_code_usage,
    extract_claude_code_observations,
    read_transcripts,
)
from responses_api_agents.claude_code_agent.sandbox import ClaudeCodeArtifacts, ClaudeCodeSandboxSession


MODEL_REF = ModelServerRef(type="responses_api_models", name="policy")
T = TypeVar("T")


def _records(bundle: AgentObservationBundle, record_type: type[T]) -> list[T]:
    return [record for record in bundle.records if isinstance(record, record_type)]


def _write(path: Path, *events: dict | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(event if isinstance(event, str) else json.dumps(event) for event in events))


def _event(
    session: str,
    role: str,
    timestamp: str,
    content: str | list[dict],
    *,
    agent: str | None = None,
    message_id: str | None = None,
    message_extra: dict | None = None,
    **extra: object,
) -> dict:
    message = {"role": role, "content": content, **(message_extra or {})}
    if message_id:
        message["id"] = message_id
    event = {
        "type": role,
        "sessionId": session,
        "timestamp": timestamp,
        "message": message,
        **extra,
    }
    if agent:
        event["agentId"] = agent
    return event


def _assistant(session: str, timestamp: str, message_id: str, *content: dict, agent: str | None = None) -> dict:
    return _event(
        session,
        "assistant",
        timestamp,
        list(content),
        agent=agent,
        message_id=message_id,
        uuid=f"{message_id}-event",
    )


def _tool_result(
    session: str,
    timestamp: str,
    tool_call_id: str,
    *,
    agent: str | None = None,
    child_id: str | None = None,
    status: str = "completed",
    is_error: bool = False,
) -> dict:
    content = [{"type": "tool_result", "tool_use_id": tool_call_id, "content": "result", "is_error": is_error}]
    event = _event(session, "user", timestamp, content, agent=agent, uuid=f"{tool_call_id}-result")
    if child_id is not None:
        event["toolUseResult"] = {"agentId": child_id, "status": status}
    return event


def test_extracts_nested_tree_model_refs_and_parallel_tool_timing(tmp_path: Path) -> None:
    session = "session-root"
    child = "agent-child"
    grandchild = "agent-grandchild"
    root = tmp_path / "projects" / "work" / f"{session}.jsonl"
    subagents = root.parent / session / "subagents"

    _write(
        root,
        _event(session, "user", "2026-07-22T10:00:00Z", "solve", uuid="root-user"),
        _assistant(
            session,
            "2026-07-22T10:00:01Z",
            "msg-root",
            {"type": "thinking", "thinking": "plan", "signature": "sig"},
        ),
        _assistant(
            session,
            "2026-07-22T10:00:02Z",
            "msg-root",
            {"type": "tool_use", "id": "tool-fast", "name": "Read", "input": {"path": "a"}},
            {"type": "tool_use", "id": "tool-child", "name": "Agent", "input": {"prompt": "delegate"}},
        ),
        _tool_result(session, "2026-07-22T10:00:03Z", "tool-fast"),
        _tool_result(
            session,
            "2026-07-22T10:00:05Z",
            "tool-child",
            child_id=child,
        ),
    )
    _write(
        subagents / f"{child}.jsonl",
        _event(session, "user", "2026-07-22T10:00:02.100Z", "child task", agent=child, uuid="child-user"),
        _assistant(
            session,
            "2026-07-22T10:00:03Z",
            "msg-child",
            {"type": "tool_use", "id": "tool-grandchild", "name": "Agent", "input": {}},
            agent=child,
        ),
        _tool_result(
            session,
            "2026-07-22T10:00:04Z",
            "tool-grandchild",
            agent=child,
            child_id=grandchild,
            status="timeout",
        ),
    )
    _write(
        subagents / f"{grandchild}.jsonl",
        _assistant(
            session,
            "2026-07-22T10:00:03.100Z",
            "msg-grandchild",
            {"type": "text", "text": "done"},
            agent=grandchild,
        ),
    )

    bundle = extract_claude_code_observations(
        tmp_path,
        model_ref=MODEL_REF,
        root_status="completed",
        root_duration_ms=5000,
    )

    invocations = {invocation.invocation_id: invocation for invocation in _records(bundle, AgentInvocation)}
    assert set(invocations) == {session, child, grandchild}
    root_invocation = invocations[session]
    child_invocation = invocations[child]
    grandchild_invocation = invocations[grandchild]
    assert root_invocation.status == "completed"
    assert root_invocation.duration_ms == 5000
    assert child_invocation.parent_invocation_id == session
    assert child_invocation.spawned_by_tool_call_id == "tool-child"
    assert grandchild_invocation.parent_invocation_id == child
    assert grandchild_invocation.spawned_by_tool_call_id == "tool-grandchild"
    assert grandchild_invocation.status == "incomplete"
    assert [reference.response_id for reference in root_invocation.model_calls] == ["msg-root"]
    assert [reference.response_id for reference in child_invocation.model_calls] == ["msg-child"]
    assert [reference.response_id for reference in grandchild_invocation.model_calls] == ["msg-grandchild"]
    assert all(
        reference.model_ref == MODEL_REF for invocation in invocations.values() for reference in invocation.model_calls
    )
    assert [item.type for item in root_invocation.conversation] == [
        "message",
        "reasoning",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert all(item.id is None for item in root_invocation.conversation if isinstance(item, NeMoGymFunctionCallOutput))
    [grandchild_result] = [
        item for item in child_invocation.conversation if isinstance(item, NeMoGymFunctionCallOutput)
    ]
    assert grandchild_result.status == "incomplete"

    timings = {tool.tool_call_id: tool for tool in _records(bundle, ToolCallObservation)}
    assert timings["tool-fast"].duration_ms == pytest.approx(1000)
    assert timings["tool-child"].duration_ms == pytest.approx(3000)
    assert timings["tool-grandchild"].duration_ms == pytest.approx(1000)
    assert timings["tool-grandchild"].status == "timeout"
    assert all(tool.timing_source == "artifact" for tool in timings.values())
    assert bundle.gaps == []


def test_extracts_explicit_compaction_markers(tmp_path: Path) -> None:
    _write(
        tmp_path / "projects" / "work" / "session.jsonl",
        _assistant("root", "2026-07-22T09:59:59Z", "msg-before", {"type": "text", "text": "before"}),
        _event(
            "root",
            "system",
            "2026-07-22T10:00:01Z",
            "",
            subtype="compact_boundary",
        ),
        _event(
            "root",
            "user",
            "bad-timestamp",
            "summary",
            isCompactSummary=True,
            compactMetadata={"tokensBefore": 1000, "tokensAfter": 200, "trigger": "auto"},
        ),
        _assistant("root", "2026-07-22T10:00:02Z", "msg-after", {"type": "text", "text": "after"}),
    )

    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)

    [compaction] = _records(bundle, ContextCompactionObservation)
    assert compaction.trigger == "automatic"
    assert compaction.tokens_before == 1000
    assert compaction.tokens_after == 200
    assert compaction.summary == "summary"
    assert compaction.outcome == "completed"
    assert compaction.observed_at == pytest.approx(1784714401)
    assert compaction.before_model_call.response_id == "msg-before"
    assert compaction.after_model_call.response_id == "msg-after"
    assert compaction.model_calls == []
    codes = {gap.code for gap in bundle.gaps}
    assert "compaction_model_call_reference_unavailable" in codes
    assert "compaction_timestamp_missing" not in codes


def test_compaction_metadata_does_not_assume_success(tmp_path: Path) -> None:
    _write(
        tmp_path / "projects" / "work" / "session.jsonl",
        _event(
            "root",
            "system",
            "2026-07-22T10:00:00Z",
            "",
            compact_metadata={"tokensBefore": 100, "tokensAfter": 80},
        ),
    )

    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)

    [compaction] = _records(bundle, ContextCompactionObservation)
    assert compaction.outcome == "unknown"
    assert "compaction_outcome_unavailable" in {gap.code for gap in bundle.gaps}


def test_malformed_and_incomplete_artifacts_produce_sanitized_gaps(tmp_path: Path) -> None:
    sentinel = "redacted-payload-line"
    _write(
        tmp_path / "projects" / "work" / "root.jsonl",
        f'{{"private":"{sentinel}"',
        _assistant(
            "root",
            "bad-timestamp",
            "msg-root",
            {"type": "tool_use", "id": "pending", "name": "Bash", "input": {}},
        ),
        _assistant(
            "root",
            "2026-07-22T10:00:05Z",
            "msg-later",
            {"type": "tool_use", "id": "reversed", "name": "Bash", "input": {}},
        ),
        _tool_result("root", "2026-07-22T09:59:59Z", "reversed"),
        _tool_result("root", "2026-07-22T10:00:03Z", "orphan"),
    )
    _write(
        tmp_path / "projects" / "work" / "subagents" / "agent-orphan.jsonl",
        _assistant(
            "root",
            "2026-07-22T10:00:01Z",
            "msg-orphan",
            {"type": "text", "text": "answer"},
            agent="agent-orphan",
        ),
    )

    bundle = extract_claude_code_observations(tmp_path)
    codes = {gap.code for gap in bundle.gaps}

    assert {
        "malformed_transcript_line",
        "subagent_parent_unavailable",
        "tool_result_missing",
        "tool_start_timestamp_missing",
        "tool_start_missing",
        "tool_timing_invalid",
    } <= codes
    invocations = {invocation.invocation_id: invocation for invocation in _records(bundle, AgentInvocation)}
    assert all(not invocation.model_calls for invocation in invocations.values())
    assert [item.type for item in invocations["root"].conversation] == [
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert sentinel not in bundle.model_dump_json()


def test_rejects_cyclic_subagent_parents(tmp_path: Path) -> None:
    _write(
        tmp_path / "projects" / "work" / "root.jsonl",
        _tool_result("root", "2026-07-22T10:00:00Z", "self", child_id="root"),
        _tool_result("root", "2026-07-22T10:00:01Z", "spawn", child_id="agent-a"),
        _tool_result(
            "root",
            "2026-07-22T10:00:02Z",
            "back-edge",
            agent="agent-a",
            child_id="root",
        ),
    )

    bundle = extract_claude_code_observations(tmp_path)
    invocations = {invocation.invocation_id: invocation for invocation in _records(bundle, AgentInvocation)}

    assert invocations["root"].parent_invocation_id is None
    assert invocations["agent-a"].parent_invocation_id == "root"
    assert [gap.code for gap in bundle.gaps].count("cyclic_subagent_parent") == 2


def test_ignores_non_transcript_jsonl_and_reports_no_usable_transcript(tmp_path: Path) -> None:
    _write(
        tmp_path / "skills" / "fixture.jsonl",
        _assistant("unrelated", "2026-07-22T10:00:00Z", "msg-unrelated", {"type": "text", "text": "x"}),
    )
    (tmp_path / "projects").mkdir()

    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)

    assert _records(bundle, AgentInvocation) == []
    assert "agent_transcript_unavailable" in {gap.code for gap in bundle.gaps}


def test_reports_missing_response_id_and_unsupported_content_blocks(tmp_path: Path) -> None:
    _write(
        tmp_path / "projects" / "work" / "session.jsonl",
        _event(
            "root",
            "assistant",
            "2026-07-22T10:00:00Z",
            [{"type": "image", "source": "omitted"}],
            uuid="assistant-event",
        ),
        _event(
            "root",
            "user",
            "2026-07-22T10:00:01Z",
            [{"type": "image", "source": "omitted"}],
            uuid="user-event",
        ),
    )

    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    codes = {gap.code for gap in bundle.gaps}

    assert "model_response_id_missing" in codes
    assert "unsupported_assistant_content_block" in codes
    assert "unsupported_user_content_block" in codes
    assert _records(bundle, AgentInvocation)[0].model_calls == []


def test_api_request_blob_record_is_no_event(tmp_path: Path) -> None:
    """Claude Code 2.1.312 records a message of a model request that no event holds as it was sent, here the tool
    result joined with its own text and an assistant message. The record has no id of an event or of a response."""
    session = "session"
    tool_use = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "true"}}
    result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "result"}
    request_messages = [
        {"role": "user", "content": [result, {"type": "text", "text": "Output token limit hit."}]},
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "I think."}, {"type": "text", "text": "x"}],
        },
    ]
    _write(
        tmp_path / "projects" / "work" / f"{session}.jsonl",
        _event(session, "user", "2026-07-22T10:00:00Z", "prompt", uuid="prompt"),
        _assistant(session, "2026-07-22T10:00:01Z", "msg-1", tool_use),
        _tool_result(session, "2026-07-22T10:00:02Z", "toolu_1"),
        *({"type": "api-request-blob", "sessionId": session, "hash": "0", "message": m} for m in request_messages),
        _assistant(session, "2026-07-22T10:00:03Z", "msg-2", {"type": "text", "text": "Done."}),
    )

    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)

    codes = {gap.code for gap in bundle.gaps}
    assert not codes & {
        "ambiguous_tool_artifact",
        "model_response_id_missing",
        "assistant_item_id_missing",
        "reasoning_item_id_missing",
    }
    [tool] = _records(bundle, ToolCallObservation)
    assert (tool.tool_call_id, tool.status) == ("toolu_1", "completed")
    [invocation] = _records(bundle, AgentInvocation)
    assert [reference.response_id for reference in invocation.model_calls] == ["msg-1", "msg-2"]


def _compaction_bundle() -> AgentObservationBundle:
    before = ModelCallRef(model_ref=MODEL_REF, response_id="msg-before")
    after = ModelCallRef(model_ref=MODEL_REF, response_id="msg-after")
    return AgentObservationBundle(
        source="claude_code",
        records=[
            AgentInvocation(invocation_id="root", model_calls=[before, after]),
            ContextCompactionObservation(
                invocation_id="root",
                outcome="completed",
                summary=(
                    "This session is being continued from a previous conversation that ran out of context. "
                    "The summary below covers the earlier portion of the conversation.\n\n"
                    "Summary:\nKeep this.\n\nRecent messages are preserved verbatim."
                ),
                before_model_call=before,
                after_model_call=after,
            ),
        ],
        gaps=[ObservationGap(code="compaction_model_call_reference_unavailable", invocation_id="root")],
    )


def _captured_call(call_id: str, response_id: str, *, compact: bool = False) -> dict:
    return {
        "model_call_id": call_id,
        "response_id": response_id,
        "dialect": "messages",
        "status_code": 200,
        "model_ref": MODEL_REF.model_dump(mode="json"),
        "request": {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Your task is to create a detailed summary of this conversation." if compact else "continue"
                    ),
                }
            ]
        },
        "response": {
            "id": response_id,
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "content": [
                {
                    "type": "text",
                    "text": ("<analysis>private</analysis><summary>Keep this.</summary>" if compact else "ok"),
                }
            ],
        },
    }


def _rollout_record(tmp_path: Path, *calls: dict) -> dict:
    store = CaptureStore(tmp_path)
    for call in calls:
        store.record("0-0", call)
    return {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "ng_agent_observations": _compaction_bundle().model_dump(mode="json"),
    }


def _agent(capture_dir: Path) -> ClaudeCodeAgent:
    return ClaudeCodeAgent(
        config=ClaudeCodeAgentConfig(
            name="claude", host="127.0.0.1", port=8080, entrypoint="app.py", model_server=MODEL_REF
        ),
        server_client=MagicMock(
            spec=ServerClient,
            global_config_dict={"observability_enabled": True, "model_call_capture_dir": str(capture_dir)},
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["local", "sandbox"])
async def test_adapter_associates_compaction_before_collection(tmp_path: Path, monkeypatch, execution: str) -> None:
    record = _rollout_record(
        tmp_path,
        _captured_call("call-before", "msg-before"),
        _captured_call("call-compact", "msg-compact", compact=True),
        _captured_call("call-after", "msg-after"),
    )
    summary = _records(_compaction_bundle(), ContextCompactionObservation)[0].summary
    transcript = tmp_path / "projects" / "work" / "session.jsonl"
    _write(
        transcript,
        _assistant("root", "2026-07-22T09:59:59Z", "msg-before", {"type": "text", "text": "before"}),
        _event("root", "system", "2026-07-22T10:00:00Z", "", subtype="compact_boundary"),
        _event("root", "user", "2026-07-22T10:00:01Z", summary, isCompactSummary=True),
        _assistant("root", "2026-07-22T10:00:02Z", "msg-after", {"type": "text", "text": "after"}),
    )
    instance = _agent(tmp_path)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Continue")
    if execution == "local":

        async def run(self, prompt, *, observation_collector, **kwargs):
            observation_collector(read_transcripts(tmp_path), {"status": "completed"})
            return [], "fixture", {}

        monkeypatch.setattr(ClaudeCodeAgent, "_run_claude_code", run)
        episode = await instance._create_episode(body, rollout_id="0-0")
        observations, response = episode.observations, episode.response
    else:
        archive_bytes = io.BytesIO()
        with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
            archive.add(transcript, arcname="projects/work/session.jsonl")
        artifacts = ClaudeCodeArtifacts(
            '{"type":"result","subtype":"success","is_error":false}', archive_bytes.getvalue()
        )
        state = ClaudeCodeSandboxSession(
            request=AgentSeedSessionRequest(
                agent_session_id="session",
                episode_id={"rollout_id": "0-0"},
                task_id={"taskset": "fixture", "task_id": "task"},
            ),
            runtime="/runtime",
            session=SimpleNamespace(session_dir="/tmp/session", workdir="/app", cleanup=None),
        )
        monkeypatch.setattr(ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=artifacts))
        monkeypatch.setattr(ClaudeCodeAgent, "_resolve_call_base_url", lambda *args: None)
        response = await instance._sandbox_response(state, body, prompt="Continue", system=None)
        observations = state.observations

    assert (response.usage.input_tokens, response.usage.output_tokens) == (30, 6)
    [compaction] = _records(observations, ContextCompactionObservation)
    assert [reference.model_call_id for reference in compaction.model_calls] == ["call-compact"]
    record["ng_agent_observations"] = observations.model_dump(mode="json")

    merge_model_call_capture_into_record(record, [tmp_path], include_payloads=True)

    observations = AgentObservationBundle.model_validate(record["ng_agent_observations"])
    [invocation] = _records(observations, AgentInvocation)
    [compaction] = _records(observations, ContextCompactionObservation)
    assert [reference.model_call_id for reference in invocation.model_calls] == [
        "call-before",
        "call-compact",
        "call-after",
    ]
    assert [reference.model_call_id for reference in compaction.model_calls] == ["call-compact"]
    assert "compaction_model_call_reference_unavailable" not in {gap.code for gap in observations.gaps}
    trajectory = _build_trajectory_record(record, record)
    assert [reference.model_call_id for turn in trajectory.turns for reference in turn.model_calls] == [
        "call-before",
        "call-after",
    ]
    assert record["ng_model_call_capture"]["metrics"]["tokens_in"] == 30


@pytest.mark.asyncio
async def test_compaction_resolver_failure_preserves_generic_model_call_join(tmp_path: Path) -> None:
    record = _rollout_record(
        tmp_path,
        _captured_call("call-before", "msg-before"),
        _captured_call("call-after", "msg-after"),
    )

    with patch(
        "responses_api_agents.claude_code_agent.app.read_available_model_call_records",
        side_effect=RuntimeError,
    ):
        observations = await _agent(tmp_path)._reconcile_captured_calls(_compaction_bundle(), rollout_id="0-0")
    record["ng_agent_observations"] = observations.model_dump(mode="json")
    merge_model_call_capture_into_record(record, [tmp_path])

    observations = AgentObservationBundle.model_validate(record["ng_agent_observations"])
    [invocation] = _records(observations, AgentInvocation)
    assert [reference.model_call_id for reference in invocation.model_calls] == ["call-before", "call-after"]
    assert "compaction_model_call_join_failed" in {gap.code for gap in observations.gaps}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["disabled", "missing", "other_rollout", "other_model"])
async def test_adapter_requires_its_own_capture(tmp_path: Path, case: str) -> None:
    instance = _agent(tmp_path)
    if case == "disabled":
        instance.server_client.global_config_dict = {}
    call = _captured_call("call-compact", "msg-compact", compact=True)
    if case == "other_model":
        call["model_ref"] = {"type": "responses_api_models", "name": "other"}
    if case != "missing":
        store = CaptureStore(tmp_path)
        for captured in (_captured_call("call-before", "msg-before"), call, _captured_call("call-after", "msg-after")):
            store.record("other" if case == "other_rollout" else "0-0", captured)
    bundle = _compaction_bundle()
    associated = await instance._reconcile_captured_calls(bundle, rollout_id="0-0")
    assert associated == bundle


@pytest.mark.asyncio
async def test_adapter_waits_for_claimed_capture_write(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path)
    store.mark_pending("0-0", "call-compact")

    async def finish_capture():
        await asyncio.sleep(0.01)
        for call in (
            _captured_call("call-before", "msg-before"),
            _captured_call("call-compact", "msg-compact", compact=True),
            _captured_call("call-after", "msg-after"),
        ):
            store.record("0-0", call)
        store.clear_pending("0-0", "call-compact")

    associated, _ = await asyncio.gather(
        _agent(tmp_path)._reconcile_captured_calls(_compaction_bundle(), rollout_id="0-0"), finish_capture()
    )
    [compaction] = _records(associated, ContextCompactionObservation)
    assert [reference.model_call_id for reference in compaction.model_calls] == ["call-compact"]


@pytest.mark.parametrize("separator", ["\n", "\n\n", "\nunexpected content\n"])
def test_compaction_matches_native_continuation_suffix(separator: str) -> None:
    bundle = _compaction_bundle()
    [compaction] = _records(bundle, ContextCompactionObservation)
    compaction.summary = (
        "This session is being continued from a previous conversation that ran out of context. "
        "The summary below covers the earlier portion of the conversation.\n\nSummary:\nKeep this."
        "\n\nIf you need specific details from before compaction "
        "(like exact code snippets, error messages, or content you generated), "
        "read the full transcript at: /config/projects/work/session.jsonl"
        + separator
        + "Continue the conversation from where it left off without asking the user "
        "any further questions. Resume directly — do not acknowledge the summary, do not recap "
        'what was happening, do not preface with "I\'ll continue" or similar. '
        "Pick up the last task as if the break never happened."
    )
    calls = [
        ModelCallRecord.model_validate(call | {"call_index": index})
        for index, call in enumerate(
            [
                _captured_call("call-before", "msg-before"),
                _captured_call("call-compact", "msg-compact", compact=True),
                _captured_call("call-after", "msg-after"),
            ]
        )
    ]
    associated = associate_claude_code_compaction_calls(bundle, calls)
    [compaction] = _records(associated, ContextCompactionObservation)
    assert [ref.model_call_id for ref in compaction.model_calls] == (
        [] if "unexpected content" in separator else ["call-compact"]
    )


# The text of a summary record of Claude Code 2.1.312, which kept the latest messages of the conversation.
SUMMARY_OF_2_1_312 = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The summary below covers the earlier portion of the conversation.\n\n"
    "<system-reminder>\n<tools-used-before-summary>Bash</tools-used-before-summary>\n</system-reminder>\n"
    "Summary:\nKeep this."
    "\n\nIf you need specific details from before compaction "
    "(like exact code snippets, error messages, or content you generated), "
    "read the full transcript at: /config/projects/work/session.jsonl"
    "\nContinue the conversation from where it left off without asking the user "
    "any further questions. Resume directly — do not acknowledge the summary, do not recap "
    'what was happening, do not preface with "I\'ll continue" or similar. '
    "Pick up the last task as if the break never happened."
    "\n\nThe messages after this summary are the most recent messages from before compaction, kept verbatim. "
    "The summary was written without seeing them, so something it says has not happened yet may already have "
    "happened in them."
)


@pytest.mark.parametrize("tools", ["Bash", "Bash, Read", "unexpected\ncontent"])
def test_compaction_matches_summary_record_of_claude_code_2_1_312(tools: str) -> None:
    """Claude Code 2.1.312 keeps the latest messages and summarizes the earlier ones. Its record names the tools
    used before the summary in front of the summary and ends with a sentence on the kept messages."""
    bundle = _compaction_bundle()
    [compaction] = _records(bundle, ContextCompactionObservation)
    compaction.summary = SUMMARY_OF_2_1_312.replace("Bash", tools)
    calls = [
        ModelCallRecord.model_validate(call | {"call_index": index})
        for index, call in enumerate(
            [
                _captured_call("call-before", "msg-before"),
                _captured_call("call-compact", "msg-compact", compact=True),
                _captured_call("call-after", "msg-after"),
            ]
        )
    ]
    associated = associate_claude_code_compaction_calls(bundle, calls)
    [compaction] = _records(associated, ContextCompactionObservation)
    assert [ref.model_call_id for ref in compaction.model_calls] == ([] if "\n" in tools else ["call-compact"])


def test_compaction_matches_summary_request_followed_by_a_system_note() -> None:
    """Claude Code can follow its instruction with a note of its own, such as one on a file that changed on disk,
    as a system message. The request is still the request for the summary."""
    summary_call = _captured_call("call-compact", "msg-compact", compact=True)
    summary_call["request"]["messages"].append({"role": "system", "content": "Note: a.py changed on disk."})
    calls = [
        ModelCallRecord.model_validate(call | {"call_index": index})
        for index, call in enumerate(
            [_captured_call("call-before", "msg-before"), summary_call, _captured_call("call-after", "msg-after")]
        )
    ]
    associated = associate_claude_code_compaction_calls(_compaction_bundle(), calls)
    [compaction] = _records(associated, ContextCompactionObservation)
    assert [ref.model_call_id for ref in compaction.model_calls] == ["call-compact"]
    assert not associated.gaps


def _kept_messages_transcript(tmp_path: Path, turns: int, session: str = "session") -> None:
    """Write the transcript of a conversation that Claude Code 2.1.312 compacted before its last model call.

    ``turns`` model calls precede the compaction. The ``compact_boundary`` record states the token counts. Two
    attachment records follow it, and then the summary record, each the child of the record before it. The ids
    of the records and of the replies of a session other than ``session`` end with its name.
    """
    end = "" if session == "session" else f"-{session}"
    link = {"sessionId": session, "timestamp": "2026-07-22T10:00:10Z"}
    kept = {"anchorUuid": f"s{end}"}
    metadata = {"trigger": "auto", "preTokens": 197000, "postTokens": 2400, "preservedSegment": kept}
    _write(
        tmp_path / "projects" / "work" / f"{session}.jsonl",
        _event(session, "user", "2026-07-22T10:00:00Z", "prompt", uuid=f"prompt{end}"),
        *(
            _assistant(session, f"2026-07-22T10:00:0{turn}Z", f"msg-{turn}{end}", {"type": "text", "text": "ok"})
            for turn in range(1, turns + 1)
        ),
        {"type": "system", "subtype": "compact_boundary", "uuid": f"b{end}", "compactMetadata": metadata} | link,
        {"type": "attachment", "uuid": f"a1{end}", "parentUuid": f"b{end}", "attachment": {"type": "session_context"}}
        | link,
        {"type": "attachment", "uuid": f"a2{end}", "parentUuid": f"a1{end}", "attachment": {"type": "date"}} | link,
        _event(session, "user", "2026-07-22T10:00:10Z", SUMMARY_OF_2_1_312, uuid=f"s{end}", parentUuid=f"a2{end}")
        | {"isCompactSummary": True},
        _assistant(session, "2026-07-22T10:00:20Z", f"msg-last{end}", {"type": "text", "text": "Done."}),
    )


def _capture(*calls: dict) -> list[ModelCallRecord]:
    """Return the records of captured calls in their order, each with 10 input tokens and 2 output tokens."""
    tokens = {"tokens_in": 10, "tokens_out": 2, "tokens_total": 12}
    return [ModelCallRecord.model_validate(call | tokens | {"call_index": index}) for index, call in enumerate(calls)]


def _stating_session(call: dict, session: object) -> dict:
    """Return the captured call with a request that states ``session`` as a request of Claude Code 2.1.312 does."""
    call["request"]["metadata"] = {"user_id": json.dumps({"device_id": "d", "session_id": session})}
    return call


def _unused_summary_call(call_id: str, block: dict, session: str | None = "session") -> dict:
    """Return a captured summary call whose answer is ``block``, which is not the persisted summary.

    Its request states ``session``, or no session for None.
    """
    call = _captured_call(call_id, f"msg-{call_id}", compact=True)
    if session is not None:
        _stating_session(call, session)
    return call | {"response": {"id": f"msg-{call_id}", "content": [block]}}


def test_summary_record_behind_attachments_joins_its_boundary_record(tmp_path: Path) -> None:
    """One compaction is one observation: the boundary record states its token counts and the summary record its
    summary, and the usage counts the summary call."""
    _kept_messages_transcript(tmp_path, turns=1)
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)

    [compaction] = _records(bundle, ContextCompactionObservation)
    assert (compaction.tokens_before, compaction.tokens_after, compaction.trigger) == (197000, 2400, "automatic")
    assert compaction.summary == SUMMARY_OF_2_1_312 and compaction.outcome == "completed"
    assert (compaction.before_model_call.response_id, compaction.after_model_call.response_id) == ("msg-1", "msg-last")

    calls = _capture(
        _captured_call("call-1", "msg-1"),
        _captured_call("call-summary", "msg-summary", compact=True),
        _captured_call("call-last", "msg-last"),
    )
    associated = associate_claude_code_compaction_calls(bundle, calls)

    [compaction] = _records(associated, ContextCompactionObservation)
    assert [reference.model_call_id for reference in compaction.model_calls] == ["call-summary"]
    assert "compaction_model_call_reference_unavailable" not in {gap.code for gap in associated.gaps}
    usage = captured_claude_code_usage(associated, calls)
    assert (usage.input_tokens, usage.output_tokens) == (30, 6)


REASONING_ALONE = {"type": "thinking", "thinking": "<summary>Keep this.</summary>"}
NO_SUMMARY_BLOCK = {"type": "text", "text": "The conversation so far, in plain words."}


@pytest.mark.parametrize(
    ("unused", "attempts", "block"),
    [(2, 2, REASONING_ALONE), (1, 2, REASONING_ALONE), (3, 2, REASONING_ALONE), (1, 0, NO_SUMMARY_BLOCK)],
    ids=["as many calls as failed attempts", "fewer calls", "more calls", "an answer without a summary block"],
)
def test_summary_calls_without_used_answer_are_invocation_calls(
    tmp_path: Path, unused: int, attempts: int, block: dict
) -> None:
    """Claude Code asks for a summary again after an answer of reasoning alone, which its events state as a failed
    attempt, and after an answer without a summary block. It writes no record for a call whose answer it did not
    use. The invocation names every such call, so the usage counts it, and the failed attempts take the calls
    where there are as many of both."""
    _kept_messages_transcript(tmp_path, turns=3)
    failed_attempts = [{"invocation_id": "session", "outcome": "failed"}] * attempts
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF, compaction_attempts=failed_attempts)
    calls = _capture(
        _captured_call("call-1", "msg-1"),
        *(_unused_summary_call(f"unused-{number}", block) for number in range(unused)),
        _captured_call("call-2", "msg-2"),
        _captured_call("call-3", "msg-3"),
        _captured_call("call-summary", "msg-summary", compact=True),
        _captured_call("call-last", "msg-last"),
    )

    associated = associate_claude_code_compaction_calls(bundle, calls)

    compactions = _records(associated, ContextCompactionObservation)
    of_the_failed = [
        [reference.model_call_id for reference in record.model_calls]
        for record in compactions
        if record.outcome == "failed"
    ]
    [completed] = [record for record in compactions if record.outcome == "completed"]
    [invocation] = _records(associated, AgentInvocation)
    names = [f"unused-{number}" for number in range(unused)]
    assert of_the_failed == ([[name] for name in names] if unused == attempts else [[]] * attempts)
    assert [reference.model_call_id for reference in completed.model_calls] == ["call-summary"]
    # In the order of the capture.
    assert [reference.model_call_id or reference.response_id for reference in invocation.model_calls] == [
        "msg-1",
        *names,
        "msg-2",
        "msg-3",
        "call-summary",
        "msg-last",
    ]
    usage = captured_claude_code_usage(associated, calls)
    assert (usage.input_tokens, usage.output_tokens) == (10 * len(calls), 2 * len(calls))


def test_summary_record_behind_message_joins_no_earlier_boundary_record(tmp_path: Path) -> None:
    """The search for the boundary record of a summary ends at a record that holds a message. A summary record
    without a boundary record of its own, behind a later message, is a compaction of its own."""
    _kept_messages_transcript(tmp_path, turns=1)
    transcript = tmp_path / "projects" / "work" / "session.jsonl"
    later_summary = SUMMARY_OF_2_1_312.replace("Keep this.", "Keep that.")
    last = _assistant("session", "2026-07-22T10:00:20Z", "msg-last", {"type": "text", "text": "Done."})
    _write(
        transcript,
        *transcript.read_text().splitlines()[:-1],
        last | {"parentUuid": "s"},
        _event("session", "user", "2026-07-22T10:00:30Z", later_summary, uuid="s2", parentUuid=last["uuid"])
        | {"isCompactSummary": True},
    )

    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)

    first, second = _records(bundle, ContextCompactionObservation)
    assert (first.summary, first.tokens_before) == (SUMMARY_OF_2_1_312, 197000)
    assert (second.summary, second.tokens_before) == (later_summary, None)
    assert second.before_model_call.response_id == "msg-last"


def test_unused_summary_call_joins_neither_of_two_invocations(tmp_path: Path) -> None:
    """With a compaction in each of two invocations, nothing says which of them made a request for a summary whose
    answer was not used. No invocation names it, and the usage is not stated as a sum without it."""
    _kept_messages_transcript(tmp_path, turns=1)
    _kept_messages_transcript(tmp_path, turns=1, session="other")
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    calls = _capture(
        _captured_call("call-1", "msg-1"),
        _unused_summary_call("unused", REASONING_ALONE),
        _captured_call("call-summary", "msg-summary", compact=True),
        _captured_call("call-last", "msg-last"),
        _captured_call("call-1-other", "msg-1-other"),
        _captured_call("call-summary-other", "msg-summary-other", compact=True),
        _captured_call("call-last-other", "msg-last-other"),
    )

    associated = associate_claude_code_compaction_calls(bundle, calls)

    named = {
        invocation.invocation_id: [
            reference.model_call_id or reference.response_id for reference in invocation.model_calls
        ]
        for invocation in _records(associated, AgentInvocation)
    }
    assert named == {
        "session": ["msg-1", "call-summary", "msg-last"],
        "other": ["msg-1-other", "call-summary-other", "msg-last-other"],
    }
    assert captured_claude_code_usage(associated, calls) is None


@pytest.mark.parametrize("session_id", [None, "child"], ids=["no session id", "the session id of the subagent"])
def test_unused_summary_call_does_not_join_the_only_invocation_with_a_compaction(
    tmp_path: Path, session_id: str | None
) -> None:
    """With a subagent, the transcripts do not say which invocation made a request for a summary whose answer was
    not used. The root, the one invocation with a compaction, does not name the call, and the usage is not stated
    as a sum without it. The shared join gives the call to the subagent where the call carries its session id."""
    _kept_messages_transcript(tmp_path, turns=1)
    _write(
        tmp_path / "projects" / "work" / "session" / "subagents" / "agent-child.jsonl",
        _event("session", "user", "2026-07-22T10:00:02Z", "delegated", agent="child", uuid="child-user"),
        _assistant("session", "2026-07-22T10:00:03Z", "msg-child", {"type": "text", "text": "ok"}, agent="child"),
    )
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    calls = _capture(
        _captured_call("call-1", "msg-1"),
        _captured_call("call-child", "msg-child"),
        _unused_summary_call("unused", NO_SUMMARY_BLOCK) | {"client_session_id": session_id},
        _captured_call("call-summary", "msg-summary", compact=True),
        _captured_call("call-last", "msg-last"),
    )

    associated = associate_claude_code_compaction_calls(bundle, calls)

    named = {
        invocation.invocation_id: [
            reference.model_call_id or reference.response_id for reference in invocation.model_calls
        ]
        for invocation in _records(associated, AgentInvocation)
    }
    assert named == {"session": ["msg-1", "call-summary", "msg-last"], "child": ["msg-child"]}
    assert captured_claude_code_usage(associated, calls) is None
    joined = join_agent_model_calls(associated, calls)
    assert "model_call_reference_conflict" not in {gap.code for gap in joined.gaps}
    assert [
        invocation.invocation_id
        for invocation in _records(joined, AgentInvocation)
        if "unused" in {reference.model_call_id for reference in invocation.model_calls}
    ] == ([session_id] if session_id else [])


@pytest.mark.parametrize("stated", ["session", None], ids=["states its session", "states no session"])
@pytest.mark.parametrize("interleaved", [False, True], ids=["one after the other", "interleaved"])
def test_unused_summary_call_of_another_activation_joins_no_invocation_of_this_one(
    tmp_path: Path, stated: str | None, interleaved: bool
) -> None:
    """One capture holds the calls of every activation of a rollout. An activation names a request for a summary
    whose answer was not used only where the request states its session, so it names no call of the other
    activation, and the observations of the two together hold no call twice."""
    first = [
        _captured_call("call-1", "msg-1"),
        _unused_summary_call("unused", REASONING_ALONE, session=stated),
        _captured_call("call-summary", "msg-summary", compact=True),
        _captured_call("call-last", "msg-last"),
    ]
    second = [
        _captured_call("call-1-other", "msg-1-other"),
        _captured_call("call-summary-other", "msg-summary-other", compact=True),
        _captured_call("call-last-other", "msg-last-other"),
    ]
    calls = _capture(*([*first[:3], second[0], first[3], *second[1:]] if interleaved else first + second))
    bundles = []
    for session in ("session", "other"):
        _kept_messages_transcript(tmp_path / session, turns=1, session=session)
        bundle = extract_claude_code_observations(tmp_path / session, model_ref=MODEL_REF)
        bundles.append(associate_claude_code_compaction_calls(bundle, calls))

    named = {
        invocation.invocation_id: [
            reference.model_call_id or reference.response_id for reference in invocation.model_calls
        ]
        for bundle in bundles
        for invocation in _records(bundle, AgentInvocation)
    }
    assert named == {
        "session": ["msg-1", *(["unused"] if stated else []), "call-summary", "msg-last"],
        "other": ["msg-1-other", "call-summary-other", "msg-last-other"],
    }
    # For each activation the capture holds a summary call that it does not name and that states no session: the
    # other activation's.
    assert [captured_claude_code_usage(bundle, calls) for bundle in bundles] == [None, None]
    together = AgentObservationBundle(
        source="claude_code", records=[record for bundle in bundles for record in bundle.records]
    )
    assert "model_call_reference_conflict" not in {gap.code for gap in join_agent_model_calls(together, calls).gaps}


@pytest.mark.parametrize("other_compacts", [False, True], ids=["one compaction", "a compaction in each"])
def test_summary_call_that_states_another_activation_keeps_the_usage_reconciled(
    tmp_path: Path, other_compacts: bool
) -> None:
    """One capture holds the calls of every activation of a rollout. A summary call whose request states the session
    of the other activation is not a call that this activation fails to name, so the usage of each activation is
    the sum of its own calls."""
    _kept_messages_transcript(tmp_path / "session", turns=1)
    first = [
        _captured_call("call-1", "msg-1"),
        _captured_call("call-summary", "msg-summary", compact=True),
        _captured_call("call-last", "msg-last"),
    ]
    second = [_captured_call("call-1-other", "msg-1-other")]
    if other_compacts:
        _kept_messages_transcript(tmp_path / "other", turns=1, session="other")
        second += [
            _captured_call("call-summary-other", "msg-summary-other", compact=True),
            _captured_call("call-last-other", "msg-last-other"),
        ]
    else:
        _write(
            tmp_path / "other" / "projects" / "work" / "other.jsonl",
            _event("other", "user", "2026-07-22T10:00:00Z", "prompt", uuid="prompt-other"),
            _assistant("other", "2026-07-22T10:00:01Z", "msg-1-other", {"type": "text", "text": "ok"}),
        )
    calls = _capture(
        *(_stating_session(call, "session") for call in first),
        *(_stating_session(call, "other") for call in second),
    )

    usages = []
    for session in ("session", "other"):
        bundle = extract_claude_code_observations(tmp_path / session, model_ref=MODEL_REF)
        usages.append(captured_claude_code_usage(associate_claude_code_compaction_calls(bundle, calls), calls))

    assert [(usage.input_tokens, usage.output_tokens) for usage in usages] == [
        (10 * len(first), 2 * len(first)),
        (10 * len(second), 2 * len(second)),
    ]


@pytest.mark.parametrize("session_id", [123, "", ["session"]], ids=["a number", "empty", "a list"])
def test_summary_request_with_an_unusable_session_id_leaves_usage_unreconciled(
    tmp_path: Path, session_id: object
) -> None:
    """A session id that is empty or no string states no session. A request for a summary with such an id can be
    a request of this activation, so the sum over the named calls is not the usage."""
    _write(
        tmp_path / "projects" / "work" / "session.jsonl",
        _event("session", "user", "2026-07-22T10:00:00Z", "prompt", uuid="prompt"),
        _assistant("session", "2026-07-22T10:00:01Z", "msg-1", {"type": "text", "text": "ok"}),
    )
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    unnamed = _stating_session(_unused_summary_call("unused", NO_SUMMARY_BLOCK, session=None), session_id)
    calls = _capture(_captured_call("call-1", "msg-1"), unnamed)

    assert captured_claude_code_usage(associate_claude_code_compaction_calls(bundle, calls), calls) is None


@pytest.mark.parametrize("attempt", ["of another invocation", "with a call"])
def test_unused_summary_call_joins_only_an_attempt_of_the_invocation_that_names_no_call(attempt: str) -> None:
    """A request for a summary whose answer was not used becomes the call of a failed attempt only where the
    attempt belongs to the one invocation and names no call. A failed attempt of an invocation that the bundle
    does not hold takes none, and a failed attempt keeps the call that it names."""
    bundle = _compaction_bundle()
    [invocation] = _records(bundle, AgentInvocation)
    earlier = ModelCallRef(model_call_id="call-earlier")
    if attempt == "with a call":
        invocation.model_calls.insert(1, earlier)
        failed = ContextCompactionObservation(invocation_id="root", outcome="failed", model_calls=[earlier])
    else:
        failed = ContextCompactionObservation(invocation_id="other", outcome="failed")
    bundle.records.append(failed)
    calls = _capture(
        _captured_call("call-before", "msg-before"),
        *([_unused_summary_call("call-earlier", REASONING_ALONE, session="root")] if failed.model_calls else []),
        _unused_summary_call("unused", REASONING_ALONE, session="root"),
        _captured_call("call-compact", "msg-compact", compact=True),
        _captured_call("call-after", "msg-after"),
    )

    associated = associate_claude_code_compaction_calls(bundle, calls)

    [_, attempt_after] = _records(associated, ContextCompactionObservation)
    assert attempt_after.model_calls == failed.model_calls
    [invocation] = _records(associated, AgentInvocation)
    assert "unused" in [reference.model_call_id for reference in invocation.model_calls]


def test_summary_request_without_compaction_leaves_usage_unreconciled(tmp_path: Path) -> None:
    """A capture can hold a request for a summary where the transcript and the events state no compaction. No
    invocation names the call, so the sum over the named calls is not the usage."""
    _write(
        tmp_path / "projects" / "work" / "session.jsonl",
        _event("session", "user", "2026-07-22T10:00:00Z", "prompt", uuid="prompt"),
        _assistant("session", "2026-07-22T10:00:01Z", "msg-1", {"type": "text", "text": "ok"}),
    )
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    calls = _capture(_captured_call("call-1", "msg-1"), _unused_summary_call("unused", NO_SUMMARY_BLOCK))

    associated = associate_claude_code_compaction_calls(bundle, calls)

    [invocation] = _records(associated, AgentInvocation)
    assert [reference.response_id for reference in invocation.model_calls] == ["msg-1"]
    assert captured_claude_code_usage(associated, calls) is None
    assert captured_claude_code_usage(associated, calls[:1]).input_tokens == 10


def test_tool_result_quoting_summary_instruction_is_no_summary_request(tmp_path: Path) -> None:
    """Claude Code appends its instruction to the last user message as a text block, beside the tool results of
    that message. A tool result that quotes the instruction makes no summary call of an unowned call."""
    _kept_messages_transcript(tmp_path, turns=1)
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    instruction = "Your task is to create a detailed summary of this conversation."
    result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": instruction}]}
    quoting = _captured_call("call-quoting", "msg-quoting") | {
        "request": {"messages": [{"role": "user", "content": [result, {"type": "text", "text": "Go on."}]}]}
    }
    appended = _captured_call("call-summary", "msg-summary", compact=True) | {
        "request": {"messages": [{"role": "user", "content": [result, {"type": "text", "text": instruction}]}]}
    }
    calls = _capture(_captured_call("call-1", "msg-1"), quoting, appended, _captured_call("call-last", "msg-last"))

    associated = associate_claude_code_compaction_calls(bundle, calls)

    [compaction] = _records(associated, ContextCompactionObservation)
    [invocation] = _records(associated, AgentInvocation)
    assert [reference.model_call_id for reference in compaction.model_calls] == ["call-summary"]
    assert [reference.model_call_id or reference.response_id for reference in invocation.model_calls] == [
        "msg-1",
        "call-summary",
        "msg-last",
    ]
    usage = captured_claude_code_usage(associated, calls)
    assert (usage.input_tokens, usage.output_tokens) == (30, 6)


def test_compaction_without_summary_call_leaves_usage_unreconciled(tmp_path: Path) -> None:
    _kept_messages_transcript(tmp_path, turns=1)
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF)
    calls = _capture(_captured_call("call-1", "msg-1"), _captured_call("call-last", "msg-last"))

    associated = associate_claude_code_compaction_calls(bundle, calls)

    assert captured_claude_code_usage(associated, calls) is None
    assert "compaction_model_call_reference_unavailable" in {gap.code for gap in associated.gaps}


# The first event of a Messages stream and of a Chat Completions stream. Each states 10 input tokens and 2 output
# tokens.
MESSAGE_START = (
    "event: message_start\n"
    'data: {"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 2}}}\n\n'
)
CHAT_CHUNK = (
    'data: {"choices": [{"delta": {"content": "Keep"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\n\n'
)
ZERO_USAGE = {"input_tokens": 0, "output_tokens": 0}


def _truncated_answer(ending: str = "ends", first_event: str = MESSAGE_START) -> Callable[..., StreamingResponse]:
    """Return a handler that begins a stream with ``first_event`` and then cuts it as ``ending`` says.

    The stream ends there, sends an ``error`` event and ends, or raises.
    """

    def events():
        yield first_event
        if ending == "ends with an error event":
            yield 'event: error\ndata: {"type": "error"}\n\n'
        elif ending == "raises":
            raise RuntimeError("the stream failed")

    def answer(body: dict = Body()) -> StreamingResponse:
        return StreamingResponse(events(), media_type="text/event-stream")

    return answer


def _refused_with_an_http_error(body: dict = Body()) -> JSONResponse:
    """Refuse the request with HTTP 400 and an error object."""
    return JSONResponse({"type": "error", "error": {"type": "invalid_request_error"}}, status_code=400)


def _record_local_refusal(request: Request) -> None:
    """Record the execution facts of a call as ``vllm_model`` records them for a request that its backend refused
    for its length, where it does not pass the refusal on. They state the refusal as the error category of the
    call and ``local`` as the source of the response."""
    execution = start_model_execution(request, upstream_attempted=True)
    execution["error_category"] = "context_length_exceeded"
    execution.update(response_source="local", local_response_reason="context_length_exceeded")


def _refused_with_a_local_response(request: Request, body: dict = Body()) -> dict:
    """Answer a refused request as ``vllm_model`` does, with HTTP 200 and counts of zero."""
    _record_local_refusal(request)
    return {"content": [{"type": "text", "text": ""}], "usage": ZERO_USAGE}


def _refused_with_a_local_stream_that_raises(request: Request, body: dict = Body()) -> StreamingResponse:
    """Answer a refused request with a stream that states counts of zero in its first event and then raises."""
    _record_local_refusal(request)
    message_start = {"type": "message_start", "message": {"usage": ZERO_USAGE}}
    return _truncated_answer("raises", f"event: message_start\ndata: {json.dumps(message_start)}\n\n")(body)


def _answered_with_counts_of_zero(body: dict = Body()) -> dict:
    """Answer with a summary and counts of zero, which a model server writes where its answer states no usage."""
    return {"content": [{"type": "text", "text": "<summary>Other.</summary>"}], "usage": ZERO_USAGE}


def _summary_request(session: str | None) -> dict:
    """Return the body of a request for a summary that states ``session``, or no session for None."""
    call = _captured_call("unnamed", "msg-unnamed", compact=True)
    return (call if session is None else _stating_session(call, session))["request"]


def _capture_summary_request(
    capture_dir: Path, session: str | None, answer: Callable[..., object], path: str = "/v1/messages"
) -> ModelCallRecord:
    """Send a request for a summary through the capture middleware to ``answer``, the handler of ``path``.

    The capture writes the call to rollout ``0-0`` of ``capture_dir``, and its record is returned. The request
    states ``session``, or no session for None. ``answer`` reads the request body, as a model server does, so the
    record holds the request.
    """
    app = FastAPI()
    app.post(path)(answer)
    install_model_call_capture(
        app,
        ModelCallCaptureConfig(observability_enabled=True, model_call_capture_dir=capture_dir),
        model_server_name=MODEL_REF.name,
    )
    request = _summary_request(session)
    TestClient(app, raise_server_exceptions=False).post(f"/ng-rollout/0-0{path}", json=request)
    record = read_model_call_records(CaptureStore(capture_dir), "0-0")[-1]
    assert record.request == request
    return record


SUMMARY_TEXT = "<summary>Keep this.</summary>"


class _ModelWithoutUsage(SimpleResponsesAPIModel):
    """A model server whose backend answers a request with ``SUMMARY_TEXT`` and states no usage.

    It records the answer as ``vllm_model`` records an answer of its backend, with the ``response_source``
    ``upstream``.
    """

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        execution = start_model_execution(request, upstream_attempted=True)
        execution["response_source"] = "upstream"
        text = {"type": "output_text", "text": SUMMARY_TEXT, "annotations": []}
        message = {"type": "message", "id": "item", "role": "assistant", "status": "completed", "content": [text]}
        return NeMoGymResponse(
            id="msg-unnamed",
            created_at=0,
            model="model",
            object="response",
            output=[message],
            tool_choice="auto",
            parallel_tool_calls=True,
            tools=[],
        )

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        raise NotImplementedError


async def _disconnect_after_summary_text(
    capture_dir: Path, session: str | None, *, with_cancellation: bool
) -> ModelCallRecord:
    """Send a streamed request for a summary to ``_ModelWithoutUsage`` and disconnect after the summary's text.

    The request passes the capture middleware and the Messages handler of the model server, which converts the
    answer of the backend and streams it. The client disconnects on the event that holds the text, before the
    events that end the message. ``with_cancellation`` adds the exception middleware and the cancellation
    middleware as ``run_webserver`` adds them to every server that it starts. The cancellation middleware then
    receives the disconnect and cancels the request. Without it the streaming response receives the disconnect
    and ends the stream. The capture writes the call to rollout ``0-0`` of ``capture_dir``, and its record is
    returned. The request states ``session``, or no session for None.
    """
    server = _ModelWithoutUsage(
        config=BaseResponsesAPIModelConfig(name=MODEL_REF.name, host="127.0.0.1", port=8081, entrypoint="app.py"),
        server_client=MagicMock(
            spec=ServerClient,
            global_config_dict={"observability_enabled": True, "model_call_capture_dir": str(capture_dir)},
        ),
    )
    request = _summary_request(session) | {"stream": True}
    received: asyncio.Queue[dict] = asyncio.Queue()
    await received.put({"type": "http.request", "body": json.dumps(request).encode()})

    async def send(message: dict) -> None:
        # The client disconnects on the event that holds the text and reads no later event.
        if b"text_delta" in message.get("body", b""):
            await received.put({"type": "http.disconnect"})
            await asyncio.Event().wait()

    # uvicorn states version 2.3 of the ASGI HTTP specification. Under that version a streaming response ends its
    # stream on a disconnect that it receives.
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": "/ng-rollout/0-0/v1/messages",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    app = server.setup_webserver()
    if with_cancellation:
        # In the order of run_webserver, so that the cancellation middleware is outermost.
        server.setup_exception_middleware(app)
        server.setup_cancellation_middleware(app)
    # Bounded, because a stream that the disconnect did not stop would wait in ``send`` without end.
    await asyncio.wait_for(app(scope, received.get, send), 5)
    # The capture can write a cancelled call after the request has ended.
    assert await await_model_call_capture_quiescence("0-0", [capture_dir])
    record = read_model_call_records(CaptureStore(capture_dir), "0-0")[-1]
    assert record.request == request
    return record


def _facts(call: ModelCallRecord) -> tuple:
    """Return the record's dialect, status, error category, input and output token counts, and response source."""
    return call.dialect, call.status_code, call.error_category, call.tokens_in, call.tokens_out, call.response_source


async def _episode_with_compaction_attempt(tmp_path: Path, monkeypatch, outcome: str) -> AgentEpisode:
    """Return the agent's episode of a run with two model calls and one compaction attempt of ``outcome``.

    The transcript names the calls ``msg-1`` and ``msg-2`` of the session ``session``, and Claude Code counts 100
    input tokens and 7 output tokens. The agent reads the capture of rollout ``0-0`` in ``tmp_path``.
    """
    _write(
        tmp_path / "projects" / "work" / "session.jsonl",
        _event("session", "user", "2026-07-22T10:00:00Z", "prompt", uuid="prompt"),
        _assistant("session", "2026-07-22T10:00:01Z", "msg-1", {"type": "text", "text": "ok"}),
        _assistant("session", "2026-07-22T10:00:02Z", "msg-2", {"type": "text", "text": "ok"}),
    )
    attempts = [{"invocation_id": "session", "outcome": outcome}]

    async def run(self, prompt, *, observation_collector, **kwargs):
        observation_collector(read_transcripts(tmp_path), {"status": "completed", "compaction_attempts": attempts})
        return [], "fixture", {"input_tokens": 100, "output_tokens": 7}

    monkeypatch.setattr(ClaudeCodeAgent, "_run_claude_code", run)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Continue")
    return await _agent(tmp_path)._create_episode(body, rollout_id="0-0")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failed", "unknown"])
@pytest.mark.parametrize("stated", ["session", None], ids=["states its session", "states no session"])
@pytest.mark.parametrize(
    ("ending", "facts"),
    [
        ("ends", ("messages", 200, "stream_truncated", 10, 2, None)),
        ("ends with an error event", ("messages", 200, "upstream_error", 10, 2, None)),
        ("raises", ("messages", 200, "exception", None, None, None)),
    ],
    ids=["ends", "ends with an error event", "raises"],
)
async def test_truncated_summary_call_leaves_usage_unreconciled(
    tmp_path: Path, monkeypatch, outcome: str, stated: str | None, ending: str, facts: tuple
) -> None:
    """The model server began a successful answer to a request for a summary, and the stream of the answer was cut.
    The capture keeps the counts that the stream stated where it ended without ``message_stop`` or with an
    ``error`` event, and no count where it raised. No invocation names such a request. Where it states the session
    of the invocation, or no session, the sum over the named calls lacks its tokens, so the response keeps Claude
    Code's count."""
    store = CaptureStore(tmp_path)
    store.record("0-0", _captured_call("call-1", "msg-1"))
    assert _facts(_capture_summary_request(tmp_path, stated, _truncated_answer(ending))) == facts
    store.record("0-0", _captured_call("call-2", "msg-2"))

    episode = await _episode_with_compaction_attempt(tmp_path, monkeypatch, outcome)

    [invocation] = _records(episode.observations, AgentInvocation)
    assert [reference.response_id for reference in invocation.model_calls] == ["msg-1", "msg-2"]
    assert captured_claude_code_usage(episode.observations, read_model_call_records(store, "0-0")) is None
    assert (episode.response.usage.input_tokens, episode.response.usage.output_tokens) == (100, 7)
    assert "model_usage_reconciliation_unavailable" in {gap.code for gap in episode.observations.gaps}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failed", "unknown"])
@pytest.mark.parametrize("stated", ["session", None], ids=["states its session", "states no session"])
@pytest.mark.parametrize(
    ("with_cancellation", "facts"),
    [
        (True, ("messages", 200, "cancelled", None, None, "upstream")),
        (False, ("messages", 200, "stream_truncated", 0, 0, "upstream")),
    ],
    ids=["with the cancellation middleware", "without the cancellation middleware"],
)
async def test_disconnected_summary_call_leaves_usage_unreconciled(
    tmp_path: Path, monkeypatch, outcome: str, stated: str | None, with_cancellation: bool, facts: tuple
) -> None:
    """The backend of the model server generated the text of a summary and stated no usage, and the client left
    before the stream of the answer ended. A model server that ``run_webserver`` starts has the cancellation
    middleware, so the request is cancelled and the record of the call holds no token count. An app without that
    middleware ends the stream, and the record holds the counts of zero that the model server writes where its
    backend states no usage. The request used tokens in both cases. No invocation names it, so the sum over the
    named calls lacks its tokens and the response keeps Claude Code's count."""
    store = CaptureStore(tmp_path)
    store.record("0-0", _captured_call("call-1", "msg-1"))
    record = await _disconnect_after_summary_text(tmp_path, stated, with_cancellation=with_cancellation)
    assert _facts(record) == facts
    assert SUMMARY_TEXT in record.response_raw
    store.record("0-0", _captured_call("call-2", "msg-2"))

    episode = await _episode_with_compaction_attempt(tmp_path, monkeypatch, outcome)

    [invocation] = _records(episode.observations, AgentInvocation)
    assert [reference.response_id for reference in invocation.model_calls] == ["msg-1", "msg-2"]
    assert (episode.response.usage.input_tokens, episode.response.usage.output_tokens) == (100, 7)
    assert "model_usage_reconciliation_unavailable" in {gap.code for gap in episode.observations.gaps}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session", "path", "first_event", "dialect"),
    [("other", "/v1/messages", MESSAGE_START, "messages"), ("session", "/v1/chat/completions", CHAT_CHUNK, "chat")],
    ids=["of another activation", "to another API"],
)
async def test_truncated_call_of_another_activation_or_api_keeps_usage_reconciled(
    tmp_path: Path, monkeypatch, session: str, path: str, first_event: str, dialect: str
) -> None:
    """A truncated call leaves the sum over the named calls complete in two cases. In the first the request for a
    summary states the session of another activation. In the second the request holds the summary instruction and
    is a request to the Chat Completions API, which Claude Code does not call."""
    store = CaptureStore(tmp_path)
    store.record("0-0", _captured_call("call-1", "msg-1"))
    record = _capture_summary_request(tmp_path, session, _truncated_answer(first_event=first_event), path)
    assert _facts(record) == (dialect, 200, "stream_truncated", 10, 2, None)
    store.record("0-0", _captured_call("call-2", "msg-2"))

    episode = await _episode_with_compaction_attempt(tmp_path, monkeypatch, "failed")

    assert (episode.response.usage.input_tokens, episode.response.usage.output_tokens) == (20, 4)
    assert "model_usage_reconciliation_unavailable" not in {gap.code for gap in episode.observations.gaps}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "facts"),
    [
        (_refused_with_an_http_error, ("messages", 400, "client_error", None, None, None)),
        (_refused_with_a_local_response, ("messages", 200, "context_length_exceeded", 0, 0, "local")),
        (_refused_with_a_local_stream_that_raises, ("messages", 200, "context_length_exceeded", None, None, "local")),
    ],
    ids=["an HTTP error", "HTTP 200 and a local response", "a local response whose stream raises"],
)
async def test_refused_summary_request_keeps_usage_reconciled(
    tmp_path: Path, monkeypatch, answer: Callable[..., object], facts: tuple
) -> None:
    """A refused request for a summary used no token, so the usage is the sum of the two calls that the invocation
    names. The model server began no successful answer where it refused with an HTTP error. Where it answered the
    refusal itself, the record states ``local`` as the source of the response. It states that also where the
    stream of the answer raised, so that the capture read no count."""
    store = CaptureStore(tmp_path)
    store.record("0-0", _captured_call("call-1", "msg-1"))
    assert _facts(_capture_summary_request(tmp_path, "session", answer)) == facts
    store.record("0-0", _captured_call("call-2", "msg-2"))

    episode = await _episode_with_compaction_attempt(tmp_path, monkeypatch, "failed")

    assert (episode.response.usage.input_tokens, episode.response.usage.output_tokens) == (20, 4)
    assert "model_usage_reconciliation_unavailable" not in {gap.code for gap in episode.observations.gaps}


@pytest.mark.asyncio
async def test_answered_summary_request_with_counts_of_zero_leaves_usage_unreconciled(
    tmp_path: Path, monkeypatch
) -> None:
    """An answered request for a summary used tokens whatever its record counts. No invocation names one that
    states no session, so the sum over the named calls is not the usage."""
    store = CaptureStore(tmp_path)
    store.record("0-0", _captured_call("call-1", "msg-1"))
    record = _capture_summary_request(tmp_path, None, _answered_with_counts_of_zero)
    assert _facts(record) == ("messages", 200, None, 0, 0, None)
    store.record("0-0", _captured_call("call-2", "msg-2"))

    episode = await _episode_with_compaction_attempt(tmp_path, monkeypatch, "failed")

    assert (episode.response.usage.input_tokens, episode.response.usage.output_tokens) == (100, 7)
    assert "model_usage_reconciliation_unavailable" in {gap.code for gap in episode.observations.gaps}


def test_compaction_call_correlation_rejects_ambiguous_matches() -> None:
    calls = [
        ModelCallRecord.model_validate(_captured_call("call-before", "msg-before") | {"call_index": 0}),
        ModelCallRecord.model_validate(_captured_call("call-1", "msg-1", compact=True) | {"call_index": 1}),
        ModelCallRecord.model_validate(_captured_call("call-2", "msg-2", compact=True) | {"call_index": 2}),
        ModelCallRecord.model_validate(_captured_call("call-after", "msg-after") | {"call_index": 3}),
    ]

    associated = associate_claude_code_compaction_calls(_compaction_bundle(), calls)

    [compaction] = _records(associated, ContextCompactionObservation)
    assert compaction.model_calls == []
    assert "compaction_model_call_reference_unavailable" in {gap.code for gap in associated.gaps}
    assert "compaction_model_call_match_ambiguous" in {gap.code for gap in associated.gaps}


@pytest.mark.parametrize("case", ["marker_in_history", "failed_call", "outside_boundaries"])
def test_compaction_call_correlation_rejects_inexact_matches(case: str) -> None:
    calls = [
        ModelCallRecord.model_validate(_captured_call("call-before", "msg-before") | {"call_index": 0}),
        ModelCallRecord.model_validate(
            _captured_call("call-compact", "msg-compact", compact=True) | {"call_index": 1}
        ),
        ModelCallRecord.model_validate(_captured_call("call-after", "msg-after") | {"call_index": 2}),
    ]
    compact_call = calls[1]
    if case == "marker_in_history":
        compact_call.request["messages"].append({"role": "user", "content": "continue"})
    elif case == "failed_call":
        compact_call.status_code = 500
    else:
        compact_call.call_index = 3

    associated = associate_claude_code_compaction_calls(_compaction_bundle(), calls)

    [compaction] = _records(associated, ContextCompactionObservation)
    assert compaction.model_calls == []
    assert "compaction_model_call_reference_unavailable" in {gap.code for gap in associated.gaps}


@pytest.mark.parametrize("broken", [None, "missing", "ambiguous", "unknown_usage"])
def test_captured_usage_counts_owned_calls_once_including_cache(broken):
    from nemo_gym.trajectory import build_model_call_record

    exchanges = [
        _captured_call("call-before", "msg-before"),
        _captured_call("call-compact", "msg-compact", compact=True),
        _captured_call("call-after", "msg-after"),
        _captured_call("unrelated", "other"),
    ]
    for exchange in exchanges:
        exchange["response"]["usage"].update(cache_read_input_tokens=3, cache_creation_input_tokens=2)
    calls = [build_model_call_record(e, call_index=i) for i, e in enumerate(exchanges)]
    bundle = associate_claude_code_compaction_calls(_compaction_bundle(), calls)
    invocation = _records(bundle, AgentInvocation)[0]
    invocation.model_calls.append(invocation.model_calls[0].model_copy())
    if broken == "missing":
        calls.pop(0)
    elif broken == "ambiguous":
        calls.append(calls[0].model_copy())
    elif broken == "unknown_usage":
        calls[1].tokens_in = None
    usage = captured_claude_code_usage(bundle, calls)
    if broken:
        assert usage is None
    else:
        assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (45, 6, 51)
        assert usage.input_tokens_details.cached_tokens == 9
        assert usage.output_tokens_details.reasoning_tokens is None


@pytest.mark.parametrize(
    "mode", ["retry", "terminal", "other_session", "ambiguous", "child_session", "unknown_session"]
)
def test_failed_calls_need_retry_or_single_session_ownership(mode):
    good = ModelCallRecord.model_validate(_captured_call("good", "response") | {"call_index": 1})
    good.request["metadata"] = {"user_id": json.dumps({"session_id": "root"})}
    failed = good.model_copy(
        deep=True,
        update={
            "model_call_id": "failed",
            "response_id": None,
            "status_code": 429,
            "response": {"error": {"message": "retry"}},
        },
    )
    root = AgentInvocation(
        invocation_id="root",
        model_calls=(
            [ModelCallRef(model_call_id="good")] if mode in {"retry", "child_session", "unknown_session"} else []
        ),
    )
    bundle = AgentObservationBundle(source="claude_code", records=[root])
    if mode == "other_session":
        failed.request["metadata"]["user_id"] = json.dumps({"session_id": "elsewhere"})
    if mode in {"ambiguous", "child_session", "unknown_session"}:
        bundle.records.append(AgentInvocation(invocation_id="child", parent_invocation_id="root"))
    if mode in {"child_session", "unknown_session"}:
        good.client_session_id = "root"
        failed.client_session_id = "child" if mode == "child_session" else "unknown"
    associate_claude_code_error_calls(bundle, [failed, good])
    associate_claude_code_error_calls(bundle, [failed, good])
    assert sum(ref.model_call_id == "failed" for ref in root.model_calls) == int(mode in {"retry", "terminal"})
    assert failed.tokens_in is None and failed.tokens_out is None
    joined = join_agent_model_calls(bundle, [failed, good])
    owners = [
        record.invocation_id
        for record in joined.records
        if isinstance(record, AgentInvocation) and any(ref.model_call_id == "failed" for ref in record.model_calls)
    ]
    assert owners == (["root"] if mode in {"retry", "terminal"} else ["child"] if mode == "child_session" else [])
    assert "model_call_reference_conflict" not in {gap.code for gap in joined.gaps}


def test_synthetic_api_error_message_is_not_a_provider_response(tmp_path):
    event = _assistant("root", "2026-01-01T00:00:00Z", "synthetic", {"type": "text", "text": "API Error: 400"})
    event["isApiErrorMessage"] = True
    _write(tmp_path / "projects" / "work" / "root.jsonl", event)
    bundle = extract_claude_code_observations(tmp_path, model_ref=MODEL_REF, root_status="failed")
    [invocation] = _records(bundle, AgentInvocation)
    assert invocation.model_calls == []
    assert "API Error: 400" in str(invocation.conversation)
