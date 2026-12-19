# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gateway selects source-compatible parents and preserves root capture."""

import asyncio
from copy import deepcopy

import pytest

from nemo_gym.core.responses_api_types import NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.models.token_capture.external_capture import VLLMWorkerCaptureHandler
from nemo_gym.models.token_capture.lineage import FileLineageStore, InMemoryLineageStore
from nemo_gym.models.token_capture.records import ModelRef, ParentResolutionStatus
from nemo_gym.models.token_capture.replay import replay_context, summarize_replay
from nemo_gym.models.token_capture.sink import (
    CaptureContext,
    register_call_intent,
    reset_token_sink,
    resolve_parent,
    set_token_sink,
)
from nemo_gym.models.token_capture.staging.records import CaptureAdmission
from tests.unit_tests.models.test_external_capture_handlers import _staged_coords


@pytest.fixture(params=["memory", "file"])
def ledger(request, tmp_path):
    return InMemoryLineageStore() if request.param == "memory" else FileLineageStore(tmp_path)


async def _serve(
    ledger,
    call_id,
    items,
    *,
    ordinary=False,
    splice=False,
    started=None,
    finish=None,
    model="model",
    match_chat_tool_reasoning=False,
    match_hermes_parallel_tool_ids=False,
    mode="source_history",
    served_message=None,
    finish_reason="tool_calls",
    served_output=None,
    match_responses_reasoning=False,
    model_ref=None,
    cum_hash=None,
):
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id=call_id,
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode=mode,
        match_chat_tool_reasoning=match_chat_tool_reasoning,
        match_responses_reasoning=match_responses_reasoning,
        model_ref=model_ref,
        match_hermes_parallel_tool_ids=match_hermes_parallel_tool_ids,
    )
    token = set_token_sink(context)
    handler = VLLMWorkerCaptureHandler()
    try:
        await resolve_parent(items)
        candidate = context.capture_admission
        if candidate is None:
            return context, candidate
        await register_call_intent()
        if ordinary:
            context.parent_resolution_mode = "fingerprint"
            context.capture_admission = CaptureAdmission(
                **{
                    **candidate.model_dump(
                        exclude={"request_replay", "candidate_replay", "requires_empty_tool_content_equivalence"}
                    ),
                    "mode": "token_in",
                }
            )
        request_payload = {"model": model, "messages": items}
        wire_messages = deepcopy(items)
        handler.prepare_request(request_payload)
        assert request_payload["messages"] == wire_messages == context.request_items
        if started is not None:
            started.set()
        if finish is not None:
            await finish.wait()
        coords = dict(model_call_id=call_id, staging_key=f"rollout-1/{call_id}")
        if cum_hash is not None:
            coords["cumulative_hash"] = cum_hash
        if splice:
            coords.update(
                parent_call_id=candidate.parent_call_id, prev_len=candidate.prev_len, cum_len=candidate.prev_len + 3
            )
        handler.prepare_response({"ng_commit_coords": _staged_coords(**coords)})
        payload = {"id": f"response-{call_id}"}
        if served_output is not None:
            payload["output"] = served_output
        elif served_message is not None:
            payload["choices"] = [{"message": served_message, "finish_reason": finish_reason}]
        else:
            payload["output"] = [
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]}
            ]
        wire_payload = deepcopy(payload)
        await handler.finalize_response(payload)
        assert payload == wire_payload
        return context, candidate
    finally:
        reset_token_sink(token)


async def test_source_rewrite_roots_without_candidate_and_keeps_source_evidence(ledger):
    await _serve(ledger, "c1", [{"role": "user", "content": "old question"}])
    context, admission = await _serve(ledger, "c2", [{"role": "user", "content": "compacted summary"}])
    assert admission.mode == "text"
    assert admission.root_reason == "no_prefix_match"
    assert admission.parent_call_id is None
    assert admission.staging_chain == []
    assert context.committed
    manifest = await ledger.manifest("rollout-1")
    assert not manifest["failures"]
    first, second = manifest["records"]
    assert first["root_reason"] == "first_call"
    assert second["root_reason"] == "no_prefix_match"
    assert second["parent_call_id"] is None
    assert second["mode"] == "text"
    assert second["prev_len"] == 0
    assert second["replay"]["source_digest"] != first["replay"]["source_digest"]
    # A continuation must name only c2's new root.
    _, next_admission = await _serve(
        ledger,
        "c3",
        [
            {"role": "user", "content": "compacted summary"},
            {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            {"role": "user", "content": "continue"},
        ],
        splice=True,
    )
    assert next_admission.staging_chain == ["rollout-1/c2"]


_CHAT_PROMPT = [{"role": "user", "content": "Use a tool"}]


def _chat_tool_turn(content):
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "Read", "arguments": '{"path":"fixture","options":{"first":1,"second":2}}'},
            },
        ],
    }


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
@pytest.mark.parametrize(
    "change",
    [
        None,
        "argument_order",
        "empty_reasoning",
        "null_content",
        "omitted_content",
        "false_content",
        "number_content",
        "list_content",
        "object_content",
        "null_without_reasoning",
        "omitted_without_reasoning",
        "argument_value",
        "tool_name",
        "tool_id",
        "thinking",
        "aliases",
        "visible",
        "visible_match",
        "visible_changed",
        "nested_tags",
        "pre_opt_in",
    ],
)
async def test_chat_tool_reasoning_matches_only_equivalent_transitions(ledger, mode, change):
    visible = "I will read the file. " if change in ("visible_match", "visible_changed") else ""
    served = _chat_tool_turn(f"<think>Use the fixture. </think>{visible}")
    original = deepcopy(served)
    _, first = await _serve(
        ledger,
        "first",
        _CHAT_PROMPT,
        mode=mode,
        match_chat_tool_reasoning=change != "pre_opt_in",
        served_message=served,
    )
    assert first.mode == "text"
    assert served == original
    echo = {**_chat_tool_turn(visible), "reasoning_content": "Use the fixture. "}
    if change == "empty_reasoning":
        echo = {**deepcopy(served), "reasoning_content": ""}
    matches = change in (None, "empty_reasoning", "null_content", "omitted_content", "visible_match")
    if change in ("null_content", "null_without_reasoning"):
        echo["content"] = None
    if change in ("omitted_content", "omitted_without_reasoning"):
        echo.pop("content")
    if change in ("null_without_reasoning", "omitted_without_reasoning"):
        echo.pop("reasoning_content")
    if change in ("false_content", "number_content", "list_content", "object_content"):
        echo["content"] = {"false_content": False, "number_content": 0, "list_content": [], "object_content": {}}[
            change
        ]
    tool = echo["tool_calls"][0]
    if change == "argument_order":
        tool["function"]["arguments"] = '{"path":"fixture","options":{"second":2,"first":1}}'
    if change == "argument_value":
        tool["function"]["arguments"] = '{"path":"other","options":{"first":1,"second":2}}'
    if change == "tool_name":
        tool["function"]["name"] = "read"
    if change == "tool_id":
        tool["id"] = "call1"
    if change == "thinking":
        echo["reasoning_content"] = "Use the fixture."
    if change == "aliases":
        echo["reasoning"] = "An inconsistent alias"
    if change == "visible":
        echo["content"] = "A visible answer"
    if change == "visible_changed":
        echo["content"] = visible.rstrip()
    if change == "nested_tags":
        echo["reasoning_content"] = "<think>literal text</think>"
    # Parsed argument values and key order agree despite reserialization.
    if change is None:
        tool["function"]["arguments"] = '{ "path": "fixture", "options": {"first": 1, "second": 2} }'
    history = _CHAT_PROMPT + [echo, {"role": "tool", "tool_call_id": tool["id"], "content": "result"}]
    wire_history = deepcopy(history)
    if mode == "fingerprint" and change in ("false_content", "number_content", "object_content"):
        with pytest.raises(RuntimeError, match="ledger lineage resolution failed"):
            await _serve(ledger, "second", history, mode=mode, match_chat_tool_reasoning=True)
        assert history == wire_history
        return
    context, second = await _serve(
        ledger,
        "second",
        history,
        mode=mode,
        match_chat_tool_reasoning=True,
        served_message=served,
        splice=matches,
    )
    assert context.request_items == wire_history == history
    if matches:
        assert second.mode == ("candidate" if mode == "source_history" else "token_in")
        assert second.parent_call_id == "first"
        assert context.committed
    elif mode == "source_history":
        assert second.mode == "text" and second.parent_call_id is None
    else:
        assert second is None and context.parent_resolution.reason == "no_match"


@pytest.mark.parametrize("suffix_role", [None, "user", "developer"])
@pytest.mark.parametrize(
    "change",
    [
        None,
        "original_ids",
        "original_ids_reverse_results",
        "wrong_alias",
        "swapped_results",
        "missing_result",
        "extra_result",
        "reused_alias",
        "argument_order",
        "argument_value",
        "opt_out",
    ],
)
async def test_hermes_parallel_tool_id_replay_preserves_result_bindings(ledger, change, suffix_role):
    served = _chat_tool_turn("<think>Read both fixtures. </think>")
    first_tool = served["tool_calls"][0]
    first_tool["id"] = "chatcmpl-tool-afd263558a1b0e79"
    served["tool_calls"].append(
        {**first_tool, "id": "chatcmpl-tool-80ce354a7fccebf0", "function": {"name": "List", "arguments": "{}"}}
    )
    original = deepcopy(served)
    opt_in = change != "opt_out"
    options = {
        "mode": "fingerprint",
        "match_chat_tool_reasoning": True,
        "match_hermes_parallel_tool_ids": opt_in,
    }
    first_context, root = await _serve(ledger, "first", _CHAT_PROMPT, served_message=served, **options)
    assert root.mode == "text" and first_context.committed
    assert served == original

    echo = {**deepcopy(served), "content": "", "reasoning_content": "Read both fixtures. "}
    original_ids = change in ("original_ids", "original_ids_reverse_results")
    if not original_ids:
        echo["tool_calls"][0]["id"] = "call_47aae1fbcc99"
        echo["tool_calls"][1]["id"] = "call_5c5c1600476f"
    if change == "wrong_alias":
        echo["tool_calls"][0]["id"] = "call_000000000000"
    if change == "reused_alias":
        echo["tool_calls"][1]["id"] = echo["tool_calls"][0]["id"]
    if change == "argument_order":
        echo["tool_calls"][0]["function"]["arguments"] = '{"path":"fixture","options":{"second":2,"first":1}}'
    if change == "argument_value":
        echo["tool_calls"][0]["function"]["arguments"] = '{"path":"different","options":{"first":1,"second":2}}'
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": f"Result {index}"}
        for index, call in enumerate(echo["tool_calls"])
    ]
    if change == "original_ids_reverse_results":
        results.reverse()
    if change == "swapped_results":
        results[0]["tool_call_id"], results[1]["tool_call_id"] = results[1]["tool_call_id"], results[0]["tool_call_id"]
    if change == "missing_result":
        results.pop()
    history = _CHAT_PROMPT + [echo, *results]
    if suffix_role is not None:
        history.append({"role": suffix_role, "content": "continue"})
    if change == "extra_result":
        history.append(dict(results[0]))
    original_history = deepcopy(history)
    history = NeMoGymChatCompletionCreateParamsNonStreaming(messages=history).model_dump(exclude_none=True)["messages"]
    follow_up = _chat_tool_turn("<think>Check the result. </think>")
    matches = change is None or original_ids
    context, second = await _serve(ledger, "second", history, served_message=follow_up, splice=True, **options)
    assert context.request_items == original_history == history
    if not matches:
        assert second is None and context.parent_resolution.reason == "no_match"
        assert not context.committed
        assert len((await ledger.manifest("rollout-1"))["records"]) == 1
        return
    assert second.mode == "token_in" and second.parent_call_id == "first" and context.committed
    next_echo = {**_chat_tool_turn(""), "reasoning_content": "Check the result. "}
    next_history = history + [next_echo, {"role": "tool", "tool_call_id": "call-1", "content": "Confirmed"}]
    _, third = await _serve(ledger, "third", next_history, splice=True, **options)
    assert third.mode == "token_in" and third.parent_call_id == "second"


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
@pytest.mark.parametrize("content", ["", None, "omitted"])
async def test_equivalent_chat_tool_reasoning_leaves_conflicting_parents_ambiguous(ledger, mode, content):
    served = _chat_tool_turn("<think>Find the fixture</think>")
    for call, digest in [("first", "a" * 64), ("second", "b" * 64)]:
        await _serve(
            ledger,
            call,
            _CHAT_PROMPT,
            mode=mode,
            match_chat_tool_reasoning=True,
            served_message=served,
            cum_hash=digest,
        )
    echo = {**_chat_tool_turn(content), "reasoning_content": "Find the fixture"}
    if content == "omitted":
        echo.pop("content")
    history = _CHAT_PROMPT + [echo, {"role": "tool", "tool_call_id": "call-1", "content": "result"}]
    context, last = await _serve(ledger, "third", history, mode=mode, match_chat_tool_reasoning=True)
    if mode == "source_history":
        assert last.mode == "text" and last.root_reason == "ambiguous_candidate"
    else:
        assert last is None and context.parent_resolution.reason == "ambiguous"


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
@pytest.mark.parametrize("content", [None, "omitted"])
@pytest.mark.parametrize("change", [None, "visible", "thinking", "tool_id", "tool_name", "arguments", "ambiguous"])
async def test_nullable_reasoning_tool_content_in_retained_history(ledger, mode, content, change):
    served = _chat_tool_turn("<think>Find the fixture</think>")
    await _serve(ledger, "first", _CHAT_PROMPT, mode=mode, match_chat_tool_reasoning=True, served_message=served)
    echo = {**_chat_tool_turn(""), "reasoning_content": "Find the fixture"}
    history = _CHAT_PROMPT + [echo, {"role": "tool", "tool_call_id": "call-1", "content": "result"}]
    _, second = await _serve(ledger, "second", history, mode=mode, match_chat_tool_reasoning=True, splice=True)
    assert second.parent_call_id == "first"
    if change == "ambiguous":
        _, retry = await _serve(
            ledger,
            "retry",
            history,
            mode=mode,
            match_chat_tool_reasoning=True,
            splice=True,
            cum_hash="b" * 64,
        )
        assert retry.parent_call_id == "first"
    retained = deepcopy(history) + [
        {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "continue"},
    ]
    if content is None:
        retained[1]["content"] = None
    else:
        retained[1].pop("content")
    tool = retained[1]["tool_calls"][0]
    if change == "visible":
        retained[1]["content"] = "Changed visible text"
    elif change == "thinking":
        retained[1]["reasoning_content"] = "Find another fixture"
    elif change == "tool_id":
        tool["id"] = retained[2]["tool_call_id"] = "changed-call"
    elif change == "tool_name":
        tool["function"]["name"] = "Changed"
    elif change == "arguments":
        tool["function"]["arguments"] = '{"path":"other","options":{"first":1,"second":2}}'
    wire_history = deepcopy(retained)
    context, third = await _serve(
        ledger,
        "third",
        retained,
        mode=mode,
        match_chat_tool_reasoning=True,
        splice=change is None,
    )
    assert context.request_items == retained == wire_history
    assert history[1]["content"] == ""
    if change is None:
        assert third.mode == ("candidate" if mode == "source_history" else "token_in")
        assert third.parent_call_id == "second"
        assert third.staging_chain == ["rollout-1/first", "rollout-1/second"]
        assert context.committed
        assert not (await ledger.manifest("rollout-1"))["failures"]
    elif mode == "source_history":
        assert third.mode == "text" and third.parent_call_id is None
        assert third.root_reason == ("ambiguous_candidate" if change == "ambiguous" else "no_prefix_match")
    else:
        assert third is None
        assert context.parent_resolution.reason == ("ambiguous" if change == "ambiguous" else "no_match")


@pytest.mark.parametrize("role", ["system", "developer", "assistant", "user"])
async def test_root_reason_distinguishes_source_boundary_and_worker_decision(ledger, role):
    history = [{"role": "user", "content": "question"}]
    await _serve(ledger, "a", history)
    history += [
        {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": role, "content": "reminder"},
    ]
    _, admission = await _serve(ledger, "b", history)
    if role == "user":
        # A source candidate is only a proposal; the worker can start a root.
        assert admission.mode == "candidate" and admission.root_reason is None
    else:
        assert admission.mode == "text" and admission.root_reason == "non_user_suffix"
    manifest = await ledger.manifest("rollout-1")
    assert manifest["records"][-1]["root_reason"] == ("worker_rooted" if role == "user" else "non_user_suffix")
    assert manifest["records"][-1]["parent_call_id"] is None
    if isinstance(ledger, FileLineageStore):
        reopened = FileLineageStore(ledger._ledger_root)
        assert await reopened.manifest("rollout-1") == manifest
        await reopened.close()


async def test_render_change_root_reason_is_persisted(ledger):
    history = [{"role": "user", "content": "question"}]
    await _serve(ledger, "a", history)
    history += [
        {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "continue"},
    ]
    context, proposed = await _serve(ledger, "b", history, model="different")
    assert proposed.mode == "candidate"
    assert context.capture_admission.mode == "text"
    assert (await ledger.manifest("rollout-1"))["records"][-1]["root_reason"] == "render_options_changed"


async def test_ordinary_admission_still_rejects_different_worker_parent(ledger):
    await _serve(ledger, "c1", [{"role": "user", "content": "question"}])
    context, _ = await _serve(
        ledger,
        "c2",
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            {"role": "user", "content": "continue"},
        ],
        ordinary=True,
    )
    assert not context.committed
    assert (await ledger.manifest("rollout-1"))["failures"]


async def test_failed_capture_does_not_block_other_roots_or_healthy_continuations(ledger):
    await _serve(ledger, "accepted", [{"role": "user", "content": "question"}])
    await ledger.begin_call("rollout-1", "missing")
    await ledger.record_failure("rollout-1", "missing", "uncommitted_call")
    context, root = await _serve(ledger, "independent", [{"role": "user", "content": "other task"}])
    assert context.committed and root.mode == "text" and root.parent_call_id is None
    context, candidate = await _serve(
        ledger,
        "continuation",
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            {"role": "user", "content": "continue"},
        ],
        splice=True,
    )
    assert context.committed and candidate.parent_call_id == "accepted"
    assert candidate.staging_chain == ["rollout-1/accepted"]
    manifest = await ledger.manifest("rollout-1")
    assert manifest["pending_call_ids"] == ["missing"]
    assert [(failure["model_call_id"], failure["reason"]) for failure in manifest["failures"]] == [
        ("missing", "uncommitted_call")
    ]
    assert [record["model_call_id"] for record in manifest["records"]] == ["accepted", "independent", "continuation"]


def test_exposed_reasoning_survives_source_comparison():
    a = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "first"}]}]
    b = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "edited"}]}]
    assert replay_context(a) != replay_context(b)
    assert replay_context(a) != replay_context([])


def test_tool_argument_reserialization_is_qualified():
    a = {"type": "function_call", "name": "tool", "call_id": "call", "arguments": '{"x":1,"y":2}'}
    b = {**a, "arguments": '{ "y": 2, "x": 1 }'}
    assert replay_context([a]) == replay_context([b])
    assert replay_context([a]) != replay_context([{**a, "arguments": '{"x":2,"y":2}'}])
    assert summarize_replay(replay_context([a])) == summarize_replay(replay_context([b]))


def test_chat_tool_argument_reserialization_preserves_content_and_identity():
    def message(arguments, identity="call"):
        return {
            "role": "assistant",
            "tool_calls": [{"id": identity, "type": "function", "function": {"name": "tool", "arguments": arguments}}],
        }

    a = message('{"x":1,"y":2}')
    b = message('{ "y": 2, "x": 1 }')
    assert replay_context([a]) == replay_context([b])
    assert replay_context([a]) != replay_context([message('{"x":2,"y":2}')])
    assert replay_context([a]) != replay_context([message('{"x":1,"y":2}', "other")])
    assert replay_context([message('{"x":')]) != replay_context([message('{ "x":')])
    assert a["tool_calls"][0]["function"]["arguments"] == '{"x":1,"y":2}'


@pytest.mark.parametrize("tool_calls", [None, []])
def test_empty_chat_tool_calls_match_omission_without_mutating_source(tool_calls):
    message = {"role": "assistant", "content": "answer"}
    echoed = {**message, "tool_calls": tool_calls}
    assert replay_context([message]) == replay_context([echoed])
    assert summarize_replay(replay_context([message])) == summarize_replay(replay_context([echoed]))
    assert "tool_calls" in echoed and echoed["tool_calls"] == tool_calls


def test_nonempty_chat_tool_calls_and_nested_empty_arguments_remain_distinct():
    message = {"role": "assistant", "content": "answer"}
    call = {"id": "call", "type": "function", "function": {"name": "tool", "arguments": '{"tool_calls":[]}'}}
    with_call = {**message, "tool_calls": [call]}
    changed_arguments = {**call, "function": {**call["function"], "arguments": "{}"}}
    assert replay_context([message]) != replay_context([with_call])
    assert replay_context([with_call]) != replay_context([{**message, "tool_calls": [changed_arguments]}])


def test_summary_authenticates_order_roles_and_prefix_length():
    items = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
    context = replay_context(items)
    summary = summarize_replay(context)
    assert summary == summarize_replay(replay_context(items + [{"role": "user", "content": "next"}]), item_count=2)
    assert summary != summarize_replay(replay_context(list(reversed(items))))
    changed_role = context.model_copy(deep=True)
    changed_role.items[0].role = "tool"
    assert summary != summarize_replay(changed_role)
    assert summary != summarize_replay(context, item_count=1)
    for invalid_count in (-1, 3):
        with pytest.raises(ValueError, match="prefix length"):
            summarize_replay(context, item_count=invalid_count)


async def test_intent_is_atomic_and_unknown_ack_is_retained(ledger):
    await ledger.begin_call("rollout-1", "c1")
    manifest = await ledger.manifest("rollout-1")
    assert manifest["attempted_call_ids"] == ["c1"]
    assert manifest["pending_call_ids"] == ["c1"]
    await ledger.begin_call("rollout-1", "c2")
    with pytest.raises(ValueError, match="already registered"):
        await ledger.begin_call("rollout-1", "c2")
    await ledger.record_failure("rollout-1", "c1", "request_finished_without_staged_coordinates")
    await ledger.begin_call("rollout-1", "c3")
    manifest = await ledger.manifest("rollout-1")
    assert manifest["pending_call_ids"] == ["c1", "c2", "c3"]
    assert manifest["failures"][0]["model_call_id"] == "c1"


async def test_commit_resolves_its_intent(ledger):
    await ledger.begin_call("rollout-1", "c1")
    # The HTTP admission normally precedes begin_call; finish this already admitted call directly.
    from nemo_gym.models.token_capture.staging.records import CallRecord, CaptureLedgerCommit

    coords = _staged_coords(model_call_id="c1", staging_key="rollout-1/c1")
    fields = {name: value for name, value in coords.items() if name in CallRecord.model_fields}
    fields.update(
        mode="text",
        response_id="response-c1",
        replay=summarize_replay(replay_context([{"role": "user", "content": "hello"}], render_digest="a" * 64)),
    )
    await ledger.record(
        CaptureLedgerCommit(capture_key="rollout-1", record=CallRecord(**fields), request_items=[], response_items=[])
    )
    assert not (await ledger.manifest("rollout-1"))["pending_call_ids"]
    await ledger.begin_call("rollout-1", "c2")
    assert (await ledger.manifest("rollout-1"))["pending_call_ids"] == ["c2"]


@pytest.mark.parametrize("raced", [False, True])
async def test_selected_candidate_survives_an_unrelated_commit(ledger, raced):
    items = [{"role": "user", "content": "question"}]
    await _serve(ledger, "accepted", items)
    await _serve(ledger, "rejected", [{"role": "user", "content": "another branch"}])
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="next",
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode="source_history",
    )
    token = set_token_sink(context)
    try:
        await resolve_parent(
            items
            + [
                {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
                {"role": "user", "content": "next"},
            ]
        )
        assert context.capture_admission.parent_call_id == "accepted"
        assert context.capture_admission.staging_chain == ["rollout-1/accepted"]
        if raced:
            await _serve(ledger, "racing-commit", items)
        await register_call_intent()
        assert (await ledger.manifest("rollout-1"))["pending_call_ids"] == ["next"]
    finally:
        reset_token_sink(token)


async def test_candidate_lookup_is_scoped_to_this_attempt(ledger):
    await _serve(ledger, "accepted", [{"role": "user", "content": "question"}])
    context = CaptureContext(
        capture_key="other-attempt",
        model_call_id="next",
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode="source_history",
    )
    token = set_token_sink(context)
    try:
        await resolve_parent([{"role": "user", "content": "question"}])
        assert context.capture_admission.parent_call_id is None
        assert context.capture_admission.staging_chain == []
    finally:
        reset_token_sink(token)


@pytest.mark.parametrize("ambiguous", [False, True])
async def test_empty_tool_content_candidate_is_not_just_latest_call(ledger, ambiguous):
    history = [
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call", "type": "function", "function": {"name": "check", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call", "content": "checked"},
    ]
    await _serve(ledger, "accepted", history)
    await _serve(ledger, "other", history if ambiguous else [{"role": "user", "content": "other task"}])
    echoed = [
        history[0],
        {**history[1], "content": ""},
        history[2],
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "continue"},
    ]
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="next",
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode="source_history",
    )
    token = set_token_sink(context)
    try:
        await resolve_parent(echoed)
        if ambiguous:
            assert context.capture_admission.mode == "text"
            assert context.capture_admission.root_reason == "ambiguous_candidate"
            assert context.capture_admission.parent_call_id is None
            assert context.capture_admission.staging_chain == []
        else:
            assert context.capture_admission.parent_call_id == "accepted"
            assert context.capture_admission.requires_empty_tool_content_equivalence is True
    finally:
        reset_token_sink(token)


@pytest.mark.parametrize("first", ["b", "c"])
@pytest.mark.parametrize("splice", [False, True])
async def test_concurrent_calls_finish_after_admissions_close(ledger, first, splice):
    history = [{"role": "user", "content": "task"}]
    await _serve(ledger, "a", history)
    continuation = history + [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "continue"},
    ]
    # c either shares a or rewrites its context into a separate root.
    prompts = {"b": continuation, "c": continuation if splice else [{"role": "user", "content": "summary"}]}
    starts = {name: asyncio.Event() for name in prompts}
    finishes = {name: asyncio.Event() for name in prompts}
    tasks = {
        name: asyncio.create_task(
            _serve(ledger, name, prompt, splice=(name == "b" or splice), started=starts[name], finish=finishes[name])
        )
        for name, prompt in prompts.items()
    }
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in starts.values())), timeout=5)
        closed = await ledger.close_admissions("rollout-1")
        assert set(closed["pending_call_ids"]) == {"b", "c"}
        assert await ledger.close_admissions("rollout-1") == closed
        with pytest.raises(ValueError, match="closed"):
            await ledger.begin_call("rollout-1", "late")
        for name in (first, "c" if first == "b" else "b"):
            finishes[name].set()
            await tasks[name]
        manifest = await ledger.manifest("rollout-1")
        assert not manifest["pending_call_ids"] and not manifest["failures"]
        by_call = {r["model_call_id"]: r for r in manifest["records"]}
        assert by_call["b"]["parent_call_id"] == "a"
        assert by_call["b"]["cum_len"] == 6
        assert by_call["c"]["parent_call_id"] == ("a" if splice else None)
        assert [r["model_call_id"] for r in manifest["records"]][1] == first
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


async def test_continuation_rebuilds_full_staging_chain(ledger):
    history = [{"role": "user", "content": "task"}]
    await _serve(ledger, "a", history)
    for name, expected in (("b", ["rollout-1/a"]), ("c", ["rollout-1/a", "rollout-1/b"])):
        history += [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            {"role": "user", "content": "more"},
        ]
        _, candidate = await _serve(ledger, name, history, splice=True)
        assert candidate.staging_chain == expected


async def test_close_racing_begin_has_no_unaccounted_dispatch(ledger):
    # Use separate instances for the file store, as separate serving processes do.
    peer = FileLineageStore(ledger._ledger_root) if isinstance(ledger, FileLineageStore) else ledger
    for index in range(10):
        owner = f"race-{index}"
        begin, snapshot = await asyncio.gather(
            peer.begin_call(owner, "call"), ledger.close_admissions(owner), return_exceptions=True
        )
        assert isinstance(snapshot, dict)
        if isinstance(begin, ValueError):
            assert "closed" in str(begin)
            assert snapshot["attempted_call_ids"] == []
        else:
            assert begin is None
            assert snapshot["pending_call_ids"] == ["call"]
        with pytest.raises(ValueError, match="closed"):
            await peer.begin_call(owner, "late")


@pytest.mark.parametrize(
    "edit",
    [
        "exact",
        "null_empty",
        "empty_null",
        "empty_user",
        "empty_assistant",
        "empty_tool",
        "last_response",
        "question",
        "reasoning",
        "media",
        "shortened",
        "order",
        "no_suffix",
        "assistant_suffix",
        "tool_id",
        "arguments",
        "text",
        "whitespace",
        "render",
    ],
)
async def test_source_and_effective_options_choose_root_or_proven_candidate(ledger, edit):
    from copy import deepcopy

    history = [
        {"role": "user", "content": [{"type": "input_image", "image_url": "https://example.test/a.png"}]},
        {
            "role": "assistant",
            "content": None,
            "reasoning": "exposed reasoning",
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "tool", "arguments": '{"x":1}'}}],
        },
        {"role": "tool", "content": "observation", "tool_call_id": "call-1"},
    ]
    empty_index = {"empty_user": 0, "empty_assistant": 1, "empty_tool": 2}.get(edit)
    if empty_index is not None:
        history[empty_index]["content"] = None
        history[empty_index].pop("tool_calls", None)
    if edit == "empty_null":
        history[1]["content"] = ""
    await _serve(ledger, "a", history)
    current = deepcopy(history) + [
        {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
        {"role": "user", "content": "continue"},
    ]
    if edit == "null_empty":
        current[1]["content"] = ""
    elif edit == "empty_null":
        current[1]["content"] = None
    elif empty_index is not None:
        current[empty_index]["content"] = ""
    elif edit == "last_response":
        current[-2]["content"] = "changed answer"
    elif edit == "question":
        current[0]["content"] = "new question"
    elif edit == "reasoning":
        current[1].pop("reasoning")
    elif edit == "media":
        current[0]["content"][0]["image_url"] = "https://example.test/b.png"
    elif edit == "shortened":
        current = current[:1]
    elif edit == "order":
        current[:2] = reversed(current[:2])
    elif edit == "no_suffix":
        current.pop()
    elif edit == "assistant_suffix":
        current[-1]["role"] = "assistant"
    elif edit == "tool_id":
        current[1]["tool_calls"][0]["id"] = "other"
    elif edit == "arguments":
        current[1]["tool_calls"][0]["function"]["arguments"] = '{"x":2}'
    elif edit in ("text", "whitespace"):
        current[1]["content"] = "new text" if edit == "text" else " "
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="b",
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode="source_history",
    )
    token = set_token_sink(context)
    try:
        await resolve_parent(current)
        payload = VLLMWorkerCaptureHandler().prepare_request(
            {
                "model": "different" if edit == "render" else "model",
                "messages": current,
                "required_prefix_token_ids": [999],
            }
        )
        admission = context.capture_admission
        matched = edit in ("exact", "null_empty", "empty_null")
        assert admission.mode == ("candidate" if matched else "text")
        assert admission.root_reason == (
            None
            if matched
            else "render_options_changed"
            if edit == "render"
            else "non_user_suffix"
            if edit == "assistant_suffix"
            else "no_prefix_match"
        )
        assert admission.parent_call_id == ("a" if matched else None)
        assert admission.requires_empty_tool_content_equivalence == (
            (edit in ("null_empty", "empty_null")) if matched else None
        )
        assert admission.staging_chain == (["rollout-1/a"] if matched else [])
        assert context.parent_staging_chain == admission.staging_chain
        assert admission.request_replay.render_digest is not None
        assert "required_prefix_token_ids" not in payload
    finally:
        reset_token_sink(token)


@pytest.mark.parametrize("option", ["truncate_prompt_tokens", "continue_final_message"])
async def test_framework_direct_root_keeps_unsupported_option_guard(ledger, option):
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="root",
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode="source_history",
    )
    token = set_token_sink(context)
    try:
        await resolve_parent([{"role": "user", "content": "fresh"}])
        assert context.capture_admission.mode == "text"
        with pytest.raises(ValueError, match="without truncation or assistant prefill"):
            VLLMWorkerCaptureHandler().prepare_request({"model": "model", option: 1})
    finally:
        reset_token_sink(token)


@pytest.mark.parametrize("continuation", [False, True])
async def test_framework_ack_cannot_change_the_admitted_parent(ledger, continuation):
    items = [{"role": "user", "content": "question"}]
    await _serve(ledger, "a", items)
    if continuation:
        items += [
            {"role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
            {"role": "user", "content": "next"},
        ]
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="b",
        token_sink=None,
        lineage_store=ledger,
        external_staging=True,
        parent_resolution_mode="source_history",
    )
    token = set_token_sink(context)
    try:
        await resolve_parent(items)
        await register_call_intent()
        handler = VLLMWorkerCaptureHandler()
        handler.prepare_request({"model": "model", "messages": items})
        handler.prepare_response(
            {
                "ng_commit_coords": _staged_coords(
                    model_call_id="b",
                    parent_call_id="unrelated",
                    prev_len=3,
                    cum_len=6,
                    staging_key="rollout-1/b",
                )
            }
        )
        await handler.finalize_response({"id": "response-b", "output": []})
        manifest = await ledger.manifest("rollout-1")
        assert not context.committed and manifest["failures"]
        assert [record["model_call_id"] for record in manifest["records"]] == ["a"]
    finally:
        reset_token_sink(token)


def test_system_suffix_opt_in_requires_source_history():
    from nemo_gym.models.token_capture.config import TokenCaptureConfig

    with pytest.raises(ValueError, match="allow_system_suffix requires"):
        TokenCaptureConfig(token_id_capture={"allow_system_suffix": True})


@pytest.mark.parametrize("backend", ["vllm_worker", "dynamo_worker"])
@pytest.mark.parametrize("allow_system_suffix", [False, True])
def test_system_suffix_opt_in_requires_verified_worker(backend: str, allow_system_suffix: bool) -> None:
    from nemo_gym.models.token_capture.config import TokenCaptureConfig

    settings = {
        "enabled": True,
        "external_staging": True,
        "external_staging_backend": backend,
        "rebuild_response": False,
        "parent_resolution": "source_history",
        "allow_system_suffix": allow_system_suffix,
    }
    if allow_system_suffix and backend != "vllm_worker":
        with pytest.raises(ValueError, match="allow_system_suffix requires external_staging_backend=vllm_worker"):
            TokenCaptureConfig(token_id_capture=settings)
    else:
        config = TokenCaptureConfig(token_id_capture=settings)
        assert config.token_id_capture.allow_system_suffix is allow_system_suffix
        assert config.token_id_capture.external_staging_backend == backend


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_responses_retry_parent(ledger, empty, enabled):
    options = dict(mode="fingerprint", match_responses_reasoning=enabled)
    question = [{"role": "user", "content": "board"}]
    answer = [{"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": "move"}]}]
    await _serve(ledger, "first", question, served_output=answer, **options)
    following = question + answer + [{"role": "user", "content": "next board"}]
    output = [{"type": "reasoning", "id": "r2", "summary": [{"type": "summary_text", "text": "partial"}]}]
    if empty:
        output.append({"type": "message", "role": "assistant", "id": "m2", "content": []})
    await _serve(ledger, "retry", following, served_output=output, splice=True, **options)
    history = following + output + [{"role": "user", "content": "retry"}]
    context, admission = await _serve(ledger, "last", history, splice=True, **options)
    if not enabled:
        assert admission is None and context.parent_resolution.reason == "ambiguous"
        return
    assert admission.mode == "token_in" and admission.parent_call_id == "retry"
    assert admission.prev_len == 6
    for field, value in (
        ("id", "other"),
        ("summary", []),
        ("content", [{"type": "reasoning_text", "text": "edited"}]),
    ):
        edited = deepcopy(history)
        edited[len(following)][field] = value
        context, admission = await _serve(ledger, "edited-" + field, edited, **options)
        assert admission is None and context.parent_resolution.reason == "no_match"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("first_retry", [False, True])
async def test_responses_reject_mixed_ledger_modes(ledger, enabled, first_retry):
    options = dict(mode="fingerprint", match_responses_reasoning=enabled)
    history = [{"role": "user", "content": "board"}]
    if not first_retry:
        move = [{"role": "assistant", "content": "move"}]
        await _serve(ledger, "first", history, served_output=move, **options)
        history += move + [{"role": "user", "content": "next"}]
    retry = [{"type": "reasoning", "id": "r1", "summary": []}]
    await _serve(ledger, "retry", history, served_output=retry, splice=not first_retry, **options)
    context, admission = await _serve(
        ledger,
        "mixed",
        history + retry + [{"role": "user", "content": "retry"}],
        mode="fingerprint",
        match_responses_reasoning=not enabled,
    )
    assert admission is None
    assert context.parent_resolution.reason == "match_responses_reasoning_mismatch"


async def test_chat_and_responses_can_share_a_server(ledger):
    question = [{"role": "user", "content": "board"}]
    reasoning = [{"type": "reasoning", "id": "r1", "summary": []}]
    chat = [{"role": "user", "content": "title"}]
    title = {"role": "assistant", "content": "A game"}
    responses_options = dict(mode="fingerprint", match_responses_reasoning=True)
    chat_options = dict(mode="fingerprint", match_responses_reasoning=None)
    await _serve(ledger, "solver", question, served_output=reasoning, **responses_options)
    await _serve(ledger, "chat", chat, served_message=title, **chat_options)

    _, retry = await _serve(ledger, "retry", question + reasoning + chat, splice=True, **responses_options)
    assert retry.parent_call_id == "solver"
    _, more = await _serve(ledger, "more", chat + [title] + question, splice=True, **chat_options)
    assert more.parent_call_id == "chat"


async def test_server_switch_from_messages_after_unrelated_responses_call(ledger):
    from nemo_gym.models.base_responses_api_model import _ANTHROPIC_CONVERTER, _request_messages

    def messages(items):
        request = _ANTHROPIC_CONVERTER.anthropic_request_to_responses(dict(model="m", max_tokens=50, messages=items))
        return _request_messages(request)

    first = dict(model_ref=ModelRef(name="one"), mode="fingerprint")
    second = dict(model_ref=ModelRef(name="two"), mode="fingerprint", match_responses_reasoning=None)
    question = [{"role": "user", "content": "board"}]
    more = [{"role": "user", "content": "again"}]
    answer = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "plan", "signature": ""},
            {"type": "text", "text": "move"},
        ],
    }
    await _serve(ledger, "other", messages(more), **second)
    await _serve(ledger, "solver", more, match_responses_reasoning=True, **first)
    output = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "move"}]},
    ]
    await _serve(ledger, "messages", messages(question), served_output=output, match_responses_reasoning=None, **first)

    context, admission = await _serve(ledger, "back", messages(question + [answer] + more), **second)
    assert context.parent_resolution.reason == "model_server_changed"
    assert admission.mode == "text" and admission.parent_call_id is None


async def test_equal_context_on_other_server_does_not_displace_local_parent(ledger):
    start = [{"role": "user", "content": "start"}]
    move = [{"role": "assistant", "content": "move"}]
    reasoning = [{"type": "reasoning", "id": "r1", "summary": []}]
    first = dict(model_ref=ModelRef(name="one"), mode="fingerprint")
    second = dict(model_ref=ModelRef(name="two"), mode="fingerprint", match_responses_reasoning=True)
    await _serve(ledger, "local", start, served_output=move, **first)
    for call_id in ("a", "b"):
        await _serve(ledger, call_id, start, served_output=reasoning + move, cum_hash=call_id * 64, **second)
    _, admission = await _serve(ledger, "back", start + reasoning + move, splice=True, **first)
    assert admission.parent_call_id == "local"


@pytest.mark.parametrize("reasons", [("length", "stop"), ("stop", "length"), ("length", "length")])
async def test_duplicate_tokens_require_consistent_finish_reason(ledger, reasons):
    question = [{"role": "user", "content": "board"}]
    move = {"role": "assistant", "content": "move"}
    for call_id, reason in zip(("a", "b"), reasons, strict=True):
        context, _ = await _serve(
            ledger, call_id, question, served_message=move, finish_reason=reason, mode="fingerprint"
        )
    parent = await ledger.resolve("rollout-1", question + [move], identity=context.identity)
    if reasons[0] == reasons[1]:
        assert parent.match.model_call_id == "a"
    else:
        assert parent.status == ParentResolutionStatus.UNRESOLVED
        assert parent.reason == "ambiguous"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("output", ["text", "both", "reasoning", "empty"])
async def test_server_switch_uses_the_other_servers_lookup_mode(ledger, enabled, output):
    first = dict(model_ref=ModelRef(name="one"), mode="fingerprint", match_responses_reasoning=enabled)
    second = dict(model_ref=ModelRef(name="two"), mode="fingerprint", match_responses_reasoning=not enabled)
    start = [{"role": "user", "content": "start"}]
    one = [{"role": "assistant", "content": "move"}]
    two = []
    if output in ("both", "reasoning"):
        two.append({"type": "reasoning", "id": "r2", "summary": []})
    if output in ("both", "text"):
        two.append({"role": "assistant", "content": "reply"})
    if output == "empty":
        two.append({"type": "message", "role": "assistant", "id": "m2", "content": []})
    await _serve(ledger, "one", start, served_output=one, **first)
    middle = start + one + [{"role": "user", "content": "next"}]
    await _serve(ledger, "two", middle, served_output=two, **second)
    history = middle + two + [{"role": "user", "content": "continue"}]
    context, admission = await _serve(ledger, "back", history, **first)
    assert context.parent_resolution.status == ParentResolutionStatus.ROOT
    assert context.parent_resolution.reason == "model_server_changed"
    assert admission.mode == "text" and admission.parent_call_id is None


async def test_responses_tool_fallback_requires_reasoning(ledger):
    options = dict(mode="fingerprint", match_responses_reasoning=True)
    question = [{"role": "user", "content": "board"}]
    reasoning = {"type": "reasoning", "id": "r1", "summary": []}
    call = {"type": "function_call", "name": "move", "call_id": "c1", "arguments": "{}"}
    await _serve(ledger, "first", question, served_output=[reasoning, call], **options)
    edited = dict(call, arguments='{"x":1}')
    context, admission = await _serve(ledger, "echo", question + [reasoning, edited], splice=True, **options)
    assert admission.parent_call_id == "first" and context.parent_resolution.reason == "tool_call_turn"
    context, admission = await _serve(ledger, "missing", question + [call], **options)
    assert admission is None and context.parent_resolution.reason == "no_match"


@pytest.mark.parametrize(
    "content", [[], "", [{"type": "output_text", "text": "", "annotations": [], "logprobs": None}]]
)
async def test_responses_empty_reply_identifies_its_retry_parent(ledger, content):
    options = dict(mode="fingerprint", match_responses_reasoning=True)
    question = [{"role": "user", "content": "board"}]
    answer = [{"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": "move"}]}]
    await _serve(ledger, "first", question, served_output=answer, **options)
    following = question + answer + [{"role": "user", "content": "next board"}]
    empty = {"type": "message", "role": "assistant", "id": "m2", "content": content}
    await _serve(ledger, "retry", following, served_output=[empty], splice=True, **options)
    history = following + [empty, {"role": "user", "content": "retry"}]
    context, admission = await _serve(ledger, "last", history, splice=True, **options)
    assert admission.parent_call_id == "retry"
    edited = deepcopy(history)
    edited[len(following)]["id"] = "other"
    context, admission = await _serve(ledger, "edited", edited, **options)
    assert admission is None and context.parent_resolution.reason == "no_match"


async def test_ambiguous_reasoning_reply_on_another_server_blocks_the_older_local_parent(ledger):
    start = [{"role": "user", "content": "start"}]
    move = [{"role": "assistant", "content": "move"}]
    first = dict(model_ref=ModelRef(name="one"), mode="fingerprint")
    second = dict(model_ref=ModelRef(name="two"), mode="fingerprint", match_responses_reasoning=True)
    await _serve(ledger, "local", start, served_output=move, **first)
    middle = start + move + [{"role": "user", "content": "next"}]
    reasoning = [{"type": "reasoning", "id": "r2", "summary": []}]
    for call_id, digit in (("a", "4"), ("b", "5")):
        await _serve(ledger, call_id, middle, served_output=reasoning, cum_hash=digit * 64, **second)
    history = middle + reasoning + [{"role": "user", "content": "continue"}]
    context, admission = await _serve(ledger, "back", history, **first)
    assert admission is None
    assert (context.parent_resolution.status, context.parent_resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        "ambiguous",
    )


@pytest.mark.parametrize("content", [None, [{"type": "text", "text": ""}]])
async def test_chat_cannot_skip_a_reasoning_turn_on_a_shared_server(ledger, content):
    question = [{"role": "user", "content": "board"}]
    answer = [{"role": "assistant", "content": "move"}]
    options = dict(mode="fingerprint", match_responses_reasoning=True)
    await _serve(ledger, "first", question, served_output=answer, **options)
    following = question + answer + [{"role": "user", "content": "next"}]
    reasoning = [{"type": "reasoning", "id": "r2", "summary": []}]
    await _serve(ledger, "retry", following, served_output=reasoning, splice=True, **options)
    history = following + [{"role": "assistant", "content": content}, {"role": "user", "content": "retry"}]
    context, admission = await _serve(ledger, "chat", history, mode="fingerprint", match_responses_reasoning=None)
    assert admission is None
    assert (context.parent_resolution.status, context.parent_resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        "match_responses_reasoning_mismatch",
    )
