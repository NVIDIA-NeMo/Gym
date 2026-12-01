# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whole sampled calls and actual Hermes history have separate witnesses."""

import copy
import hashlib
import json

import pytest

from nemo_gym.models.token_capture.completion import completion_items, output_item_fingerprint
from nemo_gym.models.token_capture.harness_selection import select_hermes_sampled_calls
from nemo_gym.models.token_capture.staging.records import CallRecord, OutputItemEvidence


def _call(identity, name="Read", arguments='{"path":"file"}'):
    return {"id": identity, "type": "function", "function": {"name": name, "arguments": arguments}}


def _sample(response_id, message, history, *, indices, rewritten=False, invocation_id="root", contributed=True):
    sampled_output = completion_items({"choices": [{"message": message}]})
    history_output = [item for row in history for item in completion_items({"choices": [{"message": row}]})]
    return {
        "invocation_id": invocation_id,
        "response_id": response_id,
        "sampled_message": message,
        "history_messages": history,
        "sampled_output": sampled_output,
        "history_output": history_output,
        "contributed_to_history": contributed,
        "tool_calls_rewritten": rewritten,
        "history_tool_call_indices": indices,
    }


def _record(sample):
    return CallRecord(
        model_call_id=sample["response_id"] + "-call",
        response_id=sample["response_id"],
        mode="text",
        prev_len=0,
        delta_len=3,
        cum_len=3,
        weight_version=7,
        digest="1" * 64,
        extras_digest="2" * 64,
        chain_hash="3" * 64,
        cumulative_hash="4" * 64,
        staging_key="owner/" + sample["response_id"] + "-call",
        output_items=[
            OutputItemEvidence(id=item.get("id"), fingerprint=output_item_fingerprint(item))
            for item in sample["sampled_output"]
        ],
        response_status="completed",
        finish_reason="stop",
        last_output_item={"type": sample["sampled_output"][-1]["type"]},
    )


def _case(*, duplicate=False, aliased=False):
    ids = ["chatcmpl-tool-a", "chatcmpl-tool-b"] if aliased else ["tool-a", "tool-b"]
    sampled = [_call(ids[0])]
    if duplicate or aliased:
        sampled.append(_call(ids[1], arguments='{"path":"file"}' if duplicate else '{"path":"other"}'))
    retained = sampled[:1] if duplicate else sampled
    native = copy.deepcopy(retained)
    for call in native:
        call["function"]["name"] = "read"
        if aliased:
            call["id"] = "call_" + hashlib.sha256(call["id"].encode()).hexdigest()[:12]
    first = _sample(
        "first",
        {"role": "assistant", "content": "working", "tool_calls": sampled},
        [{"role": "assistant", "content": "working", "tool_calls": native}],
        indices=[list(range(len(native)))],
        rewritten=True,
    )
    last = _sample(
        "last", {"role": "assistant", "content": "done"}, [{"role": "assistant", "content": "done"}], indices=[[]]
    )
    samples = [first, last]
    results = [{"type": "function_call_output", "call_id": call["id"], "output": "observed"} for call in native]
    output = first["history_output"] + results + last["history_output"]
    record = {
        "kind": "agent_invocation",
        "invocation_id": "root",
        "parent_invocation_id": None,
        "model_calls": [{"response_id": "first"}, {"response_id": "last"}],
        "conversation": [{"role": "user", "content": "task"}] + output,
    }
    result = {
        "response": {"id": "harness-local", "output": output, "metadata": {}},
        "ng_agent_observations": {"records": [record]},
        "terminal_response_id": "last",
    }
    return [_record(sample) for sample in samples], result, samples


def _select(records, result, samples):
    result["response"]["metadata"]["hermes_sampled_responses"] = json.dumps(samples)
    return select_hermes_sampled_calls(records, result)


@pytest.mark.parametrize("duplicate,aliased", [(False, False), (True, False), (False, True), (True, True)])
def test_selects_original_whole_calls_and_preserves_distinct_history(duplicate, aliased):
    records, result, samples = _case(duplicate=duplicate, aliased=aliased)
    before = copy.deepcopy((records, result, samples))
    selected, terminal = _select(records, result, samples)
    assert selected == records and all(selected[index] is record for index, record in enumerate(records))
    assert terminal == "last"
    assert records == before[0] and samples == before[2]
    assert result["response"]["output"] == before[1]["response"]["output"]
    assert samples[0]["sampled_output"] != samples[0]["history_output"]
    assert len(samples[0]["sampled_message"]["tool_calls"]) == (2 if duplicate or aliased else 1)


def test_hermes_inserted_empty_message_is_only_history_context():
    records, result, samples = _case()
    first = samples[0]
    first["sampled_message"]["content"] = None
    first["sampled_output"] = completion_items({"choices": [{"message": first["sampled_message"]}]})
    blank = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "", "annotations": []}],
    }
    first["history_messages"][0]["content"] = ""
    first["history_output"][0] = blank
    result["response"]["output"][0] = blank
    result["ng_agent_observations"]["records"][0]["conversation"][1] = blank
    records[0] = _record(first)
    assert _select(records, result, samples)[0] == records


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("sampled_output", "contradicts model capture"),
        ("sampled_message", "sampled message contradicts"),
        ("sampled_id", "item identities contradict"),
        ("history_text", "text or reasoning rewrite"),
        ("arguments", "tool-argument rewrite"),
        ("history_id", "tool removal or ID rewrite"),
        ("remove_unique", "tool removal or ID rewrite"),
        ("declaration", "declaration disagrees"),
        ("source_index", "source tool-call indices disagree"),
        ("null_index", "untraceable source"),
        ("conversation", "invocation conversation"),
        ("ordinary_output", "ordinary response output"),
        ("missing_result", "ordered result pairing"),
        ("wrong_result", "ordered result pairing"),
        ("duplicate_sample", "repeats a response"),
        ("missing_sample", "does not cover invocation"),
        ("foreign_invocation", "foreign invocation"),
        ("contradictory_reference", "contradictory invocation"),
        ("terminal", "scored terminal contradicts"),
    ],
)
def test_contradictory_or_incomplete_provenance_fails_closed(mutation, reason):
    records, result, samples = _case()
    first = samples[0]
    if mutation == "sampled_output":
        first["sampled_output"][-1]["name"] = "write"
    elif mutation == "sampled_message":
        first["sampled_message"]["content"] = "edited"
    elif mutation == "sampled_id":
        first["sampled_output"][-1]["id"] = "other"
    elif mutation == "history_text":
        first["history_output"][0]["content"][0]["text"] = "edited"
        first["history_messages"][0]["content"] = "edited"
    elif mutation == "arguments":
        first["history_output"][-1]["arguments"] = '{"path":"edited"}'
        first["history_messages"][0]["tool_calls"][0]["function"]["arguments"] = '{"path":"edited"}'
    elif mutation == "history_id":
        first["history_output"][-1]["call_id"] = "other"
        first["history_messages"][0]["tool_calls"][0]["id"] = "other"
    elif mutation == "remove_unique":
        first["history_output"].pop()
        first["history_messages"][0]["tool_calls"] = []
        first["history_tool_call_indices"] = [[]]
    elif mutation == "declaration":
        first["tool_calls_rewritten"] = False
    elif mutation == "source_index":
        first["history_tool_call_indices"] = [[1]]
    elif mutation == "null_index":
        first["history_tool_call_indices"] = [[None]]
    elif mutation == "conversation":
        result["ng_agent_observations"]["records"][0]["conversation"] = []
    elif mutation == "ordinary_output":
        result["response"]["output"] = []
    elif mutation == "missing_result":
        result["ng_agent_observations"]["records"][0]["conversation"].pop(-2)
    elif mutation == "wrong_result":
        result["ng_agent_observations"]["records"][0]["conversation"][-2]["call_id"] = "other"
    elif mutation == "duplicate_sample":
        samples.append(copy.deepcopy(first))
    elif mutation == "missing_sample":
        samples.pop()
    elif mutation == "foreign_invocation":
        first["invocation_id"] = "foreign"
    elif mutation == "contradictory_reference":
        result["ng_agent_observations"]["records"][0]["model_calls"][0]["model_call_id"] = records[-1].model_call_id
    elif mutation == "terminal":
        result["terminal_response_id"] = "first"
    with pytest.raises(ValueError, match=reason):
        _select(records, result, samples)


def test_aliases_require_the_complete_parallel_batch_and_observed_results():
    records, result, samples = _case(aliased=True)
    samples[0]["sampled_message"]["tool_calls"][1]["id"] = "mixed-id"
    samples[0]["sampled_output"] = completion_items({"choices": [{"message": samples[0]["sampled_message"]}]})
    records[0] = _record(samples[0])
    with pytest.raises(ValueError, match="tool removal or ID rewrite"):
        _select(records, result, samples)


def test_subagent_calls_are_validated_in_their_own_conversation():
    records, result, samples = _case()
    child = _sample(
        "child",
        {"role": "assistant", "content": "child answer"},
        [{"role": "assistant", "content": "child answer"}],
        indices=[[]],
        invocation_id="child",
    )
    samples.append(child)
    records.append(_record(child))
    invocation = {
        "kind": "agent_invocation",
        "invocation_id": "child",
        "parent_invocation_id": "root",
        "conversation": child["history_output"],
        "model_calls": [{"response_id": "child"}],
    }
    result["ng_agent_observations"]["records"].append(invocation)
    assert _select(records, result, samples) == (records, "last")
    invocation["conversation"] = []
    with pytest.raises(ValueError, match="invocation conversation"):
        _select(records, result, samples)


def test_discarded_whole_retry_has_capture_evidence_but_no_selected_loss():
    records, result, samples = _case()
    retry = _sample("retry", {"role": "assistant", "content": "discarded"}, [], indices=[], contributed=False)
    samples.insert(0, retry)
    retry_record = _record(retry)
    result["ng_agent_observations"]["records"][0]["model_calls"].insert(0, {"response_id": "retry"})
    assert _select([retry_record, *records], result, samples) == (records, "last")
