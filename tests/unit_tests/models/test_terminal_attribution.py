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
"""Test terminal attribution: the witnesses join, the anchored builder, and delivery.

The ``/run`` result's ``response`` is the object the verifier scored.
Attribution joins it to exactly one captured call.
The builder then delivers the root-to-terminal chain that earned the reward.
Unattributed rollouts without a declared terminal response ID keep the strict
single-chain policy. An unconfirmed declaration masks the rollout instead.
"""

import asyncio
import json
from pathlib import Path

import pytest

from nemo_gym.models.token_capture.builder import run_builder
from nemo_gym.models.token_capture.consumer import _assemble
from nemo_gym.models.token_capture.delivery import (
    MASK_SAMPLE_KEY,
    TERMINAL_CALL_KEY,
    TERMINAL_RESPONSE_ID_KEY,
    TOKEN_CAPTURE_KEY,
    capture_build_can_retire,
    finalize_rollout_token_capture,
)
from nemo_gym.models.token_capture.fingerprint import FINGERPRINT_VERSION, assistant_fingerprint
from nemo_gym.models.token_capture.lineage import stamp_continuation
from nemo_gym.models.token_capture.records import (
    EngineRefusalRecord,
    ParentResolutionStatus,
    TokenEntry,
    apply_capture_incomplete_verdict,
    stamp_lineage,
)
from nemo_gym.models.token_capture.staging.digest import EMPTY_EXTRAS_DIGEST
from nemo_gym.models.token_capture.staging.records import CallRecord
from nemo_gym.models.token_capture.store import TokenCaptureStore
from nemo_gym.models.token_capture.terminal import resolve_terminal


# --- helpers ------------------------------------------------------------------


def _assistant_item(text: str, item_id: str | None = None) -> dict:
    item = {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    if item_id:
        item["id"] = item_id
    return item


def _tool_call_item(call_id: str) -> dict:
    return {
        "type": "function_call",
        "id": call_id,
        "call_id": call_id,
        "name": "exec_command",
        "arguments": '{"cmd": "ls"}',
        "status": "completed",
    }


def _tool_call_entry(
    call_id: str,
    prompt: list[int],
    gen: list[int],
    tool_call_id: str,
    *,
    chat: bool = False,
    parent_call_id: str | None = None,
) -> TokenEntry:
    """An entry whose recorded output is one tool call: a Responses ``function_call`` item, or with
    ``chat`` the chat form, where the call is nested in the assistant message's ``tool_calls``."""
    if chat:
        item = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "exec_command", "arguments": '{"cmd": "ls"}'},
                }
            ],
        }
    else:
        item = _tool_call_item(tool_call_id)
    entry = TokenEntry(
        capture_key="r",
        model_call_id=call_id,
        prompt_token_ids=prompt,
        generation_token_ids=gen,
        generation_log_probs=[-0.1] * len(gen),
        output_items=[item],
        token_item_index=0,
    )
    status = ParentResolutionStatus.RESOLVED if parent_call_id else ParentResolutionStatus.ROOT
    stamp_lineage(entry, parent_call_id, parent_resolution=status)
    return entry


def _entry(
    call_id: str,
    prompt: list[int],
    gen: list[int],
    *,
    text: str | None = None,
    response_id: str | None = None,
    created_at: float = 0.0,
    parent_call_id: str | None = None,
    **extra,
) -> TokenEntry:
    output_items = [_assistant_item(text)] if text is not None else []
    entry = TokenEntry(
        capture_key="r",
        model_call_id=call_id,
        prompt_token_ids=prompt,
        generation_token_ids=gen,
        generation_log_probs=[-0.1] * len(gen),
        output_items=output_items,
        token_item_index=0 if output_items else None,
        response_id=response_id,
        created_at=created_at,
        **extra,
    )
    status = ParentResolutionStatus.RESOLVED if parent_call_id else ParentResolutionStatus.ROOT
    stamp_lineage(entry, parent_call_id, parent_resolution=status)
    return entry


def _chain_entries() -> list[TokenEntry]:
    """Two chained calls: call2 continues call1's cumulative sequence."""
    return [
        _entry("call1", [1, 2], [3, 4], text="step one", response_id="resp_1", created_at=2.0),
        _entry(
            "call2",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            response_id="resp_2",
            created_at=3.0,
            parent_call_id="call1",
        ),
    ]


def _response(items: list[dict], response_id: str = "") -> dict:
    return {"id": response_id, "model": "m", "object": "response", "output": items}


# --- resolve_terminal: the witnesses ------------------------------------------


def test_explicit_witness_attributes():
    entries = _chain_entries()
    att = resolve_terminal(entries, None, explicit_call_id="call2")
    assert att.attributed and att.model_call_id == "call2" and att.method == "explicit"


def test_explicit_terminal_not_captured_abstains():
    att = resolve_terminal(_chain_entries(), None, explicit_call_id="ghost")
    assert not att.attributed
    assert "explicit_terminal_not_captured" in att.reason


def test_response_id_witness_attributes_a_merged_transcript():
    # simple_agent-shaped result: the final call's envelope id with a merged
    # transcript. The trailing-block content reading names the same call.
    entries = _chain_entries()
    response = _response(
        [
            _assistant_item("step one"),
            {"type": "function_call_output", "call_id": "c", "output": "ok"},
            _assistant_item("final answer"),
        ],
        response_id="resp_2",
    )
    att = resolve_terminal(entries, response)
    assert att.attributed and att.model_call_id == "call2" and att.method == "response_id"
    assert "corroborated_by=content_output" in att.reason


def test_trailing_block_attributes_a_merged_transcript_without_ids():
    # The blackbox multi-turn case: a synthesized transcript with no served id.
    # The final block of model-authored items is the terminal call's own output.
    entries = _chain_entries()
    response = _response(
        [
            _assistant_item("step one"),
            {"type": "function_call_output", "call_id": "c", "output": "ok"},
            _assistant_item("final answer"),
        ]
    )
    att = resolve_terminal(entries, response)
    assert att.attributed and att.model_call_id == "call2" and att.method == "content_output"


def test_transcript_ending_in_a_tool_result_skips_the_trailing_reading():
    # A truncated rollout ends with a pending tool result: there is no trailing
    # model-authored block, so the content witness must not match a mid-chain call.
    entries = _chain_entries()
    response = _response(
        [
            _assistant_item("step one"),
            _assistant_item("final answer"),
            {"type": "function_call_output", "call_id": "c", "output": "ok"},
        ]
    )
    att = resolve_terminal(entries, response)
    assert not att.attributed and "no_content_match" in att.reason


def test_repeated_identical_output_abstains_without_an_id():
    # The model produced the same text at two different depths. The trailing
    # reading matches both entries, their token sequences differ, and no id
    # exists to break the tie: abstain and mask rather than guess.
    entries = [
        _entry("call1", [1, 2], [3, 4], text="done", created_at=1.0),
        _entry("call2", [1, 2, 3, 4, 5, 6], [7, 8], text="done", created_at=2.0),
    ]
    response = _response(
        [
            _assistant_item("done"),
            {"type": "function_call_output", "call_id": "c", "output": "ok"},
            _assistant_item("done"),
        ]
    )
    att = resolve_terminal(entries, response)
    assert not att.attributed and "content_ambiguous" in att.reason


def test_content_witness_attributes_a_final_turn_response():
    # A single-turn (or last-response-only) result matches the entry's own output.
    entries = _chain_entries()
    response = _response([_assistant_item("final answer")])
    att = resolve_terminal(entries, response)
    assert att.attributed and att.model_call_id == "call2" and att.method == "content_output"
    assert "response_has_no_id" in att.reason


def test_cumulative_fingerprint_reading_from_a_lineage_aware_writer():
    # A lineage-aware writer stamps continuation_fingerprint (request + own output).
    # The full merged transcript then matches it even though own-output does not.
    transcript = [_assistant_item("step one"), _assistant_item("final answer")]
    target = assistant_fingerprint(transcript)
    entries = [
        _entry("call1", [1, 2], [3, 4], text="step one", created_at=2.0),
        _entry(
            "call2",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            created_at=3.0,
            continuation_fingerprint=target,
        ),
    ]
    att = resolve_terminal(entries, _response(transcript))
    assert att.attributed and att.model_call_id == "call2" and att.method == "content_cumulative"


def test_projected_parent_key_does_not_replace_cumulative_terminal_key():
    tool_turn = {
        "role": "assistant",
        "content": "<think>Look up the fixture.</think>",
        "tool_calls": [
            {"id": "call-tool", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ],
    }
    terminal = _entry("final", [1, 2], [3, 4], text="final answer")
    unrelated = _entry("other", [1, 2], [5, 6], text="other answer")
    stamp_continuation(terminal, [tool_turn], match_chat_tool_reasoning=True)
    assert terminal.parent_lookup_fingerprint != terminal.continuation_fingerprint
    transcript = [
        tool_turn,
        _assistant_item("final answer"),
        {"type": "function_call_output", "call_id": "observer", "output": "seen"},
    ]
    att = resolve_terminal([unrelated, terminal], _response(transcript))

    assert att.attributed and att.model_call_id == "final" and att.method == "content_cumulative"


def test_identical_retries_collapse_to_one_call():
    # Two servings of the same content and tokens are interchangeable for training.
    entries = [
        _entry("call_b", [1, 2], [3, 4], text="same", response_id="resp_b"),
        _entry("call_a", [1, 2], [3, 4], text="same", response_id="resp_a"),
    ]
    att = resolve_terminal(entries, _response([_assistant_item("same")]))
    assert att.attributed and att.model_call_id == "call_a" and att.method == "content_output"
    # Neither serving recorded a finish reason, so the twins agree and the verdict stands.
    assert att.finish_reason_resolved


@pytest.mark.parametrize("cut_call", ["call_a", "call_b"])
def test_identical_retries_with_different_finish_reasons_leave_the_verdict_unresolved(cut_call):
    # The same tokens were served twice, once cut at the output budget and once complete (a
    # retry under a larger budget). Content names the smaller call id, which says nothing about
    # which serving the harness kept, so the chain is attributed but the finish reason is not,
    # whichever twin was the cut one.
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="same", finish_reason="length" if cut_call == "call_a" else "stop"),
        _entry("call_b", [1, 2], [3, 4], text="same", finish_reason="length" if cut_call == "call_b" else "stop"),
    ]
    att = resolve_terminal(entries, _response([_assistant_item("same")]))
    assert att.attributed and att.model_call_id == "call_a" and att.method == "content_output"
    assert not att.finish_reason_resolved
    assert "finish_reason_disagreement" in att.reason


@pytest.mark.parametrize("witness", ["explicit", "response_id"])
def test_a_witness_that_singles_out_one_twin_settles_its_finish_reason(witness):
    # A gate seal, or possession of the served response id, names the serving the harness kept,
    # so its finish reason stands even though a token-identical twin recorded a different one.
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="same", response_id="resp_a", finish_reason="length"),
        _entry("call_b", [1, 2], [3, 4], text="same", response_id="resp_b", finish_reason="stop"),
    ]
    if witness == "explicit":
        att = resolve_terminal(entries, _response([_assistant_item("same")]), explicit_call_id="call_b")
    else:
        att = resolve_terminal(entries, _response([_assistant_item("same")], response_id="resp_b"))
    assert att.model_call_id == "call_b" and att.method == witness
    assert att.finish_reason_resolved and "finish_reason_disagreement" not in att.reason


@pytest.mark.parametrize("witness", ["explicit", "declared", "response_id"])
@pytest.mark.parametrize("other_reason", ["stop", "content_filter", None])
def test_token_identical_witnesses_must_agree_on_the_servings_finish_reason(witness, other_reason):
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="same", response_id="resp_a", finish_reason="length"),
        _entry("call_b", [1, 2], [3, 4], text="same", response_id="resp_b", finish_reason=other_reason),
    ]
    entries[1].output_items[0]["id"] = "msg_b"
    response = _response([_assistant_item("same", item_id="msg_b")], response_id="resp_b")
    explicit = "call_a" if witness == "explicit" else None
    declared = "resp_a" if witness == "declared" else None
    if witness == "response_id":
        response["id"] = "resp_a"

    att = resolve_terminal(entries, response, explicit, declared_response_id=declared)
    # The witnesses agree on tokens, but each identifies a different serving. Neither serving's
    # finish reason is corroborated, even though the token chain is safe to deliver.
    assert att.attributed and not att.finish_reason_resolved
    assert "finish_reason_disagreement" in att.reason
    built = _assemble(
        "r",
        entries,
        "prefix_merging",
        "m",
        verified_response=response,
        explicit_terminal_call_id=explicit,
        declared_response_id=declared,
    )
    assert built[MASK_SAMPLE_KEY] is False
    assert "status" not in built["rebuilt_response"]
    assert "incomplete_details" not in built["rebuilt_response"]


@pytest.mark.parametrize("witness", ["response_id", "declared"])
@pytest.mark.parametrize("kept_call", ["call_a", "call_b"])
def test_unique_item_id_settles_the_serving_when_an_envelope_id_matches_both_twins(witness, kept_call):
    entries = [
        _entry(
            call_id,
            [1, 2],
            [3, 4],
            text="same",
            response_id="shared",
            finish_reason="length" if call_id == kept_call else "stop",
        )
        for call_id in ("call_a", "call_b")
    ]
    for entry in entries:
        entry.output_items[0]["id"] = "msg_" + entry.model_call_id
    response = _response([_assistant_item("same", item_id="msg_" + kept_call)])
    if witness == "response_id":
        response["id"] = "shared"
    declared = "shared" if witness == "declared" else None
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=response, declared_response_id=declared)
    assert built[MASK_SAMPLE_KEY] is False
    assert built["rebuilt_response"].get("incomplete_details") == {"reason": "max_output_tokens"}
    assert built["metrics"]["terminal_attribution"]["call_id"] == kept_call


def test_divergent_final_retries_resolve_by_id_and_abstain_on_content():
    # Same prompt, different generations: content cannot say which was kept,
    # but possession of the served id can.
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="answer A", response_id="resp_a"),
        _entry("call_b", [1, 2], [5, 6], text="answer B", response_id="resp_b"),
    ]
    att = resolve_terminal(entries, _response([_assistant_item("answer B")], response_id="resp_b"))
    assert att.attributed and att.model_call_id == "call_b"
    # Both the id and the content witness name call_b; either may lead.
    assert att.method in ("response_id", "content_output")
    assert "corroborated_by=" in att.reason


def test_witness_disagreement_fails_closed():
    entries = _chain_entries()
    # The explicit witness names call1; the response id names call2.
    response = _response([_assistant_item("unrelated")], response_id="resp_2")
    att = resolve_terminal(entries, response, explicit_call_id="call1")
    assert not att.attributed
    assert "witness_disagreement[" in att.reason


def test_a_mutated_echo_matches_nothing():
    # A verifier that rewrites the echoed response breaks the echo contract;
    # the join must fail closed, never land on a near-miss.
    entries = _chain_entries()
    response = _response([_assistant_item("final answer [redacted]")])
    att = resolve_terminal(entries, response)
    assert not att.attributed and "no_content_match" in att.reason


@pytest.mark.parametrize(("served_tool", "attributed"), [("exec_command", True), ("apply_patch", False)])
def test_tool_id_reading_counts_an_unavailable_tool_placeholder_under_its_served_name(served_tool, attributed):
    # A transcript can end on a call OpenCode echoes as its `invalid` tool because it does not offer the tool the
    # model called. The tool-ID reading matches it to the served call it names, and only to that one. The item-ID
    # witness reads the same placeholder by its served call id.
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b")
    placeholder = {
        "type": "function_call",
        "call_id": "chatcmpl-tool-b",
        "name": "invalid",
        "arguments": json.dumps(
            {"tool": served_tool, "error": f"Model tried to call unavailable tool '{served_tool}'."}
        ),
        "status": "completed",
    }
    response = {
        "output": [
            _assistant_item("plan"),
            {"type": "function_call_output", "call_id": "earlier", "output": "ok"},
            placeholder,
        ]
    }
    verdict = resolve_terminal([a, b], response)
    if attributed:
        assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
        assert "corroborated_by=content_tool_ids" in verdict.reason
    else:
        assert not verdict.attributed
        assert "item_id_content_mismatch" in verdict.reason and "no_content_match" in verdict.reason


def _mixed_turn_entry(call_id: str, prompt: list[int], gen: list[int]) -> TokenEntry:
    """An entry whose output calls a tool OpenCode does not offer and, in the same turn, `invalid` itself."""
    entry = TokenEntry(
        capture_key="r",
        model_call_id=call_id,
        prompt_token_ids=prompt,
        generation_token_ids=gen,
        generation_log_probs=[-0.1] * len(gen),
        output_items=[
            {"type": "function_call", "call_id": "x", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
            {
                "type": "function_call",
                "call_id": "y",
                "name": "invalid",
                "arguments": json.dumps({"tool": "read", "error": "bad"}),
            },
        ],
        token_item_index=0,
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    return entry


@pytest.mark.parametrize("distinct_sibling", [False, True])
def test_tool_id_reading_reads_each_placeholder_in_a_mixed_turn_on_its_own(distinct_sibling):
    # OpenCode echoes the exec_command call as its placeholder, and the model's own `invalid` call with rewritten
    # arguments. Only reading the first one matches the served turn.
    a = _entry("a", [1, 2], [3], text="plan")
    entries = [a, _mixed_turn_entry("b", [1, 2, 3, 4], [5])]
    if distinct_sibling:
        entries.append(_mixed_turn_entry("c", [1, 2, 3, 4], [6]))
    echoed = [
        {
            "type": "function_call",
            "call_id": "x",
            "name": "invalid",
            "arguments": json.dumps({"tool": "exec_command", "error": "unavailable"}),
            "status": "completed",
        },
        {
            "type": "function_call",
            "call_id": "y",
            "name": "invalid",
            "arguments": json.dumps({"tool": "read", "error": "rewritten"}),
            "status": "completed",
        },
    ]
    response = {
        "output": [_assistant_item("plan"), {"type": "function_call_output", "call_id": "earlier", "output": "ok"}]
        + echoed
    }
    verdict = resolve_terminal(entries, response)
    if distinct_sibling:
        # Two different token sequences match the same turn and the same last call id, so both witnesses abstain.
        assert not verdict.attributed
        assert "tool_ids_ambiguous" in verdict.reason and "item_id_ambiguous" in verdict.reason
    else:
        # The item-ID witness reads the last placeholder as the model's own `invalid` call.
        assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
        assert "corroborated_by=content_tool_ids" in verdict.reason


def _calls_entry(call_id: str, gen: list[int], calls: list[dict]) -> TokenEntry:
    entry = TokenEntry(
        capture_key="r",
        model_call_id=call_id,
        prompt_token_ids=[1, 2, 3, 4],
        generation_token_ids=gen,
        generation_log_probs=[-0.1] * len(gen),
        output_items=calls,
        token_item_index=0,
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    return entry


def _placeholder_call(call_id: str, error: str) -> dict:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "invalid",
        "arguments": json.dumps({"tool": "read", "error": error}),
    }


@pytest.mark.parametrize("calls", [6, 7])
def test_tool_id_reading_abstains_unless_every_placeholder_reading_was_compared(calls):
    # Six placeholders: the turn matches `b` (all read) and `c` (only the first read), so the reading abstains.
    # Seven: the readings are not all tried, so the reading abstains rather than pick from some of them.
    # The item-ID witness reads only the last call, whose placeholder it reads both ways.
    ids = [f"t{index}" for index in range(calls)]
    read = {"type": "function_call", "name": "read", "arguments": "{}"}
    entries = [
        _entry("a", [1, 2], [3], text="plan"),
        _calls_entry("b", [5], [read | {"call_id": call_id} for call_id in ids]),
    ]
    if calls == 6:
        entries.append(
            _calls_entry("c", [6], [read | {"call_id": ids[0]}] + [_placeholder_call(i, "bad") for i in ids[1:]])
        )
    echoed = [_placeholder_call(call_id, "rewritten") | {"status": "completed"} for call_id in ids]
    response = {
        "output": [_assistant_item("plan"), {"type": "function_call_output", "call_id": "earlier", "output": "ok"}]
        + echoed
    }
    verdict = resolve_terminal(entries, response)
    if calls == 6:
        # `b` and `c` both recorded the last call's id, under names the placeholder can stand for.
        assert not verdict.attributed
        assert "tool_ids_ambiguous" in verdict.reason and "item_id_ambiguous" in verdict.reason
        # The same six-call turn with only `b` captured is attributed to it.
        assert resolve_terminal(entries[:2], response).model_call_id == "b"
    else:
        # The tool-ID reading still abstains, so nothing corroborates the item-ID witness.
        assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
        assert "no_content_match" in verdict.reason and "corroborated_by" not in verdict.reason


def test_no_response_object_abstains():
    att = resolve_terminal(_chain_entries(), None)
    assert not att.attributed and "no_response_object" in att.reason


def test_duplicated_response_id_abstains_but_content_can_still_attribute():
    # Backend id reuse across different generations is a defect; the id witness
    # abstains and leaves the trail, while content still attributes.
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="answer A", response_id="resp_dup"),
        _entry("call_b", [1, 2], [5, 6], text="answer B", response_id="resp_dup"),
    ]
    att = resolve_terminal(entries, _response([_assistant_item("answer B")], response_id="resp_dup"))
    assert att.attributed and att.model_call_id == "call_b" and att.method == "content_output"
    assert "response_id_ambiguous" in att.reason


# --- the builder under an attributed terminal ---------------------------------


def _aux_entries() -> list[TokenEntry]:
    """A two-call main chain plus an earlier-completing auxiliary call."""
    return _chain_entries() + [
        # A title-generator call: unrelated prompt, finished first.
        _entry("aux", [90, 91], [92], text="A Title", response_id="resp_aux", created_at=1.0),
    ]


def test_item_id_witness_attributes_a_transcript_ending_in_a_tool_result():
    """A session killed while a tool ran ends its transcript on that tool's output. The last
    model-authored item is the tool call before that output, and its served call id names the
    entry. The response id cannot, because the agent server assigned it. The content readings
    cannot either, because they skip a transcript that ends in a tool result."""
    a = _entry("a", [1, 2], [3], text="plan")
    a.output_items[0]["id"] = "msg_a"
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b")
    response = {
        "id": "resp_minted_by_the_agent_server",
        "output": [
            _assistant_item("plan", item_id="msg_a"),
            _tool_call_item("chatcmpl-tool-b"),
            {"type": "function_call_output", "call_id": "chatcmpl-tool-b", "output": "ok"},
        ],
    }
    verdict = resolve_terminal([a, b], response)
    assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
    assert "response_id_no_match" in verdict.reason


def test_item_id_witness_uses_a_served_message_id_and_content_corroborates():
    a = _entry("a", [1, 2], [3], text="plan")
    b = _entry("b", [1, 2, 3, 4], [5], text="done")
    b.output_items[0]["id"] = "msg_b"
    response = {
        "output": [
            _assistant_item("plan"),
            {"type": "function_call_output", "call_id": "x", "output": "ok"},
            _assistant_item("done", item_id="msg_b"),
        ]
    }
    verdict = resolve_terminal([a, b], response)
    assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
    assert "corroborated_by=content_output" in verdict.reason


def test_a_message_the_harness_composed_does_not_attribute_by_item_id():
    """A closing message written by the agent server carries no served id, so the witness
    abstains instead of naming an earlier call."""
    a = _entry("a", [1, 2], [3], text="plan", response_id="resp_a")
    response = {
        "output": [_assistant_item("plan"), _assistant_item("Submitting ./kernel.py", item_id="msg-submit-1234")]
    }
    verdict = resolve_terminal([a], response)
    assert not verdict.attributed
    assert "item_id_no_match" in verdict.reason


def test_item_id_disagreeing_with_the_response_id_fails_closed():
    a = _entry("a", [1, 2], [3], text="plan", response_id="resp_a")
    b = _entry("b", [1, 2, 3, 4], [5], text="done")
    b.output_items[0]["id"] = "msg_b"
    response = {"id": "resp_a", "output": [_assistant_item("plan"), _assistant_item("done", item_id="msg_b")]}
    verdict = resolve_terminal([a, b], response)
    assert not verdict.attributed
    assert "witness_disagreement" in verdict.reason


def test_item_id_witness_reads_tool_calls_nested_in_a_chat_message():
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b", chat=True)
    response = {
        "output": [
            _assistant_item("plan"),
            _tool_call_item("chatcmpl-tool-b"),
            {"type": "function_call_output", "call_id": "chatcmpl-tool-b", "output": "ok"},
        ]
    }
    verdict = resolve_terminal([a, b], response)
    assert (verdict.model_call_id, verdict.method) == ("b", "item_id")


def test_item_id_witness_ignores_the_namespace_prefix_on_a_flattened_tool_name():
    """A namespaced Responses tool reaches the chat backend as ``<namespace>__<name>`` and is
    recorded that way; codex's rollout file keeps the bare name, so a transcript ending on such a
    call must still match the entry by served id and content."""
    a = _entry("a", [1, 2], [3], text="plan")
    b = TokenEntry(
        capture_key="r",
        model_call_id="b",
        prompt_token_ids=[1, 2, 3, 4],
        generation_token_ids=[5],
        generation_log_probs=[-0.1],
        output_items=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "chatcmpl-tool-ns",
                        "type": "function",
                        "function": {"name": "multi_agent_v1__send_input", "arguments": '{"id": "agent-1"}'},
                    }
                ],
            }
        ],
        token_item_index=0,
    )
    stamp_lineage(b, None, parent_resolution=ParentResolutionStatus.ROOT)
    response = {
        "output": [
            _assistant_item("plan"),
            {
                "type": "function_call",
                "id": "chatcmpl-tool-ns",
                "call_id": "chatcmpl-tool-ns",
                "name": "send_input",
                "arguments": '{"id": "agent-1"}',
                "status": "completed",
            },
            {"type": "function_call_output", "call_id": "chatcmpl-tool-ns", "output": "sent"},
        ]
    }
    verdict = resolve_terminal([a, b], response)
    assert (verdict.model_call_id, verdict.method) == ("b", "item_id")


def test_item_id_shared_by_two_different_calls_abstains():
    a = _tool_call_entry("a", [1, 2], [3], "chatcmpl-tool-x")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-x")
    response = {
        "output": [
            _tool_call_item("chatcmpl-tool-x"),
            {"type": "function_call_output", "call_id": "chatcmpl-tool-x", "output": "ok"},
        ]
    }
    verdict = resolve_terminal([a, b], response)
    assert not verdict.attributed
    assert "item_id_ambiguous" in verdict.reason


def test_last_item_without_a_served_id_abstains():
    a = _entry("a", [1, 2], [3], text="plan")
    response = {
        "output": [
            _assistant_item("plan"),
            {"type": "function_call_output", "call_id": "x", "output": "ok"},
            _assistant_item("done"),
        ]
    }
    verdict = resolve_terminal([a], response)
    assert "last_item_has_no_id" in verdict.reason


def test_item_id_with_different_content_does_not_attribute():
    """A reused call id whose recorded arguments differ from the transcript's last tool call
    names nothing: attributing it would train a chain that lacks the real terminal turn."""
    a = _tool_call_entry("a", [1, 2], [3], "call_0")
    last = {**_tool_call_item("call_0"), "arguments": '{"cmd": "rm -rf build"}'}
    response = {
        "output": [
            _tool_call_item("call_0"),
            {"type": "function_call_output", "call_id": "call_0", "output": "ok"},
            last,
            {"type": "function_call_output", "call_id": "call_0", "output": "done"},
        ]
    }
    verdict = resolve_terminal([a], response)
    assert not verdict.attributed
    assert "item_id_content_mismatch" in verdict.reason


def _opencode_tool_part(call_id: str, tool: str, tool_input: dict, *, error: str | None = None) -> list[dict]:
    """The call and result items Gym's opencode_agent emits for one tool part of an OpenCode session export."""
    status = "completed" if error is None else "incomplete"
    call = {
        "type": "function_call",
        "id": None,
        "call_id": call_id,
        "name": tool,
        "arguments": json.dumps(tool_input),
        "status": status,
        "namespace": None,
    }
    result = {
        "type": "function_call_output",
        "id": None,
        "call_id": call_id,
        "output": error or "ok",
        "status": status,
    }
    return [call, result]


def _unavailable_tool_part(call_id: str, served_tool: str) -> list[dict]:
    """A call OpenCode echoes as its `invalid` tool, with that tool's error as the result."""
    return _opencode_tool_part(call_id, "invalid", {"tool": served_tool, "error": "unavailable"}, error="unavailable")


@pytest.mark.parametrize(("served_tool", "attributed"), [("exec_command", True), ("apply_patch", False)])
def test_item_id_witness_reads_a_final_unavailable_tool_placeholder_followed_by_its_error(served_tool, attributed):
    """The session ends on a call to a tool OpenCode does not offer and that call's error. The placeholder keeps
    the served call id, so the item-ID witness names the served call when the placeholder names its tool, and the
    auxiliary root no longer masks the rollout. No other witness can: the response id was minted by the agent
    server, and the content readings skip a transcript that ends in a tool result."""
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b", parent_call_id="a")
    aux = _entry("aux", [90, 91], [92], text="A Title", response_id="resp_aux", created_at=1.0)
    response = {
        "id": "resp_minted_by_the_agent_server",
        "output": [
            _assistant_item("plan", item_id="msg_minted"),
            *_unavailable_tool_part("chatcmpl-tool-b", served_tool),
        ],
    }
    verdict = resolve_terminal([a, b, aux], response)
    built = _assemble("r", [a, b, aux], "prefix_merging", "m", verified_response=response)
    if attributed:
        assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
        assert built[MASK_SAMPLE_KEY] is False
        assert built["metrics"]["terminal_attribution"]["chain"] == "delivered"
        delivered = [i for i in built["rebuilt_response"]["output"] if i.get("generation_token_ids")]
        assert [i["generation_token_ids"] for i in delivered] == [[3], [5]]
    else:
        assert not verdict.attributed and "item_id_content_mismatch" in verdict.reason
        assert built[MASK_SAMPLE_KEY] is True


@pytest.mark.parametrize(
    ("recorded_name", "recorded_arguments", "attributed"),
    [
        ("read", '{"filePath": "a"}', True),
        # The model called `invalid` itself, and OpenCode rewrote the error it passed.
        ("invalid", json.dumps({"tool": "read", "error": "bad"}), True),
        ("write", '{"filePath": "a"}', False),
    ],
)
def test_item_id_witness_reads_a_placeholder_ending_a_turn_with_interleaved_results(
    recorded_name, recorded_arguments, attributed
):
    # OpenCode emits a two-call turn as call/result pairs, so the turn's model-authored items are not contiguous.
    a = _entry("a", [1, 2], [3], text="plan")
    b = _calls_entry(
        "b",
        [5],
        [
            {"type": "function_call", "call_id": "x", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
            {"type": "function_call", "call_id": "y", "name": recorded_name, "arguments": recorded_arguments},
        ],
    )
    response = {
        "output": [
            _assistant_item("plan"),
            *_opencode_tool_part("x", "exec_command", {"cmd": "ls"}),
            *_unavailable_tool_part("y", "read"),
        ]
    }
    verdict = resolve_terminal([a, b], response)
    if attributed:
        assert (verdict.model_call_id, verdict.method) == ("b", "item_id")
    else:
        assert not verdict.attributed and "item_id_content_mismatch" in verdict.reason


@pytest.mark.parametrize(
    ("sibling_name", "sibling_arguments", "sibling_gen", "expected"),
    [
        ("exec_command", '{"cmd": "ls"}', [6], None),
        # A recorded `invalid` call that equals the placeholder still pools with the served-name reading.
        ("invalid", json.dumps({"tool": "exec_command", "error": "unavailable"}), [6], None),
        # Token-identical retries are one delivered chain.
        ("exec_command", '{"cmd": "ls"}', [5], "b"),
    ],
)
def test_item_id_witness_pools_both_placeholder_readings_before_deciding(
    sibling_name, sibling_arguments, sibling_gen, expected
):
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b")
    sibling = _calls_entry(
        "c",
        sibling_gen,
        [
            {
                "type": "function_call",
                "call_id": "chatcmpl-tool-b",
                "name": sibling_name,
                "arguments": sibling_arguments,
            }
        ],
    )
    response = {"output": [_assistant_item("plan"), *_unavailable_tool_part("chatcmpl-tool-b", "exec_command")]}
    verdict = resolve_terminal([a, b, sibling], response)
    assert verdict.model_call_id == expected
    if expected is None:
        assert "item_id_ambiguous" in verdict.reason


@pytest.mark.parametrize(
    "arguments",
    [
        {"tool": "exec_command", "error": "unavailable", "detail": "extra"},
        {"tool": "exec_command", "error": 5},
        {"tool": "exec_command"},
    ],
)
def test_item_id_witness_compares_an_invalid_call_without_the_placeholder_shape_strictly(arguments):
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b")
    response = {
        "output": [
            _assistant_item("plan"),
            *_opencode_tool_part("chatcmpl-tool-b", "invalid", arguments, error="unavailable"),
        ]
    }
    verdict = resolve_terminal([a, b], response)
    assert not verdict.attributed and "item_id_content_mismatch" in verdict.reason


def test_item_id_witness_compares_a_placeholder_strictly_when_an_earlier_call_used_its_id():
    """Without its arguments, a placeholder whose call id the transcript already used could name the earlier call
    when the final call was not captured, which would train a chain that lacks the real terminal turn."""
    a = _tool_call_entry("a", [1, 2], [3], "call_0")
    response = {
        "output": [
            *_opencode_tool_part("call_0", "exec_command", {"cmd": "ls"}),
            *_unavailable_tool_part("call_0", "exec_command"),
        ]
    }
    verdict = resolve_terminal([a], response)
    assert not verdict.attributed and "item_id_content_mismatch" in verdict.reason


def test_item_id_witness_compares_a_placeholder_strictly_when_reasoning_follows_it():
    """A reasoning item after the placeholder's error came from a later call whose only output was reasoning, so
    the placeholder does not name the terminal call."""
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b", parent_call_id="a")
    response = {
        "output": [
            _assistant_item("plan"),
            *_unavailable_tool_part("chatcmpl-tool-b", "exec_command"),
            {"type": "reasoning", "id": "rs_c", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]},
        ]
    }
    verdict = resolve_terminal([a, b], response)
    assert not verdict.attributed and "item_id_content_mismatch" in verdict.reason


def test_item_id_witness_placeholder_check_reads_only_the_last_calls_own_fields():
    # The strict comparison never reads a call's `tool_calls`, and the placeholder check must not either:
    # resolve_terminal never raises.
    a = _entry("a", [1, 2], [3], text="plan")
    b = _tool_call_entry("b", [1, 2, 3, 4], [5], "chatcmpl-tool-b", parent_call_id="a")
    response = {"output": [_assistant_item("plan"), {**_tool_call_item("chatcmpl-tool-b"), "tool_calls": 5}]}
    verdict = resolve_terminal([a, b], response)
    assert (verdict.model_call_id, verdict.method) == ("b", "item_id")


def test_unattributed_aux_call_masks_and_picks_the_wrong_root():
    out = run_builder(_aux_entries())
    assert out.notes.roots == 2 and out.notes.chains == 2
    # Legacy selection picks the earliest root: the auxiliary call.
    main = [c for c in out.chains if c.chain_id == "main"][0]
    assert main.links[0].entry.model_call_id == "aux"


def test_attributed_terminal_delivers_the_verified_chain_and_excludes_aux():
    out = run_builder(_aux_entries(), terminal_call_id="call2")
    assert out.notes.terminal_chain == "delivered"
    main = [c for c in out.chains if c.chain_id == "main"][0]
    assert [link.entry.model_call_id for link in main.links] == ["call1", "call2"]


def test_terminal_truncates_calls_served_after_the_kept_response():
    entries = _chain_entries() + [
        _entry(
            "call3",
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            [10],
            text="post-terminal",
            created_at=4.0,
            parent_call_id="call2",
        ),
    ]
    out = run_builder(entries, terminal_call_id="call2")
    assert out.notes.terminal_chain == "delivered"
    main = [c for c in out.chains if c.chain_id == "main"][0]
    assert [link.entry.model_call_id for link in main.links] == ["call1", "call2"]


def test_terminal_resolves_a_final_retry_group():
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="answer A", response_id="resp_a"),
        _entry("call_b", [1, 2], [5, 6], text="answer B", response_id="resp_b"),
    ]
    out = run_builder(entries, terminal_call_id="call_b")
    assert out.notes.terminal_chain == "delivered"
    assert out.notes.unresolved_retries == []
    main = [c for c in out.chains if c.chain_id == "main"][0]
    assert [link.entry.model_call_id for link in main.links] == ["call_b"]
    # Without attribution the same shape is unresolved.
    legacy = run_builder(entries)
    assert set(legacy.notes.unresolved_retries) == {"call_a", "call_b"}


def test_a_call_delivered_before_a_checkpoint_and_issued_again_after_a_restore_keeps_only_the_reissued_call():
    # The model server delivered a reply before its own checkpoint, so that checkpoint keeps the call's row,
    # but the agent held the reply at the boundary before the call.
    # After a crash the restored agent calls again from that boundary: same parent and prompt, another generation.
    entries = [
        _entry("call1", [1, 2], [3, 4], text="step one", response_id="resp_1"),
        _entry("delivered", [1, 2, 3, 4, 5], [6, 7], text="held", response_id="resp_held", parent_call_id="call1"),
        _entry("reissued", [1, 2, 3, 4, 5], [8, 9], text="again", response_id="resp_again", parent_call_id="call1"),
        _entry(
            "terminal",
            [1, 2, 3, 4, 5, 8, 9, 10],
            [11],
            text="final answer",
            response_id="resp_final",
            parent_call_id="reissued",
        ),
    ]
    out = run_builder(entries, terminal_call_id="terminal")

    # The two calls are a retry group; the sibling on the terminal path is kept, as for a client retry.
    assert out.notes.terminal_chain == "delivered"
    assert out.quarantined == ["delivered"]
    assert out.notes.unresolved_retries == []
    main = [c for c in out.chains if c.chain_id == "main"][0]
    assert [link.entry.model_call_id for link in main.links] == ["call1", "reissued", "terminal"]


def test_terminal_not_captured_is_reported():
    out = run_builder(_chain_entries(), terminal_call_id="ghost")
    assert out.notes.terminal_chain == "not_captured"


# --- consumer mask semantics ---------------------------------------------------


def test_assemble_attributed_aux_rollout_is_not_masked():
    entries = _aux_entries()
    response = _response(
        [_assistant_item("step one"), _assistant_item("final answer")],
        response_id="resp_2",
    )
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=response)
    assert built[MASK_SAMPLE_KEY] is False
    attribution = built["metrics"]["terminal_attribution"]
    assert attribution["method"] == "response_id" and attribution["chain"] == "delivered"
    # The rebuilt response carries only the verified chain's tokens.
    delivered = [i for i in built["rebuilt_response"]["output"] if i.get("generation_token_ids")]
    assert [i["generation_token_ids"] for i in delivered] == [[3, 4], [7, 8]]


def test_assemble_unattributed_aux_rollout_keeps_the_strict_policy():
    built = _assemble("r", _aux_entries(), "prefix_merging", "m", verified_response=None)
    assert built[MASK_SAMPLE_KEY] is True
    assert built["metrics"]["terminal_attribution"]["method"] == "none"


@pytest.mark.parametrize("valid_binding", [False, True], ids=["label", "fingerprint"])
def test_echoed_request_metadata_preserves_literal_content_attribution(valid_binding: bool) -> None:
    literal = "<think>literal</think> stays"
    entries = [_entry("literal", [1], [2], text=literal), _entry("other", [3], [4], text="different")]
    output = [_assistant_item(literal)]
    label = "ordinary caller label"
    if valid_binding:
        # Even a well-formed caller value pointing to the other call has no bearing on attribution.
        other = assistant_fingerprint(entries[1].output_items)
        label = f"{FINGERPRINT_VERSION}:{assistant_fingerprint(output)}:{other}"
    response = {"output": output, "metadata": {"ng_terminal_text_fingerprint": label}}
    attribution = resolve_terminal(entries, response)
    assert attribution.model_call_id == "literal", attribution
    assert attribution.method == "content_output"


def test_split_text_requires_the_complete_served_output_and_the_scored_final_message():
    from nemo_gym.models.token_capture.terminal import terminal_text_metadata

    original = "<think>work</think>\tanswer"
    response = {
        **terminal_text_metadata(served_text=original, scored_text="answer"),
        "output": [_assistant_item("answer")],
    }
    bare = _entry("bare", [1], [2], text="answer")
    served = _entry("served", [3], [4], text=original)
    other = _entry("other", [5], [6], text=original)
    assert not resolve_terminal([bare], response).attributed
    assert "content_ambiguous" in resolve_terminal([bare, served, other], response).reason
    assert "witness_disagreement" in resolve_terminal([bare, served], response, "bare").reason
    changed = {**response, "output": [_assistant_item("answer"), _assistant_item("another answer")]}
    assert not resolve_terminal([served], changed).attributed
    assert not resolve_terminal(
        [served], {**response, "output": [*response["output"], _tool_call_item("t")]}
    ).attributed
    assert not resolve_terminal([served], {**response, "ng_terminal_text_fingerprint": 9}).attributed
    # Without a split reported by the harness, tags remain literal in either direction.
    assert not resolve_terminal([served], {"output": response["output"]}).attributed
    assert resolve_terminal([bare, served], {"output": [_assistant_item(original)]}).model_call_id == "served"


def test_assemble_attributed_but_undeliverable_chain_masks():
    # The named terminal is not among the buildable entries.
    built = _assemble(
        "r",
        _chain_entries(),
        "prefix_merging",
        "m",
        explicit_terminal_call_id="ghost",
        verified_response=None,
    )
    # "ghost" is not captured: no witness lands, so this is unattributed and
    # falls back to the strict policy (single clean chain -> deliverable).
    assert built["metrics"]["terminal_attribution"]["method"] == "none"
    assert built[MASK_SAMPLE_KEY] is False


def test_assemble_broken_terminal_chain_masks():
    # Attribution succeeds but the terminal's ancestry is quarantined.
    e1a = _entry("dup_a", [1, 2], [3, 4], text="same", created_at=1.0)
    e1b = _entry("dup_b", [1, 2], [3, 4], text="same", created_at=1.5)
    child = _entry(
        "child",
        [1, 2, 5, 6, 9],
        [10],
        text="final",
        response_id="resp_child",
        created_at=2.0,
        parent_call_id="dup_a",
    )
    built = _assemble(
        "r",
        [e1a, e1b, child],
        "prefix_merging",
        "m",
        explicit_terminal_call_id="child",
    )
    assert built["metrics"]["terminal_attribution"]["chain"] == "broken"
    assert built[MASK_SAMPLE_KEY] is True


@pytest.mark.parametrize("cut_call", ["call_a", "call_b"])
def test_assemble_withholds_the_truncation_verdict_when_identical_retries_disagree(cut_call):
    # Two token-identical servings, one cut at the output budget. Content attribution picks the
    # smaller call id, so without the finish-reason rule the delivered response would read
    # incomplete or complete depending on which twin drew that id. The chain is delivered either
    # way; the status stays unset either way.
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="same", finish_reason="length" if cut_call == "call_a" else "stop"),
        _entry("call_b", [1, 2], [3, 4], text="same", finish_reason="length" if cut_call == "call_b" else "stop"),
    ]
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=_response([_assistant_item("same")]))
    assert built[MASK_SAMPLE_KEY] is False
    assert built["metrics"]["terminal_attribution"]["chain"] == "delivered"
    assert "finish_reason_disagreement" in built["metrics"]["terminal_attribution"]["reason"]
    rebuilt = built["rebuilt_response"]
    assert "status" not in rebuilt and "incomplete_details" not in rebuilt


def test_assemble_keeps_the_truncation_verdict_when_identical_retries_agree():
    # Both servings stopped at the output budget, so the verdict does not depend on the call id.
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="same", finish_reason="length"),
        _entry("call_b", [1, 2], [3, 4], text="same", finish_reason="length"),
    ]
    built = _assemble("r", entries, "prefix_merging", "m", verified_response=_response([_assistant_item("same")]))
    assert built[MASK_SAMPLE_KEY] is False
    assert built["rebuilt_response"]["status"] == "incomplete"
    assert built["rebuilt_response"]["incomplete_details"] == {"reason": "max_output_tokens"}


# --- delivery end to end -------------------------------------------------------


def _delivery_case(tmp_path, result: dict, *, with_aux: bool = True) -> dict:
    store = TokenCaptureStore(tmp_path)

    async def go() -> dict:
        for entry in _aux_entries() if with_aux else _chain_entries():
            await store.put(entry.model_copy(update={"capture_key": "t0-r0"}))
        return await finalize_rollout_token_capture(result, store)

    return asyncio.run(go())


def test_finalize_attributes_from_the_result_response(tmp_path):
    result = {
        "_ng_rollout_id": "t0-r0",
        "response": _response(
            [_assistant_item("step one"), _assistant_item("final answer")],
            response_id="resp_2",
        ),
        "reward": 1.0,
    }
    built = _delivery_case(tmp_path, result)
    assert built[MASK_SAMPLE_KEY] is False
    assert result.get(MASK_SAMPLE_KEY) is not True
    attribution = result[TOKEN_CAPTURE_KEY]["terminal_attribution"]
    assert attribution["method"] == "response_id" and attribution["chain"] == "delivered"
    delivered = [i for i in result["response"]["output"] if i.get("generation_token_ids")]
    assert [i["generation_token_ids"] for i in delivered] == [[3, 4], [7, 8]]


def _length_cut_chain_entries() -> list[TokenEntry]:
    """Two chained calls whose terminal call stopped at the output-token budget."""
    return [
        _entry("call1", [1, 2], [3, 4], text="step one", response_id="resp_1", created_at=2.0),
        _entry(
            "call2",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            response_id="resp_2",
            created_at=3.0,
            parent_call_id="call1",
            finish_reason="length",
        ),
    ]


def _finalize_length_cut_rollout(
    tmp_path, harness_status: str | None, incomplete_details: dict | None = None
) -> tuple[dict, dict]:
    """Deliver a length-cut rollout whose harness response reports ``harness_status`` (or none).

    ``incomplete_details`` is the harness's own cause for an ``incomplete`` status.
    """
    store = TokenCaptureStore(tmp_path)
    response = _response([_assistant_item("step one"), _assistant_item("final answer")], response_id="resp_2")
    if harness_status is not None:
        response["status"] = harness_status
    if incomplete_details is not None:
        response["incomplete_details"] = incomplete_details
    result = {"_ng_rollout_id": "t0-r0", "response": response, "reward": 1.0}

    async def go() -> dict:
        for entry in _length_cut_chain_entries():
            await store.put(entry.model_copy(update={"capture_key": "t0-r0"}))
        return await finalize_rollout_token_capture(result, store)

    return asyncio.run(go()), result


@pytest.mark.parametrize("harness_status", ["completed", None])
def test_finalize_marks_the_delivered_response_incomplete_when_the_terminal_call_was_cut(tmp_path, harness_status):
    # The agent server's response says "completed" (or says nothing) because the harness ended the
    # rollout on its own terms, but the capture shows the terminal call stopped at the output
    # budget. Delivery carries the builder's verdict onto the result's response, so a consumer
    # reading ``incomplete_details`` sees the truncation that the rebuilt output reflects.
    built, result = _finalize_length_cut_rollout(tmp_path, harness_status)
    assert built[MASK_SAMPLE_KEY] is False
    assert built["rebuilt_response"]["status"] == "incomplete"
    assert result["response"]["status"] == "incomplete"
    assert result["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert [i["generation_token_ids"] for i in result["response"]["output"] if i.get("generation_token_ids")] == [
        [3, 4],
        [7, 8],
    ]


def test_finalize_keeps_a_harness_verdict_that_is_already_a_failure(tmp_path):
    # A harness that reported ``failed`` gave a more specific verdict than the capture's truncation;
    # delivery replaces the output but leaves that status and its absent ``incomplete_details``.
    built, result = _finalize_length_cut_rollout(tmp_path, "failed")
    assert built["rebuilt_response"]["status"] == "incomplete"
    assert result["response"]["status"] == "failed"
    assert "incomplete_details" not in result["response"]
    assert [i["generation_token_ids"] for i in result["response"]["output"] if i.get("generation_token_ids")] == [
        [3, 4],
        [7, 8],
    ]


def test_finalize_keeps_a_harness_verdict_that_is_already_incomplete(tmp_path):
    # A harness that reported ``incomplete`` for a reason of its own gave the more specific
    # verdict; delivery replaces the output but leaves that status and its ``incomplete_details``
    # alone instead of overwriting them with the capture's ``max_output_tokens``.
    built, result = _finalize_length_cut_rollout(tmp_path, "incomplete", {"reason": "result_missing"})
    assert built["rebuilt_response"]["status"] == "incomplete"
    assert result["response"]["status"] == "incomplete"
    assert result["response"]["incomplete_details"] == {"reason": "result_missing"}
    assert [i["generation_token_ids"] for i in result["response"]["output"] if i.get("generation_token_ids")] == [
        [3, 4],
        [7, 8],
    ]


@pytest.mark.parametrize(
    ("status", "details", "changed", "expected"),
    [
        (None, None, True, ("incomplete", {"reason": "max_output_tokens"})),
        ("completed", None, True, ("incomplete", {"reason": "max_output_tokens"})),
        ("incomplete", {"reason": "result_missing"}, False, ("incomplete", {"reason": "result_missing"})),
        ("failed", None, False, ("failed", None)),
    ],
    ids=["no-status", "completed", "incomplete-for-its-own-reason", "failed"],
)
def test_apply_capture_incomplete_verdict_keeps_a_harness_verdict_of_its_own(status, details, changed, expected):
    # One precedence rule for both capture placements: a response that reported ``completed`` or
    # no status takes the capture's verdict; one that reported ``incomplete`` or ``failed``
    # itself keeps its status and its ``incomplete_details``.
    response = {"id": "resp", "output": []}
    if status is not None:
        response["status"] = status
    if details is not None:
        response["incomplete_details"] = details
    assert apply_capture_incomplete_verdict(response, "max_output_tokens") is changed
    assert (response.get("status"), response.get("incomplete_details")) == expected


def test_apply_capture_incomplete_verdict_leaves_a_complete_ending_alone():
    response = {"id": "resp", "output": [], "status": "completed"}
    assert apply_capture_incomplete_verdict(response, None) is False
    assert response == {"id": "resp", "output": [], "status": "completed"}


def _completed_chain_entries() -> list[TokenEntry]:
    """Two chained calls whose terminal call completed on its own."""
    return [
        _entry("call1", [1, 2], [3, 4], text="step one", response_id="resp_1", created_at=2.0),
        _entry(
            "call2",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            response_id="resp_2",
            created_at=3.0,
            parent_call_id="call1",
        ),
    ]


def _aux_root_entry() -> TokenEntry:
    """A side call with its own prompt, served while the main chain was already complete."""
    return _entry("aux1", [9, 9], [8, 8], text="summary", response_id="resp_aux", created_at=3.2)


def _terminal_twin_entry() -> TokenEntry:
    """A retry of the terminal call that served the same tokens under its own call id."""
    return _entry(
        "call2b",
        [1, 2, 3, 4, 5, 6],
        [7, 8],
        text="final answer",
        response_id="resp_2b",
        created_at=3.2,
        parent_call_id="call1",
    )


_RESOLVED = ParentResolutionStatus.RESOLVED


@pytest.mark.parametrize(
    ("extra_entries", "refusal", "expected_status"),
    [
        ([], {"parent_call_id": "call2", "parent_resolution": _RESOLVED}, "incomplete"),
        ([_terminal_twin_entry()], {"parent_call_id": "call2b", "parent_resolution": _RESOLVED}, "incomplete"),
        ([], {"parent_call_id": "call1", "parent_resolution": _RESOLVED, "created_at": 2.5}, None),
        ([_aux_root_entry()], {"parent_call_id": "aux1", "parent_resolution": _RESOLVED}, None),
        ([], {"parent_call_id": "call2", "parent_resolution": _RESOLVED, "code": None}, None),
        ([], {"parent_resolution": ParentResolutionStatus.UNRESOLVED}, None),
    ],
    ids=[
        "continues-terminal",
        "continues-terminal-twin",
        "recovered",
        "auxiliary-branch",
        "parameter-error",
        "unresolved-parent",
    ],
)
def test_a_refusal_ends_the_rebuilt_response_only_when_it_continued_the_terminal_call(
    extra_entries, refusal, expected_status
):
    # The refused request's lineage, resolved before dispatch like a served call's, says what it
    # continued. Only a context-window refusal of the request that followed the delivered terminal
    # call (or a token-identical retry of it) ended the rollout at the model's limit. A refusal the
    # harness recovered from, one on an auxiliary branch, one of an output-token parameter, and one
    # whose parent is unknown leave the verdict alone, however late they were recorded.
    record = EngineRefusalRecord(
        **{"model_call_id": "call3", "code": "context_length_exceeded", "created_at": 3.5, **refusal}
    )
    built = _assemble(
        "r",
        _completed_chain_entries() + extra_entries,
        "prefix_merging",
        "m",
        explicit_terminal_call_id="call2",
        engine_refusals=(record,),
    )
    assert built[MASK_SAMPLE_KEY] is False
    assert built["rebuilt_response"].get("status") == expected_status
    expected_details = {"reason": "max_output_tokens"} if expected_status else None
    assert built["rebuilt_response"].get("incomplete_details") == expected_details


@pytest.mark.parametrize(
    ("retained_call", "refusal_created_at", "expected_status"),
    [
        ("call2b", 3.1, None),
        ("call2b", 3.5, "incomplete"),
        ("call2", 3.1, None),
        ("call2", 3.2, None),
        ("call2", 3.5, "incomplete"),
    ],
    ids=[
        "twin-retained-twin-served-after-the-refusal",
        "twin-retained-twin-served-before-the-refusal",
        "parent-retained-twin-served-after-the-refusal",
        "parent-retained-twin-served-with-the-refusal",
        "parent-retained-twin-served-before-the-refusal",
    ],
)
def test_a_refusal_of_a_retry_twin_counts_only_when_every_twin_preceded_it(
    retained_call, refusal_created_at, expected_status
):
    # ``call2`` and ``call2b`` served the same tokens; attribution may retain either one (by
    # response id, or the smaller call id when it can only name them by content). A refusal that
    # continued ``call2`` is placed against the whole twin group by the records' timestamps.
    # Recorded before ``call2b`` was served (3.2), or at the same instant, it was superseded by
    # that successful re-serving: the harness recovered, and the retained twin's own ending stands
    # whichever twin that is. Recorded after it, the refusal is the harness's next request not
    # fitting, and the rollout ended at the window.
    record = EngineRefusalRecord(
        model_call_id="call3",
        code="context_length_exceeded",
        created_at=refusal_created_at,
        parent_call_id="call2",
        parent_resolution=_RESOLVED,
    )
    built = _assemble(
        "r",
        _completed_chain_entries() + [_terminal_twin_entry()],
        "prefix_merging",
        "m",
        explicit_terminal_call_id=retained_call,
        engine_refusals=(record,),
    )
    assert built[MASK_SAMPLE_KEY] is False
    assert built["rebuilt_response"].get("status") == expected_status
    expected_details = {"reason": "max_output_tokens"} if expected_status else None
    assert built["rebuilt_response"].get("incomplete_details") == expected_details


@pytest.mark.parametrize(
    ("terminal_finish_reason", "expected_reason"),
    [("content_filter", "content_filter"), ("length", "max_output_tokens"), ("stop", "max_output_tokens")],
)
def test_a_terminal_refusal_only_fills_a_verdict_the_finish_reason_left_empty(terminal_finish_reason, expected_reason):
    # The finish-reason verdict of the delivered terminal call comes first: a ``content_filter``
    # stop keeps its own reason although the next request was refused for the window. The refusal
    # fills the verdict only when the finish reason gave none (``stop``); a ``length`` stop and the
    # refusal agree on ``max_output_tokens``.
    entries = [
        _entry("call1", [1, 2], [3, 4], text="step one", response_id="resp_1", created_at=2.0),
        _entry(
            "call2",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            response_id="resp_2",
            created_at=3.0,
            parent_call_id="call1",
            finish_reason=terminal_finish_reason,
        ),
    ]
    record = EngineRefusalRecord(
        model_call_id="call3",
        code="context_length_exceeded",
        created_at=3.5,
        parent_call_id="call2",
        parent_resolution=_RESOLVED,
    )
    built = _assemble(
        "r", entries, "prefix_merging", "m", explicit_terminal_call_id="call2", engine_refusals=(record,)
    )
    assert built["rebuilt_response"]["status"] == "incomplete"
    assert built["rebuilt_response"]["incomplete_details"] == {"reason": expected_reason}


@pytest.mark.parametrize("refused_parent", ["call2", "call2b"])
def test_twins_that_disagree_on_the_finish_reason_still_take_a_terminal_refusals_verdict(refused_parent):
    # Two token-identical servings recorded different finish reasons, and attribution can only
    # name them by their shared response id, so the finish-reason verdict is withheld. The
    # withholding does not reach the refusal: the refused request continued one of the twins and
    # was recorded after both were served, so the rollout still ended at the window.
    entries = [
        _entry("call1", [1, 2], [3, 4], text="step one", response_id="resp_1", created_at=2.0),
        _entry(
            "call2",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            response_id="resp_2",
            created_at=3.0,
            parent_call_id="call1",
            finish_reason="length",
        ),
        _entry(
            "call2b",
            [1, 2, 3, 4, 5, 6],
            [7, 8],
            text="final answer",
            response_id="resp_2",
            created_at=3.2,
            parent_call_id="call1",
            finish_reason="stop",
        ),
    ]
    record = EngineRefusalRecord(
        model_call_id="call3",
        code="context_length_exceeded",
        created_at=3.5,
        parent_call_id=refused_parent,
        parent_resolution=_RESOLVED,
    )
    built = _assemble("r", entries, "prefix_merging", "m", declared_response_id="resp_2", engine_refusals=(record,))
    assert built["rebuilt_response"]["status"] == "incomplete"
    assert built["rebuilt_response"]["incomplete_details"] == {"reason": "max_output_tokens"}


def test_finalize_reports_a_terminal_refusal_on_the_result(tmp_path):
    # The store records the refusal and resolves the refused call's intent, so the frozen
    # snapshot is complete; the refusal reaches delivery as the builder's verdict and as a
    # metrics entry that distinguishes it from a served ``length`` stop.
    store = TokenCaptureStore(tmp_path)
    response = _response([_assistant_item("step one"), _assistant_item("final answer")], response_id="resp_2")
    result = {"_ng_rollout_id": "t0-r0", "response": response, "reward": 1.0}

    async def go() -> dict:
        for entry in _completed_chain_entries():
            await store.put(entry.model_copy(update={"capture_key": "t0-r0"}))
        await store.begin_call("t0-r0", "call3")
        await store.record_engine_refusal(
            "t0-r0",
            model_call_id="call3",
            code="context_length_exceeded",
            parent_call_id="call2",
            parent_resolution=ParentResolutionStatus.RESOLVED,
        )
        return await finalize_rollout_token_capture(result, store)

    built = asyncio.run(go())
    assert built[MASK_SAMPLE_KEY] is False
    assert result.get(MASK_SAMPLE_KEY) is not True
    assert result["response"]["status"] == "incomplete"
    assert result["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
    (refusal,) = result[TOKEN_CAPTURE_KEY]["engine_refusals"]
    assert (refusal["model_call_id"], refusal["code"]) == ("call3", "context_length_exceeded")
    assert refusal["created_at"] > 3.0
    assert (refusal["parent_call_id"], refusal["parent_resolution"]) == (
        "call2",
        ParentResolutionStatus.RESOLVED.value,
    )


def test_finalize_withholds_a_cutoff_when_identified_servings_disagree(tmp_path):
    store = TokenCaptureStore(tmp_path)
    entries = [
        _entry("call_a", [1, 2], [3, 4], text="same", response_id="resp_a", finish_reason="length"),
        _entry("call_b", [1, 2], [3, 4], text="same", response_id="resp_b", finish_reason="stop"),
    ]
    response = _response([_assistant_item("same")], response_id="resp_b")
    response["status"] = "completed"
    result = {"_ng_rollout_id": "r", TERMINAL_CALL_KEY: "call_a", "response": response, "reward": 1.0}

    async def go():
        for entry in entries:
            await store.put(entry)
        return await finalize_rollout_token_capture(result, store)

    built = asyncio.run(go())
    assert built[MASK_SAMPLE_KEY] is False
    assert result["response"]["status"] == "completed"
    assert "incomplete_details" not in result["response"]
    assert result["response"]["output"][0]["generation_token_ids"] == [3, 4]
    assert result["reward"] == 1.0


def test_finalize_honors_an_explicit_terminal_key(tmp_path):
    result = {
        "_ng_rollout_id": "t0-r0",
        "response": {"id": "", "model": "m", "object": "response", "output": []},
        TERMINAL_CALL_KEY: "call2",
        "reward": 1.0,
    }
    built = _delivery_case(tmp_path, result)
    assert built[MASK_SAMPLE_KEY] is False
    attribution = result[TOKEN_CAPTURE_KEY]["terminal_attribution"]
    assert attribution["method"] == "explicit" and attribution["chain"] == "delivered"


def test_finalize_honors_a_declared_terminal_response_id(tmp_path):
    result = {
        "_ng_rollout_id": "t0-r0",
        "response": {"id": "", "model": "m", "object": "response", "output": []},
        TERMINAL_RESPONSE_ID_KEY: "resp_2",
        "reward": 1.0,
    }
    built = _delivery_case(tmp_path, result)
    assert built[MASK_SAMPLE_KEY] is False
    attribution = result[TOKEN_CAPTURE_KEY]["terminal_attribution"]
    assert attribution["method"] == "declared" and attribution["chain"] == "delivered"
    assert attribution["call_id"] == "call2"


@pytest.mark.parametrize("with_aux", [False, True])
@pytest.mark.parametrize(
    ("declared_response_id", "reason"),
    [
        ("resp_unknown", "declared_terminal_not_captured"),
        ("resp_1", "witness_disagreement"),
    ],
    ids=["uncaptured-id", "conflicting-id"],
)
def test_finalize_masks_when_the_declared_response_id_is_unconfirmed(
    tmp_path: Path, with_aux: bool, declared_response_id: str, reason: str
) -> None:
    result = {
        "_ng_rollout_id": "t0-r0",
        "response": _response(
            [_assistant_item("step one"), _assistant_item("final answer")],
            response_id="resp_2",
        ),
        TERMINAL_RESPONSE_ID_KEY: declared_response_id,
        "reward": 1.0,
    }
    built = _delivery_case(tmp_path, result, with_aux=with_aux)
    # A declaration the records cannot confirm never falls back to weaker witnesses.
    assert built[MASK_SAMPLE_KEY] is True
    assert result[MASK_SAMPLE_KEY] is True
    assert not capture_build_can_retire(built)
    assert result["reward"] == 1.0
    attribution = result[TOKEN_CAPTURE_KEY]["terminal_attribution"]
    assert attribution["method"] == "none"
    assert reason in attribution["reason"]


def test_finalize_without_witnesses_keeps_the_strict_policy(tmp_path):
    result = {
        "_ng_rollout_id": "t0-r0",
        "response": {"id": "", "model": "m", "object": "response", "output": []},
        "reward": 1.0,
    }
    built = _delivery_case(tmp_path, result)
    # Two roots (main chain + aux) and no attribution: masked, as before.
    assert built[MASK_SAMPLE_KEY] is True
    assert result[MASK_SAMPLE_KEY] is True


def _rewritten_tool_call_item(call_id: str, arguments: str) -> dict:
    return {
        "type": "function_call",
        "call_id": call_id,
        "id": call_id,
        "name": "Bash",
        "arguments": arguments,
        "status": "completed",
    }


def test_content_attribution_falls_back_to_tool_call_ids_when_arguments_were_rewritten():
    """Claude Code echoes tool-call ids verbatim but rewrites arguments (drops `cd /testbed && `)."""
    served = _entry("c-1", [1, 2], [3], response_id="resp_1")
    served.output_items = [_rewritten_tool_call_item("t1", '{"command": "cd /testbed && pytest"}')]
    other = _entry("c-0", [1], [2], response_id="resp_0")
    other.output_items = [_rewritten_tool_call_item("t0", '{"command": "ls"}')]
    transcript = {
        "id": "uuid-from-the-harness",
        "output": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix"}]},
            _rewritten_tool_call_item("t1", '{"command": "pytest", "description": "run tests"}'),
        ],
    }
    attribution = resolve_terminal([other, served], transcript)
    assert attribution.model_call_id == "c-1"
    assert attribution.method == "content_tool_ids"


def test_content_attribution_refuses_ambiguous_tool_call_ids():
    a = _entry("c-a", [1], [2], response_id="resp_a")
    a.output_items = [_rewritten_tool_call_item("dup", "{}")]
    b = _entry("c-b", [3], [4], response_id="resp_b")
    b.output_items = [_rewritten_tool_call_item("dup", "{}")]
    transcript = {
        "id": "x",
        "output": [{"type": "message", "role": "user", "content": "q"}, _rewritten_tool_call_item("dup", '{"k": 1}')],
    }
    attribution = resolve_terminal([a, b], transcript)
    assert attribution.model_call_id is None
    assert "tool_ids_ambiguous" in attribution.reason


@pytest.mark.parametrize("matching_id", [False, True])
def test_staged_terminal_rewritten_tools_abstains_without_crashing(matching_id):
    row = CallRecord(
        model_call_id="c1",
        prev_len=0,
        delta_len=3,
        cum_len=3,
        weight_version=1,
        digest="b" * 64,
        extras_digest=EMPTY_EXTRAS_DIGEST,
        staging_key="r/c1",
        mode="text",
        chain_hash="b" * 64,
        cumulative_hash="b" * 64,
        response_id="resp_c1",
        output_fingerprint=assistant_fingerprint([_rewritten_tool_call_item("t1", '{"command":"cd /testbed && ls"}')]),
        fingerprint_version=FINGERPRINT_VERSION,
    )
    response = {
        "id": "resp_c1" if matching_id else "harness",
        "output": [_rewritten_tool_call_item("t1", '{"command":"ls"}')],
    }
    result = resolve_terminal([row], response)
    assert result.model_call_id == ("c1" if matching_id else None)
