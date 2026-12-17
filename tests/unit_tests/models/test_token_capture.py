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
"""Test training-token capture records, stores, and sources.

Served-path tests build a real ``SimpleResponsesAPIModel``.
Middleware mints a ``model_call_id``.
Middleware sets a request-scoped token sink.
The model server records a ``TokenEntry``.
Consumers read records through ``TokenSource.freeze``.
"""

import asyncio
import errno
import json
import logging
import multiprocessing
import subprocess
import sys
import threading
from time import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import orjson
import pytest
from fastapi import Body, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.testclient import TestClient
from openai.types.responses.response import IncompleteDetails
from pydantic import BaseModel, ValidationError

from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.responses_api_types import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
)
from nemo_gym.models.base_responses_api_model import (
    BaseResponsesAPIModelConfig,
    SimpleResponsesAPIModel,
    _request_messages,
)
from nemo_gym.models.model_call_capture import CaptureStore, _reconstruct_streamed_response
from nemo_gym.models.token_capture.config import TokenCaptureConfig, token_capture_enabled_for_agent
from nemo_gym.models.token_capture.external_capture import TOKEN_FIELDS
from nemo_gym.models.token_capture.fingerprint import assistant_fingerprint, conversation_digest
from nemo_gym.models.token_capture.lineage import (
    FileLineageStore,
    InMemoryLineageStore,
    LineageIndex,
    RolloutLineage,
    stamp_continuation,
)
from nemo_gym.models.token_capture.protocols import (
    LineageMatch,
    LineageResolution,
    TokenCaptureFrozenError,
    TokenCaptureRetiredError,
    TokenSource,
    install_token_sink,
)
from nemo_gym.models.token_capture.records import (
    ENGINE_REFUSED_CALL_REASON,
    TOKEN_ENTRY_MIN_SCHEMA_VERSION,
    TOKEN_ENTRY_RECORD_SCHEMA_VERSION,
    UNCOMMITTED_CALL_REASON,
    UNSERVED_CALL_FAILURE_REASONS,
    CallIdentity,
    ModelRef,
    ParentResolutionStatus,
    TokenEntry,
    compute_digest,
    cumulative_tokens,
    extract_token_fields,
    response_finish_reason,
    stamp_lineage,
)
from nemo_gym.models.token_capture.sink import (
    CaptureContext,
    _mark_incomplete,
    capture_engine_refusal,
    capture_tokens,
    commit_entry,
    current_capture_context,
    register_call_intent,
    reset_token_sink,
    resolve_parent,
    set_token_sink,
)
from nemo_gym.models.token_capture.store import TokenCaptureStore, make_token_store
from nemo_gym.rollouts.model_calls import read_model_call_records


# An unnamed agent on a model server without a configured name: the lineage scope of these tests' calls.
UNNAMED_IDENTITY = CallIdentity()


_ASSISTANT_TURN = {
    "role": "assistant",
    "content": "checking",
    "tool_calls": [{"function": {"name": "search", "arguments": '{"q":"alpha"}'}}],
}

_MSG_ARGS = {"model": "downstream-model", "max_tokens": 64}

PTOKS = [1, 2, 3]
GTOKS = [4, 5]
LPS = [-0.1, -0.2]


# --- schema / extractor -------------------------------------------------------


def test_extract_token_fields_responses_shape():
    payload = {
        "output": [
            {"type": "message", "prompt_token_ids": PTOKS, "generation_token_ids": GTOKS, "generation_log_probs": LPS}
        ]
    }
    assert extract_token_fields(payload) == {
        "prompt_token_ids": PTOKS,
        "generation_token_ids": GTOKS,
        "generation_log_probs": LPS,
        "routed_experts": None,
    }


def test_extract_token_fields_chat_shape():
    payload = {
        "choices": [
            {"message": {"prompt_token_ids": [1], "generation_token_ids": [7], "generation_log_probs": [-0.3]}}
        ]
    }
    got = extract_token_fields(payload)
    assert got["generation_token_ids"] == [7] and got["prompt_token_ids"] == [1]


def test_extract_token_fields_absent_returns_none():
    assert extract_token_fields({"output": [{"type": "message"}]}) is None
    assert extract_token_fields({}) is None


def test_extract_token_fields_rejects_partial_metadata():
    with pytest.raises(ValueError, match="prompt_token_ids"):
        extract_token_fields(
            {
                "output": [
                    {
                        "type": "message",
                        "generation_token_ids": GTOKS,
                        "generation_log_probs": LPS,
                    }
                ]
            }
        )


def test_extract_token_fields_rejects_multiple_carriers():
    carrier = {
        "prompt_token_ids": PTOKS,
        "generation_token_ids": GTOKS,
        "generation_log_probs": LPS,
    }
    with pytest.raises(ValueError, match="multiple response items"):
        extract_token_fields({"output": [carrier, carrier]})


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        # A chat payload states the reason directly.
        ({"choices": [{"finish_reason": "length", "message": {}}]}, "length"),
        ({"choices": [{"finish_reason": "tool_calls", "message": {}}]}, "tool_calls"),
        ({"choices": [{"message": {}}]}, None),
        # A Responses payload states only ``incomplete_details``; map it back to the chat vocabulary.
        (
            {
                "output": [{"type": "message"}],
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            "length",
        ),
        (
            {
                "output": [{"type": "message"}],
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
            "content_filter",
        ),
        ({"output": [{"type": "message"}, {"type": "function_call"}], "status": "completed"}, "tool_calls"),
        ({"output": [{"type": "message"}]}, "stop"),
        ({"output": [{"type": "message"}], "status": "incomplete"}, None),
        # An Anthropic Messages payload states ``stop_reason``; map it back through the converter's table.
        ({"type": "message", "role": "assistant", "content": [], "stop_reason": "max_tokens"}, "length"),
        ({"type": "message", "role": "assistant", "content": [], "stop_reason": "tool_use"}, "tool_calls"),
        ({"type": "message", "role": "assistant", "content": [], "stop_reason": "end_turn"}, "stop"),
        ({"type": "message", "role": "assistant", "content": [], "stop_reason": "refusal"}, "content_filter"),
        ({"type": "message", "role": "assistant", "content": [], "stop_reason": None}, None),
        ({}, None),
    ],
)
def test_response_finish_reason_speaks_the_chat_vocabulary_for_every_served_payload_shape(payload, expected):
    assert response_finish_reason(payload) == expected


def test_token_entry_rejects_mismatched_generation_arrays():
    with pytest.raises(ValidationError, match="same length"):
        TokenEntry(
            capture_key="r0",
            model_call_id="c0",
            prompt_token_ids=PTOKS,
            generation_token_ids=GTOKS,
            generation_log_probs=[-0.1],
        )


def test_token_entry_rejects_inconsistent_parent_resolution():
    common = {
        "capture_key": "r0",
        "model_call_id": "c0",
        "prompt_token_ids": PTOKS,
        "generation_token_ids": GTOKS,
        "generation_log_probs": LPS,
    }
    with pytest.raises(ValidationError, match="requires parent_call_id"):
        TokenEntry(**common, parent_resolution=ParentResolutionStatus.RESOLVED)
    with pytest.raises(ValidationError, match="cannot carry parent_call_id"):
        TokenEntry(
            **common,
            parent_resolution=ParentResolutionStatus.ROOT,
            parent_call_id="parent",
        )


# --- store --------------------------------------------------------------------


def test_token_store_round_trip(tmp_path):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="t0-r0",
        model_call_id="abc",
        model="m",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    store.append(entry)
    store.append(entry.model_copy(update={"model_call_id": "def"}))
    read = store.read_entries("t0-r0")
    assert [e.model_call_id for e in read] == ["abc", "def"]
    assert read[0].prompt_token_ids == PTOKS
    assert store.read_entries("missing") == []


def test_token_store_put_is_idempotent_and_conflicts_fail_closed(tmp_path):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c0",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    asyncio.run(store.put(entry))
    asyncio.run(store.put(entry))
    assert store.read_entries("r0") == [entry]

    with pytest.raises(ValueError, match="reused with a different payload"):
        asyncio.run(store.put(entry.model_copy(update={"generation_token_ids": [8, 9]})))
    assert store.is_incomplete("r0")
    assert store.read_entries("r0") == [entry]


def test_token_store_replays_pre_responses_mode_rows(tmp_path):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(**_entry_fields())
    legacy = entry.model_dump(mode="json", exclude={"match_responses_reasoning"})
    line = orjson.dumps(legacy, option=orjson.OPT_SORT_KEYS) + b"\n"
    store.path_for("r0").write_bytes(line)
    store.append(store.read_entries("r0")[0])
    assert not store.is_incomplete("r0")
    assert store.path_for("r0").read_bytes() == line
    with pytest.raises(ValueError, match="different payload"):
        store.append(entry.model_copy(update={"match_responses_reasoning": None}))


@pytest.mark.parametrize("mode", [True, None])
def test_token_store_retains_non_default_match_responses_reasoning_values(tmp_path, mode):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(**_entry_fields(match_responses_reasoning=mode))
    store.append(entry)
    store.append(entry)
    assert store.read_entries("r0")[0].match_responses_reasoning is mode


def test_token_store_append_uses_the_compact_entry_index(tmp_path, monkeypatch):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c0",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    store.append(entry)

    def fail_if_rescanned(_rollout_id):
        raise AssertionError("append rescanned prior token records")

    monkeypatch.setattr(store, "_read_entries_unlocked", fail_if_rescanned)
    store.append(entry.model_copy(update={"model_call_id": "c1"}))
    store.append(entry)


def test_token_store_recovers_an_unindexed_durable_tail(tmp_path):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c0",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    payload = orjson.dumps(entry.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS) + b"\n"
    store.path_for("r0").write_bytes(payload)

    store.append(entry)

    assert store.read_entries("r0") == [entry]
    state = orjson.loads(store.state_path_for("r0").read_bytes())
    assert state["indexed_size"] == len(payload)
    assert set(state["entry_digests"]) == {"c0"}


def test_dangling_call_intent_marks_frozen_snapshot_incomplete(tmp_path):
    store = TokenCaptureStore(tmp_path)
    asyncio.run(store.begin_call("lost", "c1"))

    snapshot = store.freeze_now("lost")

    assert snapshot.entries == ()
    assert snapshot.incomplete is True


def test_committed_call_satisfies_its_intent(tmp_path):
    store = TokenCaptureStore(tmp_path)
    asyncio.run(store.begin_call("complete", "c1"))
    entry = TokenEntry(
        capture_key="complete",
        model_call_id="c1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    asyncio.run(store.put(entry))

    snapshot = store.freeze_now("complete")

    assert [entry.model_call_id for entry in snapshot.entries] == ["c1"]
    assert snapshot.incomplete is False


def test_register_call_intent_uses_optional_sink_extension():
    calls: list[tuple[str, str]] = []

    class Sink:
        async def begin_call(self, rollout_id: str, model_call_id: str, *, identity=None) -> None:
            calls.append((rollout_id, model_call_id))

    token = set_token_sink(CaptureContext(capture_key="r", model_call_id="c", token_sink=Sink()))
    try:
        asyncio.run(register_call_intent())
    finally:
        reset_token_sink(token)

    assert calls == [("r", "c")]


def test_a_refused_call_resolves_its_intent_and_the_snapshot_reports_it(tmp_path):
    """A call the engine refused never generated, so its intent is resolved rather than lost."""
    store = TokenCaptureStore(tmp_path)
    asyncio.run(store.begin_call("refused", "c1"))
    entry = TokenEntry(
        capture_key="refused",
        model_call_id="c1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    asyncio.run(store.put(entry))
    asyncio.run(store.begin_call("refused", "c2"))
    asyncio.run(store.record_engine_refusal("refused", model_call_id="c2", code="context_length_exceeded"))

    snapshot = store.freeze_now("refused")

    assert [entry.model_call_id for entry in snapshot.entries] == ["c1"]
    assert snapshot.incomplete is False
    assert [(record.model_call_id, record.code) for record in snapshot.engine_refusals] == [
        ("c2", "context_length_exceeded")
    ]
    assert snapshot.engine_refusals[0].created_at > 0
    # The refusal is a lifecycle fact and lives in the fsynced state file; there is no payload file for it.
    state = orjson.loads(store.state_path_for("refused").read_bytes())
    assert [record["model_call_id"] for record in state["engine_refusals"]] == ["c2"]
    assert sorted(path.suffix for path in tmp_path.iterdir()) == [".intents", ".json", ".jsonl", ".lock"]


def test_a_refusal_repeats_idempotently_and_conflicts_on_a_different_code(tmp_path):
    store = TokenCaptureStore(tmp_path)
    asyncio.run(store.record_engine_refusal("r0", model_call_id="c2", code="context_length_exceeded"))
    asyncio.run(store.record_engine_refusal("r0", model_call_id="c2", code="context_length_exceeded"))

    with pytest.raises(ValueError, match="different code"):
        asyncio.run(store.record_engine_refusal("r0", model_call_id="c2", code=None))

    assert len(store.freeze_now("r0").engine_refusals) == 1


def test_a_refusal_after_freeze_is_rejected_and_the_snapshot_is_unchanged(tmp_path):
    store = TokenCaptureStore(tmp_path)
    before = store.freeze_now("r0")

    with pytest.raises(TokenCaptureFrozenError):
        asyncio.run(store.record_engine_refusal("r0", model_call_id="c9", code="context_length_exceeded"))

    after = store.freeze_now("r0")
    assert after.engine_refusals == ()
    assert (after.snapshot_id, after.version) == (before.snapshot_id, before.version)


def test_retire_clears_the_recorded_engine_refusals(tmp_path):
    # The retirement fence keeps the state file so a late writer still meets it, and the fence
    # carries no refusal of the retired attempt: a refusal is a lifecycle fact of the records it
    # resolved an intent for, and those records are gone.
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r0")
    asyncio.run(store.begin_call("r0", "c2"))
    asyncio.run(store.record_engine_refusal("r0", model_call_id="c2", code="context_length_exceeded"))

    assert store.retire_now(["r0"]) == {"removed": ["r0"], "absent": []}

    state = orjson.loads(store.state_path_for("r0").read_bytes())
    assert state["retired"] is True
    assert state["engine_refusals"] == []


def test_a_refusal_for_a_retired_rollout_is_rejected(tmp_path):
    store = TokenCaptureStore(tmp_path)
    snapshot = store.freeze_now("r0")
    assert asyncio.run(store.drop("r0", snapshot_id=snapshot.snapshot_id, version=snapshot.version))

    with pytest.raises(TokenCaptureRetiredError):
        asyncio.run(store.record_engine_refusal("r0", model_call_id="c9", code="context_length_exceeded"))


def test_record_refusal_uses_the_optional_sink_extension():
    # The record carries the lineage decision ``resolve_parent`` made for the request before
    # dispatch, so the builder can place the refusal on the branch it continued.
    calls: list[tuple] = []

    class Sink:
        async def record_engine_refusal(
            self,
            rollout_id: str,
            *,
            model_call_id: str,
            code: str | None,
            parent_call_id: str | None = None,
            parent_resolution: ParentResolutionStatus | None = None,
        ) -> None:
            calls.append((rollout_id, model_call_id, code, parent_call_id, parent_resolution))

    context = CaptureContext(capture_key="r", model_call_id="c", token_sink=Sink())
    context.parent_resolution = LineageResolution(
        ParentResolutionStatus.RESOLVED,
        match=LineageMatch(model_call_id="p", cumulative_token_ids=(1, 2, 3), digest="d"),
    )
    token = set_token_sink(context)
    try:
        asyncio.run(capture_engine_refusal("context_length_exceeded"))
    finally:
        reset_token_sink(token)

    assert calls == [("r", "c", "context_length_exceeded", "p", ParentResolutionStatus.RESOLVED)]
    assert context.engine_refusal_recorded is True


def test_record_refusal_without_a_lineage_decision_records_no_parent():
    calls: list[tuple] = []

    class Sink:
        async def record_engine_refusal(
            self, rollout_id: str, *, model_call_id: str, code: str | None, **lineage
        ) -> None:
            calls.append((code, lineage))

    context = CaptureContext(capture_key="r", model_call_id="c", token_sink=Sink())
    token = set_token_sink(context)
    try:
        asyncio.run(capture_engine_refusal(None))
    finally:
        reset_token_sink(token)

    assert calls == [(None, {"parent_call_id": None, "parent_resolution": None})]


def test_record_refusal_without_the_extension_warns_once_and_leaves_the_intent_dangling(caplog):
    class Sink:
        async def begin_call(self, rollout_id: str, model_call_id: str, *, identity=None) -> None:
            pass

    context = CaptureContext(capture_key="r", model_call_id="c", token_sink=Sink())
    token = set_token_sink(context)
    try:
        with patch("nemo_gym.models.token_capture.sink._REFUSE_CALL_MISSING_NOTED", [False]):
            with caplog.at_level(logging.WARNING, logger="nemo_gym.models.token_capture.sink"):
                asyncio.run(register_call_intent())
                asyncio.run(capture_engine_refusal("context_length_exceeded"))
                asyncio.run(capture_engine_refusal("context_length_exceeded"))
    finally:
        reset_token_sink(token)

    warnings = [r.getMessage() for r in caplog.records if "does not implement record_engine_refusal" in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].startswith("Sink Sink does not implement record_engine_refusal")
    assert context.engine_refusal_recorded is False


def test_the_unserved_call_reasons_are_the_refusal_and_the_uncommitted_call():
    """Pin the set a framework's receipt builder treats as off-chain rather than poisoning."""
    import nemo_gym.models.token_capture as token_id_capture

    assert UNSERVED_CALL_FAILURE_REASONS == frozenset({UNCOMMITTED_CALL_REASON, ENGINE_REFUSED_CALL_REASON})
    # NeMo RL reads both names from the package root with a getattr fallback, so a dropped export
    # would silently poison refused calls' receipts rather than fail an import.
    assert token_id_capture.UNSERVED_CALL_FAILURE_REASONS is UNSERVED_CALL_FAILURE_REASONS
    assert token_id_capture.ENGINE_REFUSED_CALL_REASON == ENGINE_REFUSED_CALL_REASON


def test_record_refusal_never_raises(caplog):
    class Sink:
        async def record_engine_refusal(
            self, rollout_id: str, *, model_call_id: str, code: str | None, **lineage
        ) -> None:
            raise RuntimeError("disk full")

    context = CaptureContext(capture_key="r", model_call_id="c", token_sink=Sink())
    token = set_token_sink(context)
    try:
        with caplog.at_level(logging.WARNING, logger="nemo_gym.models.token_capture.sink"):
            asyncio.run(capture_engine_refusal("context_length_exceeded"))
    finally:
        reset_token_sink(token)

    assert context.engine_refusal_recorded is False
    assert any("Could not record the engine refusal" in r.getMessage() for r in caplog.records)


def test_token_store_freeze_is_atomic_and_conditional_drop_is_race_safe(tmp_path):
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c0",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    asyncio.run(store.put(entry))
    snapshot = asyncio.run(store.freeze("r0"))
    assert snapshot.entries == (entry,)
    assert asyncio.run(store.freeze("r0")) == snapshot

    with pytest.raises(RuntimeError, match="already frozen"):
        asyncio.run(store.put(entry.model_copy(update={"model_call_id": "late"})))
    asyncio.run(store.mark_incomplete("r0", "late"))
    assert not asyncio.run(store.drop("r0", snapshot_id=snapshot.snapshot_id, version=snapshot.version))
    updated = asyncio.run(store.freeze("r0"))
    assert updated.incomplete
    assert asyncio.run(store.drop("r0", snapshot_id=updated.snapshot_id, version=updated.version))
    assert store.read_entries("r0") == []
    state = orjson.loads(store.state_path_for("r0").read_bytes())
    assert state["retired"] is True
    assert state["indexed_size"] == 0
    assert state["entry_digests"] == {}
    with pytest.raises(RuntimeError, match="retired"):
        asyncio.run(store.freeze("r0"))
    with pytest.raises(RuntimeError, match="retired"):
        asyncio.run(store.put(entry.model_copy(update={"model_call_id": "late-after-drop"})))

    store.delete_now(["r0"])
    replacement = entry.model_copy(update={"model_call_id": "replacement"})
    asyncio.run(store.put(replacement))
    assert store.read_entries("r0") == [replacement]


def test_a_late_capture_after_freeze_is_dropped_without_marking_the_frozen_rollout(tmp_path, caplog):
    """A commit that lost the freeze race must not disturb the sealed verdict.

    The store rejects the late write with the typed frozen error.
    The sink drops the record without a traceback.
    It must not mark the rollout incomplete.
    A post-freeze mark would change the snapshot version and break retirement.
    """
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="late-r0",
        model_call_id="c1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    asyncio.run(store.put(entry))
    snapshot = asyncio.run(store.freeze("late-r0"))
    assert snapshot.incomplete is False

    with pytest.raises(TokenCaptureFrozenError):
        asyncio.run(store.put(entry.model_copy(update={"model_call_id": "c2"})))

    context = CaptureContext(capture_key="late-r0", model_call_id="c2", token_sink=store)
    token = set_token_sink(context)
    try:
        with caplog.at_level(logging.WARNING):
            asyncio.run(commit_entry(entry.model_copy(update={"model_call_id": "c2"})))
    finally:
        reset_token_sink(token)

    assert context.committed is False
    assert any("arrived after the capture was frozen" in record.message for record in caplog.records)
    assert all(record.exc_info is None for record in caplog.records)
    # The frozen snapshot identity and verdict are unchanged, so it still retires.
    assert not store.is_incomplete("late-r0")
    assert asyncio.run(store.freeze("late-r0")) == snapshot
    assert asyncio.run(store.drop("late-r0", snapshot_id=snapshot.snapshot_id, version=snapshot.version))


def test_a_late_capture_after_retire_is_dropped_like_one_after_freeze(tmp_path, caplog):
    """An abandoned attempt that keeps running must not be reported as a capture failure."""
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="abandoned",
        model_call_id="c1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    asyncio.run(store.put(entry))
    store.retire_now(["abandoned"])

    context = CaptureContext(capture_key="abandoned", model_call_id="c2", token_sink=store)
    token = set_token_sink(context)
    try:
        with caplog.at_level(logging.WARNING):
            asyncio.run(commit_entry(entry.model_copy(update={"model_call_id": "c2"})))
    finally:
        reset_token_sink(token)

    assert context.committed is False
    assert any("arrived after the capture was frozen or retired" in record.message for record in caplog.records)
    assert all(record.exc_info is None for record in caplog.records)
    assert not any("failed to" in record.message for record in caplog.records)
    assert store.read_entries("abandoned") == []
    assert not store.incomplete_path_for("abandoned").exists()


def _store_entry(store: TokenCaptureStore, rollout_id: str) -> None:
    entry = TokenEntry(
        capture_key=rollout_id,
        model_call_id=f"{rollout_id}-c1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    store.append(entry)


def test_token_store_retire_fences_a_rollout_whatever_its_state(tmp_path):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "live")
    _store_entry(store, "frozen")
    store.freeze_now("frozen")
    asyncio.run(store.mark_incomplete("live", "lost-call"))

    result = asyncio.run(store.retire(["live", "frozen", "never-captured"]))

    assert result == {"removed": ["live", "frozen"], "absent": ["never-captured"]}
    for rollout_id in ("live", "frozen", "never-captured"):
        assert store.read_entries(rollout_id) == []
        assert not store.incomplete_path_for(rollout_id).exists()
        # The fence refuses later writes, as after ``drop``.
        with pytest.raises(TokenCaptureRetiredError):
            _store_entry(store, rollout_id)
        with pytest.raises(TokenCaptureRetiredError):
            asyncio.run(store.begin_call(rollout_id, "late"))
        with pytest.raises(TokenCaptureRetiredError):
            asyncio.run(store.mark_incomplete(rollout_id, "late"))
        with pytest.raises(TokenCaptureRetiredError):
            store.freeze_now(rollout_id)
    # Retiring again is a no-op.
    assert asyncio.run(store.retire(["live"])) == {"removed": [], "absent": ["live"]}


def test_token_store_retire_syncs_fences_then_removals_once_per_batch(tmp_path):
    store = TokenCaptureStore(tmp_path)
    for rollout_id in ("r1", "r2", "r3"):
        _store_entry(store, rollout_id)

    with patch.object(store, "_fsync_root", wraps=store._fsync_root) as fsync_root:
        store.retire_now(["r1", "r2", "r3"])
        # One sync makes every fence durable, a second one the removed records.
        assert fsync_root.call_count == 2
        # A repeat writes nothing but still syncs once: an overlapping retire may have written a fence it found
        # without syncing it yet.
        store.retire_now(["r1", "r2", "r3"])
        assert fsync_root.call_count == 3
        # An empty batch has nothing to make durable.
        store.retire_now([])
        assert fsync_root.call_count == 3

    _store_entry(store, "r4")
    snapshot = store.freeze_now("r4")
    with patch.object(store, "_fsync_root", wraps=store._fsync_root) as fsync_root:
        assert asyncio.run(store.drop("r4", snapshot_id=snapshot.snapshot_id, version=snapshot.version))
    assert fsync_root.call_count == 2


def test_token_store_delete_syncs_every_non_empty_batch(tmp_path):
    """An overlapping delete may have removed the files without syncing yet, so a delete that finds nothing still syncs."""
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r1")

    with patch.object(store, "_fsync_root", wraps=store._fsync_root) as fsync_root:
        assert store.delete_now(["r1"]) == {"removed": ["r1"], "absent": []}
        assert store.delete_now(["r1", "never-captured"]) == {"removed": [], "absent": ["r1", "never-captured"]}
        assert fsync_root.call_count == 2
        # An empty batch has nothing to make durable.
        store.delete_now([])
        assert fsync_root.call_count == 2


def _fail_unlinking_records_of(store: TokenCaptureStore, rollout_id: str):
    """Make removing one rollout's token records fail, as an I/O error would."""
    target = store.path_for(rollout_id)
    real_unlink = type(target).unlink

    def unlink(path, missing_ok=False):
        if path == target:
            raise OSError(errno.EIO, "injected I/O error", str(path))
        return real_unlink(path, missing_ok=missing_ok)

    return patch.object(type(target), "unlink", unlink)


@pytest.mark.parametrize("method", ["retire_now", "delete_now"])
def test_token_store_batch_that_fails_part_way_still_syncs_what_it_changed(tmp_path, method):
    store = TokenCaptureStore(tmp_path)
    for rollout_id in ("r1", "r2", "r3"):
        _store_entry(store, rollout_id)

    with patch.object(store, "_fsync_root", wraps=store._fsync_root) as fsync_root:
        with _fail_unlinking_records_of(store, "r3"), pytest.raises(OSError):
            getattr(store, method)(["r1", "r2", "r3"])
        # r1 and r2 changed before r3 failed; a retry over them finds nothing left to do.
        getattr(store, method)(["r1", "r2"])

    assert fsync_root.call_count >= 1


def test_token_store_retire_that_fails_part_way_leaves_the_rollout_usable(tmp_path):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r1")

    with _fail_unlinking_records_of(store, "r1"), pytest.raises(OSError):
        store.retire_now(["r1"])

    # The fence is written first, so the rollout already refuses late writes cleanly.
    with pytest.raises(TokenCaptureRetiredError):
        _store_entry(store, "r1")
    with pytest.raises(TokenCaptureRetiredError):
        store.freeze_now("r1")
    # A retry finishes removing the records.
    assert store.retire_now(["r1"]) == {"removed": ["r1"], "absent": []}
    assert not store.path_for("r1").exists()


def test_token_store_retire_that_cannot_write_its_fence_changes_nothing(tmp_path):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r1")

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with patch.object(store, "_write_state", no_space), pytest.raises(OSError):
        store.retire_now(["r1"])

    assert len(store.freeze_now("r1").entries) == 1


def test_a_late_call_without_token_ids_after_retire_is_not_reported_as_a_failure(tmp_path, caplog):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "abandoned")
    store.retire_now(["abandoned"])

    context = CaptureContext(capture_key="abandoned", model_call_id="c2", token_sink=store)
    token = set_token_sink(context)
    try:
        with caplog.at_level(logging.WARNING):
            asyncio.run(capture_tokens({"id": "resp-1", "output": []}))
    finally:
        reset_token_sink(token)

    assert all(record.exc_info is None for record in caplog.records)
    assert not any("Could not mark rollout" in record.getMessage() for record in caplog.records)


def test_token_store_overlapping_retire_returns_only_once_the_fence_is_durable(tmp_path):
    """A second retire of the same ID must not report success before the first one has synced the fence."""
    store = TokenCaptureStore(tmp_path)
    for rollout_id in ("r1", "r2"):
        _store_entry(store, rollout_id)
    events = []
    real_fsync, real_write_state = store._fsync_root, store._write_state

    def fsync_root():
        events.append("fsync")
        real_fsync()

    def write_state(rollout_id, state, **kwargs):
        real_write_state(rollout_id, state, **kwargs)
        if rollout_id == "r2" and state.get("retired"):
            # The first retire has handled r1 but not finished its batch: a second retire of r1 overlaps here.
            second = threading.Thread(target=lambda: (store.retire_now(["r1"]), events.append("second returned")))
            second.start()
            second.join()

    with patch.object(store, "_fsync_root", fsync_root), patch.object(store, "_write_state", write_state):
        store.retire_now(["r1", "r2"])

    assert "fsync" in events[: events.index("second returned")]


def test_token_store_sync_failure_after_an_error_does_not_hide_the_error(tmp_path):
    store = TokenCaptureStore(tmp_path)
    for rollout_id in ("r1", "r2"):
        _store_entry(store, rollout_id)

    real_fsync = store._fsync_root
    syncs = []

    def sync_that_fails_after_the_first():
        syncs.append(1)
        if len(syncs) > 1:
            raise OSError(errno.EIO, "sync failed")
        real_fsync()

    with patch.object(store, "_fsync_root", sync_that_fails_after_the_first), _fail_unlinking_records_of(store, "r2"):
        with pytest.raises(OSError, match="injected I/O error"):
            store.retire_now(["r1", "r2"])


def test_a_late_build_failure_after_retire_is_not_counted_as_a_capture_failure(tmp_path, caplog):
    from nemo_gym.models.token_capture import sink as sink_module

    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "abandoned")
    store.retire_now(["abandoned"])
    context = CaptureContext(capture_key="abandoned", model_call_id="c2", token_sink=store)
    failures_before = sink_module._CAPTURE_FAILURES[0]

    async def build_fails():
        try:
            raise ValueError("bad payload")
        except ValueError:
            await sink_module._capture_failed(context, "build")

    with caplog.at_level(logging.WARNING):
        asyncio.run(build_fails())

    assert sink_module._CAPTURE_FAILURES[0] == failures_before
    assert not any("failed to build" in record.getMessage() for record in caplog.records)
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize("method", ["retire_now", "delete_now"])
def test_token_store_syncs_files_removed_before_a_later_removal_failed(tmp_path, method):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r1")
    asyncio.run(store.mark_incomplete("r1", "lost-call"))
    target = store.incomplete_path_for("r1")
    real_unlink = type(target).unlink

    def unlink(path, missing_ok=False):
        # The records file goes first; the incomplete marker after it fails.
        if path == target:
            raise OSError(errno.EIO, "injected I/O error", str(path))
        return real_unlink(path, missing_ok=missing_ok)

    syncs = []
    real_fsync = store._fsync_root
    with (
        patch.object(type(target), "unlink", unlink),
        patch.object(store, "_fsync_root", lambda: (syncs.append(store.path_for("r1").exists()), real_fsync())),
    ):
        with pytest.raises(OSError, match="injected I/O error"):
            getattr(store, method)(["r1"])

    # The failed call itself synced after the records file was already gone.
    assert False in syncs


def test_token_store_retire_leaves_a_reused_rollout_alone_after_a_delete_between_its_phases(tmp_path):
    """Between fencing and removing, a delete can clear the fence and a reused rollout ID can write again."""
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r1")
    real_fsync = store._fsync_root
    reused = []

    def fsync_root():
        real_fsync()
        if not reused:
            reused.append(True)
            store.delete_now(["r1"])
            _store_entry(store, "r1")

    with patch.object(store, "_fsync_root", fsync_root):
        store.retire_now(["r1"])

    # The new attempt's records survive, and its state still matches them.
    assert [entry.model_call_id for entry in store.freeze_now("r1").entries] == ["r1-c1"]


def test_token_store_delete_removes_the_fence_so_the_rollout_id_can_be_reused(tmp_path):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r0")
    store.retire_now(["r0"])

    assert asyncio.run(store.delete(["r0"])) == {"removed": [], "absent": ["r0"]}

    assert not store.state_path_for("r0").exists()
    _store_entry(store, "r0")
    assert [entry.model_call_id for entry in store.read_entries("r0")] == ["r0-c1"]


@pytest.mark.parametrize("method", ["retire_now", "delete_now"])
def test_token_store_rejects_a_bare_rollout_id_and_invalid_batches(tmp_path, method):
    store = TokenCaptureStore(tmp_path)
    _store_entry(store, "r1")
    # A string is a sequence of one-character IDs; treating it as a batch would remove the wrong rollouts.
    with pytest.raises(TypeError, match="sequence of capture keys"):
        getattr(store, method)("r1")
    with pytest.raises(ValueError, match="Invalid rollout id"):
        getattr(store, method)(["r1", "../escape"])
    assert [entry.model_call_id for entry in store.read_entries("r1")] == ["r1-c1"]


def test_token_store_recovers_state_lag_from_the_durable_jsonl_tail(tmp_path):
    store = TokenCaptureStore(tmp_path)
    first = TokenEntry(
        capture_key="lag",
        model_call_id="c1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    stamp_lineage(first, None, parent_resolution=ParentResolutionStatus.ROOT)
    store.append(first)
    state_after_first = store.state_path_for("lag").read_bytes()
    second = first.model_copy(update={"model_call_id": "c2"})
    store.append(second)

    store.state_path_for("lag").write_bytes(state_after_first)
    snapshot = store.freeze_now("lag")

    assert {entry.model_call_id for entry in snapshot.entries} == {"c1", "c2"}
    assert snapshot.incomplete is False


# --- config -------------------------------------------------------------------


def _block(**kwargs) -> dict:
    return {
        "token_id_capture": {
            "enabled": True,
            "rebuild_response": False,
            "allow_unresolved_continuations": True,
            **kwargs,
        }
    }


def test_config_disabled_needs_no_dir():
    cfg = TokenCaptureConfig.model_validate({})
    assert cfg.enabled is False
    assert make_token_store({}) is None


def test_config_enabled_requires_absolute_dir(tmp_path):
    """Reject a relative capture directory.

    Relative paths depend on the server working directory.
    """
    with pytest.raises(ValueError):
        TokenCaptureConfig.model_validate(_block(dir="relative/dir"))
    cfg = TokenCaptureConfig.model_validate(_block(dir=str(tmp_path)))
    assert cfg.resolved_dir() == tmp_path


def test_config_falls_back_to_model_call_capture_dir(tmp_path):
    cfg = TokenCaptureConfig.model_validate(_block() | {"model_call_capture_dir": str(tmp_path)})
    assert cfg.resolved_dir() == tmp_path


def test_config_keeps_settings_when_capture_is_off(tmp_path):
    """Allow inactive settings in templated configurations.

    A run may toggle only ``enabled``.
    """
    cfg = TokenCaptureConfig.model_validate({"token_id_capture": {"enabled": False, "dir": str(tmp_path)}})
    assert cfg.enabled is False
    assert cfg.build_sink() is None


def test_model_config_accepts_exact_non_generating_requests():
    cfg = BaseResponsesAPIModelConfig(
        host="0.0.0.0",
        port=8099,
        entrypoint="app.py",
        name="custom_model",
        token_id_capture_non_generating_requests=[{"method": "get", "path": "/custom/metadata"}],
    )

    assert [(request.method, request.path) for request in cfg.token_id_capture_non_generating_requests] == [
        ("GET", "/custom/metadata")
    ]


@pytest.mark.parametrize(
    "declaration",
    [
        {"method": "*", "path": "/v1/models"},
        {"method": 123, "path": "/v1/models"},
        {"method": True, "path": "/v1/models"},
        {"method": "GET", "path": "v1/models"},
        {"method": "GET", "path": "/v1/*"},
        {"method": "GET", "path": "/v1/models?all=true"},
    ],
)
def test_model_config_rejects_invalid_non_generating_requests(declaration):
    with pytest.raises(ValidationError):
        BaseResponsesAPIModelConfig(
            host="0.0.0.0",
            port=8099,
            entrypoint="app.py",
            name="custom_model",
            token_id_capture_non_generating_requests=[declaration],
        )


def test_mask_fraction_limit_defaults_off_and_parses():
    default = TokenCaptureConfig.model_validate(_block(dir="/tmp/token-capture"))
    configured = TokenCaptureConfig.model_validate(_block(dir="/tmp/token-capture", max_mask_fraction=0.5))

    assert default.token_id_capture.max_mask_fraction is None
    assert configured.token_id_capture.max_mask_fraction == 0.5
    assert configured.token_id_capture.mask_fraction_min_samples == 50


def test_removed_gate_config_fails_loudly(tmp_path):
    """Configs that still set the deleted ``gate`` block must not be silently ignored."""
    with pytest.raises(ValueError, match="gate"):
        TokenCaptureConfig.model_validate(
            _block(gate={"enabled": True, "state_store_path": str(tmp_path / "gate.json")})
        )


def test_external_staging_requires_framework_owned_rebuild_and_active_capture():
    with pytest.raises(ValueError, match="rebuild_response=false"):
        TokenCaptureConfig.model_validate({"token_id_capture": {"enabled": True, "external_staging": True}})
    with pytest.raises(ValueError, match="requires token_id_capture.enabled"):
        TokenCaptureConfig.model_validate(
            {
                "token_id_capture": {
                    "enabled": False,
                    "rebuild_response": False,
                    "external_staging": True,
                }
            }
        )
    config = TokenCaptureConfig.model_validate(
        {
            "token_id_capture": {
                "enabled": True,
                "rebuild_response": False,
                "external_staging": True,
            }
        }
    )
    assert config.token_id_capture.external_staging is True


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
def test_parent_resolution_modes(mode):
    config = TokenCaptureConfig.model_validate(
        _block(external_staging=True, rebuild_response=False, parent_resolution=mode)
    )
    assert config.token_id_capture.parent_resolution == mode
    assert TokenCaptureConfig().token_id_capture.parent_resolution == "fingerprint"


@pytest.mark.parametrize("staging,backend", [(False, "vllm_worker"), (True, "megatron_worker")])
def test_source_history_requires_external_vllm_staging(staging, backend):
    with pytest.raises(ValueError, match="source_history requires external vLLM or Dynamo staging"):
        TokenCaptureConfig.model_validate(
            _block(
                external_staging=staging,
                external_staging_backend=backend,
                rebuild_response=False,
                parent_resolution="source_history",
            )
        )


@pytest.mark.parametrize("setting", [{"parent_resolution": "unsupported"}, {"framework_owned_context": True}])
def test_invalid_or_obsolete_parent_resolution_is_rejected(setting):
    with pytest.raises(ValidationError):
        TokenCaptureConfig.model_validate(_block(**setting))


def test_megatron_worker_backend_requires_external_staging():
    with pytest.raises(ValueError, match="requires external_staging=true"):
        TokenCaptureConfig.model_validate(
            {
                "token_id_capture": {
                    "external_staging_backend": "megatron_worker",
                }
            }
        )


def test_agent_capture_selection_uses_static_agent_config_or_all_agents():
    config = {
        "token_id_capture": {"enabled": True, "rebuild_response": False, "allow_unresolved_continuations": True},
        "captured": {"responses_api_agents": {"implementation": {"token_id_capture": True}}},
        "ordinary": {"responses_api_agents": {"implementation": {"token_id_capture": False}}},
    }

    assert token_capture_enabled_for_agent(config, "captured")
    assert not token_capture_enabled_for_agent(config, "ordinary")
    assert not token_capture_enabled_for_agent(config, "missing")
    assert token_capture_enabled_for_agent(
        {**config, "token_id_capture": {**config["token_id_capture"], "all_agents": True}},
        "ordinary",
    )
    assert not token_capture_enabled_for_agent(
        {**config, "token_id_capture": {**config["token_id_capture"], "enabled": False, "all_agents": True}},
        "captured",
    )


def test_config_warns_rather_than_fails_on_a_sink_beside_a_directory(caplog):
    """Warn when a custom sink replaces the configured directory."""
    with caplog.at_level(logging.WARNING):
        cfg = TokenCaptureConfig.model_validate(_block(sink=f"{__name__}:_ConfiguredSink", dir="/tmp/x"))
    assert cfg.enabled is True
    assert "will not be written to" in caplog.text


def test_config_rejects_an_unknown_key():
    """A typo in this block silently disables capture, so it is refused at startup."""
    with pytest.raises(ValueError):
        TokenCaptureConfig.model_validate({"token_id_capture": {"enabled": True, "dirr": "/tmp/x"}})


def test_config_accepts_a_sink_without_constructing_the_consumer_source():
    config = TokenCaptureConfig.model_validate(
        {
            "token_id_capture": {
                "enabled": True,
                "sink": f"{__name__}:_ConfiguredSink",
                "allow_unresolved_continuations": True,
            }
        }
    )
    assert config.token_id_capture.sink == f"{__name__}:_ConfiguredSink"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("source", "framework.capture:Source"),
        ("source_kwargs", {"endpoint": "transport://tokens"}),
    ],
)
def test_config_rejects_framework_source_construction(key, value):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        TokenCaptureConfig.model_validate(
            {"token_id_capture": {"enabled": True, "rebuild_response": False, key: value}}
        )


# --- source / readers ---------------------------------------------------------


def _training_response(text: str, model: str = "downstream-model") -> NeMoGymResponse:
    return NeMoGymResponse(
        id=f"resp_{uuid4().hex}",
        created_at=int(time()),
        model=model,
        object="response",
        output=[
            {
                "type": "message",
                "id": f"msg_{uuid4().hex}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
                "prompt_token_ids": PTOKS,
                "generation_token_ids": GTOKS,
                "generation_log_probs": LPS,
            }
        ],
        tool_choice="auto",
        parallel_tool_calls=True,
        tools=[],
    )


def _training_chat_completion(model: str = "downstream-model") -> NeMoGymChatCompletion:
    return NeMoGymChatCompletion.model_validate(
        {
            "id": f"chatcmpl_{uuid4().hex}",
            "created": int(time()),
            "model": model,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "hi",
                        "prompt_token_ids": PTOKS,
                        "generation_token_ids": GTOKS,
                        "generation_log_probs": LPS,
                    },
                }
            ],
        }
    )


class _CapturingModel(SimpleResponsesAPIModel):
    config: BaseResponsesAPIModelConfig
    model_config = {"arbitrary_types_allowed": True}

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        return _training_response("hi from responses")

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        return _training_chat_completion()


class _TruncatedModel(_CapturingModel):
    """Serve calls whose generation was cut at the output-token budget, on both dialects."""

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        # The Responses converter reports a chat ``length`` stop this way.
        return _training_response("cut off").model_copy(
            update={"status": "incomplete", "incomplete_details": IncompleteDetails(reason="max_output_tokens")}
        )

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        completion = _training_chat_completion()
        completion.choices[0].finish_reason = "length"
        return completion


def _server(
    global_config_dict, *, num_workers: int | None = None, model_cls: type = _CapturingModel
) -> SimpleResponsesAPIModel:
    return model_cls(
        config=BaseResponsesAPIModelConfig(
            host="0.0.0.0",
            port=8099,
            entrypoint="",
            name="srv",
            num_workers=num_workers,
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict=global_config_dict),
    )


def _both_enabled(tmp_path) -> dict:
    return {
        "observability_enabled": True,
        "model_call_capture_dir": str(tmp_path),
        "token_id_capture": {"enabled": True, "dir": str(tmp_path)},
    }


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/responses", {"input": "hi"}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ],
)
def test_disabled_capture_does_not_serialize_request_messages(path, body):
    client = TestClient(_server({}).setup_webserver())
    with patch(
        "nemo_gym.models.base_responses_api_model._request_messages",
        side_effect=AssertionError("disabled capture serialized request messages"),
    ):
        response = client.post(path, json=body)
    assert response.status_code == 200


def test_responses_call_captures_tokens_joined_to_eval_record(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    resp = client.post("/ng-rollout/task0-roll0/training-token-capture/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200

    tokens = TokenCaptureStore(tmp_path).read_entries("task0-roll0")
    assert len(tokens) == 1
    assert tokens[0].generation_token_ids == GTOKS and tokens[0].prompt_token_ids == PTOKS
    # A completed Responses payload without tool calls records the chat reason ``stop``.
    assert tokens[0].finish_reason == "stop"

    records = read_model_call_records(CaptureStore(tmp_path), "task0-roll0")
    assert len(records) == 1
    # The training entry joins its eval record by the middleware-minted model_call_id.
    assert tokens[0].model_call_id == records[0].model_call_id


@pytest.mark.parametrize(
    "selection, incomplete",
    [
        ({"model_call_capture_servers": ["judge_model"]}, False),
        ({"model_call_capture_sample_every": 4, "model_call_capture_min_free_gib": 5}, False),
        ({"model_call_capture_min_free_gib": 5}, True),
    ],
    ids=["unlisted-server", "sampled-out", "low-disk"],
)
def test_training_tokens_survive_evaluation_capture_selection(tmp_path, monkeypatch, selection, incomplete) -> None:
    monkeypatch.setattr("os.statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=1))
    config = {**_both_enabled(tmp_path), "judge_model": {"responses_api_models": {"vllm_model": {}}}, **selection}
    client = TestClient(_server(config).setup_webserver())

    # The sampling hash of "4-2" falls outside the selected quarter.
    response = client.post("/ng-rollout/4-2/training-token-capture/v1/responses", json={"input": "hi"})

    assert response.status_code == 200
    store = CaptureStore(tmp_path)
    assert store.read("4-2") == []
    assert store.is_incomplete("4-2") is incomplete
    [entry] = TokenCaptureStore(tmp_path).read_entries("4-2")
    assert entry.prompt_token_ids == PTOKS and entry.generation_token_ids == GTOKS


def test_two_agent_instances_on_one_model_server_name_every_record(tmp_path):
    from nemo_gym.models.token_capture.records import ModelRef

    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    for name in ("assistant", "judge.2"):
        response = client.post(
            f"/ng-rollout/two-agents/ng-agent-instance/{name}/training-token-capture/v1/responses",
            json={"input": name},
        )
        assert response.status_code == 200

    entries = TokenCaptureStore(tmp_path).read_entries("two-agents")
    records = read_model_call_records(CaptureStore(tmp_path), "two-agents")
    assert sorted((entry.agent_instance, entry.agent_kind) for entry in entries) == [
        ("assistant", "assistant"),
        ("judge.2", "judge"),
    ]
    assert {entry.model_ref for entry in entries} == {ModelRef(name="srv")}
    by_call = {record.model_call_id: record for record in records}
    for entry in entries:
        assert (by_call[entry.model_call_id].agent_instance, by_call[entry.model_call_id].agent_kind) == (
            entry.agent_instance,
            entry.agent_kind,
        )
        assert by_call[entry.model_call_id].model_ref.name == "srv"
    intents = TokenCaptureStore(tmp_path).intents_path_for("two-agents").read_text().splitlines()
    assert sorted(json.loads(line)["agent_instance"] for line in intents) == ["assistant", "judge.2"]


def test_an_unnamed_call_records_only_the_model_server(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    client.post("/ng-rollout/one-agent/training-token-capture/v1/responses", json={"input": "hi"})

    [entry] = TokenCaptureStore(tmp_path).read_entries("one-agent")
    payload = entry.model_dump(mode="json")
    assert "agent_instance" not in payload and "agent_kind" not in payload
    assert payload["model_ref"] == {"type": "responses_api_models", "name": "srv"}
    [record] = read_model_call_records(CaptureStore(tmp_path), "one-agent")
    assert record.agent_instance is None and record.agent_kind is None
    [exchange] = CaptureStore(tmp_path).read("one-agent")
    assert "agent_instance" not in exchange and "agent_kind" not in exchange
    [intent] = TokenCaptureStore(tmp_path).intents_path_for("one-agent").read_text().splitlines()
    assert json.loads(intent) == {"model_call_id": entry.model_call_id, "model_ref": payload["model_ref"]}


_JUDGE = CallIdentity(agent_instance="judge.1", model_ref=ModelRef(name="policy"))


def _put_root_entry(store: TokenCaptureStore, rollout_id: str, model_call_id: str) -> None:
    entry = TokenEntry(
        capture_key=rollout_id,
        model_call_id=model_call_id,
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    asyncio.run(store.put(entry))


def test_an_intents_file_mixing_bare_and_json_lines_is_read(tmp_path):
    store = TokenCaptureStore(tmp_path)
    # A rollout whose first intent is a bare call id, the form a call without an identity leaves.
    store.intents_path_for("resolved").write_bytes(b"bare-1\n")
    asyncio.run(store.begin_call("resolved", "json-1", identity=_JUDGE))
    for call_id in ("bare-1", "json-1"):
        _put_root_entry(store, "resolved", call_id)
    assert store.freeze_now("resolved").incomplete is False

    for rollout_id, lost in (("bare-lost", None), ("json-lost", _JUDGE)):
        store.intents_path_for(rollout_id).write_bytes(b"bare-1\n")
        asyncio.run(store.begin_call(rollout_id, "json-1", identity=_JUDGE))
        asyncio.run(store.begin_call(rollout_id, "lost", identity=lost))
        for call_id in ("bare-1", "json-1"):
            _put_root_entry(store, rollout_id, call_id)
        assert store.freeze_now(rollout_id).incomplete is True


@pytest.mark.parametrize("keep", [40, 1], ids=["mid-object", "first-byte"])
def test_a_torn_json_intent_line_masks_the_rollout_instead_of_failing_freeze(tmp_path, keep):
    """A crash during ``begin_call`` can leave part of a line; such a rollout freezes incomplete, every time."""
    store = TokenCaptureStore(tmp_path)
    asyncio.run(store.begin_call("r", "call-1", identity=_JUDGE))
    _put_root_entry(store, "r", "call-1")
    path = store.intents_path_for("r")
    whole = path.read_bytes()
    path.write_bytes(whole + whole[:keep])

    assert store.freeze_now("r").incomplete is True
    assert store.freeze_now("r").incomplete is True


def test_a_lost_call_marks_the_rollout_incomplete_under_its_identity(tmp_path):
    store = TokenCaptureStore(tmp_path)
    context = CaptureContext(
        capture_key="r1",
        model_call_id="c9",
        agent_instance=_JUDGE.agent_instance,
        model_ref=_JUDGE.model_ref,
        token_sink=store,
    )

    assert asyncio.run(_mark_incomplete(context)) is True

    [mark] = store.incomplete_path_for("r1").read_text().splitlines()
    assert json.loads(mark) == {
        "model_call_id": "c9",
        "agent_instance": "judge.1",
        "agent_kind": "judge",
        "model_ref": {"type": "responses_api_models", "name": "policy"},
    }
    assert store.is_incomplete("r1")


def test_a_call_that_raises_is_still_recorded_under_its_agent_instance(tmp_path):
    class _Failing(_CapturingModel):
        async def responses(self, request: Request, body=Body()):
            raise RuntimeError("engine down")

    client = TestClient(
        _server(_both_enabled(tmp_path), model_cls=_Failing).setup_webserver(), raise_server_exceptions=False
    )
    response = client.post(
        "/ng-rollout/failed/ng-agent-instance/judge.1/training-token-capture/v1/responses", json={"input": "hi"}
    )
    assert response.status_code == 500

    [exchange] = CaptureStore(tmp_path).read("failed")
    assert (exchange["agent_instance"], exchange["agent_kind"]) == ("judge.1", "judge")


def test_captured_entry_carries_content(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    client.post("/ng-rollout/task0-rollC/training-token-capture/v1/responses", json={"input": "hi"})
    tokens = TokenCaptureStore(tmp_path).read_entries("task0-rollC")
    assert len(tokens) == 1
    # Not token-only: the captured record carries the content-bearing output items.
    assert tokens[0].output_items
    text = tokens[0].output_items[-1]["content"][0]["text"]
    assert text == "hi from responses"


def test_token_arrays_are_stored_once(tmp_path):
    """Store token arrays once and preserve response content.

    Served responses carry arrays on an output item.
    Captured records move them to the entry.
    Chained trajectories rebuild each item's running prompt.
    """
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    client.post("/ng-rollout/task0-rollDedup/training-token-capture/v1/responses", json={"input": "hi"})
    entry = TokenCaptureStore(tmp_path).read_entries("task0-rollDedup")[0]
    assert entry.generation_token_ids == GTOKS
    for item in entry.output_items:
        assert not any(field in item for field in TOKEN_FIELDS)
    # Content is kept; only the arrays move off.
    assert entry.output_items[-1]["content"][0]["text"] == "hi from responses"
    # Which item they came off, so a consumer can put the chain-correct values back.
    assert entry.token_item_index == len(entry.output_items) - 1


def test_messages_call_captures_tokens(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    resp = client.post(
        "/ng-rollout/task0-roll1/training-token-capture/v1/messages",
        json={"model": "claude-x", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status_code == 200
    # The Anthropic response on the wire never carries token ids.
    assert "generation_token_ids" not in resp.text
    tokens = TokenCaptureStore(tmp_path).read_entries("task0-roll1")
    assert len(tokens) == 1 and tokens[0].generation_token_ids == GTOKS


def test_chat_completions_call_captures_tokens(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    resp = client.post(
        "/ng-rollout/task0-roll2/training-token-capture/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    tokens = TokenCaptureStore(tmp_path).read_entries("task0-roll2")
    assert len(tokens) == 1 and tokens[0].generation_token_ids == GTOKS
    assert tokens[0].finish_reason == "stop"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/responses", {"input": "hi"}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ],
)
def test_a_call_cut_at_the_output_budget_records_the_chat_finish_reason(tmp_path, path, body):
    """Record ``length`` whether the served payload is a chat completion or its Responses conversion."""
    client = TestClient(_server(_both_enabled(tmp_path), model_cls=_TruncatedModel).setup_webserver())
    resp = client.post(f"/ng-rollout/task0-rollCut/training-token-capture{path}", json=body)
    assert resp.status_code == 200
    tokens = TokenCaptureStore(tmp_path).read_entries("task0-rollCut")
    assert len(tokens) == 1
    assert tokens[0].finish_reason == "length"


def test_tokens_captured_even_when_eval_capture_disabled(tmp_path):
    config = {"token_id_capture": {"enabled": True, "dir": str(tmp_path)}}
    client = TestClient(_server(config).setup_webserver())
    resp = client.post("/ng-rollout/task1-roll0/training-token-capture/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200
    assert len(TokenCaptureStore(tmp_path).read_entries("task1-roll0")) == 1
    # No eval capture file was written.
    assert read_model_call_records(CaptureStore(tmp_path), "task1-roll0") == []


def test_observability_prefix_does_not_enable_training_token_capture(tmp_path):
    """Rollout correlation is neutral; token capture requires explicit path intent."""
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    resp = client.post("/ng-rollout/observed-only/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200
    assert TokenCaptureStore(tmp_path).read_entries("observed-only") == []
    assert len(read_model_call_records(CaptureStore(tmp_path), "observed-only")) == 1


def test_uncorrelated_call_captures_nothing(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    resp = client.post("/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200
    # No rollout prefix -> nothing recorded, no file created.
    assert list(tmp_path.glob("*.tokens.jsonl")) == []


def test_unimplemented_model_discovery_does_not_mark_capture_incomplete(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    response = client.get("/ng-rollout/models-roll0/training-token-capture/v1/models")

    assert response.status_code == 404
    assert TokenCaptureStore(tmp_path).freeze_now("models-roll0").incomplete is False


def test_unimplemented_method_does_not_mark_capture_incomplete(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.get("/metadata")
    async def metadata():
        return {"kind": "metadata"}

    client = TestClient(app)
    response = client.post("/ng-rollout/probe-roll0/training-token-capture/metadata")

    assert response.status_code == 405
    assert TokenCaptureStore(tmp_path).freeze_now("probe-roll0").incomplete is False


def test_successful_unknown_capture_path_fails_closed(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.post("/v1/unsupported-generation")
    async def unsupported_generation():
        return {"output": "generated"}

    client = TestClient(app)
    response = client.post(
        "/ng-rollout/unknown-roll0/training-token-capture/v1/unsupported-generation",
        json={"input": "hi"},
    )

    assert response.status_code == 200
    assert TokenCaptureStore(tmp_path).freeze_now("unknown-roll0").incomplete is True


def test_unknown_head_request_fails_closed(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.head("/metadata")
    async def metadata():
        return Response(status_code=200)

    client = TestClient(app)
    response = client.head("/ng-rollout/head-roll0/training-token-capture/metadata")

    assert response.status_code == 200
    assert TokenCaptureStore(tmp_path).freeze_now("head-roll0").incomplete is True


def test_unknown_redirect_fails_closed(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.get("/redirect")
    async def redirect():
        return RedirectResponse("/v1/responses", status_code=307)

    client = TestClient(app, follow_redirects=False)
    response = client.get("/ng-rollout/redirect-roll0/training-token-capture/redirect")

    assert response.status_code == 307
    assert response.headers["location"] == "/ng-rollout/redirect-roll0/training-token-capture/v1/responses"
    assert TokenCaptureStore(tmp_path).freeze_now("redirect-roll0").incomplete is True


def test_router_redirect_preserves_capture_prefix(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.get("/metadata/")
    async def metadata():
        return {"kind": "metadata"}

    client = TestClient(app, follow_redirects=False)
    response = client.get("/ng-rollout/router-redirect-roll0/training-token-capture/metadata")

    assert response.status_code == 307
    assert (
        response.headers["location"]
        == "http://testserver/ng-rollout/router-redirect-roll0/training-token-capture/metadata/"
    )
    assert TokenCaptureStore(tmp_path).freeze_now("router-redirect-roll0").incomplete is True


@pytest.mark.parametrize("status", [204, 400, 500])
def test_unknown_status_other_than_not_found_or_method_not_allowed_fails_closed(tmp_path, status):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.get("/status")
    async def status_response():
        return Response(status_code=status)

    client = TestClient(app)
    response = client.get("/ng-rollout/status-roll0/training-token-capture/status")

    assert response.status_code == status
    assert TokenCaptureStore(tmp_path).freeze_now("status-roll0").incomplete is True


def test_unknown_exception_before_response_fails_closed(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    @app.get("/crash")
    async def crash():
        raise RuntimeError("boom")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/ng-rollout/crash-roll0/training-token-capture/crash")

    assert response.status_code == 500
    assert TokenCaptureStore(tmp_path).freeze_now("crash-roll0").incomplete is True


def test_unknown_request_without_response_start_fails_closed(tmp_path):
    app = _server(_both_enabled(tmp_path)).setup_webserver()

    async def silent_app(scope, receive, send):
        return

    app.mount("/silent", silent_app)
    client = TestClient(app)

    # No Gym middleware here answers for the app, so the client gets no reply at all.
    with pytest.raises(AssertionError, match="did not receive any response"):
        client.get("/ng-rollout/silent-roll0/training-token-capture/silent/")

    assert TokenCaptureStore(tmp_path).freeze_now("silent-roll0").incomplete is True


def test_model_server_can_declare_successful_non_generating_route(tmp_path):
    config = _both_enabled(tmp_path)

    server = _CapturingModel(
        config=BaseResponsesAPIModelConfig(
            host="0.0.0.0",
            port=8099,
            entrypoint="",
            name="srv",
            token_id_capture_non_generating_requests=[
                {"method": "POST", "path": "/v1/custom-metadata"},
            ],
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict=config),
    )
    app = server.setup_webserver()

    @app.post("/v1/custom-metadata")
    async def custom_metadata():
        return {"capabilities": ["tools"]}

    client = TestClient(app)
    response = client.post(
        "/ng-rollout/declared-roll0/training-token-capture/v1/custom-metadata",
        json={},
    )

    assert response.status_code == 200
    assert TokenCaptureStore(tmp_path).freeze_now("declared-roll0").incomplete is False


def test_embeddings_route_is_non_generating(tmp_path):
    class _EmbeddingsModel(_CapturingModel):
        async def embeddings(self, body: dict = Body()) -> dict:
            return {"data": [{"embedding": [0.5], "index": 0}]}

    client = TestClient(_server(_both_enabled(tmp_path), model_cls=_EmbeddingsModel).setup_webserver())

    response = client.post("/ng-rollout/embed-roll0/training-token-capture/v1/embeddings", json={"input": "hi"})

    assert response.status_code == 200
    assert TokenCaptureStore(tmp_path).freeze_now("embed-roll0").incomplete is False


def test_package_is_dependency_free_leaf():
    """Keep token capture independent of Gym's server stack.

    Framework inference workers import the record and protocols.
    They must not import Ray, FastAPI, uvicorn, or an OpenAI client through this package.
    Importing the package loads none of its modules, so the check loads every name each public API serves.
    A subprocess isolates this check from earlier test imports.
    """
    heavy = ("ray", "fastapi", "starlette", "uvicorn", "aiohttp", "requests", "httpx", "openai", "torch")
    program = (
        "import importlib, sys\n"
        "for package in ('nemo_gym.models.token_capture', 'nemo_gym.models.token_capture.staging'):\n"
        "    module = importlib.import_module(package)\n"
        "    for name in module._PUBLIC_API:\n"
        "        getattr(module, name)\n"
        f"print(','.join(m for m in {heavy!r} if m in sys.modules))"
    )
    proc = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "", f"leaf package pulled in: {proc.stdout.strip()}"


def test_streamed_messages_capture_tokens_absent_from_the_stream(tmp_path):
    """Capture tokens before streaming Anthropic messages.

    Token ids exist only on the assembled response.
    Anthropic conversion omits them from SSE.
    This test covers the complete served path.
    """
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    with client.stream(
        "POST",
        "/ng-rollout/stream0-roll0/training-token-capture/v1/messages",
        json={
            "model": "claude-x",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    # Nothing on the wire carries token ids.
    assert "generation_token_ids" not in body
    assert "prompt_token_ids" not in body
    # ...yet the record is complete.
    entries = TokenCaptureStore(tmp_path).read_entries("stream0-roll0")
    assert len(entries) == 1
    assert entries[0].generation_token_ids == GTOKS
    assert entries[0].prompt_token_ids == PTOKS
    assert entries[0].output_items, "content must be captured alongside the tokens"


def test_capture_failure_marks_the_rollout_incomplete(tmp_path, monkeypatch):
    """Mark a rollout incomplete when capture loses a call.

    A bad payload must not break the model call.
    Consumers must still detect the missing record.
    """
    store = TokenCaptureStore(tmp_path)

    async def boom(self, entry):
        raise RuntimeError("sink is down")

    monkeypatch.setattr(TokenCaptureStore, "put", boom)
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    # The model call still succeeds.
    resp = client.post("/ng-rollout/fail0-roll0/training-token-capture/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200
    assert store.read_entries("fail0-roll0") == []
    assert store.is_incomplete("fail0-roll0")


class _SilentModel(_CapturingModel):
    """A model server that answers normally but returns no token ids."""

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        response = _training_response("hi with no tokens")
        for field in ("prompt_token_ids", "generation_token_ids", "generation_log_probs"):
            setattr(response.output[0], field, None)
        return response


def _silent_server(global_config_dict) -> SimpleResponsesAPIModel:
    return _SilentModel(
        config=BaseResponsesAPIModelConfig(host="0.0.0.0", port=8099, entrypoint="", name="srv"),
        server_client=MagicMock(spec=ServerClient, global_config_dict=global_config_dict),
    )


def test_a_response_without_token_ids_marks_the_rollout_incomplete(tmp_path):
    """Treat missing token ids as an incomplete capture.

    Silent omission makes the rollout look complete.
    Generated tokens may then enter the next prompt with mask zero.
    """
    client = TestClient(_silent_server(_both_enabled(tmp_path)).setup_webserver())
    resp = client.post("/ng-rollout/silent0-roll0/training-token-capture/v1/responses", json={"input": "hi"})
    # The model call itself still succeeds; capture never breaks the harness's run.
    assert resp.status_code == 200

    store = TokenCaptureStore(tmp_path)
    assert store.read_entries("silent0-roll0") == []
    assert store.is_incomplete("silent0-roll0")


def _external_mode(tmp_path) -> dict:
    """Capture on, no destination in this process: records are staged elsewhere."""
    return {
        "observability_enabled": False,
        "token_id_capture": {"enabled": True, "rebuild_response": False, "allow_unresolved_continuations": True},
    }


def test_external_mode_still_mints_identity_for_a_correlated_call(tmp_path):
    """Create capture identity without a local destination.

    Framework inference workers use the identity minted here.
    Local destination availability must not gate that identity.
    """
    seen = {}

    class _Peek(_CapturingModel):
        async def responses(self, request: Request, body=Body()) -> NeMoGymResponse:
            context = current_capture_context()
            seen["rollout_id"] = context.capture_key if context else None
            seen["model_call_id"] = context.model_call_id if context else None
            seen["sink"] = context.token_sink if context else "no context"
            return _training_response("hi")

    model = _Peek(
        config=BaseResponsesAPIModelConfig(host="0.0.0.0", port=8099, entrypoint="", name="srv"),
        server_client=MagicMock(spec=ServerClient, global_config_dict=_external_mode(tmp_path)),
    )
    assert (
        TestClient(model.setup_webserver())
        .post("/ng-rollout/ext0-r0/training-token-capture/v1/responses", json={"input": "hi"})
        .status_code
        == 200
    )

    assert seen["rollout_id"] == "ext0-r0"
    assert seen["model_call_id"], "a call id has to be minted for the staged record to key on"
    assert seen["sink"] is None, "no destination in this process"


def test_external_mode_does_not_mark_a_token_less_response_incomplete(tmp_path):
    """Leave completeness to external staging without a local destination.

    This process cannot distinguish a lost call from normal external capture.
    Marking locally would mask every rollout.
    """
    client = TestClient(_silent_server(_external_mode(tmp_path)).setup_webserver())
    assert (
        client.post("/ng-rollout/ext1-r0/training-token-capture/v1/responses", json={"input": "hi"}).status_code == 200
    )
    assert list(tmp_path.glob("**/*.incomplete")) == []


def test_a_committed_call_is_not_marked_even_without_token_ids(tmp_path):
    """A caller that had the arrays when this process did not has already accounted for the call."""
    store = TokenCaptureStore(tmp_path)
    context = CaptureContext(capture_key="cm0-r0", model_call_id="c1", token_sink=store)
    token = set_token_sink(context)
    try:
        asyncio.run(
            commit_entry(
                TokenEntry(
                    capture_key="cm0-r0",
                    model_call_id="c1",
                    prompt_token_ids=PTOKS,
                    generation_token_ids=GTOKS,
                    generation_log_probs=LPS,
                )
            )
        )
        assert context.committed is True
        asyncio.run(capture_tokens({"output": [{"type": "message"}]}))
    finally:
        reset_token_sink(token)

    assert not store.is_incomplete("cm0-r0"), "the call was recorded, so it is not a hole"


def test_untagged_traffic_without_token_ids_marks_nothing(tmp_path):
    """No rollout prefix means no sink, so there is no rollout to call incomplete."""
    client = TestClient(_silent_server(_both_enabled(tmp_path)).setup_webserver())
    assert client.post("/v1/responses", json={"input": "hi"}).status_code == 200
    assert list(tmp_path.glob("**/*.incomplete")) == []


def test_delete_removes_records_and_marker(tmp_path):
    store = TokenCaptureStore(tmp_path)
    store.append(
        TokenEntry(
            capture_key="gone-0",
            model_call_id="c",
            prompt_token_ids=PTOKS,
            generation_token_ids=GTOKS,
            generation_log_probs=LPS,
        )
    )
    asyncio.run(store.mark_incomplete("gone-0", "c"))
    asyncio.run(store.record_engine_refusal("gone-0", model_call_id="c2", code="context_length_exceeded"))
    assert store.path_for("gone-0").exists() and store.is_incomplete("gone-0")
    store.delete_now(["gone-0"])
    assert not store.path_for("gone-0").exists()
    assert not store.is_incomplete("gone-0")
    # The refusal went with the state file.
    assert not store.state_path_for("gone-0").exists()
    assert store.freeze_now("gone-0").engine_refusals == ()
    # Idempotent: consuming a rollout twice must not raise.
    store.delete_now(["gone-0"])


def test_concurrent_appends_to_one_rollout_stay_intact(tmp_path):
    """Keep concurrent writers from interleaving partial records.

    The exclusive file lock covers threads and processes.
    """
    import concurrent.futures

    store = TokenCaptureStore(tmp_path)
    entries = [
        TokenEntry(
            capture_key="r0",
            model_call_id=f"call-{i}",
            prompt_token_ids=list(range(200)),
            generation_token_ids=[i] * 64,
            generation_log_probs=[-0.1] * 64,
        )
        for i in range(32)
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(store.append, entries))

    read_back = store.read_entries("r0")
    assert len(read_back) == 32
    assert sorted(e.model_call_id for e in read_back) == sorted(e.model_call_id for e in entries)
    # Every line parsed, so no write landed inside another.
    assert all(len(e.generation_token_ids) == 64 for e in read_back)


# --- framework-owned sink: the documented extension point ---------------------


class _RecordingSink:
    """Implement ``TokenSink`` without a file store.

    Framework transports may keep no local files.
    The capture path must accept this protocol-only implementation.
    """

    def __init__(self) -> None:
        self.entries: list[TokenEntry] = []
        self.incomplete: list[tuple[str, str]] = []

    async def put(self, entry: TokenEntry) -> None:
        self.entries.append(entry)

    async def mark_incomplete(self, rollout_id: str, model_call_id: str = "", *, identity=None) -> None:
        self.incomplete.append((rollout_id, model_call_id))

    async def close(self) -> None:
        pass


@pytest.fixture
def installed_sink():
    sink = _RecordingSink()
    install_token_sink(sink)
    try:
        yield sink
    finally:
        install_token_sink(None)


def test_installed_sink_receives_entries_without_a_capture_dir(installed_sink):
    """The framework path: capture on, no directory anywhere, records still arrive."""
    config = {"token_id_capture": {"enabled": True, "rebuild_response": False, "allow_unresolved_continuations": True}}
    client = TestClient(_server(config).setup_webserver())
    resp = client.post("/ng-rollout/task0-sink0/training-token-capture/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200
    assert len(installed_sink.entries) == 1
    assert installed_sink.entries[0].generation_token_ids == GTOKS
    assert installed_sink.entries[0].capture_key == "task0-sink0"


def test_config_allows_no_directory_when_a_sink_is_installed(installed_sink):
    """Requiring a directory would block the sink-only deployment the docstring describes."""
    assert TokenCaptureConfig.model_validate(_block()).resolved_dir() is None


def test_config_allows_capture_with_no_destination_at_all():
    """Allow external staging without a local store.

    This process still resolves the capture identity.
    """
    cfg = TokenCaptureConfig.model_validate(_block())
    assert cfg.enabled is True
    assert cfg.resolved_dir() is None
    assert cfg.build_sink() is None


def test_installed_sink_is_marked_incomplete_through_the_protocol(installed_sink, monkeypatch):
    """Send incomplete state through the ``TokenSink`` protocol.

    Capture code must not require concrete store attributes.
    """

    async def boom(entry):
        raise RuntimeError("transport down")

    monkeypatch.setattr(installed_sink, "put", boom)
    client = TestClient(
        _server(
            {"token_id_capture": {"enabled": True, "rebuild_response": False, "allow_unresolved_continuations": True}}
        ).setup_webserver()
    )
    resp = client.post("/ng-rollout/task0-sink1/training-token-capture/v1/responses", json={"input": "hi"})
    assert resp.status_code == 200  # capture never fails the model call
    assert installed_sink.incomplete == [("task0-sink1", installed_sink.incomplete[0][1])]


def test_a_sink_without_mark_incomplete_is_refused_at_install():
    """Reject a sink that cannot report a lost call.

    Without ``mark_incomplete``, a failed write could leave no durable evidence.
    Installation rejects that sink before it can silently lose capture records.
    """

    class _PutOnlySink:
        async def put(self, entry):
            raise RuntimeError("transport down")

    from nemo_gym.models.token_capture.protocols import installed_token_sink

    with pytest.raises(TypeError, match="mark_incomplete"):
        install_token_sink(_PutOnlySink())
    assert installed_token_sink() is None


def test_commit_entry_records_a_call_with_no_token_fields_on_the_response(installed_sink):
    """Allow engine-side capture to commit an existing entry.

    Engine-side callers already have the token arrays.
    They should share the standard durability path.
    """
    entry = TokenEntry(
        capture_key="task0-sink3",
        model_call_id="mc-1",
        prompt_token_ids=PTOKS,
        generation_token_ids=GTOKS,
        generation_log_probs=LPS,
    )
    token = set_token_sink(CaptureContext(capture_key="task0-sink3", model_call_id="mc-1", token_sink=installed_sink))
    try:
        asyncio.run(commit_entry(entry))
    finally:
        reset_token_sink(token)
    assert len(installed_sink.entries) == 1
    # The commit step stamps lineage even when the caller skips extraction.
    assert installed_sink.entries[0].cum_len == len(PTOKS) + len(GTOKS)
    assert installed_sink.entries[0].digest


def test_records_carry_a_schema_version():
    """Writer and reader are different processes and may be different repositories."""
    assert TOKEN_ENTRY_RECORD_SCHEMA_VERSION == 2
    entry = TokenEntry(
        capture_key="r",
        model_call_id="c",
        prompt_token_ids=[1],
        generation_token_ids=[2],
        generation_log_probs=[-0.1],
    )
    assert entry.schema_version == TOKEN_ENTRY_RECORD_SCHEMA_VERSION
    assert "schema_version" in entry.model_dump_json()


def test_a_malformed_token_payload_does_not_fail_the_model_call(installed_sink):
    """Guard record construction failures.

    ``capture_tokens`` runs on the model response path.
    Invalid token fields must not fail the model call.
    The rollout must still be marked incomplete.
    """
    entry_ctor = TokenEntry

    def _bad_entry(**kwargs):
        # Stand in for a payload that fails validation, e.g. token ids that are not integers.
        raise ValueError("prompt_token_ids: not a list of ints")

    with patch("nemo_gym.models.token_capture.sink.TokenEntry", _bad_entry):
        client = TestClient(
            _server(
                {
                    "token_id_capture": {
                        "enabled": True,
                        "rebuild_response": False,
                        "allow_unresolved_continuations": True,
                    }
                }
            ).setup_webserver()
        )
        resp = client.post("/ng-rollout/task0-bad0/training-token-capture/v1/responses", json={"input": "hi"})

    assert resp.status_code == 200, "a malformed token payload must not fail the model call"
    assert installed_sink.entries == [], "nothing should have been written"
    assert [r for r, _ in installed_sink.incomplete] == ["task0-bad0"], (
        "the rollout lost a call and must not look complete"
    )
    assert entry_ctor is TokenEntry  # patch scoped


def test_capture_stamps_cum_len_and_digest(tmp_path):
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    client.post("/ng-rollout/lineage0-roll0/training-token-capture/v1/responses", json={"input": "hi"})
    (entry,) = TokenCaptureStore(tmp_path).read_entries("lineage0-roll0")
    assert entry.cum_len == len(PTOKS) + len(GTOKS)
    assert entry.digest == compute_digest(PTOKS + GTOKS)
    # A missing parent link makes the builder match strict token prefixes.
    assert entry.parent_call_id is None


def test_digest_round_trip_and_stamp_lineage():
    entry = TokenEntry(
        capture_key="r",
        model_call_id="c",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.5],
    )
    stamp_lineage(entry, "parent-1")
    assert cumulative_tokens(entry) == [1, 2, 3]
    assert entry.cum_len == 3
    assert entry.parent_call_id == "parent-1"
    assert entry.digest == compute_digest([1, 2, 3])
    # Distinct sequences must not collide.
    # The empty sequence has a stable digest.
    assert compute_digest([1, 2, 3]) != compute_digest([1, 2, 4])
    assert compute_digest([]) == compute_digest([])
    with pytest.raises(ValueError):
        compute_digest([-1])


def test_fingerprint_ignores_non_assistant_turns():
    """Use only model-authored turns for lineage lookup."""
    a = assistant_fingerprint([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
    b = assistant_fingerprint([{"role": "user", "content": "DIFFERENT"}, {"role": "assistant", "content": "a"}])
    assert a == b != ""
    # A request without an assistant turn starts a new conversation.
    assert assistant_fingerprint([{"role": "user", "content": "q"}]) == ""


@pytest.mark.parametrize("fingerprint", [assistant_fingerprint, conversation_digest])
def test_fingerprint_preserves_namespaced_tool_identity(fingerprint):
    call = {"type": "function_call", "call_id": "call-1", "name": "weather", "arguments": '{"city":"Paris"}'}
    served = {**call, "namespace": "functions"}
    backend = {**call, "name": "functions__weather"}
    assert fingerprint([served]) == fingerprint([backend])
    assert fingerprint([served]) != fingerprint([{**served, "namespace": "other"}])
    assert fingerprint([served]) != fingerprint([call])


def test_fingerprint_survives_tool_argument_reserialization():
    """Match tool arguments across equivalent JSON serializations."""
    compact = [
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": '{"b":1,"a":2}'}}]}
    ]
    pretty = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "f", "arguments": '{\n  "a": 2,\n  "b": 1\n}'}}],
        }
    ]
    assert assistant_fingerprint(compact) == assistant_fingerprint(pretty)


def test_lineage_resolves_the_parent_across_a_turn():
    lineage = RolloutLineage()
    first_request = [{"role": "user", "content": "hello"}]
    lineage.record("call-1", first_request + [{"role": "assistant", "content": "hi"}], [1, 2, 3], "d1")

    # The next request echoes the assistant turn.
    second_request = first_request + [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "more"}]
    parent = lineage.resolve(second_request)
    assert parent.status == ParentResolutionStatus.RESOLVED
    assert parent.match is not None and parent.match.model_call_id == "call-1"
    assert parent.match.cumulative_token_ids == (1, 2, 3)


def test_lineage_record_is_idempotent():
    lineage = RolloutLineage()
    messages = [{"role": "assistant", "content": "hi"}]
    lineage.record("call-1", messages, [1, 2, 3], "d1")
    lineage.record("call-1", messages, [1, 2, 3], "d1")

    parent = lineage.resolve(messages)
    assert parent.status == ParentResolutionStatus.RESOLVED
    assert parent.match is not None and parent.match.model_call_id == "call-1"


def test_lineage_rejects_a_conflicting_call_identity():
    lineage = RolloutLineage()
    lineage.record("call-1", [{"role": "assistant", "content": "a"}], [1], "d1")

    with pytest.raises(ValueError, match="conflicting lineage record"):
        lineage.record("call-1", [{"role": "assistant", "content": "b"}], [2], "d2")


def test_lineage_misses_on_a_rewritten_history():
    """Treat compacted or rewritten model history as unresolved."""
    lineage = RolloutLineage()
    lineage.record("call-1", [{"role": "assistant", "content": "hi"}], [1, 2, 3], "d1")
    assert (
        lineage.resolve([{"role": "assistant", "content": "a summary of the above"}]).status
        == ParentResolutionStatus.UNRESOLVED
    )


def test_duplicate_inline_tokens_with_different_finish_reasons_are_ambiguous():
    lineage = RolloutLineage()
    question = [{"role": "user", "content": "board"}]
    move = [{"role": "assistant", "content": "move"}]
    for call_id, reason in (("a", "length"), ("b", "stop")):
        entry = TokenEntry(**(_entry_fields() | {"model_call_id": call_id}), output_items=move, finish_reason=reason)
        stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
        stamp_continuation(entry, question)
        lineage.add_entry(entry)
    parent = lineage.resolve(question + move)
    assert parent.status == ParentResolutionStatus.UNRESOLVED
    assert parent.reason == "ambiguous"


def test_lineage_refuses_an_ambiguous_parent():
    """Refuse to guess between calls with identical output."""
    lineage = RolloutLineage()
    messages = [{"role": "assistant", "content": "same"}]
    lineage.record("call-a", messages, [1, 2], "da")
    lineage.record("call-b", messages, [3, 4], "db")
    assert lineage.resolve(messages).status == ParentResolutionStatus.UNRESOLVED


def test_lineage_is_a_tree_so_forks_get_the_parent_not_the_previous_call():
    """Resolve both branches to their shared parent.

    A running cursor would give the second branch the first branch's generation.
    Exact prefix supply would then consume the wrong cumulative tokens.
    """
    lineage = RolloutLineage()
    shared = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "plan"}]
    lineage.record("parent", shared, [1, 2, 3], "dp")
    lineage.record(
        "branch-a",
        shared + [{"role": "user", "content": "a"}, {"role": "assistant", "content": "A"}],
        [1, 2, 3, 4],
        "da",
    )

    # The second branch continues the shared parent.
    second = shared + [{"role": "user", "content": "b"}]
    parent = lineage.resolve(second)
    assert parent.status == ParentResolutionStatus.RESOLVED
    assert parent.match is not None and parent.match.model_call_id == "parent"
    assert parent.match.cumulative_token_ids == (1, 2, 3)


def test_lineage_index_is_bounded():
    """Bound worker-local lineage for abandoned rollouts."""
    index = LineageIndex(max_rollouts=3)
    for i in range(10):
        index.for_rollout(f"r{i}")
    assert len(index) == 3


def _put_shared_file_entry(
    root: str,
    rollout_id: str = "process-shared",
    model_call_id: str = "child-process-call",
    response_text: str = "hi",
) -> None:
    request = [{"role": "user", "content": "hello"}]
    entry = TokenEntry(
        capture_key=rollout_id,
        model_call_id=model_call_id,
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
        output_items=[{"role": "assistant", "content": response_text}],
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    stamp_continuation(entry, request)
    TokenCaptureStore(root).append(entry)


def _put_shared_file_delta_chain(root: str, depth: int) -> tuple[list[dict], list[int]]:
    """Write a resolved delta chain and return its next request and cumulative tokens."""
    rollout_id = "delta-chain"
    request = [{"role": "user", "content": "start"}]
    cumulative: list[int] = []
    store = TokenCaptureStore(root)
    for index in range(depth):
        output = [{"role": "assistant", "content": f"answer-{index}"}]
        parent_call_id = f"call-{index - 1}" if index else None
        parent_resolution = ParentResolutionStatus.RESOLVED if index else ParentResolutionStatus.ROOT
        prompt_tokens = [10 + index]
        generation_tokens = [100 + index]
        cumulative = cumulative + prompt_tokens + generation_tokens
        entry = TokenEntry(
            capture_key=rollout_id,
            model_call_id=f"call-{index}",
            prompt_token_ids=prompt_tokens,
            generation_token_ids=generation_tokens,
            generation_log_probs=[-0.1],
            output_items=output,
            parent_call_id=parent_call_id,
            parent_resolution=parent_resolution,
            prompt_is_delta=index > 0,
        )
        stamp_continuation(entry, request)
        stamp_lineage(
            entry,
            parent_call_id,
            parent_resolution=parent_resolution,
            cumulative=cumulative,
        )
        store.append(entry)
        request.extend(output)
        request.append({"role": "user", "content": f"continue-{index}"})
    return request, cumulative


async def test_file_lineage_resolves_across_independent_worker_instances(tmp_path):
    reader = FileLineageStore(tmp_path)
    request = [{"role": "user", "content": "hello"}]
    response = [{"role": "assistant", "content": "hi"}]
    _put_shared_file_entry(str(tmp_path), "shared-rollout", "call-1")

    parent = await reader.resolve(
        "shared-rollout", request + response + [{"role": "user", "content": "next"}], identity=UNNAMED_IDENTITY
    )

    assert parent.status == ParentResolutionStatus.RESOLVED
    assert parent.match is not None
    assert parent.match.model_call_id == "call-1"
    assert parent.match.cumulative_token_ids == (1, 2, 3)


async def test_file_lineage_batch_loads_and_flattens_a_delta_chain(tmp_path):
    request, expected_tokens = _put_shared_file_delta_chain(str(tmp_path), depth=100)
    resolver = FileLineageStore(tmp_path)

    with patch.object(resolver, "_load_entries", wraps=resolver._load_entries) as load_entries:
        resolution = await resolver.resolve("delta-chain", request, identity=UNNAMED_IDENTITY)

    assert resolution.status == ParentResolutionStatus.RESOLVED
    assert resolution.match is not None
    assert resolution.match.model_call_id == "call-99"
    assert resolution.match.cumulative_token_ids == tuple(expected_tokens)
    load_entries.assert_called_once()
    assert len(load_entries.call_args.args[1]) == 100


async def test_file_lineage_reuses_the_latest_materialized_parent(tmp_path):
    request, expected_tokens = _put_shared_file_delta_chain(str(tmp_path), depth=100)
    resolver = FileLineageStore(tmp_path)
    assert (
        await resolver.resolve("delta-chain", request, identity=UNNAMED_IDENTITY)
    ).status == ParentResolutionStatus.RESOLVED

    output = [{"role": "assistant", "content": "answer-100"}]
    expected_tokens.extend([110, 200])
    entry = TokenEntry(
        capture_key="delta-chain",
        model_call_id="call-100",
        prompt_token_ids=[110],
        generation_token_ids=[200],
        generation_log_probs=[-0.1],
        output_items=output,
        parent_call_id="call-99",
        parent_resolution=ParentResolutionStatus.RESOLVED,
        prompt_is_delta=True,
    )
    stamp_continuation(entry, request)
    stamp_lineage(
        entry,
        "call-99",
        parent_resolution=ParentResolutionStatus.RESOLVED,
        cumulative=expected_tokens,
    )
    TokenCaptureStore(tmp_path).append(entry)
    request.extend(output)
    request.append({"role": "user", "content": "continue-100"})

    with patch.object(resolver, "_load_entries", wraps=resolver._load_entries) as load_entries:
        resolution = await resolver.resolve("delta-chain", request, identity=UNNAMED_IDENTITY)

    assert resolution.match is not None
    assert resolution.match.cumulative_token_ids == tuple(expected_tokens)
    assert len(load_entries.call_args.args[1]) == 1


async def test_file_lineage_cache_is_lru_and_keeps_nodes_metadata_only(tmp_path):
    resolver = FileLineageStore(tmp_path, max_cached_rollouts=2)
    continuation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "next"},
    ]
    for rollout_id in ("r-a", "r-b", "r-c"):
        _put_shared_file_entry(str(tmp_path), rollout_id, f"{rollout_id}-c1")

    await resolver.resolve("r-a", continuation, identity=UNNAMED_IDENTITY)
    await resolver.resolve("r-b", continuation, identity=UNNAMED_IDENTITY)
    await resolver.resolve("r-a", continuation, identity=UNNAMED_IDENTITY)
    await resolver.resolve("r-c", continuation, identity=UNNAMED_IDENTITY)

    assert "r-a" in resolver._cache
    assert "r-b" not in resolver._cache
    node = resolver._cache["r-a"][2][(None, None)].by_call_id["r-a-c1"]
    assert node.cum_tokens is None
    assert node.entry_offset >= 0

    cold = await resolver.resolve("r-b", continuation, identity=UNNAMED_IDENTITY)
    assert cold.status == ParentResolutionStatus.RESOLVED
    assert cold.match is not None
    assert cold.match.cumulative_token_ids == (1, 2, 3)


async def test_file_lineage_materialized_cache_has_a_global_token_bound(tmp_path):
    resolver = FileLineageStore(tmp_path, max_cached_tokens=4)
    continuation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "next"},
    ]
    for rollout_id in ("r-a", "r-b"):
        _put_shared_file_entry(str(tmp_path), rollout_id, f"{rollout_id}-c1")
        assert (
            await resolver.resolve(rollout_id, continuation, identity=UNNAMED_IDENTITY)
        ).status == ParentResolutionStatus.RESOLVED

    assert "r-a" not in resolver._materialized
    assert resolver._materialized["r-b"][1] == (1, 2, 3)
    assert resolver._materialized_tokens == 3


def test_file_lineage_uses_bounded_striped_locks(tmp_path):
    resolver = FileLineageStore(tmp_path)

    for index in range(10_000):
        resolver._rollout_lock(f"r-{index}")

    assert len(resolver._rollout_locks) == 256


async def test_file_lineage_appends_without_rewriting_prior_records(tmp_path):
    _put_shared_file_entry(str(tmp_path), "shared-rollout", "call-1", "first")
    path = tmp_path / "shared-rollout.tokens.jsonl"
    first_payload = path.read_bytes()
    first_inode = path.stat().st_ino

    _put_shared_file_entry(str(tmp_path), "shared-rollout", "call-2", "second")

    payload = path.read_bytes()
    assert path.stat().st_ino == first_inode
    assert payload.startswith(first_payload)
    assert len(payload.splitlines()) == 2


async def test_file_lineage_resolves_across_spawned_worker_processes(tmp_path):
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_put_shared_file_entry, args=(str(tmp_path),))
    process.start()
    # A spawned worker re-imports this test module, which is slow on a loaded host.
    # Join returns as soon as the worker exits.
    # The bound only keeps a hung worker from stalling the suite.
    try:
        process.join(timeout=120)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()

    store = FileLineageStore(tmp_path)
    parent = await store.resolve(
        "process-shared",
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "next"},
        ],
        identity=UNNAMED_IDENTITY,
    )
    assert parent.status == ParentResolutionStatus.RESOLVED
    assert parent.match is not None and parent.match.model_call_id == "child-process-call"


async def test_failed_token_commit_never_becomes_resolver_visible(tmp_path, monkeypatch):
    token_store = TokenCaptureStore(tmp_path)
    resolver = FileLineageStore(tmp_path)
    request = [{"role": "user", "content": "hello"}]
    entry = TokenEntry(
        capture_key="failed-publication",
        model_call_id="call-1",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
        output_items=[{"role": "assistant", "content": "hi"}],
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    stamp_continuation(entry, request)

    # The model server registers the call's intent before dispatch. It is what shows the resolver that this
    # lineage scope has called, so the next request is not taken for its first.
    await token_store.begin_call(entry.capture_key, entry.model_call_id, identity=UNNAMED_IDENTITY)
    monkeypatch.setattr(token_store, "append", MagicMock(side_effect=RuntimeError("write failed")))
    with pytest.raises(RuntimeError, match="write failed"):
        await token_store.put(entry)

    resolution = await resolver.resolve(
        entry.capture_key,
        request + entry.output_items + [{"role": "user", "content": "next"}],
        identity=UNNAMED_IDENTITY,
    )
    assert resolution.status == ParentResolutionStatus.UNRESOLVED


async def test_retirement_invalidates_warm_worker_indexes(tmp_path):
    _put_shared_file_entry(str(tmp_path), "retired-rollout", "call-1")
    resolver = FileLineageStore(tmp_path)
    continuation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "next"},
    ]
    assert (
        await resolver.resolve("retired-rollout", continuation, identity=UNNAMED_IDENTITY)
    ).status == ParentResolutionStatus.RESOLVED

    token_store = TokenCaptureStore(tmp_path)
    lock_inode = token_store.lock_path_for("retired-rollout").stat().st_ino
    snapshot = await token_store.freeze("retired-rollout")
    assert await token_store.drop(
        "retired-rollout",
        snapshot_id=snapshot.snapshot_id,
        version=snapshot.version,
    )

    assert (
        await resolver.resolve("retired-rollout", continuation, identity=UNNAMED_IDENTITY)
    ).status == ParentResolutionStatus.UNRESOLVED
    assert token_store.lock_path_for("retired-rollout").stat().st_ino == lock_inode
    with pytest.raises(RuntimeError, match="retired"):
        _put_shared_file_entry(str(tmp_path), "retired-rollout", "late-call")


def test_served_calls_link_to_their_parent(tmp_path):
    """Record the echoed first call as the second call's parent."""
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    first = [{"role": "user", "content": "hello"}]
    client.post("/ng-rollout/lin0-roll0/training-token-capture/v1/chat/completions", json={"messages": first})
    entries = TokenCaptureStore(tmp_path).read_entries("lin0-roll0")
    assert len(entries) == 1 and entries[0].parent_call_id is None
    assert entries[0].parent_resolution == ParentResolutionStatus.ROOT
    assert entries[0].continuation_fingerprint
    assert entries[0].continuation_context_digest

    content = entries[0].output_items[0]["content"]
    served_text = content if isinstance(content, str) else content[0]["text"]
    second = first + [{"role": "assistant", "content": served_text}, {"role": "user", "content": "more"}]
    client.post("/ng-rollout/lin0-roll0/training-token-capture/v1/chat/completions", json={"messages": second})

    entries = TokenCaptureStore(tmp_path).read_entries("lin0-roll0")
    assert len(entries) == 2
    assert entries[1].parent_call_id == entries[0].model_call_id
    assert entries[1].parent_resolution == ParentResolutionStatus.RESOLVED


class _BlankTextToolModel(_CapturingModel):
    """Serve whitespace text before a tool call, as a policy can between its reasoning and the call."""

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        response = _training_response(" \n")
        call = NeMoGymResponseFunctionToolCall(
            type="function_call", id="call-1", call_id="call-1", name="check", arguments="{}", status="completed"
        )
        return response.model_copy(update={"output": [*response.output, call]})


@pytest.mark.parametrize("stream", [False, True])
def test_messages_echo_with_blank_text_links_to_its_parent(tmp_path, stream):
    """Serve blank text as generated, so an unchanged Messages echo matches ordinary capture."""
    client = TestClient(_server(_both_enabled(tmp_path), model_cls=_BlankTextToolModel).setup_webserver())
    path = "/ng-rollout/blank0/training-token-capture/v1/messages"
    first = [{"role": "user", "content": "task"}]
    response = client.post(path, json={"messages": first, "stream": stream, **_MSG_ARGS})
    served = _reconstruct_streamed_response(response.content, "messages") if stream else response.json()
    assert [block["type"] for block in served["content"]] == ["text", "tool_use"]
    result = {"type": "tool_result", "tool_use_id": "call-1", "content": "ok"}
    second = first + [{"role": "assistant", "content": served["content"]}, {"role": "user", "content": [result]}]
    client.post(path, json={"messages": second, "stream": stream, **_MSG_ARGS})

    entries = TokenCaptureStore(tmp_path).read_entries("blank0")
    assert len(entries) == 2
    assert entries[0].prompt_token_ids == PTOKS
    assert entries[0].generation_token_ids == GTOKS
    assert entries[0].generation_log_probs == LPS
    assert entries[0].token_item_index == 0
    assert entries[0].output_items[0]["content"][0]["text"] == " \n"
    assert entries[1].parent_resolution == ParentResolutionStatus.RESOLVED
    assert entries[1].parent_call_id == entries[0].model_call_id


def test_separate_model_worker_instances_share_committed_lineage(tmp_path):
    config = _both_enabled(tmp_path)
    worker_a = TestClient(_server(config, num_workers=2).setup_webserver())
    worker_b = TestClient(_server(config, num_workers=2).setup_webserver())
    first = [{"role": "user", "content": "hello"}]

    worker_a.post("/ng-rollout/two-workers/training-token-capture/v1/chat/completions", json={"messages": first})
    first_entry = TokenCaptureStore(tmp_path).read_entries("two-workers")[0]
    content = first_entry.output_items[0]["content"]
    served_text = content if isinstance(content, str) else content[0]["text"]
    second = first + [{"role": "assistant", "content": served_text}, {"role": "user", "content": "more"}]
    worker_b.post("/ng-rollout/two-workers/training-token-capture/v1/chat/completions", json={"messages": second})

    entries = TokenCaptureStore(tmp_path).read_entries("two-workers")
    assert len(entries) == 2
    assert entries[1].parent_resolution == ParentResolutionStatus.RESOLVED
    assert entries[1].parent_call_id == entries[0].model_call_id


def test_served_calls_do_not_link_across_a_changed_system_prompt(tmp_path):
    """Reject lineage across a changed system prompt.

    Anthropic sends the system prompt beside the message list.
    Reusing the old prefix would continue instructions that the harness did not send.
    """
    client = TestClient(_server(_both_enabled(tmp_path)).setup_webserver())
    store = TokenCaptureStore(tmp_path)

    def call(rollout, system, messages):
        client.post(
            f"/ng-rollout/{rollout}/training-token-capture/v1/messages",
            json={"system": system, "messages": messages, **_MSG_ARGS},
        )

    first = [{"role": "user", "content": "hello"}]
    call("sys0", "SYSTEM ONE", first)
    served = store.read_entries("sys0")[0]
    content = served.output_items[0]["content"]
    echoed = content if isinstance(content, str) else content[0]["text"]
    second = first + [{"role": "assistant", "content": echoed}, {"role": "user", "content": "more"}]

    # Same conversation, different instructions.
    call("sys0", "SYSTEM TWO", second)
    entries = store.read_entries("sys0")
    assert len(entries) == 2
    assert entries[1].parent_call_id is None
    assert entries[1].parent_resolution == ParentResolutionStatus.UNRESOLVED

    # Unchanged instructions preserve the link.
    call("sys1", "SYSTEM ONE", first)
    call("sys1", "SYSTEM ONE", second)
    linked = store.read_entries("sys1")
    assert len(linked) == 2
    assert linked[1].parent_call_id == linked[0].model_call_id
    assert linked[1].parent_resolution == ParentResolutionStatus.RESOLVED


async def test_lineage_lookup_failure_is_persisted_as_unresolved(tmp_path):
    class _FailingResolver:
        async def resolve(self, rollout_id, request_items, *, identity=None):
            raise RuntimeError("resolver unavailable")

        def is_process_shared(self):
            return True

        async def close(self):
            pass

    store = TokenCaptureStore(tmp_path)
    context = CaptureContext(
        capture_key="lookup-failure",
        model_call_id="call-1",
        token_sink=store,
        lineage_store=_FailingResolver(),
    )
    request = [{"role": "assistant", "content": "prior output"}, {"role": "user", "content": "continue"}]
    token = set_token_sink(context)
    try:
        await resolve_parent(request)
        await capture_tokens(
            {
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": "next output",
                        "prompt_token_ids": PTOKS,
                        "generation_token_ids": GTOKS,
                        "generation_log_probs": LPS,
                    }
                ]
            },
            request_messages=request,
        )
    finally:
        reset_token_sink(token)

    entry = store.read_entries("lookup-failure")[0]
    assert entry.parent_resolution == ParentResolutionStatus.UNRESOLVED
    assert entry.parent_call_id is None


def test_a_changed_tool_schema_breaks_the_link():
    """Reject lineage across a changed tool schema."""
    turn = [{"role": "user", "content": "hi"}, _ASSISTANT_TURN]
    with_search = _request_messages({"messages": turn, "tools": [{"name": "search"}]})
    with_bash = _request_messages({"messages": turn, "tools": [{"name": "bash"}]})

    lineage = RolloutLineage()
    lineage.record("call-1", with_search, [1, 2, 3], "d1")
    assert (
        lineage.resolve(with_search + [{"role": "user", "content": "next"}]).status == ParentResolutionStatus.RESOLVED
    )
    assert (
        lineage.resolve(with_bash + [{"role": "user", "content": "next"}]).status == ParentResolutionStatus.UNRESOLVED
    )


def test_the_envelope_does_not_change_the_lookup_key():
    """Exclude the request envelope from the assistant fingerprint."""
    turn = [{"role": "user", "content": "hi"}, _ASSISTANT_TURN]
    plain = _request_messages({"messages": turn})
    enveloped = _request_messages({"messages": turn, "instructions": "be brief"})
    assert len(enveloped) == len(plain) + 1
    assert assistant_fingerprint(enveloped) == assistant_fingerprint(plain) != ""


def test_the_envelope_is_stable_across_dict_and_model_tools():
    """Normalize equivalent dictionary and model tool schemas."""

    class _Tool(BaseModel):
        name: str

    as_dicts = _request_messages({"messages": [], "tools": [{"name": "search"}]})
    as_models = _request_messages({"messages": [], "tools": [_Tool(name="search")]})
    assert as_dicts == as_models


def test_fingerprint_matches_across_openai_and_anthropic_tool_shapes():
    """Match equivalent OpenAI and Anthropic tool-call shapes.

    OpenAI records calls in ``tool_calls``.
    Anthropic echoes calls in ``tool_use`` content blocks.
    """
    recorded = [
        {
            "role": "assistant",
            "content": "Let me compute that.",
            "tool_calls": [{"id": "c1", "function": {"name": "Bash", "arguments": '{"command":"echo 6"}'}}],
        }
    ]
    echoed = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me compute that."},
                {"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "echo 6"}},
            ],
        }
    ]
    assert assistant_fingerprint(recorded) == assistant_fingerprint(echoed) != ""


def test_fingerprint_agrees_across_all_three_dialects():
    """Hash equivalent turns identically across all dialects.

    Chat puts tool calls on the message.
    Anthropic nests tool calls in content blocks.
    Responses emits roleless ``function_call`` items.
    """

    anthropic = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "Bash", "input": {"cmd": "ls"}}]},
    ]
    chat = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "Bash", "arguments": '{"cmd":"ls"}'}}],
        },
    ]
    responses = [
        {"type": "message", "role": "user", "content": "hi"},
        {"type": "function_call", "name": "Bash", "arguments": '{"cmd":"ls"}', "call_id": "c1"},
    ]

    assert assistant_fingerprint(anthropic) == assistant_fingerprint(chat) == assistant_fingerprint(responses)
    assert assistant_fingerprint(responses) != ""


def test_responses_tool_calls_are_distinguished():
    """Distinguish Responses turns with different tool arguments."""

    def turn(cmd):
        return [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "checking"}]},
            {"type": "function_call", "name": "Bash", "arguments": '{"cmd":"%s"}' % cmd, "call_id": "c1"},
        ]

    assert assistant_fingerprint(turn("ls")) != assistant_fingerprint(turn("rm -rf /"))


def test_tool_call_identity_changes_the_fingerprint():
    def turn(call_id):
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "function": {"name": "Bash", "arguments": '{"cmd":"ls"}'},
                    }
                ],
            }
        ]

    assert assistant_fingerprint(turn("call-a")) != assistant_fingerprint(turn("call-b"))


def test_multimodal_content_changes_the_conversation_digest():
    def request(url):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {"type": "input_image", "image_url": url},
                ],
            }
        ]

    assert conversation_digest(request("https://example/a.png")) != conversation_digest(
        request("https://example/b.png")
    )


def test_non_object_request_items_fail_closed():
    with pytest.raises(ValueError, match="not an object"):
        conversation_digest([{"role": "user", "content": "ok"}, "unsupported"])


def test_lineage_resolves_a_tool_using_turn_echoed_in_anthropic_shape():
    lineage = RolloutLineage()
    produced = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "function": {"name": "Bash", "arguments": '{"command":"factor 420"}'}}],
    }
    lineage.record("call-1", [{"role": "user", "content": "factor 420"}, produced], [1, 2, 3], "d1")

    # The harness echoes the turn as Anthropic blocks.
    # The harness then appends the tool result.
    next_request = [
        {"role": "user", "content": "factor 420"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "factor 420"}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "420: 2 2 3 5 7"}],
        },
    ]
    parent = lineage.resolve(next_request)
    assert parent.status == ParentResolutionStatus.RESOLVED
    assert parent.match is not None and parent.match.model_call_id == "call-1"
    assert parent.match.cumulative_token_ids == (1, 2, 3)


@pytest.mark.parametrize("bad", ["", "a/b", "../escape", "a b"])
def test_an_unsafe_rollout_id_is_rejected(tmp_path, bad):
    """Reject rollout ids that could escape the store directory."""
    with pytest.raises(ValueError):
        TokenCaptureStore(tmp_path).path_for(bad)


def test_a_record_is_readable_as_soon_as_put_returns(tmp_path):
    """Make ``put`` durable before it returns.

    Consumers may run in another process after rollout completion.
    Conditional deletion requires all writes to be finished.
    """
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c1",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
    )
    asyncio.run(store.put(entry))
    assert [e.model_call_id for e in store.read_entries("r0")] == ["c1"]


def test_a_rollout_that_lost_a_call_is_distinguishable_from_a_complete_one(tmp_path):
    """Expose incomplete capture to consumers.

    Capture failures do not fail model calls.
    Surviving records may otherwise look contiguous.
    """
    store = TokenCaptureStore(tmp_path)
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c1",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
    )
    asyncio.run(store.put(entry))
    assert not store.is_incomplete("r0")
    asyncio.run(store.mark_incomplete("r0", "c2"))
    assert store.is_incomplete("r0")


# --- where records go, and surviving multiple server workers -------------------


class _ConfiguredSink:
    """Constructed by dotted path, so every server process builds its own."""

    entries: list = []

    async def put(self, entry) -> None:
        type(self).entries.append(entry)

    async def mark_incomplete(self, rollout_id: str, model_call_id: str = "", *, identity=None) -> None:
        pass

    async def close(self) -> None:
        pass


class _ConfiguredLineage:
    def __init__(self, namespace: str = "") -> None:
        self.namespace = namespace

    async def resolve(self, rollout_id: str, request_items: list[dict], *, identity=None):
        return LineageResolution(ParentResolutionStatus.ROOT)

    def is_process_shared(self) -> bool:
        return True

    async def close(self) -> None:
        pass


class _NotASink:
    async def put(self, entry) -> None:
        pass

    async def close(self) -> None:
        pass


class _NotCallableSink:
    put = "not a method"

    async def mark_incomplete(self, rollout_id: str, model_call_id: str = "", *, identity=None) -> None:
        pass

    async def close(self) -> None:
        pass


class _KwargSink:
    def __init__(self, endpoint: str, shard: int = 0) -> None:
        self.endpoint, self.shard = endpoint, shard

    async def put(self, entry) -> None:
        pass

    async def mark_incomplete(self, rollout_id: str, model_call_id: str = "", *, identity=None) -> None:
        pass

    async def close(self) -> None:
        pass


def test_a_configured_sink_receives_entries(tmp_path):
    _ConfiguredSink.entries = []
    config = {
        "token_id_capture": {
            "enabled": True,
            "rebuild_response": False,
            "sink": f"{__name__}:_ConfiguredSink",
            "allow_unresolved_continuations": True,
        }
    }
    client = TestClient(_server(config).setup_webserver())

    assert (
        client.post("/ng-rollout/task0-cfg0/training-token-capture/v1/responses", json={"input": "hi"}).status_code
        == 200
    )

    assert [e.capture_key for e in _ConfiguredSink.entries] == ["task0-cfg0"]
    assert _ConfiguredSink.entries[0].generation_token_ids == GTOKS


def test_a_configured_sink_wins_over_an_installed_one(installed_sink):
    """Both routes exist; the configured one is preferred because it survives extra workers."""
    _ConfiguredSink.entries = []
    config = {
        "token_id_capture": {
            "enabled": True,
            "rebuild_response": False,
            "sink": f"{__name__}:_ConfiguredSink",
            "allow_unresolved_continuations": True,
        }
    }
    client = TestClient(_server(config).setup_webserver())

    assert (
        client.post("/ng-rollout/task0-cfg1/training-token-capture/v1/responses", json={"input": "hi"}).status_code
        == 200
    )

    assert len(_ConfiguredSink.entries) == 1
    assert installed_sink.entries == []


def test_a_sink_receives_its_configured_kwargs():
    """Require explicit constructor wiring for a transport sink."""
    config = TokenCaptureConfig.model_validate(
        _block(sink=f"{__name__}:_KwargSink", sink_kwargs={"endpoint": "https://dp", "shard": 3})
    )
    sink = config.build_sink()
    assert (sink.endpoint, sink.shard) == ("https://dp", 3)


def test_a_lineage_store_receives_its_configured_kwargs():
    config = TokenCaptureConfig.model_validate(
        _block(
            lineage_store=f"{__name__}:_ConfiguredLineage",
            lineage_store_kwargs={"namespace": "training-run"},
        )
    )
    lineage = config.build_lineage_store()
    assert lineage.namespace == "training-run"


def test_multi_worker_custom_capture_requires_shared_lineage():
    config = _block(sink=f"{__name__}:_ConfiguredSink")
    with pytest.raises(ValueError, match="process-shared lineage resolver"):
        _server(config, num_workers=2).setup_webserver()


def test_multi_worker_custom_capture_accepts_configured_shared_lineage():
    config = _block(
        sink=f"{__name__}:_ConfiguredSink",
        lineage_store=f"{__name__}:_ConfiguredLineage",
    )
    _server(config, num_workers=2).setup_webserver()


def test_multi_worker_file_capture_uses_process_shared_lineage(tmp_path):
    _server(_both_enabled(tmp_path), num_workers=2).setup_webserver()


def test_a_sink_given_kwargs_it_cannot_take_is_refused_at_startup():
    config = TokenCaptureConfig.model_validate(_block(sink=f"{__name__}:_KwargSink", sink_kwargs={"nope": 1}))
    with pytest.raises(ValueError, match="sink_kwargs"):
        config.build_sink()


def test_a_sink_that_cannot_report_failures_is_refused_at_startup():
    """Reject sinks that cannot mark incomplete capture."""
    config = TokenCaptureConfig.model_validate(
        {
            "token_id_capture": {
                "enabled": True,
                "rebuild_response": False,
                "sink": f"{__name__}:_NotASink",
                "allow_unresolved_continuations": True,
            }
        }
    )
    with pytest.raises(ValueError, match="mark_incomplete"):
        config.build_sink()


def test_a_sink_whose_protocol_member_is_not_callable_is_refused():
    """Require callable methods for the ``TokenSink`` protocol.

    Attribute presence alone is insufficient.
    Derive the checks from the protocol.
    """
    config = TokenCaptureConfig.model_validate(
        {
            "token_id_capture": {
                "enabled": True,
                "rebuild_response": False,
                "sink": f"{__name__}:_NotCallableSink",
                "allow_unresolved_continuations": True,
            }
        }
    )
    with pytest.raises(ValueError, match="put"):
        config.build_sink()


@pytest.mark.parametrize(
    "target, expected",
    [("no_colon", "module.path:ClassName"), ("nemo_gym.models.token_capture:Nope", "could not load")],
)
def test_a_malformed_sink_path_is_refused_at_startup(target, expected):
    config = TokenCaptureConfig.model_validate(
        {
            "token_id_capture": {
                "enabled": True,
                "rebuild_response": False,
                "sink": target,
                "allow_unresolved_continuations": True,
            }
        }
    )
    with pytest.raises(ValueError, match=expected):
        config.build_sink()


def test_a_programmatically_installed_sink_does_not_reach_a_spawned_worker():
    """Build configured sinks inside spawned workers.

    Uvicorn workers re-import the app module.
    They do not inherit launcher process globals.
    Each worker must construct its configured sink.
    """
    ctx = multiprocessing.get_context("spawn")  # the context uvicorn uses
    queue = ctx.Queue()
    process = ctx.Process(target=_report_installed_sink, args=(queue,))
    process.start()
    process.join(timeout=60)

    assert queue.get(timeout=10) == "None"


def _report_installed_sink(queue) -> None:
    # Runs in the spawned process, which re-imports rather than inheriting.
    from nemo_gym.models.token_capture.protocols import installed_token_sink

    queue.put(repr(installed_token_sink()))


def test_the_store_is_a_token_source(tmp_path):
    """Use the file store as the local ``TokenSource``.

    A separate local reader would only forward each call.
    """
    store = TokenCaptureStore(tmp_path)
    assert isinstance(store, TokenSource)

    store.append(
        TokenEntry(
            capture_key="r0",
            model_call_id="c1",
            prompt_token_ids=[1],
            generation_token_ids=[2],
            generation_log_probs=[-0.1],
        )
    )
    assert [e.model_call_id for e in store.read_entries("r0")] == ["c1"]

    # A colocated source can detect a capture failure.
    # This prevents training on an incomplete rollout.
    assert store.is_incomplete("r0") is False
    asyncio.run(store.mark_incomplete("r0", "c2"))
    assert store.is_incomplete("r0") is True


def _entry_fields(**overrides):
    return dict(
        capture_key="r0",
        model_call_id="c1",
        prompt_token_ids=[1],
        generation_token_ids=[2],
        generation_log_probs=[-0.1],
        **overrides,
    )


def test_a_record_below_the_schema_floor_is_refused():
    with pytest.raises(ValidationError, match="below the supported minimum"):
        TokenEntry(**_entry_fields(schema_version=TOKEN_ENTRY_MIN_SCHEMA_VERSION - 1))


def test_omitted_optional_schema_fields_use_safe_defaults():
    entry = TokenEntry(**_entry_fields())

    assert entry.prompt_is_delta is False
    assert entry.prefix_requested is False
    assert entry.prefix_supplied is False
    assert entry.finish_reason is None


def test_the_finish_reason_round_trips_through_the_store_when_stated(tmp_path):
    """Read back a stated finish reason; a record written without the field reads as ``None``."""
    store = TokenCaptureStore(tmp_path)
    store.append(TokenEntry(**_entry_fields(finish_reason="length")))
    # An older writer never wrote the field.
    older = TokenEntry(**_entry_fields()).model_dump(mode="json")
    older["model_call_id"] = "older"
    del older["finish_reason"]
    with store.path_for("r0").open("ab") as handle:
        handle.write(orjson.dumps(older) + b"\n")

    by_id = {entry.model_call_id: entry for entry in store.read_entries("r0")}
    assert by_id["c1"].finish_reason == "length"
    assert by_id["older"].finish_reason is None


def test_a_version_1_record_in_the_store_reads_its_rollout_id_as_the_capture_key(tmp_path):
    """A capture written before schema version 2 stays readable after an upgrade."""
    store = TokenCaptureStore(tmp_path)
    older = TokenEntry(**_entry_fields()).model_dump(mode="json")
    older.update(schema_version=1, rollout_id=older.pop("capture_key"), model_call_id="older")
    store.path_for("r0").write_bytes(orjson.dumps(older) + b"\n")
    store.append(TokenEntry(**_entry_fields()))

    entries = {entry.model_call_id: entry for entry in store.freeze_now("r0").entries}
    assert entries.keys() == {"older", "c1"}
    assert {entry.capture_key for entry in entries.values()} == {"r0"}
    assert entries["older"].schema_version == 1
    assert "rollout_id" not in entries["older"].model_dump()


def test_only_a_version_1_record_may_name_its_capture_key_rollout_id():
    fields = _entry_fields()
    fields["rollout_id"] = fields.pop("capture_key")

    assert TokenEntry.model_validate({**fields, "schema_version": 1}).capture_key == "r0"
    with pytest.raises(ValidationError, match="capture_key"):
        TokenEntry.model_validate({**fields, "schema_version": TOKEN_ENTRY_RECORD_SCHEMA_VERSION})


def test_a_record_newer_than_this_reader_is_refused():
    """Reject newer records hidden by ``extra="allow"``."""
    with pytest.raises(ValidationError, match="this reader understands up to"):
        TokenEntry(**_entry_fields(schema_version=TOKEN_ENTRY_RECORD_SCHEMA_VERSION + 1))


def test_a_newer_record_in_the_store_fails_the_read_rather_than_being_skipped(tmp_path):
    """Fail loudly instead of training on a partial newer record."""
    store = TokenCaptureStore(tmp_path)
    store.append(TokenEntry(**_entry_fields()))
    path = next(tmp_path.glob("*.tokens.jsonl"))
    record = json.loads(path.read_text().splitlines()[0])
    record["schema_version"] = TOKEN_ENTRY_RECORD_SCHEMA_VERSION + 1
    path.write_text(json.dumps(record) + "\n")

    with pytest.raises(ValidationError):
        store.read_entries("r0")


def test_digest_and_cum_len_are_filled_for_every_entry():
    """Stamp cumulative length and digest on every entry."""
    empty = TokenEntry(
        capture_key="r",
        model_call_id="e",
        prompt_token_ids=[],
        generation_token_ids=[],
        generation_log_probs=[],
    )
    stamp_lineage(empty, None)
    assert empty.cum_len == 0 and empty.digest == compute_digest([])

    normal = TokenEntry(
        capture_key="r",
        model_call_id="n",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
    )
    stamp_lineage(normal, None)
    assert normal.cum_len == 3 and normal.digest == compute_digest([1, 2, 3])


def test_a_rewritten_conversation_does_not_resolve_to_the_original_call():
    """Reject an assistant match when the earlier conversation changed."""
    lineage = RolloutLineage()
    original = [{"role": "user", "content": "solve task ALPHA"}]
    lineage.record("call-1", original + [_ASSISTANT_TURN], cum_tokens=[1, 2, 3], digest="d1")

    compacted = [{"role": "user", "content": "SUMMARY: we were working on task BETA"}, _ASSISTANT_TURN]

    assert lineage.resolve(compacted).status == ParentResolutionStatus.UNRESOLVED


def test_appending_a_tool_result_still_resolves():
    """Resolve a continuation after it appends a tool result."""
    lineage = RolloutLineage()
    sent = [{"role": "user", "content": "q"}]
    lineage.record("call-1", sent + [_ASSISTANT_TURN], cum_tokens=[1, 2, 3], digest="d1")

    continuation = sent + [_ASSISTANT_TURN, {"role": "tool", "content": "search result"}]

    resolved = lineage.resolve(continuation)
    assert resolved.status == ParentResolutionStatus.RESOLVED
    assert resolved.match is not None and resolved.match.model_call_id == "call-1"


def test_two_calls_with_identical_output_resolve_to_neither():
    """Resolve neither call when their outputs are identical."""
    lineage = RolloutLineage()
    messages = [{"role": "user", "content": "q"}, _ASSISTANT_TURN]
    lineage.record("call-1", messages, cum_tokens=[1, 2], digest="d1")
    lineage.record("call-2", messages, cum_tokens=[9, 9], digest="d2")

    assert lineage.resolve(messages).status == ParentResolutionStatus.UNRESOLVED


def test_identical_retries_with_the_same_tokens_share_one_parent():
    lineage = RolloutLineage()
    messages = [{"role": "user", "content": "q"}, _ASSISTANT_TURN]
    lineage.record("call-2", messages, cum_tokens=[1, 2], digest="same")
    lineage.record("call-1", messages, cum_tokens=[1, 2], digest="same")

    resolved = lineage.resolve(messages)

    assert resolved.status == ParentResolutionStatus.RESOLVED
    assert resolved.match is not None
    assert resolved.match.model_call_id == "call-1"
    assert resolved.match.cumulative_token_ids == (1, 2)


def test_a_conversation_with_no_model_turn_starts_a_new_root():
    """Start a new root when the request has no model-authored turn."""
    lineage = RolloutLineage()
    lineage.record("call-1", [{"role": "user", "content": "q"}, _ASSISTANT_TURN], cum_tokens=[1], digest="d")

    assert lineage.resolve([{"role": "user", "content": "a brand new task"}]).status == ParentResolutionStatus.ROOT
    assert assistant_fingerprint([{"role": "user", "content": "q"}]) == ""


def test_two_forks_of_one_call_both_resolve_to_it():
    """Resolve two forks to the same parent and cumulative tokens."""
    lineage = RolloutLineage()
    base = [{"role": "user", "content": "q"}, _ASSISTANT_TURN]
    lineage.record("parent", base, cum_tokens=[1, 2, 3], digest="dp")

    a = lineage.resolve(base + [{"role": "tool", "content": "branch A"}])
    b = lineage.resolve(base + [{"role": "tool", "content": "branch B"}])

    assert a.status == b.status == ParentResolutionStatus.RESOLVED
    assert a.match is not None and b.match is not None
    assert a.match.model_call_id == b.match.model_call_id == "parent"
    assert a.match.cumulative_token_ids == b.match.cumulative_token_ids == (1, 2, 3)


def test_recording_a_child_does_not_mutate_its_parent():
    """Keep a parent immutable while recording children."""
    lineage = RolloutLineage()
    base = [{"role": "user", "content": "q"}, _ASSISTANT_TURN]
    lineage.record("parent", base, cum_tokens=[1, 2, 3], digest="dp")
    before = list(lineage.by_call_id["parent"].cum_tokens)

    for i in range(5):
        lineage.record(f"child-{i}", base + [{"role": "tool", "content": str(i)}], [7, 7], "dc")

    assert lineage.by_call_id["parent"].cum_tokens == before


def test_an_evicted_rollout_resolves_to_nothing_rather_than_to_another_rollout():
    """Resolve an evicted rollout to nothing."""
    index = LineageIndex(max_rollouts=2, max_tokens=10_000_000)
    for name in ("r1", "r2", "r3"):
        index.for_rollout(name).record(name, [{"role": "user", "content": "q"}, _ASSISTANT_TURN], [1], "d")

    assert (
        index.for_rollout("r1").resolve([{"role": "user", "content": "q"}, _ASSISTANT_TURN]).status
        == ParentResolutionStatus.UNRESOLVED
    )


def test_the_last_rollout_is_kept_even_over_budget():
    """Keep the only rollout even when it exceeds the token budget."""
    index = LineageIndex(max_rollouts=1, max_tokens=1)
    messages = [{"role": "user", "content": "q"}, _ASSISTANT_TURN]
    index.for_rollout("r1").record("c1", messages, [1] * 100, "d")

    assert index.for_rollout("r1").resolve(messages).status == ParentResolutionStatus.RESOLVED


def test_a_response_echoed_as_several_items_still_resolves():
    """Resolve a response echoed as several items.

    A Responses harness can echo assistant text and a tool call as separate items.
    Indexing the served items preserves that shape.
    """
    served = [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "let me look"}]},
        {"type": "function_call", "name": "search", "arguments": '{"q":"x"}'},
    ]
    sent = [{"role": "user", "content": "find x"}]
    lineage = RolloutLineage()
    lineage.record("call-1", sent + served, cum_tokens=[1, 2, 3], digest="d", context_len=len(sent))

    continuation = sent + served + [{"type": "function_call_output", "output": "42"}]

    resolved = lineage.resolve(continuation)
    assert resolved.status == ParentResolutionStatus.RESOLVED
    assert resolved.match is not None and resolved.match.model_call_id == "call-1"


def test_reasoning_the_harness_drops_does_not_break_resolution():
    """Ignore standalone reasoning that the harness does not echo."""
    served = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]}]
    sent = [{"role": "user", "content": "q"}]
    lineage = RolloutLineage()
    lineage.record(
        "call-1",
        sent + [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]}] + served,
        cum_tokens=[1, 2],
        digest="d",
        context_len=len(sent),
    )

    resolved = lineage.resolve(sent + served)
    assert resolved.status == ParentResolutionStatus.RESOLVED
    assert resolved.match is not None and resolved.match.model_call_id == "call-1"


@pytest.mark.parametrize(
    "before, after",
    [
        # Responses stores the payload under ``output``.
        (
            [{"type": "function_call_output", "call_id": "c1", "output": "42 files"}],
            [{"type": "function_call_output", "call_id": "c1", "output": "[truncated]"}],
        ),
        # Anthropic stores the payload under ``content``.
        (
            [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "42 files"}]}],
            [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "[truncated]"}]}],
        ),
        # Chat stores the payload as plain content.
        (
            [{"role": "tool", "tool_call_id": "c1", "content": "42 files"}],
            [{"role": "tool", "tool_call_id": "c1", "content": "[truncated]"}],
        ),
    ],
)
def test_a_rewritten_tool_result_changes_the_conversation_digest(before, after):
    """Change the digest when an earlier tool result changes."""
    assert conversation_digest(before) != conversation_digest(after)


def test_the_fingerprint_still_ignores_tool_results():
    """Exclude appended tool results from the lookup fingerprint."""
    turn = [{"role": "assistant", "content": "ok"}]
    assert assistant_fingerprint(turn) == assistant_fingerprint(
        turn + [{"type": "function_call_output", "output": "42 files"}]
    )


def _chat_tool_turn(call_id: str, arguments: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "Bash", "arguments": arguments}}],
    }


def test_lineage_falls_back_to_tool_call_ids_when_the_harness_rewrites_arguments():
    """Claude Code echoes tool-call ids verbatim but rewrites arguments (drops `cd /testbed && `, adds defaults)."""
    lineage = RolloutLineage()
    ctx = [{"role": "user", "content": "fix it"}]
    lineage.record("call-1", ctx + [_chat_tool_turn("t1", '{"command": "cd /testbed && pytest"}')], [1, 2, 3], "d1")
    rewritten = ctx + [
        _chat_tool_turn("t1", '{"command": "pytest", "description": "run tests"}'),
        {"role": "tool", "tool_call_id": "t1", "content": "1 passed"},
    ]
    assert not lineage.by_fingerprint.get(assistant_fingerprint(rewritten))
    resolved = lineage.resolve(rewritten)
    assert resolved.status == ParentResolutionStatus.RESOLVED
    assert resolved.match is not None and resolved.match.model_call_id == "call-1"


def test_lineage_tool_call_id_fallback_still_requires_the_recorded_context():
    lineage = RolloutLineage()
    lineage.record(
        "call-1", [{"role": "user", "content": "fix it"}, _chat_tool_turn("t1", '{"a": 1}')], [1, 2, 3], "d1"
    )
    compacted = [{"role": "user", "content": "summary"}, _chat_tool_turn("t1", '{"a": 2}')]
    assert lineage.resolve(compacted).status == ParentResolutionStatus.UNRESOLVED


def test_lineage_tool_call_id_fallback_refuses_ambiguous_ids():
    lineage = RolloutLineage()
    ctx = [{"role": "user", "content": "q"}]
    lineage.record("call-a", ctx + [_chat_tool_turn("dup", "{}")], [1], "da")
    lineage.record("call-b", ctx + [_chat_tool_turn("dup", "{}")], [2], "db")
    assert lineage.resolve(ctx + [_chat_tool_turn("dup", '{"x": 1}')]).status == ParentResolutionStatus.UNRESOLVED


def test_lineage_add_entry_indexes_responses_function_call_ids():
    lineage = RolloutLineage()
    ctx = [{"role": "user", "content": "q"}]
    entry = TokenEntry(
        capture_key="r0",
        model_call_id="c-fc",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
        output_items=[{"type": "function_call", "call_id": "fc1", "name": "Edit", "arguments": '{"path": "a"}'}],
    )
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    lineage.add_entry(stamp_continuation(entry, ctx))
    echoed = ctx + [
        {
            "type": "function_call",
            "call_id": "fc1",
            "name": "Edit",
            "arguments": '{"path": "a", "replace_all": false}',
        },
        {"type": "function_call_output", "call_id": "fc1", "output": "ok"},
    ]
    resolved = lineage.resolve(echoed)
    assert resolved.status == ParentResolutionStatus.RESOLVED and resolved.match.model_call_id == "c-fc"


async def test_responses_retry_keeps_terminal_evidence_and_rejects_conflicting_parents():
    ledger = InMemoryLineageStore()
    prompt = [{"role": "user", "content": "board"}]
    reply = [{"type": "reasoning", "id": "r1", "summary": []}]
    for i in (1, 2):
        entry = TokenEntry(
            capture_key="r",
            model_call_id=str(i),
            prompt_token_ids=[10],
            generation_token_ids=[i],
            generation_log_probs=[-0.1],
            output_items=reply,
        )
        stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
        await ledger.put(stamp_continuation(entry, prompt, match_responses_reasoning=True))
        assert entry.output_items == reply and not entry.continuation_fingerprint
        assert entry.parent_lookup_fingerprint
        context = CaptureContext(
            capture_key="r",
            model_call_id="child",
            token_sink=None,
            lineage_store=ledger,
            match_responses_reasoning=True,
        )
        token = set_token_sink(context)
        try:
            await resolve_parent(prompt + reply + [{"role": "user", "content": "retry"}])
        finally:
            reset_token_sink(token)
        if i == 1:
            assert context.parent_resolution.match.model_call_id == "1"
        else:
            assert context.parent_resolution.reason == "ambiguous"


@pytest.mark.parametrize("file_backed", [False, True])
async def test_responses_inline_tool_lookup_and_mixed_workers(tmp_path, file_backed):
    question = [{"role": "user", "content": "board"}]
    reasoning = {"type": "reasoning", "id": "r1", "summary": []}
    call = {"type": "function_call", "name": "move", "call_id": "c1", "arguments": "{}"}
    ledger = InMemoryLineageStore()
    for idx, output in enumerate(([reasoning, call], [reasoning])):
        entry = TokenEntry(
            capture_key="r",
            model_call_id=str(idx),
            prompt_token_ids=[10],
            generation_token_ids=[idx],
            generation_log_probs=[-0.1],
            output_items=output,
        )
        stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
        stamp_continuation(entry, question, match_responses_reasoning=True)
        if file_backed:
            TokenCaptureStore(tmp_path).append(entry)
        else:
            await ledger.put(entry)
        if not idx:
            first = question + output
            question = first + [{"role": "user", "content": "next"}]
    if file_backed:
        ledger = FileLineageStore(tmp_path)

    async def lookup(items, enabled=True):
        context = CaptureContext(
            capture_key="r",
            model_call_id="lookup",
            token_sink=None,
            lineage_store=ledger,
            match_responses_reasoning=enabled,
        )
        token = set_token_sink(context)
        try:
            await resolve_parent(items)
            return context.parent_resolution
        finally:
            reset_token_sink(token)

    assert (await lookup(first)).match.model_call_id == "0"
    assert (await lookup(first[:-1] + [dict(call, arguments='{"x":1}')])).reason == "tool_call_turn"
    assert (await lookup([first[0], call])).reason == "no_match"
    assert (await lookup(question + [reasoning], False)).reason == "match_responses_reasoning_mismatch"
    assert (await lookup(question + [reasoning])).match.model_call_id == "1"


async def test_responses_reasoning_capture_links_an_inline_retry(tmp_path):
    store = TokenCaptureStore(tmp_path)
    question = [{"role": "user", "content": "board"}]
    reasoning = {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "partial"}]}

    async def call(call_id, request, output=None):
        context = CaptureContext(
            capture_key="r",
            model_call_id=call_id,
            token_sink=store,
            lineage_store=FileLineageStore(tmp_path),
            match_responses_reasoning=True,
        )
        token = set_token_sink(context)
        try:
            await resolve_parent(request)
            if output is not None:
                await capture_tokens({"output": output}, request_messages=request)
            return context.parent_resolution
        finally:
            reset_token_sink(token)

    tokens = dict(prompt_token_ids=PTOKS, generation_token_ids=GTOKS, generation_log_probs=LPS)
    await call("first", question, [dict(reasoning, **tokens)])
    assert store.read_entries("r")[0].output_items == [reasoning]
    resolution = await call("retry", question + [reasoning, {"role": "user", "content": "retry"}])
    assert resolution.match.model_call_id == "first"


async def test_a_resolver_without_the_responses_keyword_works_with_the_setting_off():
    class EarlierResolver(InMemoryLineageStore):
        async def resolve(self, rollout_id, request_items, *, identity):
            return await super().resolve(rollout_id, request_items, identity=identity)

    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "move"},
        {"role": "user", "content": "next"},
    ]
    context = CaptureContext(capture_key="r", model_call_id="c", token_sink=None, lineage_store=EarlierResolver())
    token = set_token_sink(context)
    try:
        await resolve_parent(history)
    finally:
        reset_token_sink(token)
    assert context.parent_resolution.reason == "no_match"
