# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External capture strategy lifecycle tests."""

import copy
import logging
from dataclasses import dataclass
from typing import Any

import pytest

from nemo_gym.models.token_capture.external_capture import (
    DynamoWorkerCaptureHandler,
    MegatronWorkerCaptureHandler,
    VLLMWorkerCaptureHandler,
    make_external_capture_handler,
)
from nemo_gym.models.token_capture.lineage import FileLineageStore, InMemoryLineageStore
from nemo_gym.models.token_capture.records import IDENTITY_FIELDS, ModelRef
from nemo_gym.models.token_capture.replay import replay_context
from nemo_gym.models.token_capture.sink import CaptureContext, reset_token_sink, set_token_sink
from nemo_gym.models.token_capture.staging.records import (
    INVALID_COMMIT_COORDS_REASON,
    WORKER_CAPTURE_FAILED_REASON,
    WORKER_MISSING_COMMIT_COORDS_REASON,
    CaptureAdmission,
    CaptureLedgerCommit,
    CommitCoords,
)


HANDLER_CLASSES = pytest.mark.parametrize(
    "handler_cls",
    [VLLMWorkerCaptureHandler, MegatronWorkerCaptureHandler, DynamoWorkerCaptureHandler],
    ids=["vllm", "megatron", "dynamo"],
)


def _root_context(store: InMemoryLineageStore) -> CaptureContext:
    return CaptureContext(
        capture_key="rollout-1",
        model_call_id="c1",
        token_sink=None,
        lineage_store=store,
        external_staging=True,
        request_items=[{"role": "user", "content": "go"}],
        capture_admission=CaptureAdmission(
            capture_key="rollout-1",
            model_call_id="c1",
            mode="text",
        ),
    )


def _transport_payload(**fields: Any) -> dict[str, Any]:
    message = {
        "role": "assistant",
        "content": "done",
        "prompt_token_ids": [10, 11],
        "generation_token_ids": [12],
        "generation_log_probs": [-0.2],
        "routed_experts": {"data": "unused"},
        "sampler_topk_token_ids": [[12, 13]],
        "sampler_topk_logprobs": [[-0.2, -1.8]],
        # Megatron prompt-form echo, absent from vLLM payloads; stripped defensively.
        "compact_prompt_token_ids": [10, 11],
    }
    message.update(fields)
    return {
        "id": "request-1",
        "prompt_token_ids": [10, 11],
        "choices": [
            {
                "token_ids": [12],
                "logprobs": {"content": []},
                "message": message,
            }
        ],
    }


def _assert_transport_fields_stripped(payload: dict[str, Any]) -> None:
    assert "ng_commit_coords" not in payload
    assert "prompt_token_ids" not in payload
    choice = payload["choices"][0]
    assert "token_ids" not in choice
    assert "logprobs" not in choice
    message = choice["message"]
    assert "prompt_token_ids" not in message
    assert "generation_token_ids" not in message
    assert "generation_log_probs" not in message
    assert "routed_experts" not in message
    assert "sampler_topk_token_ids" not in message
    assert "sampler_topk_logprobs" not in message
    assert "compact_prompt_token_ids" not in message


@pytest.mark.parametrize(
    ("backend", "handler", "request_payload", "metadata_field", "token_return_field"),
    [
        ("vllm", VLLMWorkerCaptureHandler(), {}, None, "return_tokens_as_token_ids"),
        ("megatron", MegatronWorkerCaptureHandler(), {}, "offload_params", None),
        (
            "megatron",
            MegatronWorkerCaptureHandler(),
            {"offload_params": {"caller_metadata": "preserved"}},
            "offload_params",
            None,
        ),
    ],
    ids=["vllm", "megatron", "megatron-existing-metadata"],
)
def test_handler_prepares_worker_staged_request(
    backend: str, handler, request_payload: dict[str, Any], metadata_field, token_return_field
) -> None:
    store = InMemoryLineageStore()
    context = _root_context(store)
    token = set_token_sink(context)
    try:
        payload = handler.prepare_request(request_payload)
    finally:
        reset_token_sink(token)

    capture_container = payload if metadata_field is None else payload[metadata_field]
    assert capture_container["ng_capture"] == context.capture_admission.model_dump(mode="json")
    if metadata_field is not None:
        assert capture_container == {
            **request_payload.get(metadata_field, {}),
            "ng_capture": context.capture_admission.model_dump(mode="json"),
        }
        assert "ng_capture" not in payload
    assert payload["logprobs"] is True
    if backend == "vllm":
        # vLLM request preprocessing owns logprob-count normalization.
        assert "top_logprobs" not in payload
    else:
        assert payload["top_logprobs"] == 0
    if token_return_field is None:
        # Megatron stages the delta on the worker; Gym asks for no token echo.
        assert "return_tokenized_data" not in payload
        assert "return_tokens_as_token_ids" not in payload
    else:
        assert payload[token_return_field] is True
        assert "return_tokenized_data" not in payload


@pytest.mark.parametrize("top_logprobs", [None, 0, 1, 32, 128])
def test_vllm_handler_preserves_requested_top_logprobs(top_logprobs: int | None) -> None:
    context = _root_context(InMemoryLineageStore())
    token = set_token_sink(context)
    try:
        payload = VLLMWorkerCaptureHandler().prepare_request({"top_logprobs": top_logprobs})
    finally:
        reset_token_sink(token)

    assert payload["logprobs"] is True
    assert payload["top_logprobs"] == top_logprobs
    assert payload["return_tokens_as_token_ids"] is True


@pytest.mark.parametrize(
    ("request_payload", "error"),
    [
        ({"n": 2}, "requires n=1"),
        ({"offload_params": []}, "offload_params must be an object"),
    ],
)
def test_megatron_handler_rejects_invalid_request_contract(request_payload: dict[str, Any], error: str) -> None:
    store = InMemoryLineageStore()
    context = _root_context(store)
    token = set_token_sink(context)
    try:
        with pytest.raises(ValueError, match=error):
            MegatronWorkerCaptureHandler().prepare_request(request_payload)
    finally:
        reset_token_sink(token)


@pytest.mark.parametrize(
    "content_part",
    [
        {"type": "image_url", "image_url": {"url": "data:,"}},
        {"type": "video_url", "video_url": {"url": "data:,"}},
    ],
    ids=["image", "video"],
)
def test_megatron_handler_admits_multimodal_requests(content_part: dict[str, Any]) -> None:
    # Media reaches the sink as staging attachments, so a request carrying image or
    # video parts is admitted exactly like a text request.
    request_payload = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "describe"}, content_part]}],
    }
    # prepare_request mutates and returns the same dict; snapshot the messages first.
    expected_messages = copy.deepcopy(request_payload["messages"])
    store = InMemoryLineageStore()
    context = _root_context(store)
    token = set_token_sink(context)
    try:
        payload = MegatronWorkerCaptureHandler().prepare_request(request_payload)
    finally:
        reset_token_sink(token)

    assert payload["messages"] == expected_messages
    assert payload["offload_params"]["ng_capture"] == context.capture_admission.model_dump(mode="json")
    assert payload["logprobs"] is True
    assert payload["top_logprobs"] == 0


def _staged_coords(**overrides: Any) -> dict[str, Any]:
    """Return a valid ``staged`` acknowledgement for the ``_root_context`` call, with overrides."""
    kwargs: dict[str, Any] = {
        "capture_key": "rollout-1",
        "model_call_id": "c1",
        "prev_len": 0,
        "weight_version": 7,
        "delta_len": 3,
        "cum_len": 3,
        "digest": "0" * 64,
        "extras_digest": "1" * 64,
        "staging_key": "r0/c1",
        "chain_hash": "2" * 64,
        "cumulative_hash": "3" * 64,
    }
    kwargs.update(overrides)
    return CommitCoords(**kwargs).model_dump(mode="json")


@HANDLER_CLASSES
@pytest.mark.parametrize("framework", [False, True])
async def test_only_framework_capture_persists_selection_and_validation_evidence(handler_cls, framework, tmp_path):
    store = FileLineageStore(tmp_path)
    context = _root_context(store)
    context.parent_resolution_mode = "source_history" if framework else "fingerprint"
    if framework:
        context.capture_admission = context.capture_admission.model_copy(
            update={"request_replay": replay_context(context.request_items, render_digest="f" * 64)}
        )
    handler = handler_cls()
    token = set_token_sink(context)
    try:
        handler.prepare_response({"ng_commit_coords": _staged_coords()})
        await handler.finalize_response(
            {
                "id": "response-1",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "item-1",
                        "content": [{"type": "output_text", "text": "private model text"}],
                    }
                ],
            }
        )
        assert context.committed
        await store.close()
        reopened = FileLineageStore(tmp_path)
        row = (await reopened.manifest(context.capture_key))["records"][0]
        assert bool(row["output_items"]) is framework
        assert row["response_status"] == ("completed" if framework else None)
        assert bool(row["last_output_item"]) is framework
        assert bool(row["replay"]) is framework
        raw = b"".join(path.read_bytes() for path in tmp_path.glob("*.lineage.jsonl"))
        assert bool(raw)
        assert (b"private model text" in raw) is framework
        assert row["response_id"] == "response-1" and row["output_fingerprint"]
        await reopened.close()
    finally:
        reset_token_sink(token)
        await store.close()


@HANDLER_CLASSES
async def test_record_last_output_item_persists_only_the_last_item_in_fingerprint_mode(handler_cls, tmp_path):
    store = FileLineageStore(tmp_path)
    context = _root_context(store)
    context.record_last_output_item = True
    handler = handler_cls()
    token = set_token_sink(context)
    try:
        handler.prepare_response({"ng_commit_coords": _staged_coords()})
        await handler.finalize_response(
            {
                "id": "response-1",
                "status": "completed",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs-1",
                        "summary": [{"type": "summary_text", "text": "private reasoning"}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "item-1",
                        "content": [{"type": "output_text", "text": "answer </think>"}],
                    },
                ],
            }
        )
        assert context.committed
        await store.close()
        reopened = FileLineageStore(tmp_path)
        row = (await reopened.manifest(context.capture_key))["records"][0]
        assert row["last_output_item"] == {"type": "message", "content": [{"text": "answer </think>"}]}
        # The other source_history evidence stays off.
        assert row["output_items"] is None
        assert row["response_status"] is None
        assert row["replay"] is None
        raw = b"".join(path.read_bytes() for path in tmp_path.glob("*.lineage.jsonl"))
        assert b"private reasoning" not in raw
        await reopened.close()
    finally:
        reset_token_sink(token)
        await store.close()


@HANDLER_CLASSES
@pytest.mark.parametrize(
    ("parse_think_tags", "structured_output", "message", "expected"),
    [
        (
            True,
            False,
            {"content": "<think>private reasoning</think>answer"},
            {"type": "message", "content": [{"text": "answer"}]},
        ),
        (
            True,
            False,
            {"reasoning_content": "private reasoning", "content": "answer"},
            {"type": "message", "content": [{"text": "answer"}]},
        ),
        (
            True,
            False,
            {"content": "<think>private reasoning</think>"},
            {"type": "reasoning", "summary": [{"text": "private reasoning"}]},
        ),
        (
            True,
            False,
            {"reasoning_content": "private reasoning", "content": None},
            {"type": "reasoning", "summary": [{"text": "private reasoning"}]},
        ),
        (
            False,
            False,
            {"content": "<think>plan</think>answer"},
            {"type": "message", "content": [{"text": "<think>plan</think>answer"}]},
        ),
        (
            True,
            True,
            {"content": '<think>plan</think>{"quote": "<think>x</think>"}'},
            {"type": "message", "content": [{"text": '{"quote": "<think>x</think>"}'}]},
        ),
    ],
    ids=[
        "inline",
        "separate_field",
        "inline_reasoning_only",
        "separate_field_reasoning_only",
        "reasoning_parser_off",
        "structured_output",
    ],
)
async def test_record_last_output_item_lifts_chat_reasoning_as_the_model_server_does(
    handler_cls, parse_think_tags, structured_output, message, expected, tmp_path
):
    store = FileLineageStore(tmp_path)
    context = _root_context(store)
    context.record_last_output_item = True
    context.parse_think_tags = parse_think_tags
    context.structured_output = structured_output
    handler = handler_cls()
    token = set_token_sink(context)
    try:
        handler.prepare_response({"ng_commit_coords": _staged_coords()})
        await handler.finalize_response(
            {
                "id": "chatcmpl-1",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
            }
        )
        assert context.committed
        await store.close()
        reopened = FileLineageStore(tmp_path)
        row = (await reopened.manifest(context.capture_key))["records"][0]
        assert row["last_output_item"] == expected
        await reopened.close()
    finally:
        reset_token_sink(token)
        await store.close()


@dataclass(frozen=True)
class _FinalizeCase:
    """One worker-acknowledgement scenario, run against every handler backend.

    ``coords_payload`` is placed verbatim on ``ng_commit_coords`` (``None``
    means the worker sent no acknowledgement at all). ``expected_failure`` is
    the poison reason the ledger must carry, or ``None`` for a committed call.
    """

    coords_payload: Any
    expected_failure: str | None
    drop_response_id: bool = False


_FINALIZE_CASES = {
    "staged": _FinalizeCase(coords_payload=_staged_coords(), expected_failure=None),
    # ``drop_response_id`` is deliberately False: finalization returns at the
    # missing-coordinates branch before the envelope id is ever inspected.
    "missing-coordinates": _FinalizeCase(
        coords_payload=None,
        expected_failure=WORKER_MISSING_COMMIT_COORDS_REASON,
    ),
    "capture-failed": _FinalizeCase(
        coords_payload=CommitCoords(
            capture_key="rollout-1",
            model_call_id="c1",
            prev_len=0,
            weight_version=7,
            delta_len=0,
            cum_len=0,
            disposition="capture_failed",
        ).model_dump(mode="json"),
        expected_failure=WORKER_CAPTURE_FAILED_REASON,
    ),
    "malformed-not-a-dict": _FinalizeCase(
        coords_payload=["not", "a", "mapping"],
        expected_failure=INVALID_COMMIT_COORDS_REASON,
    ),
    "malformed-missing-fields": _FinalizeCase(
        coords_payload={"capture_key": "rollout-1", "model_call_id": "c1"},
        expected_failure=INVALID_COMMIT_COORDS_REASON,
    ),
    "mismatched-rollout-id": _FinalizeCase(
        coords_payload=_staged_coords(capture_key="rollout-other"),
        expected_failure=INVALID_COMMIT_COORDS_REASON,
    ),
    "mismatched-model-call-id": _FinalizeCase(
        coords_payload=_staged_coords(model_call_id="c9"),
        expected_failure=INVALID_COMMIT_COORDS_REASON,
    ),
    # Self-consistent child coordinates (parent set, prev_len > 0) that
    # diverge from the parentless text admission on the context.
    "mismatched-parent-and-prev-len": _FinalizeCase(
        coords_payload=_staged_coords(parent_call_id="c0", prev_len=2, cum_len=5),
        expected_failure=INVALID_COMMIT_COORDS_REASON,
    ),
    "missing-response-id": _FinalizeCase(
        coords_payload=_staged_coords(),
        expected_failure=INVALID_COMMIT_COORDS_REASON,
        drop_response_id=True,
    ),
}


def _assert_poisoned(
    manifest: dict[str, Any],
    context: CaptureContext,
    payload: dict[str, Any],
    reason: str,
) -> None:
    """Assert a call failed closed: not committed, exactly one poison row, transport scrubbed."""
    assert context.committed is False
    assert manifest["records"] == []
    assert manifest["failures"] == [
        {
            "schema_version": 3,
            "model_call_id": "c1",
            "reason": reason,
        }
    ]
    _assert_transport_fields_stripped(payload)


async def _prepare_and_finalize(handler, context: CaptureContext, payload: dict[str, Any]) -> None:
    token = set_token_sink(context)
    try:
        handler.prepare_response(payload)
        _assert_transport_fields_stripped(payload)
        await handler.finalize_response(payload)
    finally:
        reset_token_sink(token)


@pytest.mark.asyncio
@HANDLER_CLASSES
@pytest.mark.parametrize("case", list(_FINALIZE_CASES.values()), ids=list(_FINALIZE_CASES))
async def test_handler_finalization_updates_lineage_and_cleans_transport(handler_cls, case: _FinalizeCase) -> None:
    handler = handler_cls()
    store = InMemoryLineageStore()
    context = _root_context(store)
    payload = _transport_payload()
    if case.coords_payload is not None:
        payload["ng_commit_coords"] = case.coords_payload
    if case.drop_response_id:
        payload.pop("id")

    await _prepare_and_finalize(handler, context, payload)

    manifest = await store.manifest("rollout-1")
    if case.expected_failure is None:
        assert context.committed is True
        assert manifest["failures"] == []
        record = manifest["records"][0]
        assert record["staging_key"] == "r0/c1"
        assert record["weight_version"] == 7
        assert record["chain_hash"] == "2" * 64
        assert record["cumulative_hash"] == "3" * 64
        assert record["response_id"] == "request-1"
        _assert_transport_fields_stripped(payload)
    else:
        _assert_poisoned(manifest, context, payload, case.expected_failure)


@pytest.mark.asyncio
@HANDLER_CLASSES
@pytest.mark.parametrize("case", list(_FINALIZE_CASES.values()), ids=list(_FINALIZE_CASES))
async def test_handler_writes_the_call_identity_on_the_row_it_leaves(handler_cls, case: _FinalizeCase) -> None:
    store = InMemoryLineageStore()
    context = _root_context(store)
    context.agent_instance = "judge.1"
    context.model_ref = ModelRef(name="policy")
    payload = _transport_payload()
    if case.coords_payload is not None:
        payload["ng_commit_coords"] = case.coords_payload
    if case.drop_response_id:
        payload.pop("id")

    await _prepare_and_finalize(handler_cls(), context, payload)

    # No intent row exists here, so the manifest cannot fill the identity in: the row itself must carry it.
    manifest = await store.manifest("rollout-1")
    [row] = manifest["records"] + manifest["failures"]
    assert (row.get("reason") is None) == (case.expected_failure is None)
    assert {name: row.get(name) for name in IDENTITY_FIELDS} == {
        "agent_instance": "judge.1",
        "agent_kind": "judge",
        "model_ref": {"type": "responses_api_models", "name": "policy"},
    }


@pytest.mark.asyncio
@HANDLER_CLASSES
@pytest.mark.parametrize("previous_worker_response", [False, True])
async def test_handler_leaves_synthetic_completion_uncommitted(handler_cls, previous_worker_response) -> None:
    handler = handler_cls()
    if previous_worker_response:
        previous_context = _root_context(InMemoryLineageStore())
        payload = _transport_payload()
        payload["ng_commit_coords"] = _staged_coords()
        await _prepare_and_finalize(handler, previous_context, payload)
        assert previous_context.committed

    store = InMemoryLineageStore()
    context = _root_context(store)
    token = set_token_sink(context)
    try:
        # Sending a request does not imply that a worker completion arrived:
        # context-overflow errors are converted into synthetic completions.
        handler.prepare_request({})
        await handler.finalize_response(
            {"id": "synthetic", "choices": [{"message": {"role": "assistant", "content": None}}]}
        )
    finally:
        reset_token_sink(token)

    assert not context.committed
    manifest = await store.manifest("rollout-1")
    assert manifest["records"] == []
    assert manifest["failures"] == []


class _FaultyLedger(InMemoryLineageStore):
    """Ledger whose writes can be made to raise, to exercise the poison fallback paths."""

    def __init__(self, *, record_fails: bool, record_failure_fails: bool) -> None:
        super().__init__()
        self._record_fails = record_fails
        self._record_failure_fails = record_failure_fails
        self.record_failure_calls: list[tuple[str, str, str]] = []

    async def record(self, commit: CaptureLedgerCommit) -> None:
        if self._record_fails:
            raise RuntimeError("ledger write failed")
        await super().record(commit)

    async def record_failure(self, rollout_id: str, model_call_id: str, reason: str, *, identity=None) -> None:
        self.record_failure_calls.append((rollout_id, model_call_id, reason))
        if self._record_failure_fails:
            raise RuntimeError("ledger poison write failed")
        await super().record_failure(rollout_id, model_call_id, reason)


@pytest.mark.asyncio
@HANDLER_CLASSES
async def test_handler_poisons_call_when_ledger_record_raises(handler_cls) -> None:
    handler = handler_cls()
    store = _FaultyLedger(record_fails=True, record_failure_fails=False)
    context = _root_context(store)
    payload = _transport_payload()
    payload["ng_commit_coords"] = _staged_coords()

    await _prepare_and_finalize(handler, context, payload)

    manifest = await store.manifest("rollout-1")
    _assert_poisoned(manifest, context, payload, INVALID_COMMIT_COORDS_REASON)
    assert store.record_failure_calls == [("rollout-1", "c1", INVALID_COMMIT_COORDS_REASON)]


@pytest.mark.asyncio
@HANDLER_CLASSES
async def test_handler_logs_and_continues_when_poisoning_also_fails(handler_cls, caplog) -> None:
    handler = handler_cls()
    store = _FaultyLedger(record_fails=True, record_failure_fails=True)
    context = _root_context(store)
    payload = _transport_payload()
    payload["ng_commit_coords"] = _staged_coords()

    with caplog.at_level(logging.ERROR, logger="nemo_gym.models.token_capture.external_capture"):
        # Must return normally: a valid completion is never turned into a harness failure.
        await _prepare_and_finalize(handler, context, payload)

    assert context.committed is False
    _assert_transport_fields_stripped(payload)
    assert store.record_failure_calls == [("rollout-1", "c1", INVALID_COMMIT_COORDS_REASON)]
    manifest = await store.manifest("rollout-1")
    assert manifest["records"] == []
    assert manifest["failures"] == []
    assert (
        f"{handler._BACKEND_LABEL} worker capture acknowledgement failed for rollout rollout-1 call c1" in caplog.text
    )
    assert (
        f"Could not poison rollout rollout-1 call c1 after a failed {handler._BACKEND_LABEL} worker acknowledgement"
        in caplog.text
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [VLLMWorkerCaptureHandler(), MegatronWorkerCaptureHandler(), DynamoWorkerCaptureHandler()],
    ids=["vllm", "megatron", "dynamo"],
)
async def test_handlers_strip_unadmitted_capture_responses(handler) -> None:
    store = InMemoryLineageStore()
    context = _root_context(store)
    context.capture_admission = None
    payload = _transport_payload()
    payload["ng_commit_coords"] = {"unused": True}
    token = set_token_sink(context)
    try:
        handler.prepare_response(payload)
        await handler.finalize_response(payload)
    finally:
        reset_token_sink(token)
    _assert_transport_fields_stripped(payload)
    assert context.external_commit_coords == {"unused": True}
    assert (await store.manifest("rollout-1"))["records"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [VLLMWorkerCaptureHandler(), MegatronWorkerCaptureHandler(), DynamoWorkerCaptureHandler()],
    ids=["vllm", "megatron", "dynamo"],
)
async def test_handlers_leave_uncorrelated_traffic_untouched(handler) -> None:
    payload = _transport_payload()
    handler.prepare_response(payload)
    await handler.finalize_response(payload)
    assert payload["prompt_token_ids"] == [10, 11]
    assert payload["choices"][0]["message"]["generation_token_ids"] == [12]


@pytest.mark.parametrize(
    ("backend", "handler_type"),
    [
        ("vllm_worker", VLLMWorkerCaptureHandler),
        ("megatron_worker", MegatronWorkerCaptureHandler),
        ("dynamo_worker", DynamoWorkerCaptureHandler),
    ],
)
def test_factory_selects_the_typed_backend_strategy(backend, handler_type) -> None:
    assert isinstance(make_external_capture_handler(backend), handler_type)
