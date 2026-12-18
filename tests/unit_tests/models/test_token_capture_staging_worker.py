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

"""Worker-custody tests for typed staging admission and vLLM extraction."""

import asyncio
import re
import threading
from collections.abc import Mapping
from enum import IntEnum
from types import SimpleNamespace
from typing import Any

import pytest

from nemo_gym.models.token_capture.adapters.megatron import MegatronCaptureAdapter
from nemo_gym.models.token_capture.adapters.vllm import (
    VLLMCaptureAdapter,
    extract_generation_token_info,
)
from nemo_gym.models.token_capture.sink import (
    CaptureContext,
    capture_tokens,
    mark_external_staging_committed,
    reset_token_sink,
    set_token_sink,
)
from nemo_gym.models.token_capture.staging import records as staging_records
from nemo_gym.models.token_capture.staging.capture import (
    CaptureError,
    CaptureHost,
    RolloutTokenCapture,
    StreamingUnsupportedError,
    install_capture,
)
from nemo_gym.models.token_capture.staging.digest import compute_chain_hash, compute_extras_digest, hash_token_ids
from nemo_gym.models.token_capture.staging.records import (
    CaptureAdmission,
    GenerationCutContinuation,
    StagedCallRecord,
    StageResult,
)


class _MemorySink:
    """Attachment-capable sink: stores the record and its attachments together."""

    def __init__(
        self,
        *,
        result_key: str = "backend/key",
        reject: bool = False,
        error: Exception | None = None,
        accept_attachments: bool = True,
    ) -> None:
        self.result_key = result_key
        self.reject = reject
        self.error = error
        self.accept_attachments = accept_attachments
        self.records: list[StagedCallRecord] = []
        self.attachments: list[Mapping[str, Any] | None] = []
        self.events: list[str] = []

    def stage(self, record: StagedCallRecord, *, attachments: Mapping[str, Any] | None = None) -> StageResult:
        self.events.append("stage")
        if self.error is not None:
            raise self.error
        if self.reject:
            return StageResult(ok=False, error="store rejected row")
        if attachments is not None and not self.accept_attachments:
            # A sink that cannot store attachments must reject, never drop them.
            return StageResult(ok=False, error="attachments unsupported")
        self.records.append(record)
        self.attachments.append(attachments)
        return StageResult(ok=True, staging_key=self.result_key)


class _LegacySink:
    """Pre-attachments ``stage(record)`` signature, still valid for text-only calls."""

    def __init__(self) -> None:
        self.records: list[StagedCallRecord] = []

    def stage(self, record: StagedCallRecord) -> StageResult:
        self.records.append(record)
        return StageResult(ok=True, staging_key="legacy/key")


class _IncompleteSink:
    def __init__(self) -> None:
        self.incomplete: list[tuple[str, str]] = []

    async def put(self, entry: Any) -> None:
        raise AssertionError("normal TokenEntry capture must not run")

    async def mark_incomplete(self, rollout_id: str, model_call_id: str, *, identity=None) -> None:
        self.incomplete.append((rollout_id, model_call_id))


def _root(model_call_id: str = "c1") -> CaptureAdmission:
    return CaptureAdmission(
        capture_key="rollout-1",
        model_call_id=model_call_id,
        mode="text",
    )


# The chain hash the root call [10, 11, 12] would have staged.
_PARENT_CHAIN_HASH = compute_chain_hash(None, [10, 11, 12])


def _child() -> CaptureAdmission:
    return CaptureAdmission(
        capture_key="rollout-1",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=3,
        mode="token_in",
        required_prefix_token_ids=[10, 11, 12],
        parent_chain_hash=_PARENT_CHAIN_HASH,
    )


def _chained_child() -> CaptureAdmission:
    """The externally staged encoding of ``_child``: prefix lives behind a staging chain."""
    return CaptureAdmission(
        capture_key="rollout-1",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=3,
        mode="token_in",
        staging_chain=["rollout-1/c1"],
        parent_chain_hash=_PARENT_CHAIN_HASH,
    )


def _capture(
    sink: _MemorySink | None = None,
    *,
    weight_version: int = 7,
    adapter: Any | None = None,
) -> tuple[RolloutTokenCapture, _MemorySink]:
    actual_sink = sink or _MemorySink()
    capture = RolloutTokenCapture(
        sink=actual_sink,
        weight_version_fn=lambda: weight_version,
        adapter=adapter,
    )
    return capture, actual_sink


def test_root_stages_exact_full_delta_before_returning_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    capture, sink = _capture()
    call = capture.begin_call(_root())
    # Frameworks written before the rename read the capture key as ``rollout_id``.
    monkeypatch.setattr(staging_records, "_WARNED_RENAMES", set())
    with pytest.warns(FutureWarning, match="`rollout_id` is deprecated"):
        assert call.rollout_id == call.capture_key

    coords = capture.complete_call(
        call,
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
    )

    assert sink.events == ["stage"]
    assert coords.disposition == "staged"
    assert coords.staging_key == "backend/key"
    assert (coords.prev_len, coords.delta_len, coords.cum_len) == (0, 3, 3)
    assert coords.chain_hash == compute_chain_hash(None, [10, 11, 12])
    assert coords.cumulative_hash == hash_token_ids([10, 11, 12])
    record = sink.records[0]
    assert record.mode == "text"
    assert record.weight_version == 7
    assert record.token_ids_delta == [10, 11, 12]
    assert record.token_mask_delta == [0.0, 0.0, 1.0]
    assert record.generation_log_probs_delta == [0.0, 0.0, -0.25]
    assert record.digest == coords.digest
    assert record.chain_hash == coords.chain_hash
    assert record.cumulative_hash == coords.cumulative_hash


def test_prefix_record_does_not_complete_or_stage_the_live_call() -> None:
    capture, sink = _capture()
    call = capture.begin_call(_root())

    prefix = capture.build_prefix_record(
        call,
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
    )

    assert sink.records == []
    assert not call.completed
    assert prefix.token_ids_delta == [10, 11, 12]
    final = capture.complete_call(
        call,
        prompt_token_ids=[10, 11],
        generated_token_ids=[12, 13],
        generated_logprobs=[-0.25, -0.5],
    )
    assert final.disposition == "staged"
    assert sink.records[0].token_ids_delta == [10, 11, 12, 13]


def test_generation_chunk_record_contains_only_new_generated_tokens() -> None:
    capture, _ = _capture()
    call = capture.begin_call(_root())

    chunk = capture.build_generation_chunk_record(
        call,
        generated_token_ids=[13, 14],
        generated_logprobs=[-0.5, -0.75],
    )

    assert chunk.token_ids_delta == [13, 14]
    assert chunk.token_mask_delta == [1.0, 1.0]
    assert chunk.generation_log_probs_delta == [-0.5, -0.75]
    assert chunk.weight_version == 7


def test_generation_chunk_record_commits_optional_extras() -> None:
    capture, _ = _capture()
    call = capture.begin_call(_root())
    extras = {"routed_experts": [[[-1]], [[7]]]}

    chunk = capture.build_generation_chunk_record(
        call,
        generated_token_ids=[13, 14],
        generated_logprobs=[-0.5, -0.75],
        extras=extras,
    )
    plain_chunk = capture.build_generation_chunk_record(
        call,
        generated_token_ids=[13, 14],
        generated_logprobs=[-0.5, -0.75],
    )

    assert chunk.extras == extras
    assert chunk.extras_digest != plain_chunk.extras_digest
    assert chunk.digest != plain_chunk.digest


def test_generation_cut_resume_preserves_old_generation_masks_and_logprobs() -> None:
    original_capture, sink = _capture(weight_version=7)
    original = original_capture.begin_call(_root())
    cut = original_capture.build_prefix_record(
        original,
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
    )
    admission = CaptureAdmission(
        capture_key="rollout-1-a1",
        model_call_id="c2",
        mode="text",
        generation_cut=GenerationCutContinuation(
            source_capture_key="rollout-1",
            source_model_call_id="c1",
            staging_keys=("__generation_cut__/checkpoint-1/rollout-1/c1",),
            prefix_token_count=1,
            prefix_digest=cut.digest,
            effective_output_limit=128,
        ),
    )
    resumed_capture, _ = _capture(sink, weight_version=9)
    resumed = resumed_capture.begin_call(
        admission,
        prefix_token_ids=[],
        generation_cut=cut,
        generation_cut_staging_keys=admission.generation_cut.staging_keys,
    )

    coords = resumed_capture.complete_call(
        resumed,
        prompt_token_ids=[10, 11, 12],
        generated_token_ids=[13],
        generated_logprobs=[-0.5],
    )

    assert coords.disposition == "staged"
    assert sink.records[-1].capture_key == "rollout-1-a1"
    assert sink.records[-1].model_call_id == "c2"
    assert sink.records[-1].token_ids_delta == [10, 11, 12, 13]
    assert sink.records[-1].token_mask_delta == [0.0, 0.0, 1.0, 1.0]
    assert sink.records[-1].generation_log_probs_delta == [0.0, 0.0, -0.25, -0.5]
    # The exact old/new behavior logprobs survive the resume.
    # The aggregate record uses the oldest version so staleness admission is conservative.
    assert coords.weight_version == 7
    assert sink.records[-1].weight_version == 7


def test_generation_cut_resume_and_chunk_hashes_cover_the_parent_prefix() -> None:
    extras = {"routed_experts": [[[1, 2]], [[3, 4]]]}
    original_capture, sink = _capture(weight_version=7)
    cut = original_capture.build_prefix_record(
        original_capture.begin_call(_child()),
        prompt_token_ids=[10, 11, 12, 20],
        generated_token_ids=[21, 22],
        generated_logprobs=[-0.25, -0.5],
    )
    continuation = GenerationCutContinuation(
        source_capture_key="rollout-1",
        source_model_call_id="c2",
        staging_keys=("__generation_cut__/c2",),
        prefix_token_count=2,
        prefix_digest=cut.digest,
        effective_output_limit=128,
    )
    admission = _child().model_copy(update={"capture_key": "rollout-1-a1", "generation_cut": continuation})
    resumed_capture, _ = _capture(sink, weight_version=9)
    resumed = resumed_capture.begin_call(
        admission, generation_cut=cut, generation_cut_staging_keys=continuation.staging_keys
    )

    chunk = resumed_capture.build_generation_chunk_record(
        resumed, generated_token_ids=[23], generated_logprobs=[-0.75], extras=extras
    )
    assert chunk.chain_hash == compute_chain_hash(_PARENT_CHAIN_HASH, [23])
    assert chunk.cumulative_hash == hash_token_ids([10, 11, 12, 23])
    assert chunk.extras_digest == compute_extras_digest(extras)

    coords = resumed_capture.complete_call(
        resumed,
        prompt_token_ids=[10, 11, 12, 20, 21, 22],
        generated_token_ids=[23, 24],
        generated_logprobs=[-0.75, -1.0],
        extras=extras,
    )
    assert coords.disposition == "staged"
    record = sink.records[-1]
    # The resumed delta is the durable cut plus the new tail; both hashes cover the full engine prompt and output.
    assert record.token_ids_delta == [20, 21, 22, 23, 24]
    assert record.chain_hash == compute_chain_hash(_PARENT_CHAIN_HASH, [20, 21, 22, 23, 24])
    assert record.cumulative_hash == hash_token_ids([10, 11, 12, 20, 21, 22] + [23, 24])
    assert record == StagedCallRecord.from_components(
        capture_key="rollout-1-a1",
        model_call_id="c2",
        parent_call_id="c1",
        mode="token_in",
        prev_len=3,
        delta_len=5,
        cum_len=8,
        weight_version=7,
        token_ids_delta=[20, 21, 22, 23, 24],
        token_mask_delta=[0.0, 1.0, 1.0, 1.0, 1.0],
        generation_log_probs_delta=[0.0, -0.25, -0.5, -0.75, -1.0],
        extras=extras,
        extras_digest=compute_extras_digest(extras),
        chain_hash=record.chain_hash,
        cumulative_hash=record.cumulative_hash,
    )
    assert (coords.digest, coords.chain_hash, coords.cumulative_hash) == (
        record.digest,
        record.chain_hash,
        record.cumulative_hash,
    )


class _TokenId(IntEnum):
    TWENTY_TWO = 22


@pytest.mark.parametrize(
    ("required_prefix", "prompt_token_ids", "generated_token_ids", "bad"),
    [
        ([10, 11, 12], [10, 11, 12, 20, 21], [_TokenId.TWENTY_TWO, 23], "<_TokenId.TWENTY_TWO: 22>"),
        # Each prompt prefix compares equal to the required prefix, so only an exact type check rejects it.
        ([10, 1, 12], [10, True, 12, 20, 21], [22, 23], "True"),
        ([10, 11, 12], [10.0, 11, 12, 20, 21], [22, 23], "10.0"),
    ],
)
def test_local_record_builders_reject_token_ids_that_are_not_exact_ints(
    required_prefix: list[int], prompt_token_ids: list[Any], generated_token_ids: list[Any], bad: str
) -> None:
    capture, sink = _capture()
    call = capture.begin_call(_child().model_copy(update={"required_prefix_token_ids": required_prefix}))

    with pytest.raises(ValueError, match=f"token_id must be an unsigned 64-bit integer, got {re.escape(bad)}"):
        capture.build_prefix_record(
            call,
            prompt_token_ids=prompt_token_ids,
            generated_token_ids=generated_token_ids,
            generated_logprobs=[-0.25, -0.5],
        )
    coords = capture.complete_call(
        call,
        prompt_token_ids=prompt_token_ids,
        generated_token_ids=generated_token_ids,
        generated_logprobs=[-0.25, -0.5],
    )
    assert coords.disposition == "capture_failed"
    assert sink.records == []


def test_generation_chunk_rejects_an_int_subclass_token_id() -> None:
    capture, _ = _capture()
    call = capture.begin_call(_child())

    with pytest.raises(ValueError, match="token_id must be an unsigned 64-bit integer"):
        capture.build_generation_chunk_record(
            call, generated_token_ids=[_TokenId.TWENTY_TWO], generated_logprobs=[-0.5]
        )


def _count_real_packs(monkeypatch: pytest.MonkeyPatch) -> tuple[list[tuple[int, ...]], list[tuple[str, int]]]:
    """Record every numeric column the digest module packs from scratch (reused encodings are not recorded)."""
    from nemo_gym.models.token_capture.staging import digest

    token_packs: list[tuple[int, ...]] = []
    float_packs: list[tuple[str, int]] = []
    encode_tokens, encode_floats = digest.encode_token_ids, digest._encode_float32_values

    def counting_tokens(token_ids):
        if type(token_ids) is not digest.PackedTokenIds:
            token_packs.append(tuple(token_ids))
        return encode_tokens(token_ids)

    def counting_floats(values, *, field):
        if type(values) is not digest.PackedFloat32Values:
            float_packs.append((field, len(values)))
        return encode_floats(values, field=field)

    monkeypatch.setattr(digest, "encode_token_ids", counting_tokens)
    monkeypatch.setattr(digest, "_encode_float32_values", counting_floats)
    return token_packs, float_packs


def test_local_record_builders_pack_each_numeric_column_once(monkeypatch: pytest.MonkeyPatch) -> None:
    token_packs, float_packs = _count_real_packs(monkeypatch)
    capture, _ = _capture()
    call = capture.begin_call(_child())

    prefix = capture.build_prefix_record(
        call,
        prompt_token_ids=[10, 11, 12, 20, 21],
        generated_token_ids=[22, 23],
        generated_logprobs=[-0.25, -0.5],
    )
    # Chain hash, cumulative hash, and staging digest share one delta encoding; only the parent prefix is packed besides.
    assert sorted(token_packs) == [(10, 11, 12), (20, 21, 22, 23)]
    # Pydantic kept the validated float objects, so the staging digest reused both float columns.
    assert sorted(float_packs) == [("generation_log_probs_delta", 4), ("token_mask_delta", 4)]

    token_packs.clear()
    float_packs.clear()
    chunk = capture.build_generation_chunk_record(call, generated_token_ids=[24, 25], generated_logprobs=[-0.75, -1.0])
    assert sorted(token_packs) == [(10, 11, 12), (24, 25)]
    assert sorted(float_packs) == [("generation_log_probs_delta", 2), ("token_mask_delta", 2)]

    # Wire validation still packs its own columns and accepts the reused-encoding digests.
    token_packs.clear()
    float_packs.clear()
    for record in (prefix, chunk):
        assert StagedCallRecord.model_validate_json(record.model_dump_json()) == record
    assert sorted(token_packs) == [(20, 21, 22, 23), (24, 25)]
    assert len(float_packs) == 4


def test_generation_cut_resume_rejects_a_prefix_from_newer_weights() -> None:
    newer_capture, _ = _capture(weight_version=9)
    cut = newer_capture.build_prefix_record(
        newer_capture.begin_call(_root()),
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
    )
    admission = CaptureAdmission(
        capture_key="rollout-1-a1",
        model_call_id="c2",
        mode="text",
        generation_cut=GenerationCutContinuation(
            source_capture_key="rollout-1",
            source_model_call_id="c1",
            staging_keys=("__generation_cut__/checkpoint-1/rollout-1/c1",),
            prefix_token_count=1,
            prefix_digest=cut.digest,
            effective_output_limit=128,
        ),
    )
    older_capture, _ = _capture(weight_version=7)

    with pytest.raises(CaptureError, match="newer than current rollout version"):
        older_capture.begin_call(
            admission,
            prefix_token_ids=[],
            generation_cut=cut,
            generation_cut_staging_keys=admission.generation_cut.staging_keys,
        )


def test_child_stages_only_tokens_after_verified_parent_prefix() -> None:
    capture, sink = _capture()

    coords = capture.complete_call(
        capture.begin_call(_child()),
        prompt_token_ids=[10, 11, 12, 20, 21],
        generated_token_ids=[22, 23],
        generated_logprobs=[-0.3, -0.4],
    )

    assert (coords.prev_len, coords.delta_len, coords.cum_len) == (3, 4, 7)
    assert coords.chain_hash == compute_chain_hash(_PARENT_CHAIN_HASH, [20, 21, 22, 23])
    assert coords.cumulative_hash == hash_token_ids([10, 11, 12, 20, 21, 22, 23])
    assert sink.records[0].parent_call_id == "c1"
    assert sink.records[0].token_ids_delta == [20, 21, 22, 23]
    assert sink.records[0].token_mask_delta == [0.0, 0.0, 1.0, 1.0]


def test_weight_version_is_stamped_at_admission() -> None:
    versions = iter([3, 9])
    capture, _ = _capture()
    capture._weight_version_fn = lambda: next(versions)
    first = capture.begin_call(_root("c1"))
    second = capture.begin_call(_root("c2"))
    assert (first.weight_version, second.weight_version) == (3, 9)


def test_explicit_worker_weight_version_overrides_provider() -> None:
    capture, _ = _capture(weight_version=1)
    call = capture.begin_call(_root(), weight_version=9)
    assert call.weight_version == 9


@pytest.mark.parametrize("bad_version", [-1, 1.5, True])
def test_weight_version_must_be_a_non_negative_int(bad_version: Any) -> None:
    capture, _ = _capture()
    capture._weight_version_fn = lambda: bad_version
    with pytest.raises(CaptureError, match="non-negative int"):
        capture.begin_call(_root())


def test_begin_call_requires_typed_admission_and_rejects_streaming() -> None:
    capture, _ = _capture()
    with pytest.raises(TypeError, match="CaptureAdmission"):
        capture.begin_call(_root().model_dump())  # type: ignore[arg-type]
    with pytest.raises(StreamingUnsupportedError):
        capture.begin_call(_root(), stream=True)


@pytest.mark.parametrize(
    "sink",
    [
        _MemorySink(reject=True),
        _MemorySink(error=OSError("store unavailable")),
    ],
)
def test_sink_failure_poisons_capture_without_failing_completion(sink: _MemorySink) -> None:
    capture, _ = _capture(sink)
    coords = capture.complete_call(
        capture.begin_call(_root()),
        prompt_token_ids=[1],
        generated_token_ids=[2],
        generated_logprobs=[-0.1],
    )
    assert coords.disposition == "capture_failed"
    assert coords.staging_key is None
    assert coords.chain_hash is None
    assert coords.cumulative_hash is None


def test_bad_delta_poisons_capture_without_staging() -> None:
    capture, sink = _capture()
    coords = capture.complete_call(
        capture.begin_call(_child()),
        prompt_token_ids=[1, 2],
        generated_token_ids=[3],
        generated_logprobs=[-0.1],
    )
    assert coords.disposition == "capture_failed"
    assert sink.events == []


def test_staging_chain_admission_requires_the_resolved_prefix() -> None:
    capture, sink = _capture()
    with pytest.raises(CaptureError, match="resolved prefix_token_ids"):
        capture.begin_call(_chained_child())
    assert sink.events == []


def test_staging_chain_admission_with_resolved_prefix_matches_inline_coordinates() -> None:
    inline_capture, inline_sink = _capture()
    chained_capture, chained_sink = _capture()
    kwargs = dict(prompt_token_ids=[10, 11, 12, 20, 21], generated_token_ids=[22, 23], generated_logprobs=[-0.3, -0.4])

    inline = inline_capture.complete_call(inline_capture.begin_call(_child()), **kwargs)
    chained_call = chained_capture.begin_call(_chained_child(), prefix_token_ids=[10, 11, 12])
    assert chained_call.prefix_token_ids == [10, 11, 12]
    chained = chained_capture.complete_call(chained_call, **kwargs)

    assert chained.disposition == inline.disposition == "staged"
    assert (chained.digest, chained.chain_hash, chained.cumulative_hash) == (
        inline.digest,
        inline.chain_hash,
        inline.cumulative_hash,
    )
    assert chained_sink.records[0].token_ids_delta == inline_sink.records[0].token_ids_delta == [20, 21, 22, 23]


@pytest.mark.parametrize(
    ("admission", "prefix", "match"),
    [
        (_chained_child(), [10, 11], "does not equal prev_len"),
        (_chained_child(), [10, 11, 12, 13], "does not equal prev_len"),
        (_child(), [10, 11, 99], "conflict with the admission's inline prefix"),
        (_root(), [10], "accepts no prefix_token_ids"),
        (_chained_child(), [10, -1, 12], "non-negative ints"),
    ],
)
def test_begin_call_rejects_prefixes_that_violate_the_admission(
    admission: CaptureAdmission, prefix: list[int], match: str
) -> None:
    capture, sink = _capture()
    with pytest.raises(CaptureError, match=match):
        capture.begin_call(admission, prefix_token_ids=prefix)
    assert sink.events == []


def test_inline_admission_accepts_a_matching_explicit_prefix() -> None:
    capture, _ = _capture()
    call = capture.begin_call(_child(), prefix_token_ids=[10, 11, 12])
    assert call.prefix_token_ids == [10, 11, 12]
    root = capture.begin_call(_root(), prefix_token_ids=[])
    assert root.prefix_token_ids == []


def test_resolved_prefix_still_rejects_a_generation_prompt_that_differs() -> None:
    capture, sink = _capture()
    coords = capture.complete_call(
        capture.begin_call(_chained_child(), prefix_token_ids=[10, 11, 12]),
        prompt_token_ids=[10, 99, 12, 20],
        generated_token_ids=[21],
        generated_logprobs=[-0.2],
    )
    assert coords.disposition == "capture_failed"
    assert sink.events == []


def test_child_rejects_a_generation_prompt_with_the_wrong_parent_prefix() -> None:
    capture, sink = _capture()
    coords = capture.complete_call(
        capture.begin_call(_child()),
        prompt_token_ids=[10, 99, 12, 20],
        generated_token_ids=[21],
        generated_logprobs=[-0.2],
    )
    assert coords.disposition == "capture_failed"
    assert sink.events == []


def test_legacy_sink_stages_text_calls_without_the_attachments_keyword() -> None:
    sink = _LegacySink()
    capture = RolloutTokenCapture(sink=sink, weight_version_fn=lambda: 7)
    coords = capture.complete_call(
        capture.begin_call(_root()),
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
    )
    assert coords.disposition == "staged"
    assert coords.staging_key == "legacy/key"
    assert len(sink.records) == 1


def test_attachments_reach_the_sink_unchanged_and_stay_out_of_the_record() -> None:
    capture, sink = _capture()
    attachments = {"imgs": object(), "imgs_sizes": object(), "num_frames": None}
    coords = capture.complete_call(
        capture.begin_call(_root()),
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
        attachments=attachments,
    )
    assert coords.disposition == "staged"
    assert sink.attachments == [attachments]
    assert sink.attachments[0] is attachments
    assert sink.records[0].extras is None
    assert "attachments" not in sink.records[0].model_dump()


def test_empty_attachment_mapping_is_forwarded_explicitly() -> None:
    capture, sink = _capture()
    coords = capture.complete_call(
        capture.begin_call(_root()),
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
        attachments={},
    )
    assert coords.disposition == "staged"
    assert sink.attachments == [{}]


def test_absent_attachments_use_the_legacy_call_shape() -> None:
    calls: list[tuple[Any, ...]] = []

    class _RecordingSink:
        def stage(self, *args: Any, **kwargs: Any) -> StageResult:
            calls.append((args, kwargs))
            return StageResult(ok=True, staging_key="k")

    capture = RolloutTokenCapture(sink=_RecordingSink(), weight_version_fn=lambda: 7)
    capture.complete_call(
        capture.begin_call(_root()),
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
    )
    assert len(calls) == 1
    assert calls[0][1] == {}


@pytest.mark.parametrize("sink", [_LegacySink(), _MemorySink(accept_attachments=False)])
def test_unsupported_attachments_poison_capture_without_a_fallback_write(sink: Any) -> None:
    """A legacy signature (TypeError) or an explicit rejection both yield
    capture_failed; Gym must never retry the write with the attachments dropped."""
    capture = RolloutTokenCapture(sink=sink, weight_version_fn=lambda: 7)
    coords = capture.complete_call(
        capture.begin_call(_root()),
        prompt_token_ids=[10, 11],
        generated_token_ids=[12],
        generated_logprobs=[-0.25],
        attachments={"imgs": object()},
    )
    assert coords.disposition == "capture_failed"
    assert sink.records == []


def test_attachments_do_not_change_digests_or_coordinates() -> None:
    def _stage(attachments: Mapping[str, Any] | None) -> tuple[Any, StagedCallRecord]:
        capture, sink = _capture()
        coords = capture.complete_call(
            capture.begin_call(_root()),
            prompt_token_ids=[10, 11],
            generated_token_ids=[12],
            generated_logprobs=[-0.25],
            extras={"media_spans": [{"placeholder_offset": 1}]},
            attachments=attachments,
        )
        return coords, sink.records[0]

    plain_coords, plain_record = _stage(None)
    attached_coords, attached_record = _stage({"imgs": object()})
    assert plain_coords == attached_coords
    assert plain_record == attached_record
    assert plain_record.digest == attached_record.digest
    assert plain_record.extras_digest == attached_record.extras_digest


def test_complete_call_from_response_forwards_attachments() -> None:
    capture, sink = _capture(adapter=VLLMCaptureAdapter())
    attachments = {"imgs": object(), "imgs_sizes": object()}
    payload = {
        "prompt_token_ids": [10, 11],
        "choices": [{"message": {"generation_token_ids": [12], "generation_log_probs": [-0.2]}}],
        "media_spans": [{"placeholder_offset": 0}],
    }
    coords = capture.complete_call_from_response(capture.begin_call(_root()), payload, attachments=attachments)
    assert coords.disposition == "staged"
    assert sink.attachments == [attachments]
    assert sink.records[0].extras == {"media_spans": [{"placeholder_offset": 0}]}


def test_slow_sink_write_does_not_serialize_other_completions() -> None:
    """One call's in-flight stage() must not block unrelated completions.

    The completion lock covers only the single-completion claim; sink writes
    overlap across calls (the StagingSink thread-safety contract).
    """
    first_staging = threading.Event()
    release_first = threading.Event()

    class _BlockingSink(_MemorySink):
        def stage(self, record: StagedCallRecord, *, attachments: Mapping[str, Any] | None = None) -> StageResult:
            if record.model_call_id == "c1":
                first_staging.set()
                assert release_first.wait(timeout=10.0), "test deadlocked releasing the first stage"
            return super().stage(record, attachments=attachments)

    capture, sink = _capture(_BlockingSink())
    first_call = capture.begin_call(_root("c1"))
    first_coords: list[Any] = []

    def _complete_first() -> None:
        first_coords.append(
            capture.complete_call(
                first_call,
                prompt_token_ids=[1],
                generated_token_ids=[2],
                generated_logprobs=[-0.1],
            )
        )

    first_thread = threading.Thread(target=_complete_first)
    first_thread.start()
    try:
        assert first_staging.wait(timeout=10.0), "first call never reached the sink"

        # While c1 is mid-stage, an unrelated call completes end to end...
        second_coords = capture.complete_call(
            capture.begin_call(_root("c2")),
            prompt_token_ids=[3],
            generated_token_ids=[4],
            generated_logprobs=[-0.2],
        )
        assert second_coords.disposition == "staged"

        # ...and an unrelated failure path claims and poisons without waiting.
        third_coords = capture.fail_call(capture.begin_call(_root("c3")), reason="engine error")
        assert third_coords.disposition == "capture_failed"
    finally:
        release_first.set()
        first_thread.join(timeout=10.0)

    assert not first_thread.is_alive()
    assert first_coords and first_coords[0].disposition == "staged"
    assert [record.model_call_id for record in sink.records] == ["c2", "c1"]


def test_duplicate_completion_and_failure_are_rejected() -> None:
    capture, _ = _capture()
    call = capture.begin_call(_root())
    capture.complete_call(
        call,
        prompt_token_ids=[1],
        generated_token_ids=[2],
        generated_logprobs=[-0.1],
    )
    with pytest.raises(CaptureError, match="already completed"):
        capture.fail_call(call, reason="late error")


def test_vllm_adapter_round_trips_native_tokens_logprobs_and_routes() -> None:
    capture, sink = _capture(adapter=VLLMCaptureAdapter())
    payload = {
        "prompt_token_ids": [10, 11],
        "choices": [
            {
                "message": {
                    "generation_token_ids": [12, 13],
                    "generation_log_probs": [-0.2, -0.3],
                    "routed_experts": {
                        "version": 1,
                        "encoding": "base64",
                        "data": "AAEC",
                    },
                }
            }
        ],
    }
    coords = capture.complete_call_from_response(capture.begin_call(_root()), payload)
    assert coords.disposition == "staged"
    assert sink.records[0].token_ids_delta == [10, 11, 12, 13]
    assert sink.records[0].extras == {
        "routed_experts": {
            "version": 1,
            "encoding": "base64",
            "data": "AAEC",
        }
    }


def test_vllm_adapter_supports_message_prompt_ids_and_logprob_tokens() -> None:
    adapter = VLLMCaptureAdapter()
    payload = {
        "choices": [
            {
                "message": {"prompt_token_ids": [1, 2]},
                "logprobs": {
                    "content": [
                        {"token": "token_id:3", "logprob": -0.5},
                    ]
                },
            }
        ]
    }
    assert adapter.extract_prompt_ids(payload) == [1, 2]
    assert adapter.extract_generation(payload) == ([3], [-0.5])
    assert extract_generation_token_info(payload["choices"][0]) == ([3], [-0.5])


@pytest.mark.parametrize("routes", [None, [[[1]]]])
def test_vllm_extract_extras_keeps_spans_and_routes_without_a_media_summary(routes) -> None:
    message = {} if routes is None else {"routed_experts": routes}
    payload = {"choices": [{"message": message}], "media_spans": [{"placeholder_offset": 2}]}
    extras = VLLMCaptureAdapter().extract_extras(payload)
    assert "media" not in extras
    assert extras["media_spans"] == payload["media_spans"]
    if routes is None:
        assert set(extras) == {"media_spans"}
    else:
        assert extras["routed_experts"] == routes


def test_vllm_text_call_has_no_extras() -> None:
    assert VLLMCaptureAdapter().extract_extras({"choices": [{"message": {}}]}) is None


def test_vllm_extras_do_not_adopt_unimplemented_predecessor_routes() -> None:
    payload = {"choices": [{"message": {"routed_experts": [[[1]]], "predecessor_tail_route": [2]}}]}
    assert VLLMCaptureAdapter().extract_extras(payload) == {"routed_experts": [[[1]]]}


def test_vllm_rejects_malformed_media_spans() -> None:
    with pytest.raises(ValueError):
        VLLMCaptureAdapter().extract_extras({"choices": [{"message": {}}], "media_spans": "bad"})


def test_staging_package_no_longer_exports_the_media_summary_helpers() -> None:
    import nemo_gym.models.token_capture.staging as staging

    for name in (
        "MEDIA_FIELD",
        "MediaCaptureExtras",
        "build_multimodal_extras",
        "parse_multimodal_extras",
        "COMPACT_TOKEN_IDS_DELTA_FIELD",
        "build_compact_token_ids_delta",
    ):
        assert not hasattr(staging, name), name
        assert name not in staging.__all__


def test_vllm_extraction_failure_returns_poisoned_coords() -> None:
    capture, sink = _capture(adapter=VLLMCaptureAdapter())
    coords = capture.complete_call_from_response(
        capture.begin_call(_root()),
        {"choices": [{"message": {}}]},
    )
    assert coords.disposition == "capture_failed"
    assert sink.events == []


def _minf_payload(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "prompt_token_ids": [10, 11],
        "generated_token_ids": [12, 13],
        "generated_log_probs": [-0.2, -0.3],
    }
    fields.update(overrides)
    return SimpleNamespace(**{name: value for name, value in fields.items() if value is not ...})


def test_megatron_adapter_stages_offloaded_payload_objects() -> None:
    capture, sink = _capture(adapter=MegatronCaptureAdapter())
    coords = capture.complete_call_from_response(capture.begin_call(_root()), _minf_payload())
    assert coords.disposition == "staged"
    assert sink.records[0].token_ids_delta == [10, 11, 12, 13]
    assert sink.records[0].generation_log_probs_delta == [0.0, 0.0, -0.2, -0.3]
    assert sink.records[0].extras is None


def test_megatron_adapter_reads_mapping_payloads_and_casts_scalars() -> None:
    adapter = MegatronCaptureAdapter()
    payload = {"prompt_token_ids": (1, 2), "generated_token_ids": [3], "generated_log_probs": [-1]}
    assert adapter.extract_prompt_ids(payload) == [1, 2]
    assert adapter.extract_generation(payload) == ([3], [-1.0])
    assert adapter.extract_extras(payload) is None


@pytest.mark.parametrize("missing", ["prompt_token_ids", "generated_token_ids", "generated_log_probs"])
def test_megatron_adapter_missing_field_poisons_capture(missing: str) -> None:
    capture, sink = _capture(adapter=MegatronCaptureAdapter())
    coords = capture.complete_call_from_response(
        capture.begin_call(_root()),
        _minf_payload(**{missing: ...}),
    )
    assert coords.disposition == "capture_failed"
    assert sink.events == []


def test_megatron_adapter_rejects_malformed_fields() -> None:
    adapter = MegatronCaptureAdapter()
    with pytest.raises(ValueError, match="prompt_token_ids must be a token-id sequence"):
        adapter.extract_prompt_ids(_minf_payload(prompt_token_ids=5))
    with pytest.raises(ValueError, match="lengths differ"):
        adapter.extract_generation(_minf_payload(generated_log_probs=[-0.1]))


@pytest.mark.parametrize("bad_ids", [[1.0, 2], ["1", 2], [True, 2], [None]])
def test_megatron_adapter_rejects_non_integer_token_ids(bad_ids: list) -> None:
    adapter = MegatronCaptureAdapter()
    with pytest.raises(ValueError, match="prompt_token_ids must contain only integer token ids"):
        adapter.extract_prompt_ids(_minf_payload(prompt_token_ids=bad_ids))
    with pytest.raises(ValueError, match="generated_token_ids must contain only integer token ids"):
        adapter.extract_generation(
            _minf_payload(generated_token_ids=bad_ids, generated_log_probs=[-0.1] * len(bad_ids))
        )


@pytest.mark.parametrize("bad_log_probs", [["-0.1", -0.2], [True, -0.2], [None, -0.2]])
def test_megatron_adapter_rejects_non_numeric_log_probs(bad_log_probs: list) -> None:
    adapter = MegatronCaptureAdapter()
    with pytest.raises(ValueError, match="generated_log_probs must contain only numeric log probabilities"):
        adapter.extract_generation(_minf_payload(generated_log_probs=bad_log_probs))


def test_megatron_adapter_malformed_element_poisons_capture() -> None:
    capture, sink = _capture(adapter=MegatronCaptureAdapter())
    coords = capture.complete_call_from_response(
        capture.begin_call(_root()),
        _minf_payload(generated_token_ids=[12.0, 13.0]),
    )
    assert coords.disposition == "capture_failed"
    assert sink.events == []


def test_megatron_adapter_enter_prefix_writes_the_required_prefix_field() -> None:
    request = MegatronCaptureAdapter().enter_prefix({"n": 1}, [1, 2])
    assert request == {"n": 1, "required_prefix_token_ids": [1, 2]}


def test_install_capture_uses_the_worker_host_seam() -> None:
    host = CaptureHost()
    sink = _MemorySink()
    capture = install_capture(
        host,
        sink=sink,
        weight_version_fn=lambda: 1,
        adapter=VLLMCaptureAdapter(),
    )
    assert host.token_capture is capture


def test_external_commit_marker_prevents_duplicate_missing_capture() -> None:
    sink = _IncompleteSink()
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="c1",
        token_sink=sink,
    )
    token = set_token_sink(context)
    try:
        mark_external_staging_committed(rollout_id="rollout-1", model_call_id="c1")
        asyncio.run(capture_tokens({"choices": [{"message": {"content": "done"}}]}))
    finally:
        reset_token_sink(token)
    assert context.committed
    assert sink.incomplete == []


def test_external_commit_marker_rejects_cross_request_acknowledgement() -> None:
    context = CaptureContext(
        capture_key="rollout-1",
        model_call_id="c1",
        token_sink=None,
    )
    token = set_token_sink(context)
    try:
        with pytest.raises(ValueError, match="does not match"):
            mark_external_staging_committed(rollout_id="rollout-2", model_call_id="c1")
    finally:
        reset_token_sink(token)


@pytest.mark.parametrize("child", [False, True])
def test_complete_call_computes_staging_digest_once(child: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from nemo_gym.models.token_capture.staging import records

    compute = Mock(wraps=records.compute_staging_digest)
    monkeypatch.setattr(records, "compute_staging_digest", compute)
    # Also count the former caller-side alias if duplicate hashing is reintroduced.
    monkeypatch.setattr("nemo_gym.models.token_capture.staging.capture.compute_staging_digest", compute, raising=False)
    capture, sink = _capture(weight_version=7)
    coords = capture.complete_call(
        capture.begin_call(_child() if child else _root()),
        prompt_token_ids=[10, 11, 12, 13] if child else [10],
        generated_token_ids=[21],
        generated_logprobs=[-0.25],
    )
    assert coords.disposition == "staged"
    assert compute.call_count == 1
    record = sink.records[0]
    assert coords.digest == record.digest
    assert StagedCallRecord.model_validate_json(record.model_dump_json()) == record
    assert compute.call_count == 2


def test_generation_cut_resume_rejects_a_prefix_built_on_other_parent_tokens() -> None:
    capture, _ = _capture()

    def child(rollout_id: str, parent_tokens: list[int], continuation=None) -> CaptureAdmission:
        return CaptureAdmission(
            capture_key=rollout_id,
            model_call_id="c1",
            parent_call_id="p",
            prev_len=len(parent_tokens),
            mode="token_in",
            required_prefix_token_ids=parent_tokens,
            parent_chain_hash=compute_chain_hash(None, parent_tokens),
            generation_cut=continuation,
        )

    source = child("rollout-1", [1, 2, 3])
    cut = capture.build_prefix_record(
        capture.begin_call(source),
        prompt_token_ids=[1, 2, 3, 9],
        generated_token_ids=[7, 8],
        generated_logprobs=[-0.1, -0.2],
    )
    continuation = GenerationCutContinuation(
        source_capture_key="rollout-1",
        source_model_call_id="c1",
        staging_keys=("__generation_cut__/c1",),
        prefix_token_count=2,
        prefix_digest=cut.digest,
        effective_output_limit=10,
    )
    # Same parent call ID and length, different parent tokens: the cut would splice onto the wrong prefix.
    replacement = child("rollout-1-a1", [4, 5, 6], continuation)

    with pytest.raises(CaptureError, match="does not extend the replacement's parent chain"):
        capture.begin_call(replacement, generation_cut=cut, generation_cut_staging_keys=continuation.staging_keys)
    # The replacement of the same parent is accepted.
    same = child("rollout-1-a1", [1, 2, 3], continuation)
    capture.begin_call(same, generation_cut=cut, generation_cut_staging_keys=continuation.staging_keys)


def test_generation_chunk_record_computes_staging_digest_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from nemo_gym.models.token_capture.staging import records

    compute = Mock(wraps=records.compute_staging_digest)
    monkeypatch.setattr(records, "compute_staging_digest", compute)
    # Also count a caller-side digest if the builder computes its own again.
    monkeypatch.setattr("nemo_gym.models.token_capture.staging.capture.compute_staging_digest", compute, raising=False)
    capture, _ = _capture(weight_version=7)
    chunk = capture.build_generation_chunk_record(
        capture.begin_call(_root()), generated_token_ids=[21, 22], generated_logprobs=[-0.25, -0.5]
    )
    assert compute.call_count == 1
    # The digest it computed is the one the wire format verifies.
    assert StagedCallRecord.model_validate_json(chunk.model_dump_json()) == chunk
