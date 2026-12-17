# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify that an external token-capture transport follows Gym's protocols.

A framework transport can replace Gym's file store.
For example, NeMo-RL can carry records through a transfer queue.
An incorrect implementation can lose records or make a committed parent invisible to another client.
``run_conformance`` checks these behaviors directly.
Factories must return fresh client instances over the same shared backend.
The checks use fresh instances to verify cross-client visibility.
Each check uses its own rollout id, so failed checks cannot poison later ones.
This module avoids FastAPI, Ray, Torch, and aiohttp imports.
"""

from __future__ import annotations

import warnings
from typing import Awaitable, Callable

from nemo_gym.models.token_capture.lineage import stamp_continuation
from nemo_gym.models.token_capture.protocols import (
    LineageResolver,
    TokenCaptureFrozenError,
    TokenCaptureRetiredError,
    TokenSink,
    TokenSource,
)
from nemo_gym.models.token_capture.records import (
    CONTEXT_LENGTH_EXCEEDED_ERROR_CODE,
    CallIdentity,
    ModelRef,
    ParentResolutionStatus,
    TokenEntry,
    cumulative_tokens,
    stamp_lineage,
)


# Gym passes the call's identity on every intent and incomplete mark, so the kit's writes pass one too.
_IDENTITY = CallIdentity(agent_instance="judge.1", model_ref=ModelRef(name="conformance-model"))
# Another agent instance on the same model server: its requests must never resolve to ``_IDENTITY``'s calls.
_OTHER_AGENT_INSTANCE = CallIdentity(agent_instance="assistant", model_ref=_IDENTITY.model_ref)


class ConformanceError(AssertionError):
    """One named contract check failed."""

    def __init__(self, check_name: str, detail: str) -> None:
        self.check_name = check_name
        self.detail = detail
        super().__init__(f"{check_name}: {detail}")


class ConformanceWarning(UserWarning):
    """One named contract check was skipped, and the gap has a consequence at run time.

    ``run_conformance`` issues it through ``warnings.warn`` after every check that ran passed, so
    the transport conforms and the caller still sees what the missing extension costs.
    """

    def __init__(self, check_name: str, detail: str) -> None:
        self.check_name = check_name
        self.detail = detail
        super().__init__(f"{check_name}: {detail}")


def _require(condition: bool, check_name: str, detail: str) -> None:
    if not condition:
        raise ConformanceError(check_name, detail)


def _make_entry(
    rollout_id: str,
    model_call_id: str,
    *,
    prompt: list[int],
    generation: list[int],
    request_items: list[dict],
    text: str,
) -> TokenEntry:
    """Build a committed entry with the metadata that ``capture_tokens`` records."""
    entry = TokenEntry(
        capture_key=rollout_id,
        model_call_id=model_call_id,
        model="conformance-model",
        prompt_token_ids=list(prompt),
        generation_token_ids=list(generation),
        generation_log_probs=[-0.1] * len(generation),
        output_items=[{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        token_item_index=0,
        # A non-default value, so the round trip proves a store persists the field that
        # decides the rebuilt response's truncation verdict.
        finish_reason="length",
        # Fixed so an idempotent retry can resend byte-identical payloads.
        created_at=1700000000.0,
    )
    stamp_continuation(entry, list(request_items))
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    return entry


def _identical_retry(entry: TokenEntry) -> TokenEntry:
    """Simulate a retry that resends the same serialized entry."""
    return TokenEntry.model_validate(entry.model_dump(mode="json"))


_REQUEST = [{"role": "user", "content": "What is the weather in Paris?"}]


async def run_conformance(
    sink_factory: Callable[[], TokenSink],
    source_factory: Callable[[], TokenSource],
    lineage_factory: Callable[[], LineageResolver] | None = None,
    *,
    rollout_id: str = "conformance-rollout",
) -> list[str]:
    """Run the ordered contract checks and return the names that passed.

    Raise ``ConformanceError`` on the first failure.
    Lineage checks are skipped without a ``lineage_factory``. A resolver without the optional
    ``match_responses_reasoning`` keyword triggers a ``ConformanceWarning`` after the required checks pass.
    The ``begin_call`` and ``record_engine_refusal`` checks are skipped when the sink lacks the extension.
    A sink that implements ``begin_call`` without ``record_engine_refusal`` passes with a
    ``ConformanceWarning`` for the skipped check: a call the engine refuses then leaves its
    pre-dispatch intent dangling, and the rollout is masked.
    """
    passed: list[str] = []
    closables: list = []

    def sink() -> TokenSink:
        instance = sink_factory()
        closables.append(instance)
        return instance

    def source() -> TokenSource:
        instance = source_factory()
        closables.append(instance)
        return instance

    def lineage() -> LineageResolver:
        assert lineage_factory is not None
        instance = lineage_factory()
        closables.append(instance)
        return instance

    checks: list[tuple[str, Callable[[str], Awaitable[None]]]] = [
        ("put_then_freeze_visibility", lambda r: _check_put_then_freeze(sink(), source(), r)),
        ("idempotent_reput", lambda r: _check_idempotent_reput(sink(), source(), r)),
        ("conflicting_reput", lambda r: _check_conflicting_reput(sink(), source(), r)),
        ("mark_incomplete_durability", lambda r: _check_mark_incomplete(sink(), source, r)),
        ("freeze_idempotency", lambda r: _check_freeze_idempotency(sink(), source, r)),
        ("post_freeze_write_safety", lambda r: _check_post_freeze_write(sink(), source(), r)),
        ("conditional_retirement", lambda r: _check_conditional_retirement(sink(), source(), r)),
        ("unconditional_retirement", lambda r: _check_unconditional_retirement(sink(), source(), r)),
        ("delete_clears_retirement", lambda r: _check_delete_clears_retirement(sink(), source(), r)),
    ]
    if lineage_factory is not None:
        checks.append(
            ("lineage_visibility", lambda r: _check_lineage_visibility(sink(), lineage, r, fresh_client=False))
        )
        checks.append(
            (
                "fresh_client_lineage_visibility",
                lambda r: _check_lineage_visibility(sink(), lineage, r, fresh_client=True),
            )
        )
    probe_sink = sink()
    registers_intents = getattr(probe_sink, "begin_call", None) is not None
    records_refusals = getattr(probe_sink, "record_engine_refusal", None) is not None
    if registers_intents:
        checks.append(("begin_call_custody", lambda r: _check_begin_call_custody(sink(), source(), r)))
    if records_refusals:
        checks.append(("engine_refusal_resolution", lambda r: _check_refuse_call_resolution(sink(), source(), r)))

    try:
        for name, check in checks:
            try:
                await check(f"{rollout_id}-{name.replace('_', '-')}")
            except ConformanceError:
                raise
            except Exception as error:  # noqa: BLE001 - a raising backend is a conformance failure, not a crash.
                raise ConformanceError(name, f"unexpected {type(error).__name__}: {error}") from error
            passed.append(name)
        if lineage_factory is not None:
            resolver = lineage()
            try:
                await resolver.resolve(
                    f"{rollout_id}-responses-keyword", _REQUEST, identity=_IDENTITY, match_responses_reasoning=None
                )
            except TypeError as error:
                # A resolver with the original signature still works when the server setting is off.
                if "match_responses_reasoning" not in str(error):
                    raise ConformanceError("match_responses_reasoning", str(error)) from error
                warnings.warn(
                    ConformanceWarning(
                        "match_responses_reasoning",
                        f"{type(resolver).__name__}.resolve must accept match_responses_reasoning "
                        "before enabling it on the model server",
                    )
                )
    finally:
        for closable in closables:
            await closable.close()
    if registers_intents and not records_refusals:
        # Nothing can resolve the intent of a call the engine refuses, so such a rollout freezes
        # incomplete as if the call were lost and is masked by default. The extension is optional, so
        # the kit reports the gap and passes.
        warnings.warn(
            ConformanceWarning(
                "engine_refusal_resolution",
                f"{type(probe_sink).__name__} implements begin_call but not record_engine_refusal, so the check "
                "is skipped; a call the engine refuses leaves its pre-dispatch intent dangling, and the rollout "
                "is masked by default (mask_incomplete_when_attributed: false keeps a delivered chain)",
            )
        )
    return passed


async def _check_put_then_freeze(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "put_then_freeze_visibility"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    snapshot = await src.freeze(rollout_id)
    _require(len(snapshot.entries) == 1, name, f"expected one entry, got {len(snapshot.entries)}")
    _require(not snapshot.incomplete, name, "clean rollout froze incomplete")
    _require(bool(snapshot.snapshot_id), name, "snapshot_id is empty")
    frozen = snapshot.entries[0]
    _require(
        frozen.model_dump(mode="json") == entry.model_dump(mode="json"),
        name,
        "frozen entry does not round-trip the stored payload",
    )


async def _check_idempotent_reput(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "idempotent_reput"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    await sink.put(_identical_retry(entry))
    snapshot = await src.freeze(rollout_id)
    _require(len(snapshot.entries) == 1, name, f"byte-identical retry duplicated: {len(snapshot.entries)} entries")
    _require(not snapshot.incomplete, name, "byte-identical retry marked the rollout incomplete")


async def _check_conflicting_reput(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "conflicting_reput"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    conflict = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[15], request_items=_REQUEST, text="b")
    await sink.put(entry)
    try:
        await sink.put(conflict)
    except Exception:
        return  # Fail-closed at the writer.
    # Fail-closed at the reader: the rollout must not look trainable.
    snapshot = await src.freeze(rollout_id)
    _require(
        snapshot.incomplete,
        name,
        "conflicting payload for one call id was accepted without raising or marking incomplete",
    )


async def _check_mark_incomplete(sink: TokenSink, source_factory: Callable[[], TokenSource], rollout_id: str) -> None:
    name = "mark_incomplete_durability"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    before = await source_factory().freeze(rollout_id)
    # After freeze: the marker must still land and must move the version.
    await sink.mark_incomplete(rollout_id, "call-2", identity=_IDENTITY)
    after = await source_factory().freeze(rollout_id)
    _require(after.incomplete, name, "a fresh source instance does not see the incomplete marker")
    _require(after.version != before.version, name, "mark_incomplete did not change the observable version")
    retired = await source_factory().drop(rollout_id, snapshot_id=before.snapshot_id, version=before.version)
    _require(not retired, name, "a retirement staled by mark_incomplete succeeded")


async def _check_freeze_idempotency(
    sink: TokenSink, source_factory: Callable[[], TokenSource], rollout_id: str
) -> None:
    name = "freeze_idempotency"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    first = await source_factory().freeze(rollout_id)
    second = await source_factory().freeze(rollout_id)
    _require(first.snapshot_id == second.snapshot_id, name, "snapshot_id changed across idempotent freezes")
    _require(first.version == second.version, name, "version changed across idempotent freezes")
    _require(
        {e.model_call_id: e.digest for e in first.entries} == {e.model_call_id: e.digest for e in second.entries},
        name,
        "entry set changed across idempotent freezes",
    )


async def _check_post_freeze_write(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "post_freeze_write_safety"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    snapshot = await src.freeze(rollout_id)
    late = _make_entry(
        rollout_id, "call-2", prompt=[11, 12, 13, 14], generation=[15], request_items=_REQUEST, text="b"
    )
    try:
        await sink.put(late)
    except Exception:
        return  # A hard fence is acceptable.
    # A relaxed fence must invalidate the consumed snapshot instead.
    retired = await src.drop(rollout_id, snapshot_id=snapshot.snapshot_id, version=snapshot.version)
    _require(not retired, name, "a write raced freeze, yet the stale snapshot was retired")


async def _check_conditional_retirement(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "conditional_retirement"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    snapshot = await src.freeze(rollout_id)
    stale = await src.drop(rollout_id, snapshot_id=snapshot.snapshot_id, version=snapshot.version + 1)
    _require(not stale, name, "a stale-version retirement succeeded")
    evidence = await src.freeze(rollout_id)
    _require(len(evidence.entries) == 1, name, "a failed retirement discarded the evidence")
    retired = await src.drop(rollout_id, snapshot_id=snapshot.snapshot_id, version=snapshot.version)
    _require(retired, name, "retiring the exact consumed snapshot failed")


async def _visible_entries(src: TokenSource, rollout_id: str) -> int:
    """Entries a consumer could build from; a retired rollout may refuse to freeze instead."""
    try:
        return len((await src.freeze(rollout_id)).entries)
    except TokenCaptureRetiredError:
        return 0


async def _require_fenced(name: str, call: Awaitable[object], what: str) -> None:
    """A write to a retired rollout must fail with ``TokenCaptureRetiredError``, as ``TokenSource.retire`` requires.

    The capture sink treats that error as a late write; any other error would be reported as a capture failure.
    """
    try:
        await call
    except TokenCaptureRetiredError:
        return
    except Exception as error:  # noqa: BLE001 - any other error is reported as a capture failure.
        raise ConformanceError(
            name, f"{what} after retirement raised {type(error).__name__}, not TokenCaptureRetiredError"
        ) from error
    raise ConformanceError(name, f"{what} after retirement was accepted")


async def _check_unconditional_retirement(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "unconditional_retirement"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    # No freeze first: retire works whatever the rollout's state.
    first = await src.retire([rollout_id])
    _require(first.get("removed") == [rollout_id], name, f"retire did not report the rollout as removed: {first}")
    late = _make_entry(
        rollout_id, "call-2", prompt=[11, 12, 13, 14], generation=[15], request_items=_REQUEST, text="b"
    )
    await _require_fenced(name, sink.put(late), "a late put")
    mark = getattr(sink, "mark_incomplete", None)
    if mark is not None:
        await _require_fenced(name, mark(rollout_id, "call-3", identity=_IDENTITY), "a late mark_incomplete")
    begin = getattr(sink, "begin_call", None)
    if begin is not None:
        await _require_fenced(name, begin(rollout_id, "call-4", identity=_IDENTITY), "a late begin_call")
    refuse = getattr(sink, "record_engine_refusal", None)
    if refuse is not None:
        await _require_fenced(
            name,
            refuse(rollout_id, model_call_id="call-5", code=CONTEXT_LENGTH_EXCEEDED_ERROR_CODE),
            "a late record_engine_refusal",
        )
    _require(await _visible_entries(src, rollout_id) == 0, name, "a write after retirement became visible")
    again = await src.retire([rollout_id])
    _require(again.get("absent") == [rollout_id], name, f"retiring again was not a no-op: {again}")


async def _check_delete_clears_retirement(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "delete_clears_retirement"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    await src.retire([rollout_id])
    await src.delete([rollout_id])
    # The rollout ID is reusable: a new execution starts empty and its writes are visible.
    await sink.put(entry)
    _require(await _visible_entries(src, rollout_id) == 1, name, "a write after delete was not visible")


async def _check_lineage_visibility(
    sink: TokenSink,
    lineage_factory: Callable[[], LineageResolver],
    rollout_id: str,
    *,
    fresh_client: bool,
) -> None:
    name = "fresh_client_lineage_visibility" if fresh_client else "lineage_visibility"
    # The non-fresh variant resolves through a store that existed before the write.
    store = lineage_factory() if not fresh_client else None
    entry = _make_entry(
        rollout_id,
        "call-1",
        prompt=[101, 102, 103],
        generation=[201, 202],
        request_items=_REQUEST,
        text="It is sunny.",
    )
    # Gym resolves a request within its own lineage scope (agent instance and model server), so the committed call
    # carries an identity and every probe passes one.
    entry.agent_instance = _IDENTITY.agent_instance
    entry.agent_kind = _IDENTITY.agent_kind
    entry.model_ref = _IDENTITY.model_ref
    await sink.put(entry)
    # The fresh variant constructs its resolver only after the entry is durable.
    if store is None:
        store = lineage_factory()
    faithful = list(_REQUEST) + list(entry.output_items) + [{"role": "user", "content": "And tomorrow?"}]
    resolution = await store.resolve(rollout_id, faithful, identity=_IDENTITY)
    _require(
        resolution.status == ParentResolutionStatus.RESOLVED,
        name,
        f"a faithful continuation resolved as {resolution.status}: {resolution.reason}",
    )
    assert resolution.match is not None
    _require(resolution.match.model_call_id == "call-1", name, "resolved to the wrong parent call")
    _require(
        list(resolution.match.cumulative_token_ids) == cumulative_tokens(entry),
        name,
        "resolved parent carries the wrong cumulative tokens",
    )
    other_agent_instance = await store.resolve(rollout_id, faithful, identity=_OTHER_AGENT_INSTANCE)
    _require(
        other_agent_instance.status != ParentResolutionStatus.RESOLVED,
        name,
        "another agent instance's request resolved to this agent instance's call",
    )
    rewritten = [{"role": "user", "content": "REWRITTEN"}] + list(entry.output_items)
    rewritten_resolution = await store.resolve(rollout_id, rewritten, identity=_IDENTITY)
    _require(
        rewritten_resolution.status == ParentResolutionStatus.UNRESOLVED,
        name,
        f"a rewritten context resolved as {rewritten_resolution.status}",
    )
    root = await store.resolve(rollout_id, [{"role": "user", "content": "fresh question"}], identity=_IDENTITY)
    _require(
        root.status == ParentResolutionStatus.ROOT,
        name,
        f"a request without model history resolved as {root.status}",
    )


async def _check_begin_call_custody(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "begin_call_custody"
    await sink.begin_call(rollout_id, "call-lost", identity=_IDENTITY)  # type: ignore[attr-defined]
    snapshot = await src.freeze(rollout_id)
    _require(snapshot.incomplete, name, "a dangling pre-dispatch intent did not mask the rollout")


async def _check_refuse_call_resolution(sink: TokenSink, src: TokenSource, rollout_id: str) -> None:
    name = "engine_refusal_resolution"
    entry = _make_entry(rollout_id, "call-1", prompt=[11, 12], generation=[13, 14], request_items=_REQUEST, text="a")
    await sink.put(entry)
    begin = getattr(sink, "begin_call", None)
    if begin is not None:
        await begin(rollout_id, "call-2", identity=_IDENTITY)
    await sink.record_engine_refusal(  # type: ignore[attr-defined]
        rollout_id,
        model_call_id="call-2",
        code=CONTEXT_LENGTH_EXCEEDED_ERROR_CODE,
        parent_call_id="call-1",
        parent_resolution=ParentResolutionStatus.RESOLVED,
    )
    snapshot = await src.freeze(rollout_id)
    _require(not snapshot.incomplete, name, "a refused call's intent still masked the rollout")
    _require(
        [
            (record.model_call_id, record.code, record.parent_call_id, record.parent_resolution)
            for record in snapshot.engine_refusals
        ]
        == [("call-2", CONTEXT_LENGTH_EXCEEDED_ERROR_CODE, "call-1", ParentResolutionStatus.RESOLVED)],
        name,
        f"the frozen snapshot does not report the refusal with its lineage: {snapshot.engine_refusals!r}",
    )
    try:
        await sink.record_engine_refusal(  # type: ignore[attr-defined]
            rollout_id, model_call_id="call-3", code=CONTEXT_LENGTH_EXCEEDED_ERROR_CODE
        )
    except TokenCaptureFrozenError:
        return  # The hard fence the protocol names.
    # A sink that accepts the late refusal must leave the frozen snapshot unchanged: the refusal
    # cannot change the sample that was already delivered, so a second freeze reports the same
    # snapshot, version and refusals, and the consumed snapshot's retirement is not staled.
    again = await src.freeze(rollout_id)
    _require(
        (again.snapshot_id, again.version, again.engine_refusals)
        == (snapshot.snapshot_id, snapshot.version, snapshot.engine_refusals),
        name,
        "a refusal after freeze changed the frozen snapshot",
    )
    retired = await src.drop(rollout_id, snapshot_id=snapshot.snapshot_id, version=snapshot.version)
    _require(retired, name, "a refusal after freeze changed the version and staled the consumed snapshot")
