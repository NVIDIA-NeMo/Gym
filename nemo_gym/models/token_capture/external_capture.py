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

"""Backend strategies for framework-owned token capture."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Protocol

from nemo_gym.models.token_capture.completion import (
    completion_items,
    completion_metadata,
    completion_replay_items,
    output_item_fingerprint,
    output_validation_item,
)
from nemo_gym.models.token_capture.config import ExternalStagingBackend
from nemo_gym.models.token_capture.fingerprint import FINGERPRINT_VERSION, assistant_fingerprint
from nemo_gym.models.token_capture.protocols import CAPTURE_REFUSAL_HEADER, CaptureLedger
from nemo_gym.models.token_capture.reasoning import capture_chat_tool_turns, hermes_alias_lookup
from nemo_gym.models.token_capture.records import (
    TOKEN_FIELDS,
    response_finish_reason,
    response_to_output_items,
    strip_token_fields,
)
from nemo_gym.models.token_capture.replay import render_options_digest, replay_context, summarize_replay
from nemo_gym.models.token_capture.sink import (
    NG_CAPTURE_FIELD,
    NG_COMMIT_COORDS_FIELD,
    CaptureContext,
    current_capture_context,
    mark_external_staging_committed,
)
from nemo_gym.models.token_capture.staging.records import (
    INVALID_COMMIT_COORDS_REASON,
    WORKER_CAPTURE_FAILED_REASON,
    WORKER_MISSING_COMMIT_COORDS_REASON,
    CallRecord,
    CaptureAdmission,
    CaptureLedgerCommit,
    CommitCoords,
    OutputItemEvidence,
)


LOGGER = logging.getLogger(__name__)


def validate_framework_context_options(request_payload: dict[str, Any]) -> None:
    """Reject prompt transformations unsupported by source-history capture."""
    if request_payload.get("truncate_prompt_tokens") is not None or request_payload.get("continue_final_message"):
        raise ValueError("Framework context requires explicit history without truncation or assistant prefill")


# Megatron may echo the exact prompt token form it uses for lossless
# multi-turn prefix stitching. Gym does not request or read it, but strips it
# defensively alongside ``TOKEN_FIELDS`` so it never reaches the agent hop.
_MEGATRON_TRANSPORT_FIELDS = ("compact_prompt_token_ids",)

# The Dynamo frontend accepts only OpenAI fields plus ``nvext``, and hands ``nvext.annotations`` to NeMo RL's
# chat engine, which runs inside it. NeMo RL's request fields (``ng_capture``, ``required_prefix_token_ids``,
# ``ng_measure``) therefore ride under their own names in one annotation, ``"nemo_rl:gym:<JSON object>"``.
# Every Gym request carries it, empty when no field applies: that chat engine refuses a chat call without it.
DYNAMO_GYM_EXTRAS_ANNOTATION_PREFIX = "nemo_rl:gym:"
# The engine returns its call result as this ``nvext`` object, under the native vLLM server's field names.
_DYNAMO_CALL_RESULT_FIELD = "nemo_rl"
# Dynamo's router reads session affinity only from this header.
DYNAMO_SESSION_ID_HEADER = "x-dynamo-session-id"
# Dynamo's frontend forwards only an error's status and message, so NeMo RL acknowledges a refused capture
# call (``CAPTURE_REFUSAL_HEADER`` on its vLLM server) at the end of the message.
_DYNAMO_CAPTURE_REFUSAL = re.compile(rf" \[{re.escape(CAPTURE_REFUSAL_HEADER)}: ([^\]]+)\]\Z")


def add_dynamo_gym_extras(request_payload: dict[str, Any], extras: dict[str, Any]) -> None:
    """Merge ``extras`` into the request's ``nemo_rl:gym:`` annotation, adding the annotation if absent.

    ``nvext`` and its list are copied so a shared config dict is never mutated.
    """
    nvext = request_payload.get("nvext")
    if nvext is None:
        nvext = {}
    if not isinstance(nvext, dict):
        raise ValueError("nvext must be a JSON object")
    annotations = nvext.get("annotations") or []
    if not isinstance(annotations, list):
        raise ValueError("nvext.annotations must be a JSON list")
    merged: dict[str, Any] = {}
    others = []
    for annotation in annotations:
        if isinstance(annotation, str) and annotation.startswith(DYNAMO_GYM_EXTRAS_ANNOTATION_PREFIX):
            merged = json.loads(annotation.removeprefix(DYNAMO_GYM_EXTRAS_ANNOTATION_PREFIX))
        else:
            others.append(annotation)
    merged.update(extras)
    extras_annotation = DYNAMO_GYM_EXTRAS_ANNOTATION_PREFIX + json.dumps(merged, separators=(",", ":"))
    request_payload["nvext"] = {**nvext, "annotations": [*others, extras_annotation]}


def pop_dynamo_call_result(response_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Remove ``nvext`` from a Dynamo response and return the engine's ``nvext.nemo_rl`` call result, if any."""
    nvext = response_payload.pop("nvext", None)
    result = nvext.get(_DYNAMO_CALL_RESULT_FIELD) if isinstance(nvext, dict) else None
    return result if isinstance(result, dict) else None


def dynamo_capture_refusal_suffix(model_call_id: str) -> str:
    """What NeMo RL appends, through Dynamo's frontend, to the error message of a capture call it refused."""
    return f" [{CAPTURE_REFUSAL_HEADER}: {model_call_id}]"


def split_dynamo_capture_refusal(message: str) -> tuple[str, str | None]:
    """Split ``dynamo_capture_refusal_suffix`` off an error message: the engine's message, and the refused call."""
    match = _DYNAMO_CAPTURE_REFUSAL.search(message)
    if match is None:
        return message, None
    return message[: match.start()], match.group(1)


class ExternalCaptureHandler(Protocol):
    """Prepare and finalize one backend-specific external capture call."""

    def prepare_request(self, request_payload: dict[str, Any]) -> dict[str, Any]:
        """Attach capture instructions to an admitted engine request."""
        ...

    def request_headers(self) -> dict[str, str]:
        """Return extra HTTP headers for the active call's engine request."""
        ...

    def prepare_response(self, response_payload: dict[str, Any]) -> None:
        """Retain the worker acknowledgement and remove capture-only response fields.

        Model servers must call this for every completion the worker returns,
        even one whose acknowledgement is missing. It marks the request as
        having received a worker completion, and ``finalize_response`` commits
        or poisons the call only when that mark is present. Skipping it for a
        real completion would leave the call merely uncommitted instead of
        failing closed with ``worker_response_missing_commit_coordinates``.
        Completions the model server synthesizes itself (the sequential
        reasoning guard, or a backend context-limit error converted into an
        empty completion) never pass through here, so they stay uncommitted.
        """
        ...

    async def finalize_response(self, served_payload: dict[str, Any]) -> None:
        """Commit lineage from the final API representation served to the client."""
        ...


def _strip_capture_transport_fields(payload: dict[str, Any]) -> None:
    """Keep token IDs, logprobs, routes, and coordinates off the agent hop."""
    payload.pop(NG_COMMIT_COORDS_FIELD, None)
    payload.pop("prompt_token_ids", None)
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        choice.pop("logprobs", None)
        choice.pop("token_ids", None)
        message = choice.get("message")
        if isinstance(message, dict):
            for field_name in (
                *TOKEN_FIELDS,
                *_MEGATRON_TRANSPORT_FIELDS,
                "sampler_topk_token_ids",
                "sampler_topk_logprobs",
            ):
                message.pop(field_name, None)


class _BaseExternalCaptureHandler(ABC):
    """Own the lifecycle shared by external capture backends."""

    _INVALID_CAPTURE_REASON = INVALID_COMMIT_COORDS_REASON
    _BACKEND_LABEL: str

    def prepare_request(self, request_payload: dict[str, Any]) -> dict[str, Any]:
        """Attach capture instructions to an engine-bound request.

        An unadmitted call (``UNRESOLVED`` — already poisoned in the ledger)
        is forwarded as plain traffic: the backend captures nothing and the
        completion still serves the agent.
        """
        context = current_capture_context()
        if context is None or not context.external_staging:
            return request_payload
        if request_payload.get("stream"):
            raise ValueError("external staging requires non-streaming backend requests")
        request_payload["stream"] = False
        request_payload.pop("stream_options", None)
        admission = context.capture_admission
        if admission is None:
            return request_payload
        if context.parent_resolution_mode == "source_history":
            validate_framework_context_options(request_payload)
            if admission.request_replay is None:
                raise ValueError("Framework admission is missing source request evidence")
            admission = admission.model_copy(
                update={
                    "request_replay": admission.request_replay.model_copy(
                        update={
                            "render_digest": render_options_digest(request_payload),
                        }
                    ),
                }
            )
            if admission.mode == "candidate":
                previous = admission.candidate_replay
                if previous is None or previous.render_digest is None:
                    raise ValueError("Missing predecessor render evidence")
                if previous.render_digest != admission.request_replay.render_digest:
                    admission = CaptureAdmission(
                        capture_key=admission.capture_key,
                        model_call_id=admission.model_call_id,
                        mode="text",
                        request_replay=admission.request_replay,
                        root_reason="render_options_changed",
                    )
                    context.parent_staging_chain = []
            context.capture_admission = admission
            request_payload.pop("required_prefix_token_ids", None)
        if context.admission_hook is not None:
            admission = context.admission_hook(context, admission)
            context.capture_admission = admission
        return self._prepare_admitted_request(request_payload, admission)

    @abstractmethod
    def _prepare_admitted_request(
        self,
        request_payload: dict[str, Any],
        admission: CaptureAdmission,
    ) -> dict[str, Any]:
        """Attach backend-specific fields after shared admission checks."""

    def request_headers(self) -> dict[str, str]:
        """Return no extra headers; backends that route on a header override this."""
        return {}

    def prepare_response(self, response_payload: dict[str, Any]) -> None:
        """Strip transport fields and retain the acknowledgement until API conversion finishes.

        Lineage is published from the final Chat, Responses, or Messages
        representation (see ``finalize_response``), so the worker coordinates
        are parked on the request-scoped capture context and the internal
        engine response is scrubbed of token data immediately.
        """
        context = current_capture_context()
        if context is None or not context.external_staging:
            return
        context.external_commit_coords = response_payload.pop(NG_COMMIT_COORDS_FIELD, None)
        context.external_worker_response_seen = True
        _strip_capture_transport_fields(response_payload)

    async def finalize_response(self, served_payload: dict[str, Any]) -> None:
        """Validate the retained acknowledgement and record the served response.

        ``served_payload`` is the JSON form of the response returned to the
        client, after conversion succeeded. Fingerprints are computed from that
        representation so the next turn's echoed history resolves its parent.
        """
        context = current_capture_context()
        if context is None or not context.external_staging or context.lineage_store is None:
            return
        ledger = context.lineage_store
        if not isinstance(ledger, CaptureLedger):
            raise ValueError("external staging requires a CaptureLedger on the capture context")
        admission = context.capture_admission
        if admission is None:
            # UNRESOLVED — the ledger already carries this call's poison row.
            return
        if not context.external_worker_response_seen:
            # No worker completion reached ``prepare_response``: the model
            # server built this response itself. The reasoning guard never
            # calls the worker, and on context overflow the worker returns an
            # HTTP 400 instead of a completion. Leave the call uncommitted for
            # the middleware to record. A completion the worker did return
            # without ``ng_commit_coords`` sets the flag and still fails
            # closed below with ``worker_response_missing_commit_coordinates``.
            return
        try:
            await self._finalize_admitted_response(
                served_payload,
                coords_payload=context.external_commit_coords,
                context=context,
                ledger=ledger,
                admission=admission,
            )
        except Exception:
            # Backend/framework payloads are an external integrity boundary.
            # Poison capture without turning a valid model completion into a
            # harness failure.
            LOGGER.exception(
                f"{self._BACKEND_LABEL} worker capture acknowledgement failed for rollout %s call %s",
                context.capture_key,
                context.model_call_id,
            )
            try:
                await ledger.record_failure(
                    context.capture_key,
                    context.model_call_id,
                    self._INVALID_CAPTURE_REASON,
                    identity=context.identity,
                )
            except Exception:
                LOGGER.exception(
                    f"Could not poison rollout %s call %s after a failed {self._BACKEND_LABEL} worker acknowledgement",
                    context.capture_key,
                    context.model_call_id,
                )

    async def _finalize_admitted_response(
        self,
        served_payload: dict[str, Any],
        *,
        coords_payload: dict[str, Any] | None,
        context: CaptureContext,
        ledger: CaptureLedger,
        admission: CaptureAdmission,
    ) -> None:
        """Validate the worker acknowledgement and commit lineage for an admitted response.

        This path operates only on shared Gym contracts (``CommitCoords``,
        ``CallRecord``, ``CaptureLedgerCommit``); backends differ only in how
        ``_prepare_admitted_request`` asks the engine to stage tokens.

        The ordering invariant the external sink requires — a call must not
        become a lineage parent until its staged record is durable — holds
        structurally: the worker stages before acknowledging, so the ledger
        row (which is what makes the call resolvable) is written only after
        the coordinates arrive. Custody fields were already stripped from the
        engine response by ``prepare_response``.
        """
        if coords_payload is None:
            await ledger.record_failure(
                context.capture_key,
                context.model_call_id,
                WORKER_MISSING_COMMIT_COORDS_REASON,
                identity=context.identity,
            )
            return
        coords = CommitCoords.model_validate(coords_payload)
        if coords.capture_key != context.capture_key or coords.model_call_id != context.model_call_id:
            raise ValueError(
                f"coordinates for {coords.capture_key}/{coords.model_call_id} do not match the "
                f"active capture context {context.capture_key}/{context.model_call_id}"
            )
        if coords.disposition == "capture_failed":
            await ledger.record_failure(
                context.capture_key,
                context.model_call_id,
                WORKER_CAPTURE_FAILED_REASON,
                identity=context.identity,
            )
            return
        worker_root = admission.mode == "candidate" and coords.parent_call_id is None and coords.prev_len == 0
        if not worker_root and (
            coords.parent_call_id != admission.parent_call_id or coords.prev_len != admission.prev_len
        ):
            raise ValueError(f"coordinates for {coords.model_call_id} diverge from admission")
        # The served envelope id is the terminal-attribution join key: the
        # agent proves which response it kept by possessing it. Observe the
        # payload's own id; never mint one. A served completion without an
        # id is a stamping bug and fails closed (poisons the call below).
        response_id = str(served_payload.get("id") or "")
        if not response_id:
            raise ValueError(f"served response for {coords.model_call_id} carries no envelope id")
        child_staging_chain = (list(context.parent_staging_chain) if coords.parent_call_id is not None else []) + [
            str(coords.staging_key)
        ]
        response_items, _ = strip_token_fields(response_to_output_items(served_payload))
        request_items = list(context.request_items or [])
        replay_items = (
            completion_replay_items(served_payload) if context.parent_resolution_mode == "source_history" else []
        )
        # Keep the served reply and its output witnesses intact for attribution.
        alias_fingerprint = alias_context_digest = ""
        if context.match_chat_tool_reasoning:
            request_items = capture_chat_tool_turns(request_items)
            match_response_items = capture_chat_tool_turns(response_items)
            replay_items = capture_chat_tool_turns(replay_items)
            if context.match_hermes_parallel_tool_ids:
                alias_fingerprint, alias_context_digest = hermes_alias_lookup(
                    list(context.request_items or []),
                    response_items,
                    assistant_fingerprint(request_items + match_response_items),
                )
        else:
            match_response_items = response_items
        evidence_items = completion_items(served_payload) if context.parent_resolution_mode == "source_history" else []
        # Content-witness keys, hashed while the response is still
        # server-side: this call's own output, and request + output (the
        # cumulative reading). Unfingerprintable content abstains (None)
        # rather than poisoning a valid completion.
        try:
            output_fingerprint = assistant_fingerprint(list(response_items)) or None
            continuation_fingerprint = (
                assistant_fingerprint(list(context.request_items or []) + list(response_items)) or None
            )
        except (TypeError, ValueError):
            output_fingerprint = None
            continuation_fingerprint = None
        # The lineage row omits token arrays because the worker stores token
        # deltas separately. ``CallRecord`` re-validates its wire invariants.
        record = CallRecord(
            model_call_id=coords.model_call_id,
            parent_call_id=coords.parent_call_id,
            prev_len=coords.prev_len,
            delta_len=coords.delta_len,
            cum_len=coords.cum_len,
            weight_version=coords.weight_version,
            digest=coords.digest,
            extras_digest=coords.extras_digest,
            staging_key=coords.staging_key,
            mode="text" if coords.parent_call_id is None else "token_in",
            root_reason="worker_rooted" if worker_root else admission.root_reason,
            admitted_at=context.admitted_at,
            chain_hash=coords.chain_hash,
            cumulative_hash=coords.cumulative_hash,
            response_id=response_id,
            output_items=(
                [
                    OutputItemEvidence(id=item.get("id"), fingerprint=output_item_fingerprint(item))
                    for item in evidence_items
                ]
                if context.parent_resolution_mode == "source_history"
                else None
            ),
            response_status=completion_metadata(served_payload)[0]
            if context.parent_resolution_mode == "source_history"
            else None,
            finish_reason=response_finish_reason(served_payload),
            last_output_item=output_validation_item(evidence_items[-1]) if evidence_items else None,
            output_fingerprint=output_fingerprint,
            continuation_fingerprint=continuation_fingerprint,
            fingerprint_version=FINGERPRINT_VERSION,
            replay=(
                summarize_replay(
                    replay_context(
                        request_items + replay_items,
                        render_digest=admission.request_replay.render_digest,
                    )
                )
                if context.parent_resolution_mode == "source_history" and admission.request_replay is not None
                else None
            ),
            agent_instance=context.agent_instance,
            agent_kind=context.agent_kind,
            model_ref=context.model_ref,
        )
        commit = CaptureLedgerCommit(
            capture_key=context.capture_key,
            record=record,
            # Framework capture reconstructs ancestry from CallRecord parents.
            # Only ordinary capture uses this separately persisted lookup chain.
            staging_chain=() if context.parent_resolution_mode == "source_history" else tuple(child_staging_chain),
            request_items=request_items,
            response_items=match_response_items,
            alias_lookup_fingerprint=alias_fingerprint or None,
            alias_lookup_context_digest=alias_context_digest or None,
        )
        if context.publish_on_delivery:
            context.deferred_commit = commit
            return
        await ledger.record(commit)
        mark_external_staging_committed(
            rollout_id=coords.capture_key,
            model_call_id=coords.model_call_id,
        )


async def publish_deferred_commit(context: CaptureContext) -> None:
    """Publish the ledger row a checkpoint gate deferred, once the call's response has started.

    A failed write poisons the call, as it does at finalization, and then propagates,
    so the caller does not send an answer the ledger has no row for.
    """
    ledger = context.lineage_store
    try:
        await ledger.record(context.deferred_commit)
    except Exception:
        LOGGER.exception(
            "Could not publish the ledger row of rollout %s call %s", context.capture_key, context.model_call_id
        )
        try:
            await ledger.record_failure(
                context.capture_key, context.model_call_id, INVALID_COMMIT_COORDS_REASON, identity=context.identity
            )
        except Exception:
            LOGGER.exception(
                "Could not poison rollout %s call %s after its ledger row failed",
                context.capture_key,
                context.model_call_id,
            )
        raise
    # The capture context variable may already be reset here, so the context is marked directly.
    context.committed = True


class VLLMWorkerCaptureHandler(_BaseExternalCaptureHandler):
    """Commit lineage after a vLLM worker durably stages the token delta.

    The vLLM model server normalizes missing/null ``top_logprobs`` to zero
    after all request overrides. This handler preserves explicit counts.
    """

    _BACKEND_LABEL = "vLLM"

    def _prepare_admitted_request(
        self,
        request_payload: dict[str, Any],
        admission: CaptureAdmission,
    ) -> dict[str, Any]:
        request_payload[NG_CAPTURE_FIELD] = admission.model_dump(mode="json")
        request_payload.update(
            logprobs=True,
            return_tokens_as_token_ids=True,
        )
        if admission.mode == "token_in":
            request_payload["required_prefix_token_ids"] = list(admission.required_prefix_token_ids)
        return request_payload


class MegatronWorkerCaptureHandler(_BaseExternalCaptureHandler):
    """Commit lineage after a Megatron Inference worker durably stages a canonical delta."""

    _BACKEND_LABEL = "Megatron"

    def _prepare_admitted_request(
        self,
        request_payload: dict[str, Any],
        admission: CaptureAdmission,
    ) -> dict[str, Any]:
        choice_count = request_payload.get("n")
        if choice_count is not None and choice_count != 1:
            raise ValueError("Megatron token capture requires n=1")
        # Megatron Inference forwards ``offload_params`` opaquely to its prompt preparer and
        # payload stager; the admission rides inside it. The prefix itself is resolved on the
        # worker from ``staging_chain``, so no prefix token ids travel on the request.
        offload_params = request_payload.get("offload_params")
        if offload_params is None:
            offload_params = {}
            request_payload["offload_params"] = offload_params
        if not isinstance(offload_params, dict):
            raise ValueError("Megatron offload_params must be an object")
        offload_params[NG_CAPTURE_FIELD] = admission.model_dump(mode="json")
        # The worker stages the token delta itself, so Gym requests no token
        # echo (``return_tokenized_data``) on the HTTP path.
        request_payload.update(logprobs=True, top_logprobs=0)
        return request_payload


class DynamoWorkerCaptureHandler(_BaseExternalCaptureHandler):
    """Commit lineage after a Dynamo engine worker durably stages the token delta.

    The Dynamo frontend accepts only OpenAI fields plus ``nvext``, so the admission travels as
    ``ng_capture`` in the request's ``nemo_rl:gym:`` annotation, and the acknowledgement comes back
    as ``nvext.nemo_rl.ng_commit_coords``.
    """

    _BACKEND_LABEL = "Dynamo"

    def _prepare_admitted_request(
        self,
        request_payload: dict[str, Any],
        admission: CaptureAdmission,
    ) -> dict[str, Any]:
        choice_count = request_payload.get("n")
        if choice_count is not None and choice_count != 1:
            raise ValueError("Dynamo token capture requires n=1")
        # NeMo RL resolves the prefix from ``staging_chain``, so no prefix ids travel. The engine
        # generates what the request asks for, as the vLLM worker does, so the call asks for the
        # sampled tokens' log probabilities, which the engine stages; score centering's
        # ``top_logprobs`` is kept.
        add_dynamo_gym_extras(request_payload, {NG_CAPTURE_FIELD: admission.model_dump(mode="json")})
        request_payload["logprobs"] = True
        if request_payload.get("top_logprobs") is None:
            request_payload["top_logprobs"] = 0
        return request_payload

    def request_headers(self) -> dict[str, str]:
        """Name each admitted call's rollout, so Dynamo's router can keep the rollout on one engine's KV cache."""
        context = current_capture_context()
        if context is None or not context.external_staging or context.capture_admission is None:
            return {}
        return {DYNAMO_SESSION_ID_HEADER: context.capture_admission.capture_key}

    def prepare_response(self, response_payload: dict[str, Any]) -> None:
        """Lift the acknowledgement out of ``nvext.nemo_rl`` to where the native response carries it."""
        result = pop_dynamo_call_result(response_payload)
        if result is not None and NG_COMMIT_COORDS_FIELD in result:
            response_payload[NG_COMMIT_COORDS_FIELD] = result[NG_COMMIT_COORDS_FIELD]
        super().prepare_response(response_payload)


def make_external_capture_handler(backend: ExternalStagingBackend) -> ExternalCaptureHandler:
    """Create the external capture strategy selected by typed configuration."""
    if backend == "vllm_worker":
        return VLLMWorkerCaptureHandler()
    if backend == "megatron_worker":
        return MegatronWorkerCaptureHandler()
    if backend == "dynamo_worker":
        return DynamoWorkerCaptureHandler()
    raise ValueError(f"Unsupported external staging backend: {backend}")
