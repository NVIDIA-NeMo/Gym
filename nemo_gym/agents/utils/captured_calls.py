# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve harness-kept replies against committed, token-free serving identities."""

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Literal, Self

from aiohttp import ClientError

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.models.token_capture.config import token_capture_config
from nemo_gym.models.token_capture.control_routes import CONTROL_ROUTE_PREFIX
from nemo_gym.models.token_capture.staging.rebuild import ReceiptVerificationError, staging_owner
from nemo_gym.models.token_capture.staging.records import CallRecord, RolloutManifest
from nemo_gym.models.token_capture.store import validate_rollout_id
from nemo_gym.trajectory.trajectory_record import ModelCallRef, ObservationGap, TrajectoryRecord


@dataclass(frozen=True)
class CapturedModelCalls:
    """Committed calls from one attempt, reused across its kept turns."""

    capture_key: str
    records: tuple[CallRecord, ...]

    @classmethod
    async def read(cls, *, server_client: ServerClient, capture_key: str, model_ref: ModelServerRef) -> Self | None:
        """Read the existing authenticated manifest, without diagnostic body capture."""
        try:
            settings = token_capture_config(server_client.global_config_dict)
            if settings is None or not settings.enabled or not settings.token_id_capture.external_staging:
                return None
            validate_rollout_id(capture_key)
            async with asyncio.timeout(5):
                response = await server_client.request(
                    server_name=model_ref.name,
                    url_path=f"{CONTROL_ROUTE_PREFIX}/rollouts/{capture_key}/manifest",
                    method="GET",
                    _control=True,
                    headers={"Authorization": f"Bearer {settings.token_id_capture.resolve_control_auth_token()}"},
                )
                if response.status != 200:
                    return None
                manifest = RolloutManifest.model_validate(await response.json())
            if manifest.capture_key != capture_key or manifest.pending_call_ids or manifest.failures:
                return None
            return cls(capture_key=capture_key, records=tuple(manifest.records))
        except (ClientError, OSError, TimeoutError, ValueError, TypeError, AttributeError):
            return None

    def resolve(
        self,
        *,
        model_ref: ModelServerRef,
        identity: str,
        kind: Literal["response", "assistant", "message", "item", "tool"],
        request_session_id: str | None = None,
    ) -> ModelCallRef | None:
        """Resolve an exact producer identity; content and capture order cannot select a call.

        Request-label and item-ID joins also supply their native request session.
        Direct provider reply IDs come from a parser/build hook that already owns
        that invocation; they are still unique within this attempt and model.
        """
        if not identity:
            return None
        selected = None
        for record in self.records:
            try:
                staging_owner(self.capture_key, record)
            except ReceiptVerificationError:
                continue
            if (
                record.model_ref is None
                or (record.model_ref.type, record.model_ref.name) != (model_ref.type, model_ref.name)
                or (request_session_id is not None and record.client_session_id != request_session_id)
                or record.response_status not in (None, "completed", "incomplete")
                or record.finish_reason
                not in (
                    "stop",
                    "tool_calls",
                    "function_call",
                    "end_turn",
                    "tool_use",
                    "stop_sequence",
                    "length",
                    "max_tokens",
                    "max_output_tokens",
                    "content_filter",
                )
            ):
                continue
            if kind == "response":
                occurrences = int(record.response_id == identity)
            elif kind == "assistant":
                occurrences = int(record.client_assistant_message_id == identity)
            elif kind == "message":
                occurrences = record.response_message_ids.count(identity)
            elif kind == "item":
                occurrences = (record.response_item_ids or record.response_message_ids).count(identity)
            else:
                occurrences = record.response_tool_call_ids.count(identity)
            if occurrences:
                if occurrences != 1 or selected is not None:
                    return None
                selected = record
        if selected is None:
            return None
        if (
            sum(record.response_id == selected.response_id for record in self.records) != 1
            or sum(record.model_call_id == selected.model_call_id for record in self.records) != 1
        ):
            return None
        return ModelCallRef(
            model_call_id=selected.model_call_id, response_id=selected.response_id, model_ref=model_ref
        )

    def qualify(self, trajectory: TrajectoryRecord) -> TrajectoryRecord:
        """Retain only exact committed references, reporting gaps for unresolved kept turns."""
        turns = []
        gaps = list(trajectory.gaps)
        for turn in trajectory.turns:
            refs = []
            same_attempt = trajectory.rollout_id == self.capture_key
            if same_attempt and turn.model_calls:
                for ref in turn.model_calls:
                    resolved = (
                        self.resolve(model_ref=ref.model_ref, identity=ref.response_id, kind="response")
                        if (ref.model_ref is not None and ref.response_id)
                        else None
                    )
                    if resolved is None or (ref.model_call_id and ref.model_call_id != resolved.model_call_id):
                        refs = []
                        break
                    refs.append(resolved)
            elif same_attempt and turn.source_message_id and turn.source_model_ref is not None:
                resolved = self.resolve(
                    model_ref=turn.source_model_ref,
                    identity=turn.source_message_id,
                    kind="assistant",
                    request_session_id=turn.invocation_id,
                )
                if resolved is not None:
                    refs.append(resolved)
            turns.append(turn.model_copy(update={"model_calls": refs}))
        counts = Counter(ref.model_call_id for turn in turns for ref in turn.model_calls)
        for turn in turns:
            if any(counts[ref.model_call_id] != 1 for ref in turn.model_calls):
                turn.model_calls = []
            if not turn.model_calls:
                gaps.append(ObservationGap(code="turn_model_call_unavailable", invocation_id=turn.invocation_id))
        return trajectory.model_copy(update={"turns": turns, "gaps": gaps})


async def qualify_captured_trajectory(
    *, server_client: ServerClient, model_ref: ModelServerRef, capture_key: str, trajectory: TrajectoryRecord
) -> TrajectoryRecord:
    """Qualify kept turns once at SAT close; unresolved evidence remains an explicit gap."""
    same_attempt = trajectory.rollout_id == capture_key and all(
        turn.rollout_id == capture_key for turn in trajectory.turns
    )
    captured = (
        await CapturedModelCalls.read(server_client=server_client, capture_key=capture_key, model_ref=model_ref)
        if same_attempt
        else None
    )
    if captured is not None:
        return captured.qualify(trajectory)
    return trajectory.model_copy(
        update={
            "turns": [turn.model_copy(update={"model_calls": []}) for turn in trajectory.turns],
            "gaps": [
                *trajectory.gaps,
                ObservationGap(
                    code="turn_model_call_evidence_unavailable" if same_attempt else "turn_attempt_mismatch"
                ),
            ],
        }
    )
