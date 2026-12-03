# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, TypedDict

from nemo_gym.core import NeMoGymResponse
from nemo_gym.models.token_capture.completion import completion_items
from nemo_gym.models.token_capture.staging.records import RolloutManifest


class VerifierText(TypedDict):
    model: str
    messages: list[list[str]]


def verifier_text(payload: dict[str, Any]) -> VerifierText | None:
    """Keep the served assistant text that the stateless math verifiers consume."""
    model = payload.get("model")
    if not isinstance(model, str) or not model or ("choices" in payload and len(payload["choices"]) != 1):
        return None
    try:
        messages = []
        for item in completion_items(payload):
            if item.get("type") == "message":
                if item.get("role") != "assistant" or not isinstance(item.get("content"), list):
                    return None
                texts = [part["text"] for part in item["content"] if part["type"] == "output_text"]
                if not all(isinstance(text, str) for text in texts):
                    return None
                messages.append(texts)
        return VerifierText(model=model, messages=messages)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def full_context_response(
    manifest: RolloutManifest, outputs: dict[str, VerifierText], model_server: str, window: int
) -> NeMoGymResponse | None:
    """Reconstruct the delivered main-thread answer only for one complete, unbranched exact-window chain."""
    records = manifest.records
    if not records or manifest.failures or manifest.pending_call_ids:
        return None
    end = records[-1]
    if (
        end.finish_reason != "length"
        or end.cum_len != window
        or sum(record.response_id == end.response_id for record in records) != 1
        or [record.model_call_id for record in records] != manifest.attempted_call_ids
    ):
        return None
    output = []
    previous = None
    model = None
    for record in records:
        view = outputs.get(record.model_call_id)
        if (
            view is None
            or (model is not None and model != view["model"])
            or record.source_capture_key is not None
            or record.agent_instance is not None
            or record.model_ref is None
            or record.model_ref.name != model_server
            or record.parent_call_id != (previous.model_call_id if previous else None)
            or record.prev_len != (previous.cum_len if previous else 0)
        ):
            return None
        model = view["model"]
        for index, parts in enumerate(view["messages"]):
            output.append(
                dict(
                    id=f"msg-{record.model_call_id}-{index}",
                    type="message",
                    role="assistant",
                    status="incomplete" if record == end else "completed",
                    content=[dict(type="output_text", text=text, annotations=[]) for text in parts],
                )
            )
        previous = record
    return NeMoGymResponse.model_validate(
        dict(
            id=end.response_id,
            created_at=end.admitted_at or 0.0,
            object="response",
            model=model,
            output=output,
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        )
    )
