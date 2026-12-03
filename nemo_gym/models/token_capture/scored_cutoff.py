# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-only math verifier projection sealed by the model gateway."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from nemo_gym.core import NeMoGymResponse
from nemo_gym.models.token_capture.completion import completion_items
from nemo_gym.models.token_capture.staging.records import RolloutManifest


class DeliveredOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    # One list per assistant message, in the order served by the gateway.
    messages: list[list[str]]


def delivered_output(payload: dict) -> DeliveredOutput | None:
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        return None
    if "choices" in payload and len(payload["choices"]) != 1:
        return None
    messages = []
    try:
        items = completion_items(payload)
    except (ValueError, TypeError, KeyError, AttributeError):
        # An unsupported presentation abstains from cutoff without losing ordinary, valid capture.
        return None
    for item in items:
        if item.get("type") != "message":
            continue
        if item.get("role") != "assistant" or not isinstance(item.get("content"), list):
            return None
        parts = []
        for part in item["content"]:
            if part.get("type") == "output_text":
                if not isinstance(part.get("text"), str):
                    return None
                parts.append(part["text"])
        messages.append(parts)
    return DeliveredOutput(model=payload["model"], messages=messages)


class SealedContextCutoff(BaseModel):
    model_config = ConfigDict(extra="forbid")
    capture_key: str
    response: NeMoGymResponse


def training_context_window(config) -> int | None:
    if config is None:
        return None
    value = config.get("training_context_cutoff_window")
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("training_context_cutoff_window must be the configured positive engine window")
    return value


def seal_full_context(
    manifest: RolloutManifest, rows: list[dict], *, model_server: str, terminal_id: str, window: int
) -> SealedContextCutoff | None:
    """Require one uninterrupted, uniquely ordered primary response path in this attempt."""
    records = manifest.records
    if not records or manifest.failures or manifest.pending_call_ids:
        return None
    terminal = records[-1]
    if terminal.model_call_id != terminal_id or terminal.finish_reason != "length" or terminal.cum_len != window:
        return None
    if sum(record.response_id == terminal.response_id for record in records) != 1:
        return None
    if [row.model_call_id for row in records] != manifest.attempted_call_ids:
        return None
    projected = {row["model_call_id"]: row.get("cutoff_output") for row in rows if row.get("staging_key")}
    output: list[dict[str, Any]] = []
    previous = None
    model = None
    for record in records:
        present = projected.get(record.model_call_id)
        if (
            present is None
            or record.source_capture_key is not None
            or record.agent_instance is not None
            or record.model_ref is None
            or record.model_ref.name != model_server
            or record.parent_call_id != (previous.model_call_id if previous else None)
            or record.prev_len != (previous.cum_len if previous else 0)
        ):
            return None
        served = DeliveredOutput.model_validate(present)
        if model is not None and model != served.model:
            return None
        model = served.model
        for i, parts in enumerate(served.messages):
            output.append(
                {
                    "id": f"msg-{record.model_call_id}-{i}",
                    "type": "message",
                    "role": "assistant",
                    "status": "incomplete" if record == terminal else "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []} for text in parts],
                }
            )
        previous = record
    # The response carries only assistant output_text inspected by math_with_judge. It carries no
    # observations, tool results, reasoning, reward or error from the surrounding agent episode.
    response = NeMoGymResponse.model_validate(
        {
            "id": terminal.response_id,
            "created_at": terminal.admitted_at or 0.0,
            "model": model,
            "object": "response",
            "output": output,
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
        }
    )
    return SealedContextCutoff(capture_key=manifest.capture_key, response=response)
