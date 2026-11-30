# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a native root message through the existing token-free capture manifest."""

from typing import Literal

from nemo_gym.agents.utils.captured_calls import CapturedModelCalls
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import ModelServerRef


async def captured_terminal_response_id(
    *,
    server_client: ServerClient,
    capture_key: str,
    model_ref: ModelServerRef,
    invocation_id: str,
    native_message_id: str,
    message_kind: Literal["assistant", "output"],
) -> str | None:
    """Join a native message to one committed serving, without payload or timing fallback.

    ``assistant`` uses the harness's request label; ``output`` uses the provider
    message ID retained by its native transcript. Missing or ambiguous evidence
    leaves ordinary attribution unchanged. Diagnostic capture is not required.
    """
    if not native_message_id or not invocation_id:
        return None
    captured = await CapturedModelCalls.read(server_client=server_client, capture_key=capture_key, model_ref=model_ref)
    if captured is None:
        return None
    matched = captured.resolve(
        model_ref=model_ref,
        identity=native_message_id,
        kind="assistant" if message_kind == "assistant" else "message",
        request_session_id=invocation_id,
    )
    return matched.response_id if matched is not None else None
