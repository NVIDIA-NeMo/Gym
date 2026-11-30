# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a native root message through the existing token-free capture manifest."""

import asyncio
from typing import Literal

from aiohttp import ClientError

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.models.token_capture.config import token_capture_config
from nemo_gym.models.token_capture.control_routes import CONTROL_ROUTE_PREFIX
from nemo_gym.models.token_capture.staging.records import RolloutManifest
from nemo_gym.models.token_capture.store import validate_rollout_id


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
        matches = []
        for record in manifest.records:
            if (
                record.source_capture_key not in (None, capture_key)
                or record.client_session_id != invocation_id
                or record.model_ref is None
                or (record.model_ref.type, record.model_ref.name) != (model_ref.type, model_ref.name)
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
            if message_kind == "assistant":
                matches_message = record.client_assistant_message_id == native_message_id
            else:
                matches_message = record.response_message_ids.count(native_message_id) == 1
            if matches_message:
                matches.append(record)
        if len(matches) != 1:
            return None
        identity = matches[0].response_id
        return identity if sum(record.response_id == identity for record in manifest.records) == 1 else None
    except (ClientError, OSError, TimeoutError, ValueError, TypeError, AttributeError):
        return None
