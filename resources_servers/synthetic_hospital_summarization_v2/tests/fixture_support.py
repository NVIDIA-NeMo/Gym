# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline fixtures: script only the judge's HTTP replies, exercising the real parser, capper, and verifier."""

import json
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.client import ServerClient
from resources_servers.synthetic_hospital_summarization_v2.app import (
    SyntheticHospitalSummarizationV2ResourcesServer,
    SyntheticHospitalSummarizationV2ResourcesServerConfig,
)
from resources_servers.synthetic_hospital_summarization_v2.verification import MISSING, SUPPORTED


JUDGE_NAME = "synthetic_hospital_summarization_v2_judge"


def make_server(**overrides: Any) -> SyntheticHospitalSummarizationV2ResourcesServer:
    settings: dict[str, Any] = {
        "judge": {"type": "responses_api_models", "name": JUDGE_NAME},
        "judge_chat_completion_params": {"messages": [], "temperature": 0.0, "max_tokens": 4096},
    } | overrides
    config = SyntheticHospitalSummarizationV2ResourcesServerConfig(
        host="127.0.0.1",
        port=11001,
        entrypoint="app.py",
        name="synthetic_hospital_summarization_v2",
        **settings,
    )
    return SyntheticHospitalSummarizationV2ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def judge_http_reply(text: str, *, completion_id: str = "fixture-judgement", model: str = "scripted") -> MagicMock:
    """A judge model server's HTTP reply carrying one chat completion."""
    body = json.dumps(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
        }
    ).encode()
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(return_value=body)
    reply.content.read = AsyncMock(return_value=body)
    return reply


def fixture_server() -> SyntheticHospitalSummarizationV2ResourcesServer:
    """A server whose judge labels every finding SUPPORTED for the full fixture summary and MISSING otherwise."""
    server = make_server()

    async def post(**request: Any) -> MagicMock:
        prompt = request["json"].messages[0]["content"]
        match = re.search(r"REQUIRED FINDINGS \((\d+) items\):", prompt)
        count = int(match.group(1)) if match else 1
        summary_section = prompt.split("CLINICAL SUMMARY:\n", 1)[-1].split("\n\nREQUIRED FINDINGS", 1)[0].lower()
        label = SUPPORTED if "polyuria" in summary_section and "albuminuria" in summary_section else MISSING
        payload = {"items": [{"i": idx, "label": label} for idx in range(1, count + 1)]}
        return judge_http_reply(json.dumps(payload))

    server.server_client.post = AsyncMock(side_effect=post)
    return server
