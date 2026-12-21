# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent outcome of a rollout, as the health checks and the run statistics read it."""

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from nemo_gym.agents.agent_outcome import AGENT_OUTCOME_METADATA_KEY, AgentOutcome


def agent_outcome_kind(record: Mapping[str, Any]) -> str | None:
    """The failure kind in the rollout's agent outcome, or None when the response states none or a malformed one.

    An agent states its outcome as JSON under ``ng_agent_outcome`` in the response's metadata.
    """
    response = record.get("response")
    metadata = response.get("metadata") if isinstance(response, Mapping) else None
    raw_outcome = metadata.get(AGENT_OUTCOME_METADATA_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(raw_outcome, str):
        return None
    try:
        return AgentOutcome.model_validate_json(raw_outcome).failure_kind
    except ValidationError:
        return None
