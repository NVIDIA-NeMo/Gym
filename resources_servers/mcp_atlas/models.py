# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP-Atlas session and verification payloads."""

from typing import Any

from pydantic import ConfigDict

from nemo_gym.server_runtime import BaseSeedSessionRequest, BaseVerifyRequest, BaseVerifyResponse


class MCPAtlasSeedSessionRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: dict[str, Any]


class MCPAtlasVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: dict[str, Any]


class MCPAtlasVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    coverage: float
    # Whether coverage reached pass_threshold, whichever reward_mode produced ``reward``.
    passed: bool
    passed_at_0_50: bool
    reward_mode: str
    n_claims: int
    verdicts: list[dict[str, Any]]
    tool_calls: int
    service_errors: list[str]
    # The backend that served the tools, and what a report needs to interpret the reward (always ``backend``).
    backend: str
    provenance: dict[str, Any]
    # The rollout's environment record (tool_calls, service_errors, provenance) under one MCP-Atlas-named key:
    # the only saved field ``gym eval reverify`` forwards, so a re-judged row keeps its environment attribution.
    mcp_atlas_environment: dict[str, Any]
