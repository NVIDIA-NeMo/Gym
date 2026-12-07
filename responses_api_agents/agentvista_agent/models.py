# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HTTP requests exchanged between the AgentVista Agent and the workspace owner."""

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.server_runtime import BaseRunRequest


class AgentVistaRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, str]


class AgentVistaContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verifier_metadata: dict[str, str] = Field(default_factory=dict)


class WorkspaceActivation(BaseModel):
    agent_session_id: str
    episode: AgentVistaRunRequest
    model_url: str
    rollout_id: str


class WorkspaceClose(BaseModel):
    agent_session_id: str
