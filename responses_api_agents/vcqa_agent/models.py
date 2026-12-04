# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict

from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse


class VcqaVerifierMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: Optional[str] = None
    dataset_kind: Literal["fileset", "githistory"]
    repo_full_name: Optional[str] = None
    pre_merge_sha: Optional[str] = None
    head_sha: Optional[str] = None
    artifact_key: str
    rubric: Optional[Dict[str, Any]] = None
    verifiers: Optional[Dict[str, Any]] = None
    max_turns: Optional[int] = None


class VcqaAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: VcqaVerifierMetadata


class VcqaAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    error: Optional[str] = None
    judge_per_item: Optional[List[Dict[str, Any]]] = None
    must_pass: Optional[int] = None
    must_total: Optional[int] = None
    final_answer: Optional[str] = None
    num_turns: Optional[int] = None
    # False when the reward is not a measurement of the policy (infra or judge failure).
    evaluation_completed: bool = True
    failure_stage: Optional[str] = None
    judge_errors: Optional[int] = None
