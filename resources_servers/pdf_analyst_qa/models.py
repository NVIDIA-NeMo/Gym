# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pydantic import ConfigDict

from nemo_gym.server_runtime import BaseVerifyRequest, BaseVerifyResponse
from resources_servers.pdf_analyst_qa.task_data import PdfAnalystQaSeedRequest


class PdfAnalystQaVerifyRequest(BaseVerifyRequest, PdfAnalystQaSeedRequest):
    model_config = ConfigDict(extra="allow")


class PdfAnalystQaVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    evaluation_completed: bool
    task_id: str
    workspace_id: str
    prompt_version: str
    final_answer: str
    semantic_correct: bool | None = None
    format_compliant: bool | None = None
    elapsed_s: float = 0
