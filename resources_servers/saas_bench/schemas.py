# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SaaS verifier request with explicit task metadata."""

from pydantic import ConfigDict

from nemo_gym.server_runtime import BaseVerifyRequest


class SaasVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, str]
