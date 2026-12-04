# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and verdict for live SWE instruction following."""

from pydantic import JsonValue

from resources_servers.partner_if.app import VerifyResponse
from resources_servers.partner_if.schema import VerifierMetadata
from resources_servers.scale_swe.models import ScaleSWEVerifyRequest


class SWEIFVerifyRequest(ScaleSWEVerifyRequest):
    verifier_metadata: VerifierMetadata
    task_name: str | None = None


class SWEIFVerifyResponse(VerifyResponse):
    # Scale-SWE's own verdict.
    task_outcome: dict[str, JsonValue] | None = None
    task_name: str | None = None
