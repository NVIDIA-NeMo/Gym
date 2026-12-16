# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public Gym row fields identifying a reproducible private laboratory."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: Literal["train", "eval"]
    instance_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9-]+$")
    public_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
