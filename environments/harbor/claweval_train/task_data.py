# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed task metadata for ClawEval training tasks (``task_data.json``, written by the prepare script)."""

from typing import Literal

from pydantic import BaseModel


class TaskData(BaseModel):
    task_variant: str
    family: str
    prompt_sha256: str
    task_package_sha256: str
    judge_mode: Literal["none", "zero"] | None = None
