# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for the kaggle_nooa_rl server.

A row names one Kaggle bank task by ``task_id``; the task text, data and answers live in the
task bank, never in the row. ``TASK_ID_PATTERN`` is the one task-ID rule: ``make_dataset.py``
(producer), this schema and ``/seed_session`` (``app.py``) all use it. Extra row fields are
allowed: window RL adds ``episode_id``, ``after`` and ``task_group`` per rollout.
"""

from pydantic import BaseModel, ConfigDict, Field


# A bank directory name: no path separators, no leading dot (so never "." or "..").
TASK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        pattern=TASK_ID_PATTERN,
        description="Kaggle bank task id: <public_root>/<task_id>/ and <private_root>/<task_id>/.",
        json_schema_extra={"consumed_by": ["prompt", "verify"]},
    )
