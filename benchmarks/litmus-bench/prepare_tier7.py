# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Tier 7 independently of the direct-answer subsets in the same run."""

from pathlib import Path

from .prepare import is_prepared_data_current as is_prepared_data_current
from .prepare import prepare as prepare_subset


def prepare(*, source_dir: str | None = None) -> Path:
    return prepare_subset(subset="tier7", source_dir=source_dir)
