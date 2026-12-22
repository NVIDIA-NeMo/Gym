# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare all direct-answer questions (Tiers 1, 2 and 5)."""

from pathlib import Path

from .prepare import is_prepared_data_current as is_prepared_data_current
from .prepare import prepare as prepare_subset


def prepare(*, subset: str | None = None, source_dir: str | None = None) -> Path:
    """Ignore subset arguments shared with other benchmarks in the run."""
    del subset
    return prepare_subset(subset=None, source_dir=source_dir)
