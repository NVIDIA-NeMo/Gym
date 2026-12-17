# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Tier 1/2, so it needs no prepare_script_args shared with other benchmarks in the run."""

from pathlib import Path

from .prepare import is_prepared_data_current as is_prepared_data_current
from .prepare import prepare as prepare_subset


def prepare(*, subset: str | None = None, source_dir: str | None = None) -> Path:
    """Prepare Tier 1/2 whatever ``subset`` says; see ``prepare_tier7.prepare``."""
    del subset
    return prepare_subset(subset="tier12", source_dir=source_dir)
