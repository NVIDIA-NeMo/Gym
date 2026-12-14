# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the Litmus-Bench Tier 7 subset."""

from pathlib import Path

from .prepare import is_prepared_data_current as is_prepared_data_current
from .prepare import prepare as prepare_subset


def prepare(*, subset: str | None = None, source_dir: str | None = None) -> Path:
    """Always prepare Tier 7.

    Gym shares ``prepare_script_args`` across benchmarks in a run. Each Litmus subset has its own
    preparation script, so this one ignores any ``subset`` supplied by another benchmark.
    """
    del subset
    return prepare_subset(subset="tier7", source_dir=source_dir)
