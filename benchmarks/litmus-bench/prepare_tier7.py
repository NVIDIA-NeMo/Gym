# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare Tier 7, so it needs no prepare_script_args shared with other benchmarks in the run."""

from pathlib import Path

from .prepare import is_prepared_data_current as is_prepared_data_current
from .prepare import prepare as prepare_subset


def prepare(*, subset: str | None = None, source_dir: str | None = None) -> Path:
    """Prepare Tier 7 whatever ``subset`` says.

    Gym passes a run's top-level ``prepare_script_args`` to every benchmark it prepares, so the ``subset`` of
    another Litmus-Bench config prepared in the same run arrives here too.
    """
    del subset
    return prepare_subset(subset="tier7", source_dir=source_dir)
