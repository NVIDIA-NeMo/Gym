# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gym preparation entrypoint for the throughput_100k split."""

from pathlib import Path

from .prepare import DATA_DIR, DEFAULT_DATASET_REPO, prepare_one_config


def prepare(
    *,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    dataset_revision: str | None = None,
    output_dir: Path = DATA_DIR,
) -> Path:
    """Prepare throughput_100k using Gym's existing preparation interface."""
    return prepare_one_config(
        "throughput_100k", dataset_repo=dataset_repo, dataset_revision=dataset_revision, output_dir=output_dir
    )
