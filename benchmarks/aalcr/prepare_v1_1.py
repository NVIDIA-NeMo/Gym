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
"""Prepare AA-LCR v1.1 benchmark data."""

from pathlib import Path

from benchmarks.aalcr.prepare import prepare_version


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "aalcr_v1_1_benchmark.jsonl"
DATASET_REVISION = "9a77ef56b717057ade24ceab4d273712a0b4f19e"  # pragma: allowlist secret
BENCHMARK_VERSION = "1.1"
JUDGE_PROTOCOL = "official_v1_1"


def prepare(*, dataset_revision: str = DATASET_REVISION) -> Path:
    if dataset_revision != DATASET_REVISION:
        raise ValueError(f"AA-LCR v1.1 requires dataset revision {DATASET_REVISION}, got {dataset_revision}")
    return prepare_version(
        dataset_revision=dataset_revision,
        benchmark_version=BENCHMARK_VERSION,
        judge_protocol=JUDGE_PROTOCOL,
        output_fpath=OUTPUT_FPATH,
    )


if __name__ == "__main__":
    prepare()
