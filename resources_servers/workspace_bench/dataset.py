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

from functools import lru_cache
from pathlib import Path


DATASET_REPO = "Workspace-Bench/Workspace-Bench-Lite"
DATASET_REVISION = "60b08b1cc2e8054afbc3ca2160d37876b4f0765c"  # pragma: allowlist secret


@lru_cache
def snapshot_root(source_dir: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=f"{source_dir}/**",
        )
    )


def resolve_task_path(path: str) -> Path:
    # Rows store paths relative to the pinned snapshot so they work on any machine.
    task_path = Path(path)
    return task_path if task_path.is_absolute() else snapshot_root(task_path.parts[0]) / task_path
