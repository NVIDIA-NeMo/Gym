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
"""Materialize selected tasks with pinned source and media bindings; no model calls."""

import json
import os
from pathlib import Path

from responses_api_agents.wildclawbench_agent.data import prepare_rows, selected_tasks


def prepare(output_fpath: str | Path | None = None, **kwargs: object) -> Path:
    output = Path(output_fpath or os.environ["WILDCLAW_DATASET_PATH"])
    tasks = selected_tasks(
        os.environ.get("WILDCLAW_TASKS", "all"),
        shard_index=int(os.environ.get("WILDCLAW_SHARD_INDEX", "0")),
        shard_count=int(os.environ.get("WILDCLAW_SHARD_COUNT", "1")),
    )
    rows = prepare_rows(Path(os.environ["WILDCLAW_ROOT"]), tasks)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(output)
    return output
