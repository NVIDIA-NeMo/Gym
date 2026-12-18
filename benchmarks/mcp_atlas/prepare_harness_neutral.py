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
"""Prepare the MCP-Atlas rows for harnesses that take the task's tools over MCP (opencode.yaml, pi.yaml, ...).

The rows are ``prepare.py``'s without a tool list, which these harnesses refuse in the request. They reach the same
tools, with the catalog's descriptions and schemas, through the resources server's MCP grant, which lists only the
row's ``verifier_metadata.enabled_tools``. The prompt, claims and backend are unchanged.

Presets composed in one run each schedule this script, and preparation may run them at once. So the rows are built
here from the pinned dataset, not read back from ``prepare.py``'s output, which another job may be rewriting; they are
written to a temporary file beside the output and moved into place only when every task is there, so a reader sees the
previous complete file or the new one, never a partial one.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from benchmarks.mcp_atlas import prepare as base


OUTPUT_FPATH = base.OUTPUT_FPATH.with_name("mcp_atlas_benchmark_harness_neutral.jsonl")


def harness_neutral(row: dict[str, Any]) -> dict[str, Any]:
    params = {key: value for key, value in row["responses_create_params"].items() if key != "tools"}
    return {**row, "responses_create_params": params}


def neutral_rows() -> list[dict[str, Any]]:
    """``prepare.py``'s rows, built from the pinned dataset as it builds them, without their tool list."""
    import pandas

    catalog, servers = base.load_catalog()
    with tempfile.TemporaryDirectory() as tmp:
        parquet = Path(tmp) / "MCP-Atlas.parquet"
        base._download(base.PARQUET_URL, parquet)
        records = pandas.read_parquet(parquet).to_dict(orient="records")
    return [harness_neutral(base.build_row(record, catalog, servers)) for record in records]


def publish(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write ``rows`` to ``path`` atomically, refusing anything but the benchmark's complete set of distinct tasks."""
    task_ids = {row["task_id"] for row in rows}
    if len(rows) != base.EXPECTED_TASKS or len(task_ids) != len(rows):
        raise ValueError(
            f"expected {base.EXPECTED_TASKS} distinct tasks at revision {base.REVISION}, "
            f"got {len(rows)} rows of {len(task_ids)} tasks; {path} is unchanged"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def prepare() -> Path:
    rows = neutral_rows()
    path = publish(rows, OUTPUT_FPATH)
    print(f"wrote {len(rows)} tasks to {path}")
    return path


if __name__ == "__main__":
    prepare()
