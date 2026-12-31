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
"""The state of a run's export: what its result file says, unless the run's metrics changed since.

The export step imports this module. Recovery and the resume prologue run its source with the host's own `python3`,
which can be old and has no Gym, so it uses only the standard library and quotes newer annotations:
`python3 -c <source> <aggregate metrics file> <result file>...` prints the states on one line, in the given order.
"""

import hashlib
import json
import sys
from pathlib import Path


FINISHED_STATES = ("succeeded", "skipped")
# In a result file: the `aggregate_metrics_digest` of the metrics the export published.
METRICS_DIGEST_KEY = "aggregate_metrics_digest"


def _reject_constant(constant: str) -> None:
    raise ValueError(f"{constant} is not JSON")


def aggregate_metrics_digest(aggregate_metrics_fpath: Path) -> "str | None":
    """SHA-256 of a run's aggregate metrics, or None when the file is missing or malformed.

    Key order and formatting do not count, and neither does the run health snapshot Gym adds to an entry for a
    tracking backend: all of them can change while the metrics stay the same.
    """
    try:
        entries = json.loads(aggregate_metrics_fpath.read_bytes(), parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        return None
    for entry in entries:
        entry.pop("_ng_run_health_metrics", None)
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def export_state(result_fpath: Path, metrics_digest: "str | None") -> str:
    """The state in an export's result file, or `pending` when the export still has to run for the current metrics.

    With nothing to compare, a finished export stays finished: its result has no digest (an older Gym wrote it, or
    the exporter publishes no metrics), or the run has no readable metrics now.
    """
    try:
        result = json.loads(result_fpath.read_bytes())
        state = result["state"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return "pending"
    exported_digest = result.get(METRICS_DIGEST_KEY)
    if state in FINISHED_STATES and (None in (exported_digest, metrics_digest) or exported_digest == metrics_digest):
        return state
    return "failed" if state == "failed" else "pending"


if __name__ == "__main__":
    digest = aggregate_metrics_digest(Path(sys.argv[1]))
    print(*(export_state(Path(path), digest) for path in sys.argv[2:]))
