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
"""Prepare the IHEval **gym-native** benchmark dataset.

The IHEval resources server ships ``resources_servers/iheval/prepare_iheval.py``,
which builds ``data/test.jsonl`` (the whole dataset, all tasks/settings) in
**Responses API** shape: ``function_call`` / ``function_call_output`` items
paired by ``call_id`` and tools in the flat ``FunctionToolParam`` form.

``simple_agent`` POSTs those rows to ``/v1/responses``, so ``responses_create_params``
is already in the shape this benchmark needs and passes through untouched. Only
the benchmark-local fields are normalized: ``agent_ref`` is retagged to the
benchmark agent and ``id`` is coerced to ``str``.

The gold/routing fields (``task``, ``domain``, ``setting``, ``instruction``,
``answer``) and the JSON-encoded ``answer`` are left exactly as the resources
server's ``verify()`` expects.

Running the whole gym-native eval against this dataset scores each row with the
same rule-based checkers and then aggregates via the resources server's
``compute_metrics`` → the upstream ``average_final_score.py`` **hierarchy**
``result_score`` (exact task-macro conflict score), surfaced through
``get_key_metrics``. That is the number a per-row-mean driver cannot produce.
"""

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict


BENCHMARK_DIR = Path(__file__).resolve().parent
GYM_ROOT = BENCHMARK_DIR.parents[1]
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "iheval_benchmark.jsonl"

# Whole-dataset source built by the resources server's own prepare script.
_SRC_PREPARE = GYM_ROOT / "resources_servers" / "iheval" / "prepare_iheval.py"
_SRC_TEST = GYM_ROOT / "resources_servers" / "iheval" / "data" / "test.jsonl"

# Agent that runs this benchmark (see config.yaml). Rows are tagged with it so
# they align with the agent selected at eval time.
_BENCHMARK_AGENT = "iheval_benchmark_simple_agent"


def convert_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Return *row* with the benchmark-local fields normalized.

    ``responses_create_params`` is already Responses-shaped and is not touched.
    """
    converted = dict(row)
    if "agent_ref" in converted:
        converted["agent_ref"] = {"type": "responses_api_agents", "name": _BENCHMARK_AGENT}
    # Upstream IHEval uses int ``id`` for some tasks and str for others. Gym's
    # dataset metric aggregator (dataset_preparation.aggregate_other_metrics) keys a
    # single accumulator per top-level field and cannot mix numeric (AvgMinMax)
    # and string (Counter) values, so normalize ``id`` to str across all rows.
    if "id" in converted:
        converted["id"] = str(converted["id"])
    return converted


def _ensure_source() -> None:
    """Build the whole ``test.jsonl`` if it is not already present.

    ``prepare_iheval.main`` downloads ``github.com/ytyz1307zzh/IHEval`` (or reads
    ``IHEVAL_REPO_DIR``) and writes the full dataset.
    """
    if _SRC_TEST.exists():
        return
    spec = importlib.util.spec_from_file_location("iheval_prepare_iheval", _SRC_PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main([])


def prepare() -> Path:
    """Build the gym-native IHEval benchmark JSONL (whole dataset, Responses shape)."""
    _ensure_source()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    n = 0
    with _SRC_TEST.open(encoding="utf-8") as fin, OUTPUT_FPATH.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            fout.write(json.dumps(convert_row(json.loads(line)), ensure_ascii=False) + "\n")
            n += 1

    print(f"IHEval: wrote {n} rows -> {OUTPUT_FPATH}")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
