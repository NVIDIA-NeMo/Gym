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
"""prepare_harness_neutral.py when composed presets prepare it at once, or a preparation goes wrong."""

import json
import threading
from pathlib import Path

import pandas
import pytest

from benchmarks.mcp_atlas import prepare as base
from benchmarks.mcp_atlas import prepare_harness_neutral as neutral


SERVERS = ["calculator", "whois"]
CATALOG = {
    "calculator_calculate": {"name": "calculator_calculate", "server": "calculator", "description": "Calc"},
    "whois_whois_domain": {"name": "whois_whois_domain", "server": "whois", "description": "Whois"},
}
RECORDS = [
    {
        "TASK": f"task-{index}",
        "PROMPT": f"Question {index}?",
        "ENABLED_TOOLS": json.dumps(["calculator_calculate", "whois_whois_domain"]),
        "GTFA_CLAIMS": f"['Claim {index} holds.']",
    }
    for index in range(3)
]


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Three pinned tasks, no network; ``download_gate`` holds every download until it is set."""
    state = {"records": RECORDS, "download_gate": None}

    def download(url: str, target: Path) -> None:
        if state["download_gate"] is not None:
            assert state["download_gate"].wait(timeout=30)
        target.write_bytes(b"parquet")

    monkeypatch.setattr(base, "EXPECTED_TASKS", 3)
    monkeypatch.setattr(base, "load_catalog", lambda: (CATALOG, SERVERS))
    monkeypatch.setattr(base, "_download", download)
    monkeypatch.setattr(pandas, "read_parquet", lambda path: pandas.DataFrame(state["records"]))
    monkeypatch.setattr(base, "OUTPUT_FPATH", tmp_path / "mcp_atlas_benchmark.jsonl")
    monkeypatch.setattr(neutral, "OUTPUT_FPATH", tmp_path / "mcp_atlas_benchmark_harness_neutral.jsonl")
    return state


def expected_rows() -> list[dict]:
    return [neutral.harness_neutral(base.build_row(record, CATALOG, SERVERS)) for record in RECORDS]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_rows_do_not_depend_on_prepare_py_output(dataset: dict) -> None:
    # Another job has just truncated prepare.py's output: the neutral rows are built without it.
    base.OUTPUT_FPATH.write_text("")
    path = neutral.prepare()
    assert read(path) == expected_rows()
    assert all("tools" not in row["responses_create_params"] for row in read(path))
    assert read(path)[0]["verifier_metadata"]["enabled_tools"] == ["calculator_calculate", "whois_whois_domain"]


def test_presets_prepared_at_once_both_publish_every_task(dataset: dict) -> None:
    dataset["download_gate"] = threading.Event()
    results, errors = [], []

    def job() -> None:
        try:
            results.append(neutral.prepare())
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    jobs = [threading.Thread(target=job) for _ in range(2)]
    for thread in jobs:
        thread.start()
    dataset["download_gate"].set()  # both jobs are past their start; let them overlap
    for thread in jobs:
        thread.join(timeout=60)
    assert not errors and len(results) == 2
    assert read(neutral.OUTPUT_FPATH) == expected_rows()
    assert sorted(p.name for p in neutral.OUTPUT_FPATH.parent.iterdir()) == [neutral.OUTPUT_FPATH.name]


@pytest.mark.parametrize(
    "records", [RECORDS[:2], [*RECORDS[:2], RECORDS[0]]], ids=["a task missing", "a task repeated"]
)
def test_an_incomplete_set_fails_and_keeps_the_published_file(dataset: dict, records: list[dict]) -> None:
    neutral.prepare()
    published = neutral.OUTPUT_FPATH.read_text()
    dataset["records"] = records
    with pytest.raises(ValueError, match="expected 3 distinct tasks"):
        neutral.prepare()
    assert neutral.OUTPUT_FPATH.read_text() == published
    assert sorted(p.name for p in neutral.OUTPUT_FPATH.parent.iterdir()) == [neutral.OUTPUT_FPATH.name]
