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
"""Pilot relocation preserves frozen rubrics and rejects corrupt or cross-task inputs."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.saas_bench_v11.prepare_pilot import prepare


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return {**value, "sha256": hashlib.sha256(encoded).hexdigest()}


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def refresh(root, *paths):
    manifest = json.loads((root / "manifest.json").read_text())
    for path in paths:
        manifest["files"][str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    put(root / "manifest.json", manifest)


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "release"
    rows, rubrics = [], {}
    for number in range(38):
        task_id = f"task-{number:03}"
        folder = root / "pilot_tasks" / task_id
        meta = {"task_id": task_id, "meta_data": {"sites": ["fixture-app"]}}
        put(folder / "meta.json", meta)
        description = f"Create record {number}."
        (folder / "description.md").write_text(description)
        source = hashlib.sha256((description + json.dumps(meta, sort_keys=True)).encode()).hexdigest()
        task = {"id": task_id, "apps": ["fixture-app"]}
        rubric = seal({"version": "saas_llm_verifier_v1", "task": task, "task_sha256": seal(task)["sha256"]})
        path = root / "rubrics" / (task_id + ".json")
        put(path, rubric)
        rubrics[task_id] = {"path": str(path.relative_to(root)), "sha256": sha(path), "source_sha256": source}
        rows.append(
            {
                "responses_create_params": {"input": [{"role": "user", "content": description}]},
                "verifier_metadata": {
                    "task_id": task_id,
                    "source_sha256": source,
                    "benchmark_version": "v1.1",
                    "purpose": "grpo",
                    "harness": "opencode_browser_use_mcp",
                    "harness_version": "opencode-browser-use-mcp-1.0.1",
                },
            }
        )
    (root / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    put(root / "rubrics.relative.json", rubrics)
    put(root / "judge-config.template.json", {"api_key_env": "NVIDIA_API_KEY"})
    files = {
        str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in root.rglob("*") if p.is_file()
    }
    put(root / "manifest.json", {"format": "saas_grpo_pilot38_v1", "task_count": 38, "files": files})
    return root


def test_relocation_preserves_private_rubric_bytes_and_adds_explicit_routing(release, tmp_path):
    old = {p.name: p.read_bytes() for p in (release / "rubrics").iterdir()}
    result = prepare(release=release, output_dir=tmp_path / "new cluster" / "ready")
    entries = json.loads((result / "llm-rubrics.json").read_text())
    for entry in entries.values():
        path = Path(entry["path"])
        assert path.is_absolute() and path.is_relative_to(release)
        assert path.read_bytes() == old[path.name] and sha(path) == entry["sha256"]
    rows = [json.loads(line) for line in (result / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 38 and all(row["task_source"] == "saas_bench_agent" for row in rows)
    assert all(row["verifier_metadata"]["harness_version"] == "opencode-browser-use-mcp-2.0.0" for row in rows)
    original = json.loads((release / "train.jsonl").read_text().splitlines()[0])
    assert original["verifier_metadata"]["harness_version"] == "opencode-browser-use-mcp-1.0.1"
    assert all(row["agent_ref"]["name"] == "saas_bench_agent" for row in rows)
    judge = json.loads((result / "llm-judge-config.json").read_text())
    assert judge["request_limit_directory"] == str(result / "judge-request-slots")
    assert "api_key" not in judge
    assert "'" in (result / "pilot.env").read_text()
    with pytest.raises(ValueError, match="fresh output"):
        prepare(release=release, output_dir=result)


@pytest.mark.parametrize("fault", ["task", "extra_file", "missing_row", "rubric_seal", "rubric_escape"])
def test_invalid_release_is_rejected_before_output_publication(release, tmp_path, fault):
    if fault == "task":
        (release / "pilot_tasks/task-000/description.md").write_text("another task")
    elif fault == "extra_file":
        (release / ".env").write_text("UNEXPECTED=1")
    elif fault == "missing_row":
        path = release / "train.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
        refresh(release, path)
    else:
        index_path = release / "rubrics.relative.json"
        index = json.loads(index_path.read_text())
        if fault == "rubric_seal":
            path = release / index["task-000"]["path"]
            value = json.loads(path.read_text())
            value["task"]["apps"] = ["changed-app"]
            put(path, value)
            index["task-000"]["sha256"] = sha(path)
            refresh(release, path)
        else:
            outside = tmp_path / "outside.json"
            outside.write_bytes((release / index["task-000"]["path"]).read_bytes())
            index["task-000"]["path"] = "../outside.json"
        put(index_path, index)
        refresh(release, index_path)
    output = tmp_path / "ready"
    with pytest.raises(ValueError):
        prepare(release=release, output_dir=output)
    assert not output.exists()


def test_runtime_preparation_must_bind_the_same_task_sources(release, tmp_path):
    path = tmp_path / "runtime-prepared.jsonl"
    rows = [json.loads(line) for line in (release / "train.jsonl").read_text().splitlines()]
    rows[0]["verifier_metadata"]["source_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Runtime-prepared rows differ"):
        prepare(release=release, output_dir=tmp_path / "ready", prepared_rows=path)
