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
"""Verify the pilot data release and bind its private judge inputs to local paths."""

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def within(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Pilot input leaves its release directory")
    return path


def verify_release(release: Path) -> tuple[list[dict], dict]:
    """Check every payload byte, task binding and frozen rubric without importing a model."""
    release = release.resolve(strict=True)
    manifest = json.loads((release / "manifest.json").read_text())
    if manifest.get("format") != "saas_grpo_pilot38_v1" or manifest.get("task_count") != 38:
        raise ValueError("Expected the frozen 38-task pilot release")
    expected = set(manifest["files"]) | {"manifest.json"}
    actual = {str(p.relative_to(release)) for p in release.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Pilot file inventory differs from the release manifest")
    for relative, record in manifest["files"].items():
        path = within(release, relative)
        if path.stat().st_size != record["bytes"] or checksum(path) != record["sha256"]:
            raise ValueError("Pilot payload checksum changed: " + relative)
    rows = [json.loads(line) for line in (release / "train.jsonl").read_text().splitlines() if line.strip()]
    rubrics = json.loads((release / "rubrics.relative.json").read_text())
    ids = [row["verifier_metadata"]["task_id"] for row in rows]
    if len(ids) != 38 or len(set(ids)) != 38 or set(ids) != set(rubrics):
        raise ValueError("Pilot rows and rubrics must bind the same 38 distinct tasks")
    for row in rows:
        meta = row["verifier_metadata"]
        task_id = meta["task_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", task_id):
            raise ValueError("Unsafe pilot task ID")
        if any(
            meta.get(k) != v
            for k, v in {
                "benchmark_version": "v1.1",
                "purpose": "grpo",
                "harness": "opencode_browser_use_mcp",
            }.items()
        ):
            raise ValueError("Pilot row targets another environment or agent")
        if meta.get("harness_version") not in {"opencode-browser-use-mcp-1.0.1", "opencode-browser-use-mcp-2.0.0"}:
            raise ValueError("Unsupported frozen pilot harness version")
        folder = release / "pilot_tasks" / task_id
        description = within(release, str((folder / "description.md").relative_to(release))).read_text()
        task_meta = json.loads(within(release, str((folder / "meta.json").relative_to(release))).read_text())
        source = hashlib.sha256((description + json.dumps(task_meta, sort_keys=True)).encode()).hexdigest()
        if source != meta["source_sha256"]:
            raise ValueError("Pilot task-source fingerprint changed")
        if task_meta.get("multimodal_input") or (folder / "verify.py").exists():
            raise ValueError("This pilot release must have text tasks and LLM rubrics only")
        if row["responses_create_params"]["input"] != [{"role": "user", "content": description}]:
            raise ValueError("Pilot prompt differs from its frozen task")
        entry = rubrics[task_id]
        rubric_path = within(release, entry["path"])
        rubric = json.loads(rubric_path.read_text())
        if checksum(rubric_path) != entry["sha256"] or entry["source_sha256"] != source:
            raise ValueError("Frozen rubric binding changed")
        if rubric["task"]["id"] != task_id or rubric.get("version") != "saas_llm_verifier_v1":
            raise ValueError("Rubric task or version differs")
        if rubric["sha256"] != digest({k: v for k, v in rubric.items() if k != "sha256"}):
            raise ValueError("Frozen rubric content seal changed")
        if rubric["task_sha256"] != digest(rubric["task"]):
            raise ValueError("Frozen rubric task seal changed")
    return rows, rubrics


def prepare(
    *, release: Path, output_dir: Path, prepared_rows: Path | None = None, agent_name: str = "saas_bench_agent"
) -> Path:
    """Create fresh local rows, rubric index, judge config and a sourceable environment file."""
    release = release.resolve(strict=True)
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("Pilot preparation requires a fresh output directory")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", agent_name):
        raise ValueError("Unsafe agent instance name")
    rows, rubrics = verify_release(release)
    if prepared_rows is not None:
        supplied = [json.loads(line) for line in prepared_rows.read_text().splitlines() if line.strip()]

        def key(row):
            metadata = dict(row["verifier_metadata"])
            if metadata.pop("harness_version", None) not in {
                "opencode-browser-use-mcp-1.0.1",
                "opencode-browser-use-mcp-2.0.0",
            }:
                raise ValueError("Unsupported prepared pilot harness version")
            return metadata, row["responses_create_params"]

        expected = {row["verifier_metadata"]["task_id"]: key(row) for row in rows}
        if len(supplied) != 38 or {row["verifier_metadata"]["task_id"]: key(row) for row in supplied} != expected:
            raise ValueError("Runtime-prepared rows differ from the frozen pilot")
        rows = supplied
    source_versions = sorted({row["verifier_metadata"]["harness_version"] for row in rows})
    for row in rows:
        row["verifier_metadata"]["harness_version"] = "opencode-browser-use-mcp-2.0.0"
        row["task_id"] = row["verifier_metadata"]["task_id"]
        row["agent_context"] = {
            "agent": {"values": {"row": {k: row[k] for k in ("responses_create_params", "verifier_metadata")}}}
        }
        row.update(task_source=agent_name, agent_ref={"type": "responses_api_agents", "name": agent_name})
    local_rubrics = {
        task_id: {**entry, "path": str(within(release, entry["path"]))} for task_id, entry in rubrics.items()
    }
    config = json.loads((release / "judge-config.template.json").read_text())
    output_dir = output_dir.absolute()
    config["request_limit_directory"] = str(output_dir / "judge-request-slots")
    output_dir.mkdir(parents=True)
    (output_dir / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    for name, value in [("llm-rubrics.json", local_rubrics), ("llm-judge-config.json", config)]:
        (output_dir / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    values = {
        "SAAS_GRPO_DATASET": str(output_dir / "train.jsonl"),
        "SAAS_GRPO_TASKS_DIR": "pilot_tasks",
        "SAAS_GRPO_TASK_SOURCE": str(release / "pilot_tasks"),
        "SAAS_GRPO_RUBRIC_MANIFEST": str(output_dir / "llm-rubrics.json"),
        "SAAS_GRPO_JUDGE_CONFIG": str(output_dir / "llm-judge-config.json"),
    }
    (output_dir / "pilot.env").write_text(
        "".join("export " + k + "=" + shlex.quote(v) + "\n" for k, v in values.items())
    )
    (output_dir / "preparation.json").write_text(
        json.dumps(
            {
                "task_count": 38,
                "rubric_count": 38,
                "release_manifest_sha256": checksum(release / "manifest.json"),
                "rubric_bytes_unchanged": True,
                "source_harness_versions": source_versions,
                "harness_version": "opencode-browser-use-mcp-2.0.0",
                "agent_name": agent_name,
                "model_started": False,
            },
            indent=2,
        )
        + "\n"
    )
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared-rows", type=Path)
    parser.add_argument("--agent-name", default="saas_bench_agent")
    print(prepare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
