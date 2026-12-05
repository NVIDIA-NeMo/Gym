# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from benchmarks.apex_agents import prepare as prepare_module
from benchmarks.apex_agents.prepare import (
    DATASET_REVISION,
    EXCLUDED_WORLD_IDS,
    convert_task,
    is_prepared_data_current,
    prefetch_task_files,
    prefetch_worlds,
    prepare,
    prepare_rows,
)


def test_convert_task_keeps_gold_in_verifier_metadata() -> None:
    task = {
        "task_id": "task-1",
        "task_name": "demo",
        "world_id": "world-1",
        "task_input_files": "snap_0123456789abcdef0123456789abcdef",
        "domain": "Finance",
        "prompt": "Build the model",
        "expected_output": "make_new_sheet",
        "gold_response": "secret gold",
        "gold_response_type": "text",
        "rubric": [{"verifier_id": "v1", "criteria": "Correct"}],
    }
    world = {
        "apps": [
            {"service_name": "FMP"},
            {"service_name": "Edgar SEC"},
            {"service_name": "Mail"},
        ]
    }

    row = convert_task(task, world)

    assert row["responses_create_params"]["input"][0]["content"] == "Build the model"
    assert row["foundry_services"] == ["edgar", "fmp"]
    assert row["task_input_files"] == "snap_0123456789abcdef0123456789abcdef"
    assert row["dataset_revision"] == DATASET_REVISION
    # The agent session gets the task-visible fields, and nothing held out.
    assert row["agent_context"] == {
        "agent": {
            "values": {
                "task_id": "task-1",
                "world_id": "world-1",
                "task_input_files": "snap_0123456789abcdef0123456789abcdef",
                "domain": "Finance",
                "foundry_services": ["edgar", "fmp"],
            }
        }
    }
    assert "gold" not in json.dumps(row["agent_context"]) and "rubric" not in json.dumps(row["agent_context"])
    assert "expected_output" not in row
    assert "gold_response" not in row["responses_create_params"]
    assert row["verifier_metadata"]["expected_output"] == "make_new_sheet"
    assert row["verifier_metadata"]["gold_response"] == "secret gold"
    assert row["verifier_metadata"]["rubric"][0]["grading_target"] == {
        "scope": "files",
        "expected_file_type": "Spreadsheets (.xlsx, .xls, .xlsm, .ods)",
        "extensions": [".xls", ".xlsm", ".xlsx", ".ods"],
    }


def test_prefetch_worlds_downloads_each_unique_world_once(monkeypatch, tmp_path) -> None:
    worlds_path = tmp_path / "worlds.json"
    worlds_path.write_text(
        json.dumps(
            [
                {"world_id": "world-b"},
                {"world_id": "world-a"},
                {"world_id": "world-a"},
                *({"world_id": world_id} for world_id in EXCLUDED_WORLD_IDS),
            ]
        ),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kwargs: calls.append(kwargs))

    count = prefetch_worlds(worlds_path, cache_dir=tmp_path / "cache", hf_token="hf_test_token")

    assert count == 2
    assert calls == [
        {
            "repo_id": "mercor/apex-agents",
            "filename": "world_files_zipped/world-a.zip",
            "repo_type": "dataset",
            "revision": DATASET_REVISION,
            "cache_dir": str(tmp_path / "cache"),
            "token": "hf_test_token",
        },
        {
            "repo_id": "mercor/apex-agents",
            "filename": "world_files_zipped/world-b.zip",
            "repo_type": "dataset",
            "revision": DATASET_REVISION,
            "cache_dir": str(tmp_path / "cache"),
            "token": "hf_test_token",
        },
    ]


def test_prefetch_task_files_downloads_all_needed_attachments_once(monkeypatch, tmp_path) -> None:
    excluded_world_id = next(iter(EXCLUDED_WORLD_IDS))
    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(
        json.dumps(
            [
                {
                    "task_id": "task_b",
                    "world_id": "world-kept",
                    "task_input_files": "snap_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                },
                {
                    "task_id": "task_a",
                    "world_id": "world-kept",
                    "task_input_files": "snap_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                },
                {"task_id": "task_without_files", "world_id": "world-kept", "task_input_files": None},
                {
                    "task_id": "task_excluded",
                    "world_id": excluded_world_id,
                    "task_input_files": "snap_cccccccccccccccccccccccccccccccc",
                },
            ]
        ),
        encoding="utf-8",
    )
    snapshot_root = tmp_path / "snapshot"
    for task_id in ("task_a", "task_b"):
        task_dir = snapshot_root / "task_files" / task_id
        task_dir.mkdir(parents=True)
        (task_dir / "input.docx").write_bytes(b"input")
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot_root)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    count = prefetch_task_files(tasks_path, cache_dir=tmp_path / "cache", hf_token="hf_test_token")

    assert count == 2
    assert calls == [
        {
            "repo_id": "mercor/apex-agents",
            "repo_type": "dataset",
            "revision": DATASET_REVISION,
            "cache_dir": str(tmp_path / "cache"),
            "allow_patterns": ["task_files/task_a/**", "task_files/task_b/**"],
            "token": "hf_test_token",
        }
    ]


def test_prepare_rows_excludes_external_dependency_worlds_before_limit(tmp_path) -> None:
    excluded_world_id = next(iter(EXCLUDED_WORLD_IDS))
    tasks_path = tmp_path / "tasks.json"
    worlds_path = tmp_path / "worlds.json"
    output = tmp_path / "output.jsonl"
    tasks_path.write_text(
        json.dumps(
            [
                {"task_id": "excluded", "world_id": excluded_world_id, "prompt": "skip", "rubric": []},
                {"task_id": "included", "world_id": "world-kept", "prompt": "keep", "rubric": []},
            ]
        ),
        encoding="utf-8",
    )
    worlds_path.write_text(
        json.dumps([{"world_id": excluded_world_id}, {"world_id": "world-kept"}]),
        encoding="utf-8",
    )

    count = prepare_rows(tasks_path, worlds_path, output, limit=1)

    assert count == 1
    assert json.loads(output.read_text(encoding="utf-8"))["task_id"] == "included"


def test_the_pinned_revision_is_a_full_commit_hash() -> None:
    assert len(DATASET_REVISION) == 40 and int(DATASET_REVISION, 16) >= 0


@pytest.mark.parametrize("revision", [DATASET_REVISION, "0123456789abcdef0123456789abcdef01234567"])
def test_every_download_reads_one_revision_and_rows_record_it(monkeypatch, tmp_path: Path, revision: str) -> None:
    tasks = [
        {
            "task_id": "task_a",
            "world_id": "world-kept",
            "task_input_files": "snap_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "prompt": "Do it",
            "rubric": [],
        }
    ]
    source = tmp_path / "hub"
    source.mkdir()
    (source / "tasks_and_rubrics.json").write_text(json.dumps(tasks), encoding="utf-8")
    (source / "world_descriptions.json").write_text(json.dumps([{"world_id": "world-kept"}]), encoding="utf-8")
    (source / "task_files" / "task_a").mkdir(parents=True)
    calls: list[dict] = []

    def fake_hf_hub_download(**kwargs):
        calls.append(kwargs)
        return str(source / kwargs["filename"])

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(source)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    output = tmp_path / "data" / "rows.jsonl"

    prepare(
        output=output,
        world_cache_dir=tmp_path / "worlds",
        task_files_cache_dir=tmp_path / "task_files",
        revision=revision,
    )

    # The task list, the world descriptions, every world and the attachments: one commit for all of them.
    assert [call.get("filename", "task_files") for call in calls] == [
        "tasks_and_rubrics.json",
        "world_descriptions.json",
        "world_files_zipped/world-kept.zip",
        "task_files",
    ]
    assert {call["revision"] for call in calls} == {revision}
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["dataset_revision"] for row in rows] == [revision]


def test_prepared_data_is_current_only_at_the_pinned_revision(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    assert not is_prepared_data_current(path)
    path.write_text("", encoding="utf-8")
    assert not is_prepared_data_current(path)
    current = {"task_id": "a", "dataset_revision": DATASET_REVISION, "agent_context": {"agent": {"values": {}}}}
    path.write_text(json.dumps(current) + "\n", encoding="utf-8")
    assert is_prepared_data_current(path)
    # Rows from before the agent session read its context are prepared again.
    path.write_text(json.dumps({"task_id": "a", "dataset_revision": DATASET_REVISION}) + "\n", encoding="utf-8")
    assert not is_prepared_data_current(path)
    # Rows prepared before the revision was recorded, or from another one, are prepared again.
    path.write_text(json.dumps({"task_id": "a"}) + "\n", encoding="utf-8")
    assert not is_prepared_data_current(path)
    path.write_text(json.dumps({"task_id": "a", "dataset_revision": "0" * 40}) + "\n", encoding="utf-8")
    assert not is_prepared_data_current(path)


def test_the_runtime_defaults_to_the_prepared_revision() -> None:
    from resources_servers.apex_agents.app import DEFAULT_DATASET_REVISION

    assert DEFAULT_DATASET_REVISION == prepare_module.DATASET_REVISION


def test_the_agent_context_is_what_the_agent_session_accepts() -> None:
    from nemo_gym.server_runtime import AgentContext
    from responses_api_agents.apex_agent.app import ApexAgentContext

    row = convert_task(
        {"task_id": "task_x", "world_id": "world_" + "a" * 32, "prompt": "Do it", "rubric": []},
        {"apps": [{"service_name": "Mail"}]},
    )

    context = AgentContext.model_validate(row["agent_context"]["agent"])
    assert ApexAgentContext.model_validate(context.fields()).world_id == "world_" + "a" * 32


def test_failed_prefetch_does_not_publish_current_rows_and_retry_prepares_world(monkeypatch, tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "task_a",
            "world_id": "world-kept",
            "task_input_files": "snap_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "prompt": "Do it",
            "rubric": [],
        }
    ]
    source = tmp_path / "hub"
    source.mkdir()
    (source / "tasks_and_rubrics.json").write_text(json.dumps(tasks), encoding="utf-8")
    (source / "world_descriptions.json").write_text(json.dumps([{"world_id": "world-kept"}]), encoding="utf-8")
    (source / "task_files" / "task_a").mkdir(parents=True)

    world_attempts = 0

    def flaky_hf_hub_download(**kwargs):
        nonlocal world_attempts
        if kwargs["filename"] == "world_files_zipped/world-kept.zip":
            world_attempts += 1
            if world_attempts == 1:
                raise RuntimeError("interrupted world download")
            cached = Path(kwargs["cache_dir"]) / "world-kept.zip"
            cached.write_bytes(b"zip-bytes")
            return str(cached)
        return str(source / kwargs["filename"])

    def fake_snapshot_download(**kwargs):
        return str(source)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", flaky_hf_hub_download)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    output = tmp_path / "data" / "rows.jsonl"
    world_cache_dir = tmp_path / "worlds"
    task_files_cache_dir = tmp_path / "task_files"

    with pytest.raises(RuntimeError, match="interrupted world download"):
        prepare(
            output=output,
            world_cache_dir=world_cache_dir,
            task_files_cache_dir=task_files_cache_dir,
        )

    assert not output.exists()
    assert not is_prepared_data_current(output)

    prepare(
        output=output,
        world_cache_dir=world_cache_dir,
        task_files_cache_dir=task_files_cache_dir,
    )

    assert world_attempts == 2
    assert (world_cache_dir / "world-kept.zip").is_file()
    assert is_prepared_data_current(output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["task_id"] for row in rows] == ["task_a"]
