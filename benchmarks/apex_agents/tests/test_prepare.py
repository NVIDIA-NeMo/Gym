# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import pytest

import benchmarks.apex_agents.prepare as prepare_module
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

    assert row["responses_create_params"] == {"input": [{"role": "user", "content": "Build the model"}]}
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
    assert "expected_output" not in row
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
    from nemo_gym.server_runtime import AgentContext
    from responses_api_agents.apex_agent.app import ApexAgentContext

    excluded_world_id = next(iter(EXCLUDED_WORLD_IDS))
    included_world_id = "world_" + "a" * 32
    tasks_path = tmp_path / "tasks.json"
    worlds_path = tmp_path / "worlds.json"
    output = tmp_path / "output.jsonl"
    tasks_path.write_text(
        json.dumps(
            [
                {"task_id": "excluded", "world_id": excluded_world_id, "prompt": "skip", "rubric": []},
                {"task_id": "included", "world_id": included_world_id, "prompt": "keep", "rubric": []},
            ]
        ),
        encoding="utf-8",
    )
    worlds_path.write_text(
        json.dumps([{"world_id": excluded_world_id}, {"world_id": included_world_id}]),
        encoding="utf-8",
    )

    count = prepare_rows(tasks_path, worlds_path, output, limit=1)

    assert count == 1
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["task_id"] == "included"
    context = AgentContext.model_validate(row["agent_context"]["agent"])
    assert ApexAgentContext.model_validate(context.fields()).world_id == included_world_id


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
    unversioned = {"task_id": "a", "agent_context": current["agent_context"]}
    path.write_text(json.dumps(unversioned) + "\n", encoding="utf-8")
    assert not is_prepared_data_current(path)
    path.write_text(json.dumps(current | {"dataset_revision": "0" * 40}) + "\n", encoding="utf-8")
    assert not is_prepared_data_current(path)


def test_the_runtime_defaults_to_the_prepared_revision() -> None:
    from resources_servers.apex_agents.app import DEFAULT_DATASET_REVISION

    assert DEFAULT_DATASET_REVISION == DATASET_REVISION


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


def test_prepare_falls_back_to_gym_hf_token_for_all_downloads(monkeypatch, tmp_path: Path) -> None:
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

    monkeypatch.setattr(prepare_module, "maybe_get_global_config_dict", lambda: {"hf_token": "hf_gym_token"})
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    prepare(
        output=tmp_path / "data" / "rows.jsonl",
        world_cache_dir=tmp_path / "worlds",
        task_files_cache_dir=tmp_path / "task_files",
    )

    assert len(calls) == 4
    assert {call.get("token") for call in calls} == {"hf_gym_token"}


def test_limited_prepare_writes_subset_path_and_preserves_full_split_cache_reuse(monkeypatch, tmp_path: Path) -> None:
    tasks = [
        {"task_id": "task_1", "world_id": "world-a", "prompt": "One", "rubric": []},
        {"task_id": "task_2", "world_id": "world-b", "prompt": "Two", "rubric": []},
    ]
    source = tmp_path / "hub"
    source.mkdir()
    (source / "tasks_and_rubrics.json").write_text(json.dumps(tasks), encoding="utf-8")
    (source / "world_descriptions.json").write_text(
        json.dumps([{"world_id": "world-a"}, {"world_id": "world-b"}]), encoding="utf-8"
    )

    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: str(source / kwargs["filename"]),
    )
    canonical = tmp_path / "data" / "apex_agents_benchmark.jsonl"
    monkeypatch.setattr(prepare_module, "OUTPUT_FPATH", canonical)

    # Explicitly aiming a limited prepare at the canonical split path is refused.
    with pytest.raises(ValueError, match="canonical benchmark path"):
        prepare(
            output=canonical,
            limit=1,
            world_cache_dir=tmp_path / "worlds",
            task_files_cache_dir=tmp_path / "task_files",
        )
    assert not canonical.exists()

    # Omitting output redirects a limited prepare to a subset-specific file, leaving canonical uncached.
    subset_path = prepare(
        limit=1,
        world_cache_dir=tmp_path / "worlds",
        task_files_cache_dir=tmp_path / "task_files",
    )
    assert subset_path == canonical.with_stem("apex_agents_benchmark_limit1")
    assert [json.loads(line)["task_id"] for line in subset_path.read_text(encoding="utf-8").splitlines()] == ["task_1"]
    assert not canonical.exists()
    assert not is_prepared_data_current(canonical)

    # A subsequent full-split prepare sees canonical as uncached and publishes all tasks there.
    full_path = prepare(
        world_cache_dir=tmp_path / "worlds",
        task_files_cache_dir=tmp_path / "task_files",
    )
    assert full_path == canonical
    assert is_prepared_data_current(canonical)
    assert [json.loads(line)["task_id"] for line in canonical.read_text(encoding="utf-8").splitlines()] == [
        "task_1",
        "task_2",
    ]


@pytest.mark.asyncio
async def test_benchmark_preset_uses_consistent_judge_model_default_on_provider_request(monkeypatch) -> None:
    from omegaconf import OmegaConf

    from nemo_gym.client import ServerClient
    from nemo_gym.core import NeMoGymChatCompletionCreateParamsNonStreaming
    from responses_api_models.openai_model.app import SimpleModelServer, SimpleModelServerConfig

    resources_cfg = OmegaConf.load("resources_servers/apex_agents/configs/apex_agents.yaml")
    benchmark_cfg = OmegaConf.load("benchmarks/apex_agents/config.yaml")
    merged = OmegaConf.merge(
        OmegaConf.create(
            {
                "policy_base_url": "http://policy.test/v1",
                "policy_api_key": "policy-key",
                "policy_model_name": "different-policy-model",
                "judge_base_url": "http://judge.test/v1",
                "judge_api_key": "judge-key",
            }
        ),
        resources_cfg,
        benchmark_cfg,
    )
    resolved = OmegaConf.to_container(merged, resolve=True)
    verifier_judge = resolved["apex_agents"]["resources_servers"]["apex_agents"]["judge_model"]
    adapter_cfg = resolved["apex_judge_model"]["responses_api_models"]["openai_model"]

    assert verifier_judge == "gemini-3-flash"
    assert adapter_cfg["openai_model"] == verifier_judge

    from unittest.mock import AsyncMock, MagicMock

    captured: dict[str, Any] = {}

    async def fake_create_chat_completion(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": kwargs["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    server = SimpleModelServer(
        config=SimpleModelServerConfig(
            host="127.0.0.1",
            port=0,
            entrypoint="app.py",
            name="apex_judge_model",
            openai_base_url=adapter_cfg["openai_base_url"],
            openai_api_key=adapter_cfg["openai_api_key"],
            openai_model=adapter_cfg["openai_model"],
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    fake_client = MagicMock()
    fake_client.create_chat_completion = AsyncMock(side_effect=fake_create_chat_completion)
    server._client = fake_client
    await server.chat_completions(
        NeMoGymChatCompletionCreateParamsNonStreaming(
            model=verifier_judge,
            messages=[{"role": "user", "content": "grade"}],
        )
    )

    assert captured["model"] == "gemini-3-flash"
