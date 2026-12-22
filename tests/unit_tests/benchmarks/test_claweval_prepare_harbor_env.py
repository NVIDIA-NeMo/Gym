# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ClawEval Harbor training task preparation, ordering, and entry validation."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from benchmarks.claweval.prepare_harbor_env import (
    CLAW_MEDIA_OUTPUT_BYTES,
    ENTRY_DIR,
    TASK_ORDER_FILE,
    TRUSTED_FIXTURES_DIRNAME,
    discover_packages,
    load_image_map,
    main,
    package_digest,
    read_package,
    reorder_materialized_rows,
    stage_harbor_task,
    write_entry,
)
from environment_servers.harbor.app import HarborEnvironmentServer, HarborEnvironmentServerConfig
from environments.harbor.claweval_train.task_data import TaskData
from nemo_gym.data.tasks.harbor.dataset_config import read_dataset_config
from nemo_gym.data.tasks.harbor.models import HarborTaskConfig
from nemo_gym.data.tasks.harbor.task import load_task
from nemo_gym.server_runtime import MCPToolAccess
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig, _session_opencode_config_error


IMG_DOC = "registry.example/team/claweval-doc@sha256:" + "a" * 64
IMG_WEB = "registry.example/team/claweval-web@sha256:" + "b" * 64


def _make_claw_source(tmp_path: Path) -> Path:
    src = tmp_path / "claw-eval-src"
    pkg = src / "src" / "claw_eval"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("# stub claw_eval\n", encoding="utf-8")
    return src


def _make_package(
    root: Path,
    task_id: str,
    *,
    category: str = "doc_extraction",
    prompt: str = "Extract the table from /workspace/fixtures/doc.pdf.",
    max_turns: int = 30,
    timeout_seconds: int = 600,
    fixture_name: str = "fixtures/doc.pdf",
    local_ref: str | None = "grader_reference/gt.csv",
) -> Path:
    task_dir = root / task_id
    task_dir.mkdir(parents=True)
    fixture = task_dir / fixture_name
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_bytes(b"fixture-bytes-" + task_id.encode())
    (task_dir / ".grade_artifacts.py").write_text("print('ok')\n", encoding="utf-8")
    (task_dir / ".grade_contract.json").write_text('{"limits": {}}\n', encoding="utf-8")
    (task_dir / "grader.py").write_text("class StubGrader:\n    pass\n", encoding="utf-8")
    local_files: list[str] = []
    if local_ref is not None:
        ref_path = task_dir / local_ref
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text("col\n1\n", encoding="utf-8")
        local_files.append(local_ref)
    definition = {
        "task_id": task_id,
        "category": category,
        "prompt": {"text": prompt, "language": "en"},
        "sandbox_files": [fixture_name],
        "sandbox_grader_files": [".grade_artifacts.py", ".grade_contract.json"],
        "local_grader_files": local_files,
        "env_snapshot_commands": ["python3 -I /workspace/.grade_artifacts.py"],
        "env_snapshot_files": ["/workspace/.grade_report.json"],
        "environment": {
            "timeout_seconds": timeout_seconds,
            "max_turns": max_turns,
            "env_snapshot_timeout": 120,
        },
        "services": [],
        "tools": [],
    }
    (task_dir / "task.yaml").write_text(yaml.safe_dump(definition, sort_keys=False), encoding="utf-8")
    return task_dir


def test_committed_entry_metadata_and_resolved_overlay_load_without_judge_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLAW_EVAL_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("NVINFERENCE_API_KEY", raising=False)
    dataset_doc = tomllib.loads((ENTRY_DIR / "dataset.toml").read_text(encoding="utf-8"))
    assert dataset_doc["dataset"]["name"] == "nvidia/claweval-train"
    config = read_dataset_config(ENTRY_DIR)
    assert config.type == "train"
    assert config.allowed_agents == ["opencode_agent"]

    gym_root = ENTRY_DIR.parents[2]
    perm_default = OmegaConf.load(gym_root / "responses_api_agents/opencode_agent/configs/permissions/default.yaml")
    overlay = OmegaConf.load(ENTRY_DIR / "harbor_train.yaml")
    merged = OmegaConf.to_container(OmegaConf.merge(perm_default, overlay), resolve=True)

    harbor_dict = merged["harbor_environment_server"]["environment_servers"]["harbor"]
    HarborEnvironmentServerConfig.model_validate(
        {
            "host": "127.0.0.1",
            "port": 8001,
            "entrypoint": "app.py",
            "name": "harbor_environment_server",
            "agent_server": {"type": "responses_api_agents", "name": "opencode_agent"},
            **harbor_dict,
        }
    )
    assert harbor_dict["separate_verifier_for_artifacts"] is True
    assert "task_mcp_grants" not in harbor_dict
    assert harbor_dict["export_tool_outcomes_for_grading"] is True
    assert harbor_dict["describe_tool_media_in_atif"] is True
    assert harbor_dict["secrets"]["CLAW_EVAL_JUDGE_API_KEY"] == ""

    agent_dict = merged["opencode_agent"]["responses_api_agents"]["opencode_agent"]
    assert _session_opencode_config_error(agent_dict["opencode_config"]) is None
    assert "tools" not in agent_dict["opencode_config"]
    assert "agent" not in agent_dict["opencode_config"]
    assert agent_dict["max_policy_turns"] == 30
    assert agent_dict["exclude_unfinished_call_on_timeout"] is True
    assert agent_dict["opencode_config"]["compaction"] == {"auto": False, "prune": False}
    assert agent_dict["opencode_config"]["permission"] == {
        "*": "allow",
        "bash": "allow",
        "edit": "allow",
        "skill": "allow",
        "task": "deny",
        "webfetch": "deny",
        "websearch": "deny",
    }
    # attachment.image validation rejects non-positive / boolean / unknown keys.
    assert _session_opencode_config_error({"attachment": {"image": {"max_width": 0}}}) is not None
    assert _session_opencode_config_error({"attachment": {"image": {"max_width": True}}}) is not None
    assert _session_opencode_config_error({"attachment": {"image": {"unknown": 100}}}) is not None
    OpenCodeAgentConfig.model_validate(
        {
            "host": "127.0.0.1",
            "port": 8000,
            "entrypoint": "app.py",
            "name": "opencode_agent",
            "model_server": {"type": "responses_api_models", "name": "policy_model"},
            **agent_dict,
        }
    )


def test_package_digest_is_mtime_independent_and_content_sensitive(tmp_path: Path) -> None:
    task_dir = _make_package(tmp_path / "pkgs", "D_test_1")
    definition = yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
    d1 = package_digest(task_dir, definition)

    # Changing mtime on local_grader_files must not alter the digest.
    ref = task_dir / "grader_reference/gt.csv"
    os.utime(ref, (1_700_000_000, 1_700_000_000))
    assert package_digest(task_dir, definition) == d1

    # Changing bytes must alter the digest.
    ref.write_text("col\n2\n", encoding="utf-8")
    assert package_digest(task_dir, definition) != d1


def test_prepare_from_rows_jsonl_preserves_order_images_and_separate_verifier(tmp_path: Path) -> None:
    claw_src = _make_claw_source(tmp_path)
    doc_root = tmp_path / "doc_pkgs"
    vid_root = tmp_path / "vid_pkgs"
    doc_dir = _make_package(doc_root, "D_doc_1", category="doc_extraction", max_turns=30)
    web_dir = _make_package(
        doc_root,
        "W_web_1",
        category="multimodal_webpage",
        prompt="Recreate /workspace/fixtures/ref.png.",
        max_turns=40,
        fixture_name="fixtures/ref.png",
    )
    vid_dir = _make_package(
        vid_root,
        "SV_vid_1",
        category="video_qa",
        prompt="Count events in /workspace/fixtures/video.mp4.",
        fixture_name="fixtures/video.mp4",
        local_ref=None,
    )
    doc_pkg = read_package(doc_dir, task_variant="doc_v1")

    # Deliberately non-alphabetical order: W_web_1 -> SV_vid_1 -> D_doc_1.
    rows_path = tmp_path / "rows.jsonl"
    rows = [
        {
            "task_source": "claweval_agent",
            "responses_create_params": {
                "input": [{"role": "user", "content": "Recreate /workspace/fixtures/ref.png."}]
            },
            "verifier_metadata": {
                "task_id": "W_web_1",
                "task_variant": "doc_v1",
                "family": "multimodal_webpage",
                "prompt_sha256": hashlib.sha256(b"Recreate /workspace/fixtures/ref.png.").hexdigest(),
            },
        },
        {
            "task_source": "claweval_agent",
            "responses_create_params": {
                "input": [{"role": "user", "content": "Count events in /workspace/fixtures/video.mp4."}]
            },
            "verifier_metadata": {
                "task_id": "SV_vid_1",
                "task_variant": "vid_v2",
                "family": "video_qa",
                "judge_mode": "zero",
                "prompt_sha256": hashlib.sha256(b"Count events in /workspace/fixtures/video.mp4.").hexdigest(),
            },
        },
        {
            "task_source": "claweval_agent",
            "responses_create_params": {
                "input": [{"role": "user", "content": "Extract the table from /workspace/fixtures/doc.pdf."}]
            },
            "verifier_metadata": {
                "task_id": "D_doc_1",
                "task_variant": "doc_v1",
                "family": "doc_extraction",
                "prompt_sha256": hashlib.sha256(b"Extract the table from /workspace/fixtures/doc.pdf.").hexdigest(),
                "task_package_sha256": doc_pkg["stat_task_package_sha256"],
            },
        },
    ]
    rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    image_map_path = tmp_path / "family_image_map.json"
    image_map_path.write_text(
        json.dumps(
            {
                "schema": "family_image_map/v1",
                "images": {
                    "doc_extraction": IMG_DOC,
                    "video_qa": IMG_DOC,
                    "multimodal_webpage": IMG_WEB,
                },
            }
        ),
        encoding="utf-8",
    )

    entry = tmp_path / "entry"
    overlay_path = tmp_path / "turn_limits.yaml"
    main(
        [
            "--variant-root",
            f"doc_v1={doc_root}",
            "--variant-root",
            f"vid_v2={vid_root}",
            "--rows-jsonl",
            str(rows_path),
            "--claw-eval-source",
            str(claw_src),
            "--image-map",
            str(image_map_path),
            "--entry",
            str(entry),
            "--turn-limits-overlay",
            str(overlay_path),
        ]
    )

    assert json.loads((entry / TASK_ORDER_FILE).read_text(encoding="utf-8")) == ["W_web_1", "SV_vid_1", "D_doc_1"]

    # Reordering alphabetically materialized Harbor rows restores the exact manifest order.
    alpha_jsonl = tmp_path / "tasks_alpha.jsonl"
    alpha_jsonl.write_text(
        "\n".join(
            json.dumps({"task_id": {"taskset": "claweval_train", "task_id": tid}})
            for tid in ["D_doc_1", "SV_vid_1", "W_web_1"]
        )
        + "\n",
        encoding="utf-8",
    )
    ordered_jsonl = tmp_path / "tasks_ordered.jsonl"
    assert reorder_materialized_rows(alpha_jsonl, entry / TASK_ORDER_FILE, ordered_jsonl) == 3
    emitted_ids = [json.loads(line)["task_id"]["task_id"] for line in ordered_jsonl.read_text().splitlines()]
    assert emitted_ids == ["W_web_1", "SV_vid_1", "D_doc_1"]

    for task_id, expected_image, expect_trusted_fixtures, expect_judge_mode in [
        ("D_doc_1", IMG_DOC, True, None),
        ("W_web_1", IMG_WEB, True, None),
        ("SV_vid_1", IMG_DOC, False, "zero"),
    ]:
        folder = entry / task_id
        loaded = load_task(folder)
        assert loaded.image == expected_image
        assert loaded.workdir == "/workspace"
        harbor_cfg = HarborEnvironmentServerConfig(
            host="127.0.0.1",
            port=8001,
            entrypoint="app.py",
            name="harbor_environment_server",
            agent_server={"type": "responses_api_agents", "name": "opencode_agent"},
            artifacts_dir=tmp_path,
        )
        harbor_srv = HarborEnvironmentServer.model_construct(config=harbor_cfg)
        mcp_servers = harbor_srv._task_mcp_servers(loaded)
        tool_accesses = harbor_srv._task_tool_accesses(loaded, mcp_servers)
        assert len(tool_accesses) == 1
        assert isinstance(tool_accesses[0], MCPToolAccess)
        assert tool_accesses[0].name == "claw"
        assert tool_accesses[0].required is True
        assert str(tool_accesses[0].connection.url) == "http://127.0.0.1:17654/mcp"
        assert harbor_srv._unreached_task_tools(loaded, mcp_servers, tool_accesses) == []
        step_artifacts = loaded.config.steps[0].artifacts
        assert len(step_artifacts) == 1
        assert step_artifacts[0].source == "/workspace"
        assert step_artifacts[0].exclude == ["./.claw_tools", "./fixtures"]

        td = TaskData.model_validate_json((folder / "task_data.json").read_text(encoding="utf-8"))
        assert td.judge_mode == expect_judge_mode

        toml_doc = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8"))
        assert toml_doc["environment"]["workdir"] == "/workspace"
        assert toml_doc["environment"]["env"]["CLAW_MEDIA_MAX_OUTPUT_BYTES"] == str(CLAW_MEDIA_OUTPUT_BYTES)
        assert str(CLAW_MEDIA_OUTPUT_BYTES) in (folder / "steps/solve/workdir/setup.sh").read_text(encoding="utf-8")

        step_verifier = toml_doc["steps"][0]["verifier"]
        if expect_judge_mode == "zero":
            assert step_verifier["env"] == {"CLAW_EVAL_JUDGE_MODE": "zero"}
            assert "environment_mode" not in step_verifier
        else:
            assert step_verifier["environment_mode"] == "separate"
            assert step_verifier["env"]["CLAW_EVAL_JUDGE_API_KEY"] == "${CLAW_EVAL_JUDGE_API_KEY}"

        assert (folder / "steps/solve/tests" / TRUSTED_FIXTURES_DIRNAME).is_dir() is expect_trusted_fixtures

        # Plain copies: fixtures must never share hard-link inodes with source packages.
        for f in (folder / "steps/solve/workdir/fixtures").rglob("*"):
            if f.is_file():
                assert f.stat().st_nlink == 1

    turn_overlay = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
    assert turn_overlay["opencode_agent"]["responses_api_agents"]["opencode_agent"]["task_max_policy_turns"] == {
        "W_web_1": 40
    }
    assert web_dir.is_dir() and vid_dir.is_dir()


def test_strict_row_validation_and_safety_guards(tmp_path: Path) -> None:
    claw_src = _make_claw_source(tmp_path)
    pkg_dir = _make_package(tmp_path / "root/v1", "T1", max_turns=40)
    pkg = read_package(pkg_dir, task_variant="v1")

    # Missing --turn-limits-overlay when a task has max_turns != 30 fails closed.
    with pytest.raises(ValueError, match="--turn-limits-overlay"):
        write_entry([pkg], tmp_path / "entry_fail", claw_eval_source=claw_src, default_image=IMG_DOC)

    # Refuses to wipe an unrelated non-empty directory.
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("important", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to replace non-empty directory"):
        write_entry(
            [pkg],
            unrelated,
            claw_eval_source=claw_src,
            default_image=IMG_DOC,
            turn_limits_overlay=tmp_path / "turns.yaml",
        )
    assert (unrelated / "keep.txt").read_text(encoding="utf-8") == "important"

    # Mismatched task_variant or family or task_package_sha256 is refused.
    bad_rows = tmp_path / "bad.jsonl"
    bad_rows.write_text(
        json.dumps(
            {
                "responses_create_params": {"input": [{"role": "user", "content": pkg["prompt"]}]},
                "verifier_metadata": {
                    "task_id": "T1",
                    "task_variant": "wrong_variant",
                    "family": "doc_extraction",
                    "prompt_sha256": pkg["prompt_sha256"],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="wrong_variant/T1"):
        main(
            [
                "--tasks-root",
                str(tmp_path / "root"),
                "--rows-jsonl",
                str(bad_rows),
                "--claw-eval-source",
                str(claw_src),
                "--docker-image",
                IMG_DOC,
                "--entry",
                str(tmp_path / "out_bad"),
            ]
        )


def test_stage_harbor_task_requires_image_for_judged_and_allows_dockerfile_for_zero_judge(tmp_path: Path) -> None:
    claw_src = _make_claw_source(tmp_path)
    pkg_dir = _make_package(tmp_path / "pkgs", "D_clean_1")
    pkg = read_package(pkg_dir, task_variant="v1")

    # Judged tasks (environment_mode = "separate") require a prebuilt image so Harbor's task loader accepts them.
    with pytest.raises(ValueError, match="require a prebuilt image"):
        stage_harbor_task(pkg, tmp_path / "staged_judged", claw_eval_source=claw_src)

    # Judge-free tasks may fall back to the clean Dockerfile.
    pkg_zero = {**pkg, "judge_mode": "zero"}
    dest = stage_harbor_task(pkg_zero, tmp_path / "staged_zero", claw_eval_source=claw_src)
    dockerfile = (dest / "environment/Dockerfile").read_text(encoding="utf-8")
    assert "FROM mcr.microsoft.com/playwright/python:v1.55.0-noble" in dockerfile
    assert "base64.b64decode" not in dockerfile
    parsed = HarborTaskConfig.model_validate(tomllib.loads((dest / "task.toml").read_text(encoding="utf-8")))
    assert parsed.steps[0].artifacts[0].source == "/workspace"


def test_read_package_rejects_escaping_symlink_and_entry_guards_and_order_cli(tmp_path: Path) -> None:
    claw_src = _make_claw_source(tmp_path)
    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")

    # Symlinked sandbox_files escaping task root must fail closed in read_package.
    bad_dir = _make_package(tmp_path / "pkgs", "D_sym_1")
    fixture = bad_dir / "fixtures/doc.pdf"
    fixture.unlink()
    fixture.symlink_to(secret)
    with pytest.raises(ValueError, match="escapes package"):
        read_package(bad_dir, task_variant="v1")

    # An unrelated custom directory containing dataset.toml (without .prepared.json) must NOT be replaced.
    good_dir = _make_package(tmp_path / "pkgs", "D_ok_1")
    pkg = read_package(good_dir, task_variant="v1")
    other_harbor = tmp_path / "other_harbor_dataset"
    other_harbor.mkdir()
    (other_harbor / "dataset.toml").write_text('[dataset]\nname = "other"\n', encoding="utf-8")
    (other_harbor / "precious_task").mkdir()
    with pytest.raises(ValueError, match="Refusing to replace non-empty directory"):
        write_entry([pkg], other_harbor, claw_eval_source=claw_src, default_image=IMG_DOC)
    assert (other_harbor / "precious_task").is_dir()

    # An existing empty custom directory gets seeded with dataset.toml/task_data.py/README.md.
    empty_entry = tmp_path / "empty_custom_entry"
    empty_entry.mkdir()
    write_entry([pkg], empty_entry, claw_eval_source=claw_src, default_image=IMG_DOC)
    assert (empty_entry / "dataset.toml").is_file()
    assert (empty_entry / "task_data.py").is_file()

    # Empty order list and --order-json without --reorder-rows both fail closed.
    empty_order = tmp_path / "empty_order.json"
    empty_order.write_text("[]", encoding="utf-8")
    alpha_jsonl = tmp_path / "tasks.jsonl"
    alpha_jsonl.write_text(json.dumps({"task_id": {"taskset": "claweval_train", "task_id": "D_ok_1"}}) + "\n")
    with pytest.raises(ValueError, match="non-empty JSON list"):
        reorder_materialized_rows(alpha_jsonl, empty_order, tmp_path / "out.jsonl")
    with pytest.raises(SystemExit):
        main(["--order-json", str(empty_order)])


def test_discover_packages_and_image_map_validation(tmp_path: Path) -> None:
    _make_package(tmp_path / "root" / "v1", "T1")
    found = discover_packages(tasks_root=tmp_path / "root")
    assert list(found) == [("v1", "T1")]

    bad_map = tmp_path / "bad.json"
    bad_map.write_text(json.dumps({"doc_extraction": "not an image!"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid image mapping"):
        load_image_map(bad_map)

    claw_src = _make_claw_source(tmp_path)
    pkg = read_package(tmp_path / "root/v1/T1", task_variant="v1")
    with pytest.raises(KeyError, match="not in --image-map"):
        write_entry([pkg], tmp_path / "out", claw_eval_source=claw_src, image_map={"other": IMG_DOC})


def test_upsampled_duplicate_rows_and_order_json(tmp_path: Path) -> None:
    claw_src = _make_claw_source(tmp_path)
    root = tmp_path / "root" / "v1"
    d_dir = _make_package(root, "D_doc_1", category="doc_extraction")
    v_dir = _make_package(root, "SV_vid_1", category="video_qa")
    d_pkg = read_package(d_dir, task_variant="v1")
    v_pkg = read_package(v_dir, task_variant="v1")

    def _row(pkg: dict[str, object], judge_mode: str | None = None) -> dict[str, object]:
        meta: dict[str, object] = {
            "task_id": pkg["task_id"],
            "task_variant": "v1",
            "family": pkg["family"],
            "prompt_sha256": pkg["prompt_sha256"],
            "task_package_sha256": pkg["task_package_sha256"],
        }
        if judge_mode is not None:
            meta["judge_mode"] = judge_mode
        return {
            "responses_create_params": {"input": [{"role": "user", "content": pkg["prompt"]}]},
            "verifier_metadata": meta,
        }

    # Upsampled manifest repeating SV_vid_1 twice.
    dup_rows = tmp_path / "dup_rows.jsonl"
    dup_rows.write_text(
        "\n".join(json.dumps(r) for r in [_row(v_pkg, "zero"), _row(d_pkg), _row(v_pkg, "zero")]) + "\n",
        encoding="utf-8",
    )

    # Without --allow-duplicate-rows, duplicates fail closed.
    with pytest.raises(ValueError, match="Duplicate task_id"):
        main(
            [
                "--tasks-root",
                str(tmp_path / "root"),
                "--rows-jsonl",
                str(dup_rows),
                "--claw-eval-source",
                str(claw_src),
                "--docker-image",
                IMG_DOC,
                "--entry",
                str(tmp_path / "entry_reject"),
            ]
        )

    # With --allow-duplicate-rows, unique tasks are staged once while task_order.json keeps all 3 rows.
    entry = tmp_path / "entry_upsampled"
    main(
        [
            "--tasks-root",
            str(tmp_path / "root"),
            "--rows-jsonl",
            str(dup_rows),
            "--allow-duplicate-rows",
            "--claw-eval-source",
            str(claw_src),
            "--docker-image",
            IMG_DOC,
            "--entry",
            str(entry),
        ]
    )
    assert json.loads((entry / TASK_ORDER_FILE).read_text(encoding="utf-8")) == ["SV_vid_1", "D_doc_1", "SV_vid_1"]
    assert (entry / "D_doc_1").is_dir() and (entry / "SV_vid_1").is_dir()

    # Conflicting duplicate metadata fails closed even with --allow-duplicate-rows.
    conflict_rows = tmp_path / "conflict_rows.jsonl"
    conflict_rows.write_text(
        "\n".join(json.dumps(r) for r in [_row(v_pkg, "zero"), _row(v_pkg, "none")]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicts with earlier metadata"):
        main(
            [
                "--tasks-root",
                str(tmp_path / "root"),
                "--rows-jsonl",
                str(conflict_rows),
                "--allow-duplicate-rows",
                "--claw-eval-source",
                str(claw_src),
                "--docker-image",
                IMG_DOC,
                "--entry",
                str(tmp_path / "entry_conflict"),
            ]
        )

    # --reorder-rows --order-json accepts an upsample_spec.json object with 'final_order'.
    alpha_jsonl = tmp_path / "tasks_alpha.jsonl"
    alpha_jsonl.write_text(
        "\n".join(
            json.dumps({"task_id": {"taskset": "claweval_train", "task_id": tid}}) for tid in ["D_doc_1", "SV_vid_1"]
        )
        + "\n",
        encoding="utf-8",
    )
    spec_json = tmp_path / "upsample_spec.json"
    spec_json.write_text(json.dumps({"final_order": ["SV_vid_1", "D_doc_1", "SV_vid_1"]}), encoding="utf-8")
    out_jsonl = tmp_path / "train_upsampled.jsonl"
    main(["--reorder-rows", str(alpha_jsonl), str(out_jsonl), "--order-json", str(spec_json)])
    assert [json.loads(line)["task_id"]["task_id"] for line in out_jsonl.read_text().splitlines()] == [
        "SV_vid_1",
        "D_doc_1",
        "SV_vid_1",
    ]
