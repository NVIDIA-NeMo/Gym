# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalog checks for portable tasksets and the manifest command."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from nemo_gym.cli.env import _catalog_payload, _inspect_usage
from nemo_gym.cli.main import main
from nemo_gym.data.tasks.harbor.dataset_config import TASKSET_FILE
from nemo_gym.data.tasks.harbor.parameterized import render_template_folder
from nemo_gym.environment.registry import discover_environment_catalog
from nemo_gym.environment.taskset import read_taskset


ROOT = Path(__file__).resolve().parents[3]
# Existing entries can migrate independently. A local pull is data, so only consider tracked files.
UNMIGRATED = {
    "agentic_vbench",
    "agentic_vbench_train",
    "shellbench",
    "skillsbench",
    "skillsbench_no_skill",
    "swe_interact",
    "terminal_bench_4",
    "terminal_bench_science",
}


def test_committed_harbor_entries_have_unique_taskset_manifests() -> None:
    paths = subprocess.check_output(["git", "ls-files", "-z", "environments/harbor/"], cwd=ROOT, text=True).split("\0")
    entries = {Path(path).parts[2] for path in paths if len(Path(path).parts) >= 4}
    folders = {ROOT / path for path in paths if Path(path).name == TASKSET_FILE}
    assert entries - {path.parent.name for path in folders} == UNMIGRATED, (
        "Add taskset.yaml for a new entry and remove migrated entries from UNMIGRATED"
    )
    names = {}
    for path in sorted(folders):
        manifest = read_taskset(path.parent)
        if "/" not in manifest.name:
            assert path.parent.name == manifest.name
        assert len(path.relative_to(ROOT).parts) == 4
        assert manifest.name not in names, f"{path} and {names[manifest.name]} share {manifest.name}"
        names[manifest.name] = path


@pytest.fixture
def training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "converted"
    folder.mkdir()
    (folder / "dataset.toml").write_text(
        '[dataset]\nname = "local/wordle"\n[gym]\ntype = "train"\nlicense = "Apache 2.0"\n'
    )
    source = ROOT / "environments/wordle/manifest.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gym",
            "dataset",
            "manifest",
            str(folder),
            "--from-manifest",
            str(source),
            "--name",
            "games/wordle",
            "--version",
            "1.0.0",
            "--data-access",
            "internal",
            "--intended-use",
            "training",
            "--source-revision",
            "sha256:" + "a" * 64,
        ],
    )
    main()
    return folder


def test_convert_training_manifest_once_and_move_it(
    training: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = training / TASKSET_FILE
    before = path.read_bytes()
    source = yaml.safe_load((ROOT / "environments/wordle/manifest.yaml").read_text())
    fields = yaml.safe_load(before)
    for key in ("maintainers", "capabilities", "domains", "licensing", "requirements"):
        assert fields[key] == source[key]
    assert not {"agent_server", "config_path", "datasets", "resources_server"} & fields.keys()
    with pytest.raises(SystemExit, match="2"):
        main()
    assert path.read_bytes() == before
    moved = shutil.copytree(training, tmp_path / "tasksets/games/wordle")
    monkeypatch.setattr(sys, "argv", ["gym", "dataset", "manifest", str(moved)])
    main()
    manifest = read_taskset(moved)
    assert (manifest.name, manifest.version) == ("games/wordle", "1.0.0")
    assert manifest.intended_use == "training" and manifest.data_access == "internal"


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("name", "../escape"),
        ("name", "suite//bad"),
        ("version", "latest"),
        ("capabilities", ["not-a-skill"]),
        ("domains", ["not-a-domain"]),
        ("maintainers", []),
        ("requirements", {"gpu": False}),
        ("licensing", "invalid-license"),
        ("source_revision", "main"),
        ("data_access", None),
        ("intended_use", "unspecified"),
        ("config_path", "../../other.yaml"),
    ],
)
def test_bad_metadata(training: Path, field: str, bad: object) -> None:
    path = training / TASKSET_FILE
    fields = yaml.safe_load(path.read_text())
    fields[field] = bad
    path.write_text(yaml.safe_dump(fields))
    with pytest.raises(ValueError, match=field):
        read_taskset(training)


def test_training_split_conflicts_with_evaluation_only(training: Path) -> None:
    path = training / TASKSET_FILE
    fields = yaml.safe_load(path.read_text())
    fields.update(intended_use="evaluation", primary_metric="mean/reward")
    path.write_text(yaml.safe_dump(fields))
    with pytest.raises(ValueError, match="evaluation-only"):
        read_taskset(training)


@pytest.mark.parametrize("source", ["harbor:org/demo", "harbor:org/demo@latest", "harbor:org/demo@sha256:bad"])
def test_moving_or_malformed_source_is_refused(training: Path, source: str) -> None:
    (training / "dataset.toml").write_text(f'[gym]\nsource = "{source}"\n')
    with pytest.raises(ValueError, match="source"):
        read_taskset(training)


def test_check_source_without_downloading_tasks(tmp_path: Path) -> None:
    folder = tmp_path
    for name in ("dataset.toml", TASKSET_FILE):
        shutil.copyfile(ROOT / "environments/harbor/terminal_bench_2_1" / name, folder / name)
    assert read_taskset(folder).name == "terminal_bench_2_1"
    (folder / "dataset.toml").write_text('[dataset]\nname = "bare"\n')
    with pytest.raises(ValueError, match="org/name"):
        read_taskset(folder)
    (folder / "dataset.toml").unlink()
    with pytest.raises(ValueError, match="source_revision"):
        read_taskset(folder)


def test_list_during_and_after_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = "terminal_bench_2_1"
    entry = tmp_path / "environments/harbor" / name
    entry.mkdir(parents=True)
    for file in (TASKSET_FILE, "dataset.toml"):
        shutil.copyfile(ROOT / "environments/harbor" / name / file, entry / file)
    benchmark = tmp_path / "benchmarks" / name
    benchmark.mkdir(parents=True)
    manifest = benchmark / "manifest.yaml"
    shutil.copyfile(ROOT / "benchmarks" / name / "manifest.yaml", manifest)
    (benchmark / "terminus_2.yaml").write_text("{}")
    monkeypatch.setattr("nemo_gym.environment.registry.component_search_roots", lambda: [tmp_path])
    (both,) = discover_environment_catalog()
    assert both.manifest_path == manifest and both.taskset_path == entry / TASKSET_FILE
    assert _catalog_payload(both)["taskset_version"] == "2.1.0"
    assert "--benchmark" in _inspect_usage(name, both)
    shutil.rmtree(benchmark)
    (standalone,) = discover_environment_catalog()
    assert standalone.name == name and standalone.kind == "benchmark"
    assert _catalog_payload(standalone)["config_path"] is None
    assert _inspect_usage(name, standalone).startswith(f"gym eval run {name} --agent")


def test_mismatched_dataset_license(training: Path) -> None:
    (training / "dataset.toml").write_text('[gym]\nlicense = "MIT"\n')
    with pytest.raises(ValueError, match="licensing: MIT"):
        read_taskset(training)


def test_duplicate_access_label_is_rejected(training: Path) -> None:
    with (training / TASKSET_FILE).open("a") as stream:
        stream.write("data_access: public\n")
    with pytest.raises(ValueError, match="duplicate field"):
        read_taskset(training)


def test_catalog_fields_stay_out_of_individual_tasks(training: Path, tmp_path: Path) -> None:
    template = shutil.copytree(ROOT / "environments/hello_parameterized_tasks", tmp_path / "template")
    shutil.copyfile(training / TASKSET_FILE, template / TASKSET_FILE)
    rendered = render_template_folder(template, tmp_path / "rendered")
    assert (rendered / "addition/task.toml").is_file()
    assert not list(rendered.rglob(TASKSET_FILE))
