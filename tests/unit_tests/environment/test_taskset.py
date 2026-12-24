# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalog checks for portable tasksets and the taskset command."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from nemo_gym.cli.env import _catalog_payload, _inspect_usage
from nemo_gym.cli.main import main
from nemo_gym.config.global_config import GlobalConfigDictParser
from nemo_gym.data.dataset_preparation import TrainDataProcessor, TrainDataProcessorConfig
from nemo_gym.data.tasks.harbor.dataset_config import TASKSET_FILE
from nemo_gym.data.tasks.harbor.entries import entry_target
from nemo_gym.data.tasks.harbor.parameterized import render_template_folder
from nemo_gym.data.tasks.harbor.prepare import prepare_target, resolve_agent, write_run_configs
from nemo_gym.data.tasks.harbor.taskset import read_taskset
from nemo_gym.environment.registry import RegistryError, discover_environment_catalog
from nemo_gym.environment.taskset import create_taskset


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
    paths = subprocess.check_output(["git", "ls-files", "-z", "environments/"], cwd=ROOT, text=True).split("\0")
    entries = {
        Path(path).parts[2] for path in paths if path.startswith("environments/harbor/") and len(Path(path).parts) >= 4
    }
    folders = {ROOT / path for path in paths if Path(path).name == TASKSET_FILE}
    assert entries - {path.parent.name for path in folders} <= UNMIGRATED, (
        "Add taskset.yaml for a new entry and remove migrated entries from UNMIGRATED"
    )
    names = {}
    for path in sorted(folders):
        manifest = read_taskset(path.parent)
        if "/" not in manifest.name:
            assert path.parent.name == manifest.name
        assert len(path.relative_to(ROOT).parts) == (4 if path.relative_to(ROOT).parts[1] == "harbor" else 3)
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
            "taskset",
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
    monkeypatch.setattr(sys, "argv", ["gym", "dataset", "taskset", str(moved)])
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


@pytest.mark.parametrize("absolute", [False, True])
def test_list_during_and_after_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute: bool) -> None:
    name = "terminal_bench_2_1"
    entry = tmp_path / "environments/harbor" / name
    entry.mkdir(parents=True)
    for file in (TASKSET_FILE, "dataset.toml"):
        shutil.copyfile(ROOT / "environments/harbor" / name / file, entry / file)
    benchmark = tmp_path / "benchmarks" / name
    benchmark.mkdir(parents=True)
    manifest = benchmark / "manifest.yaml"
    shutil.copyfile(ROOT / "benchmarks" / name / "manifest.yaml", manifest)
    if absolute:
        fields = yaml.safe_load(manifest.read_text())
        fields["harbor_target"] = str(entry.resolve())
        manifest.write_text(yaml.safe_dump(fields))
    (benchmark / "terminus_2.yaml").write_text("{}")
    monkeypatch.setattr("nemo_gym.environment.registry.component_search_roots", lambda: [tmp_path])
    (both,) = discover_environment_catalog()
    assert both.manifest_path == manifest and both.taskset_path == entry / TASKSET_FILE
    assert _catalog_payload(both)["taskset_version"] == "2.1.0"
    assert "--benchmark" in _inspect_usage(name, both)
    path = entry / TASKSET_FILE
    correct = path.read_text()
    path.write_text(correct.replace("name: terminal_bench_2_1", "name: terminal-bench/2.1"))
    with pytest.raises(RegistryError, match="must keep benchmark name 'terminal_bench_2_1'"):
        discover_environment_catalog()
    path.write_text(correct)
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


@pytest.mark.usefixtures("fake_registry")
def test_authored_entry_uses_catalog_name_and_preserves_source_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: Path
) -> None:
    folder = shutil.copytree(ROOT / "environments/hello_dataset", tmp_path / "environments/converted")
    shutil.copyfile(training / TASKSET_FILE, folder / TASKSET_FILE)
    (folder / "dataset.toml").write_text('[gym]\nname = "training_split"\ntype = "train"\nlicense = "Apache 2.0"\n')
    monkeypatch.setattr("nemo_gym.environment.registry.component_search_roots", lambda: [tmp_path])
    (entry,) = discover_environment_catalog()
    assert entry.name == "games/wordle"
    assert entry.harbor_target == str(folder.resolve())
    prepared = prepare_target(entry.harbor_target, output_root=tmp_path / "out")
    assert prepared.taskset == entry.name and prepared.output_dir == tmp_path / "out/games/wordle"
    rows = [json.loads(line) for line in prepared.rows_path.read_text().splitlines()]
    assert {row["task_id"]["taskset"] for row in rows} == {entry.name}
    assert {row["task_source"] for row in rows} == {"training_split"}
    path, _ = write_run_configs(prepared, resolve_agent("hermes_agent"), sandbox=None, benchmark_run=False)
    config = yaml.safe_load(path.read_text())
    assert list(config["environment_server_routes"]) == [entry.name]

    fields = yaml.safe_load((folder / TASKSET_FILE).read_text())
    fields["capabilities"] = ["typo"]
    (folder / TASKSET_FILE).write_text(yaml.safe_dump(fields))
    with pytest.raises(RegistryError, match="typo"):
        discover_environment_catalog()
    with pytest.raises(ValueError, match="typo"):
        prepare_target(str(folder), output_root=tmp_path / "out")


@pytest.mark.parametrize(
    ("kind", "use", "table", "message"),
    [
        ("benchmark", "training", "", "benchmark must allow evaluation"),
        ("environment", "training", "", "Training-only"),
        ("environment", "training", 'type = "benchmark"', "Training-only"),
        ("environment", "evaluation", 'license = "Apache 2.0"', "validation"),
        ("benchmark", "both", 'type = "train"\nlicense = "Apache 2.0"', "cannot use split"),
    ],
)
def test_use_matches_kind_and_effective_split(training: Path, kind: str, use: str, table: str, message: str) -> None:
    path = training / TASKSET_FILE
    fields = yaml.safe_load(path.read_text())
    fields.update(kind=kind, intended_use=use, primary_metric="mean/reward")
    path.write_text(yaml.safe_dump(fields))
    (training / "dataset.toml").write_text(f"[gym]\n{table}\n")
    with pytest.raises(ValueError, match=message):
        read_taskset(training)


def test_conversion_preserves_benchmark_overlaps(tmp_path: Path) -> None:
    source = tmp_path / "manifest.yaml"
    fields = yaml.safe_load((ROOT / "environments/wordle/manifest.yaml").read_text())
    fields["overlaps_with"] = ["held_out_wordle"]
    source.write_text(yaml.safe_dump(fields))
    (tmp_path / "dataset.toml").write_text('[gym]\ntype = "train"\nlicense = "Apache 2.0"\n')
    create_taskset(
        tmp_path,
        source,
        version="1.0",
        data_access="internal",
        intended_use="training",
        source_revision="a" * 40,
    )
    assert read_taskset(tmp_path).overlaps_with == ["held_out_wordle"]


@pytest.mark.parametrize("with_metadata", [True, False])
def test_catalog_only_lists_the_visible_harbor_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: Path, with_metadata: bool
) -> None:
    roots = [tmp_path / "custom", tmp_path / "builtin"]
    for root in roots:
        folder = shutil.copytree(training, root / "environments/harbor/converted")
        path = folder / TASKSET_FILE
        path.write_text(path.read_text().replace("games/wordle", f"suite/{root.name}"))
    if not with_metadata:
        (roots[0] / "environments/harbor/converted" / TASKSET_FILE).unlink()
    monkeypatch.setattr("nemo_gym.environment.registry.component_search_roots", lambda: roots)
    monkeypatch.setattr("nemo_gym.data.tasks.harbor.entries._roots", lambda: roots)
    entries = discover_environment_catalog()
    assert [e.name for e in entries] == (["suite/custom"] if with_metadata else [])
    for entry in entries:
        assert entry_target(entry.harbor_target).folder == entry.path.resolve()


@pytest.mark.usefixtures("fake_registry")
def test_nested_taskset_name_survives_collation(tmp_path: Path, training: Path) -> None:
    folder = shutil.copytree(ROOT / "environments/hello_dataset", tmp_path / "tasks")
    for filename in ("dataset.toml", TASKSET_FILE):
        shutil.copyfile(training / filename, folder / filename)
    prepared = prepare_target(str(folder), output_root=tmp_path / "out")
    _, paths = write_run_configs(prepared, resolve_agent("harbor_oracle_agent"), sandbox=None, benchmark_run=False)
    merged = OmegaConf.merge(*(OmegaConf.load(p) for p in paths), {"results_dir": str(tmp_path)})
    config = GlobalConfigDictParser().parse_no_environment(merged)
    processor = TrainDataProcessor()
    settings = TrainDataProcessorConfig(output_dirpath=str(tmp_path / "out"), mode="train_preparation")
    instances = processor.load_and_validate_server_instance_configs(settings, config)
    out = tmp_path / "prepared"
    files = processor._collate_samples_single_type("train", instances * 4, output_dir=out)
    assert len(set(files)) == len(files) == 4
    for path in files:
        assert path.parent == out
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert {row["task_id"]["taskset"] for row in rows} == {"games/wordle"}
        assert {row["task_source"] for row in rows} == {"games/wordle"}
