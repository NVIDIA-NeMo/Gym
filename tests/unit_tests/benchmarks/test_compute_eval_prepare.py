# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""benchmarks/compute_eval/prepare.py: the helpers around compute-eval's exporter.

Needs compute-eval, which Gym's own environment does not have, so CI skips this file. Run it with:
`uv run --extra dev --with 'nvidia-compute-eval[eval]==2026.3' pytest <this file>`.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


pytest.importorskip("compute_eval")

from benchmarks.compute_eval import prepare  # noqa: E402


def make_task(dataset_dir: Path, name: str) -> Path:
    task_dir = dataset_dir / name
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text("[task]\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\necho graded\n", encoding="utf-8")
    return task_dir


def test_clear_task_folders_keeps_the_committed_files(tmp_path: Path) -> None:
    (tmp_path / "dataset.toml").write_text("", encoding="utf-8")
    (tmp_path / "harbor_sandbox.yaml").write_text("", encoding="utf-8")
    make_task(tmp_path, "CUDA-0")
    make_task(tmp_path, "CUDA-1")

    prepare.clear_task_folders(tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["dataset.toml", "harbor_sandbox.yaml"]


def test_clear_task_folders_removes_a_folder_an_interrupted_run_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prepare, "DATASET_DIR", tmp_path)
    leftover = make_task(tmp_path, "CUDA-0")
    (leftover / "task.toml").unlink()

    prepare.clear_task_folders(tmp_path)

    assert not leftover.exists()


def test_clear_task_folders_deletes_nothing_from_a_shared_folder_that_holds_other_data(tmp_path: Path) -> None:
    task = make_task(tmp_path, "CUDA-0")
    other = tmp_path / "someone_elses_cache"
    other.mkdir()

    with pytest.raises(ValueError, match="someone_elses_cache"):
        prepare.clear_task_folders(tmp_path)

    assert task.is_dir() and other.is_dir()


def test_prepare_writes_the_tasks_and_dataset_file_into_a_shared_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: dict = {}
    opened: dict = {}

    def write_dataset(selected: list, scratch: Path, options: object) -> list[Path]:
        written["options"] = options
        return [make_task(scratch, "CUDA-0")]

    def open_problem_datapack(release: str, source: object, **kwargs: object) -> FakeDatapack:
        opened.update(kwargs, release=release)
        return FakeDatapack()

    monkeypatch.setattr(prepare, "open_problem_datapack", open_problem_datapack)
    monkeypatch.setattr(prepare, "select_problems", lambda problems, **kwargs: problems)
    monkeypatch.setattr(prepare, "write_dataset", write_dataset)
    dataset_dir = tmp_path / "shared" / "compute_eval"
    rows_path = tmp_path / "tasks.jsonl"

    # `gym eval prepare` passes prepare_script_args as plain strings.
    prepare.prepare(image="grader@sha256:0", dataset_dir=str(dataset_dir), rows_path=rows_path)

    assert (dataset_dir / "CUDA-0" / "task.toml").is_file()
    assert (dataset_dir / "dataset.toml").read_bytes() == (prepare.DATASET_DIR / "dataset.toml").read_bytes()
    assert prepare.is_prepared_data_current(rows_path)
    # The problems come from the pinned revision, and each task records the release and selection it came from.
    assert opened["release"] == prepare.DEFAULT_RELEASE
    assert opened["hf_revision"] == prepare.DATASET_REVISION
    assert opened["strict_default"] is True
    assert written["options"].release == prepare.DEFAULT_RELEASE
    assert written["options"].selection == "default"


def test_prepare_refuses_the_internal_release(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="internal"):
        prepare.prepare(image="grader@sha256:0", release="internal", dataset_dir=tmp_path / "compute_eval")


class FakeDatapack:
    selection = SimpleNamespace(kind="default")

    def __enter__(self) -> "FakeDatapack":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read_items(self) -> list[str]:
        return ["problem"]


def test_wrap_test_script_puts_verify_in_front_of_the_grader(tmp_path: Path) -> None:
    task_dir = make_task(tmp_path, "CUDA-0")

    prepare.wrap_test_script(task_dir)

    tests_dir = task_dir / "tests"
    assert (tests_dir / "grade.sh").read_text(encoding="utf-8") == "#!/bin/bash\necho graded\n"
    assert (tests_dir / "verify.py").read_bytes() == prepare.VERIFY_SCRIPT.read_bytes()
    test_sh = tests_dir / "test.sh"
    assert test_sh.read_text(encoding="utf-8") == prepare.TEST_SH
    assert "/tests/verify.py" in prepare.TEST_SH
    assert test_sh.stat().st_mode & 0o111


def test_gpu_info_reads_the_capability_of_the_target_gpus() -> None:
    gpu = prepare.gpu_info("9.0", True)

    assert gpu.compute_capability == (9, 0)
    assert gpu.is_datacenter_gpu


def test_gpu_info_is_none_when_every_problem_is_exported() -> None:
    assert prepare.gpu_info(None, False) is None


@pytest.mark.parametrize(("capability", "datacenter"), [("h100", True), (None, True)])
def test_gpu_info_refuses_settings_it_cannot_read(capability: str | None, datacenter: bool) -> None:
    with pytest.raises(ValueError, match="gpu_compute_capability"):
        prepare.gpu_info(capability, datacenter)


def test_the_rows_file_lists_the_exported_task_folders(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    rows_path = tmp_path / "data" / "tasks.jsonl"
    task_dirs = [make_task(dataset_dir, "CUDA-1"), make_task(dataset_dir, "CUDA-0")]

    prepare.write_rows(task_dirs, rows_path)

    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"task_id": name, "task_dir": str(dataset_dir / name)} for name in ("CUDA-0", "CUDA-1")]
    assert prepare.is_prepared_data_current(rows_path)


def test_a_rows_file_is_stale_once_a_listed_task_folder_is_gone(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    rows_path = tmp_path / "tasks.jsonl"
    task_dirs = [make_task(dataset_dir, "CUDA-0"), make_task(dataset_dir, "CUDA-1")]
    prepare.write_rows(task_dirs, rows_path)

    prepare.clear_task_folders(dataset_dir)

    assert not prepare.is_prepared_data_current(rows_path)


def test_an_empty_rows_file_is_never_current(tmp_path: Path) -> None:
    rows_path = tmp_path / "tasks.jsonl"
    prepare.write_rows([], rows_path)

    assert not prepare.is_prepared_data_current(rows_path)
