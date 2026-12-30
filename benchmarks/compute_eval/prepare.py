# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export ComputeEval problems as Harbor task folders for Gym's harbor environment server.

compute-eval owns the task shape: its exporter (compute_eval.harbor.export) writes single-step, self-grading
tasks whose tests/test.sh runs compute-eval's own grader in a separate GPU verifier sandbox. This script only
picks the release, the problems and the image, and writes the folders into environments/harbor/compute_eval/,
next to the committed dataset.toml, so `gym eval run compute_eval` and `gym dataset validate compute_eval`
resolve to them.

The compute-eval version comes from this folder's pyproject.toml. The grader's code travels in each task's tests/
folder, which is only uploaded at verify time. The image (docker/Dockerfile.eval --target grader) only holds the
third-party packages the grader imports.

Two things are added to what the exporter writes. Each task's tests/test.sh becomes a wrapper (verify.py, next
to this file) that exits 75 with no reward when the verifier sandbox has no usable GPU or the grader skips the
problem, so Gym masks those rollouts instead of scoring them 0. And the problems are downloaded at a pinned
revision of the Hugging Face dataset, so a later dataset release changes nothing here.

The exporter's tasks ask for no network. Gym sets the network in the deployment config and refuses a task that
restricts the agent's phase, so this script exports them without that setting.

    uv run --project benchmarks/compute_eval python benchmarks/compute_eval/prepare.py --image <grader image>

`gym eval prepare` runs the same export through prepare.yaml, next to this file. It calls prepare() in this
folder's locked environment and expects the rows file back, which lists the task folders that were written.
"""

import argparse
import json
import logging
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from compute_eval.data.data_model import INTERNAL_RELEASE, validate_release_name
from compute_eval.data.data_pack import open_problem_datapack
from compute_eval.harbor.export import TaskOptions, select_problems, write_dataset
from compute_eval.utils.eval_utils import GpuInfo, parse_semver


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "environments" / "harbor" / "compute_eval"
DATASET_FILE = "dataset.toml"
# What `gym eval prepare` checks for: one row per exported task folder. The run itself reads the task folders.
ROWS_PATH = Path(__file__).resolve().parent / "data" / "tasks.jsonl"
DEFAULT_RELEASE = "2026-2"
# The revision of nvidia/compute-eval on Hugging Face the problems are downloaded at ("Release 2026.3"). It holds
# every release up to 2026-3. Move it to pick up a newer release (see README.md).
DATASET_REVISION = "aa0a36ec78820e7d1574b7ec8a21551f39ee5753"
VERIFY_SCRIPT = Path(__file__).resolve().parent / "verify.py"
GRADER_PYTHON = "/opt/grader-venv/bin/python"
TEST_SH = f"""#!/bin/bash
# Runs compute-eval's grader (grade.sh) through verify.py, which exits 75 with no reward when this sandbox has no
# usable GPU or cannot run the problem.
exec {GRADER_PYTHON} /tests/{VERIFY_SCRIPT.name}
"""

LOGGER = logging.getLogger(__name__)


def clear_task_folders(dataset_dir: Path) -> None:
    """Remove task folders from an earlier export, so a narrower selection leaves no stale tasks behind.

    Every folder in the committed dataset folder is a task folder (the committed configs are plain files). So a
    folder that an interrupted run left half-removed goes too, and the next export never moves a task into a
    leftover folder. Another dataset_dir is the caller's folder: there a folder that is not a task folder stops the
    export instead, so a wrong path never deletes unrelated data.
    """
    folders = [path for path in dataset_dir.iterdir() if path.is_dir()]
    if dataset_dir != DATASET_DIR:
        foreign = sorted(path.name for path in folders if not (path / "task.toml").is_file())
        if foreign:
            raise ValueError(
                f"{dataset_dir} holds folders that are not ComputeEval task folders ({', '.join(foreign[:5])}). "
                "Pass a dataset_dir that is used for nothing else."
            )
    for path in folders:
        shutil.rmtree(path)


def wrap_test_script(task_dir: Path) -> None:
    """Put verify.py in front of the exporter's test.sh, which stays as grade.sh."""
    tests_dir = task_dir / "tests"
    test_sh = tests_dir / "test.sh"
    test_sh.rename(tests_dir / "grade.sh")
    shutil.copyfile(VERIFY_SCRIPT, tests_dir / VERIFY_SCRIPT.name)
    test_sh.write_text(TEST_SH, encoding="utf-8")
    test_sh.chmod(0o755)


def gpu_info(gpu_compute_capability: str | None, datacenter_gpu: bool) -> GpuInfo | None:
    """The GPUs the tasks will run on, or None to export every problem."""
    if gpu_compute_capability is None:
        if datacenter_gpu:
            raise ValueError("datacenter_gpu needs gpu_compute_capability")
        return None
    capability = parse_semver(str(gpu_compute_capability))
    if capability is None:
        raise ValueError(f"gpu_compute_capability must look like 9.0, got {gpu_compute_capability!r}")
    return GpuInfo(num_gpus=1, compute_capability=capability[:2], is_datacenter_gpu=datacenter_gpu)


def write_rows(task_dirs: list[Path], rows_path: Path) -> None:
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps({"task_id": task_dir.name, "task_dir": str(task_dir)}) for task_dir in sorted(task_dirs)]
    rows_path.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")


def is_prepared_data_current(rows_path: Path) -> bool:
    """Whether every task folder the rows file lists is still on disk, in whichever dataset_dir it was written to.

    Gym passes only the rows file, not the prepare_script_args, so a changed image or release is not seen here.
    """
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line]
    return bool(rows) and all((Path(row["task_dir"]) / "task.toml").is_file() for row in rows)


def prepare(
    *,
    image: str,
    release: str = DEFAULT_RELEASE,
    task_ids: list[str] | None = None,
    groups: list[str] | None = None,
    all_groups: bool = False,
    gpu_compute_capability: str | None = None,
    datacenter_gpu: bool = False,
    time_solutions: bool = True,
    dataset_dir: Path | str = DATASET_DIR,
    rows_path: Path = ROWS_PATH,
) -> Path:
    """Write the task folders into dataset_dir and return the rows file that lists them.

    dataset_dir defaults to the committed dataset folder. A launcher that installs Gym into a new folder for every
    job passes a fixed shared folder named compute_eval instead and runs that path, so a later job can resume the
    run: Gym refuses to resume when the task folder path changed. dataset.toml is copied there with the tasks.
    """
    dataset_dir = Path(dataset_dir).expanduser().resolve()
    gpu = gpu_info(gpu_compute_capability, datacenter_gpu)
    if validate_release_name(release) == INTERNAL_RELEASE:
        raise ValueError("release internal is the unreleased authoring set; export a published release")
    # A release's default selection is the set its scores are reported on: every problem for 2026-2, a subset for
    # 2026-3. strict_default stops the export when this compute-eval version cannot read that selection, instead
    # of exporting every problem.
    with open_problem_datapack(
        release, None, hf_revision=DATASET_REVISION, include=groups, all_groups=all_groups, strict_default=True
    ) as datapack:
        problems = list(datapack.read_items())
        selection = datapack.selection.kind
    selected = select_problems(problems, task_ids=task_ids or (), gpu=gpu)
    options = TaskOptions(image=image, restrict_network=False, release=release, selection=selection)
    if not time_solutions:
        options = replace(options, profile_mode=None)
    # The exporter only writes into an empty folder, and dataset_dir holds the committed configs. So export to a
    # scratch folder next to it and move the task folders in.
    dataset_dir.mkdir(parents=True, exist_ok=True)
    if dataset_dir != DATASET_DIR:
        shutil.copyfile(DATASET_DIR / DATASET_FILE, dataset_dir / DATASET_FILE)
    with tempfile.TemporaryDirectory(dir=dataset_dir.parent) as scratch:
        exported = write_dataset(selected, Path(scratch), options)
        for task_dir in exported:
            wrap_test_script(task_dir)
        clear_task_folders(dataset_dir)
        task_dirs = [Path(shutil.move(task_dir, dataset_dir / task_dir.name)) for task_dir in exported]
    write_rows(task_dirs, rows_path)
    LOGGER.info("Wrote %d of %d compute-eval %s tasks to %s", len(task_dirs), len(problems), release, dataset_dir)
    return rows_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--image",
        required=True,
        help="Image the agent works in and the grader runs in, built from this compute-eval version "
        "(docker/Dockerfile.eval --target grader). Pin a published image by digest.",
    )
    parser.add_argument(
        "--release",
        default=DEFAULT_RELEASE,
        help="The published release to export, such as 2026-2 or 2026-3. It must exist at DATASET_REVISION.",
    )
    parser.add_argument("--task-id", action="append", help="Only export this task id. Repeat for several.")
    parser.add_argument("--group", action="append", help="Only export this group. Repeat for several.")
    parser.add_argument(
        "--all-groups",
        action="store_true",
        help="Export every problem in the release, instead of its default selection.",
    )
    parser.add_argument(
        "--gpu-compute-capability",
        help="Compute capability of the GPUs the tasks will run on, such as 9.0 for H100. Problems compute-eval "
        "would skip there are left out, so they are never graded as skipped. Omit to export every problem.",
    )
    parser.add_argument(
        "--datacenter-gpu",
        action="store_true",
        help="Those GPUs are datacenter GPUs. Goes with --gpu-compute-capability.",
    )
    parser.add_argument(
        "--no-timing",
        action="store_true",
        help="Grade pass or fail only. Not for 2026-3, whose problems with a required speedup then always get "
        "reward 0. By default the grader also times the solution against the baseline for "
        "problems with a benchmark command, which makes grading slower.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Folder to write the task folders into, named compute_eval and used for nothing else. Defaults to the "
        "committed dataset folder. Pass a fixed shared folder when each job gets a new Gym checkout.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        gpu_info(args.gpu_compute_capability, args.datacenter_gpu)
    except ValueError as error:
        parser.error(str(error))
    prepare(
        image=args.image,
        release=args.release,
        task_ids=args.task_id,
        groups=args.group,
        all_groups=args.all_groups,
        gpu_compute_capability=args.gpu_compute_capability,
        datacenter_gpu=args.datacenter_gpu,
        time_solutions=not args.no_timing,
        dataset_dir=args.dataset_dir,
    )


if __name__ == "__main__":
    main()
