# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a worker does around a task load: the package import is seeded, and a lock it cannot open is not the
task's failure."""

import json
import shutil
import subprocess
from pathlib import Path

from environment_servers.inspect.tests.conftest import requires_worker, worker_python


SITE = Path(__file__).parent / "fixtures" / "site_with_extra"

# A package that draws random numbers when it is imported and builds its samples from them.
DRAWS_AT_IMPORT = """
import random

from inspect_ai import Task, task
from inspect_ai.dataset import Sample

ORDER = random.sample(range(1000), 4)


@task
def drawn() -> Task:
    return Task(dataset=[Sample(id=f"q{number}", input=str(number), target="2") for number in ORDER])
"""

# The steps of a worker's load, in its order, in a process of its own.
LOADS_AS_A_WORKER = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from inspect_worker.task_loading import import_task_package, listable_samples, load_task, task_load_lock

spec = json.loads(sys.argv[3])
import_task_package(spec, seed=0)
with task_load_lock(spec):
    samples = listable_samples(load_task(spec, seed=0))
print(json.dumps([sample.id for sample in samples]))
"""


def _load(site: Path, spec: dict, environment: dict[str, str] | None = None) -> list[str]:
    done = subprocess.run(
        [str(worker_python()), "-c", LOADS_AS_A_WORKER, str(site), str(Path(__file__).parents[1]), json.dumps(spec)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
        env=environment,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _site_with_a_package_that_draws(tmp_path: Path) -> Path:
    # Inspect registers a task under its package's name only for a package in a site-packages folder.
    site = tmp_path / "site-packages"
    shutil.copytree(SITE, site)
    folder = site / "fixture_evals" / "drawn"
    folder.mkdir()
    (folder / "__init__.py").write_text("")
    (folder / "tasks.py").write_text(DRAWS_AT_IMPORT)
    with (site / "fixture_evals" / "_registry.py").open("a") as registry:
        registry.write("from .drawn.tasks import drawn  # noqa: F401\n")
    return site


@requires_worker
def test_a_package_that_draws_random_numbers_at_import_builds_the_same_samples_in_every_worker(tmp_path: Path):
    site = _site_with_a_package_that_draws(tmp_path)
    spec = {"kind": "package", "package": "fixture_evals", "name": "drawn", "task_args": {}}

    first, second = _load(site, spec), _load(site, spec)

    # Two workers are two processes: the samples a row names must be the ones the next worker loads.
    assert len(first) == 4
    assert first == second


@requires_worker
def test_a_load_lock_folder_that_cannot_be_used_does_not_fail_the_task(tmp_path: Path):
    import os

    site = _site_with_a_package_that_draws(tmp_path)
    spec = {"kind": "package", "package": "fixture_evals", "name": "plain", "task_args": {}}
    not_a_folder = tmp_path / "taken"
    not_a_folder.write_text("a file where the lock folder would be")

    loaded = _load(site, spec, {**os.environ, "NEMO_GYM_INSPECT_LOAD_LOCK_DIR": str(not_a_folder / "load-locks")})

    assert len(loaded) == 1
