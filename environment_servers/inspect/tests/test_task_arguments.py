# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task arguments reach the task's own function whatever they are called, for a package task and a file task."""

import json
import shutil
import subprocess
from pathlib import Path

from environment_servers.inspect.tests.conftest import requires_worker, worker_python


SITE = Path(__file__).parent / "fixtures" / "site_with_extra"

# A task whose own arguments are called like the leading parameters of Inspect's registry functions.
TAKES_NAME_AND_TYPE = """
from inspect_ai import Task, task
from inspect_ai.dataset import Sample


@task
def labelled(name: str = "unset", type: str = "unset", count: int = 1) -> Task:
    return Task(dataset=[Sample(input=f"{name}|{type}|{count}", target="2")])
"""

LOADS_EACH_SPEC = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from inspect_worker.task_loading import TaskLoadError, listable_samples, load_task

found = {}
for label, spec in json.loads(sys.argv[3]).items():
    try:
        found[label] = [sample.input for sample in listable_samples(load_task(spec))]
    except TaskLoadError as error:
        found[label] = {"code": error.code, "message": str(error)}
print(json.dumps(found))
"""


@requires_worker
def test_task_arguments_called_name_and_type_reach_a_package_task_and_a_file_task(tmp_path: Path):
    # Inspect registers a task under its package's name only for a package in a site-packages folder.
    site = tmp_path / "site-packages"
    shutil.copytree(SITE, site)
    folder = site / "fixture_evals" / "labelled"
    folder.mkdir()
    (folder / "__init__.py").write_text("")
    (folder / "tasks.py").write_text(TAKES_NAME_AND_TYPE)
    with (site / "fixture_evals" / "_registry.py").open("a") as registry:
        registry.write("from .labelled.tasks import labelled  # noqa: F401\n")
    task_file = tmp_path / "file_task" / "tasks.py"
    task_file.parent.mkdir()
    task_file.write_text(TAKES_NAME_AND_TYPE)
    package = {"kind": "package", "package": "fixture_evals", "name": "labelled"}
    file = {"kind": "file", "file": str(task_file), "name": "labelled"}
    requested = {"name": "a requested name", "type": "a requested type", "count": 3}
    specs = {
        "package, name and type": {**package, "task_args": requested},
        "file, name and type": {**file, "task_args": requested},
        "package, another argument": {**package, "task_args": {"count": 2}},
        "file, another argument": {**file, "task_args": {"count": 2}},
        "package, no arguments": {**package, "task_args": {}},
        "package, an argument the task does not take": {**package, "task_args": {"no_such_argument": 1}},
        "package, no such task": {**package, "name": "not_a_task", "task_args": {}},
    }

    done = subprocess.run(
        [str(worker_python()), "-c", LOADS_EACH_SPEC, str(site), str(Path(__file__).parents[1]), json.dumps(specs)],
        capture_output=True,
        cwd=tmp_path,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
    found = json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
    assert found["package, name and type"] == ["a requested name|a requested type|3"]
    assert found["file, name and type"] == ["a requested name|a requested type|3"]
    assert found["package, another argument"] == ["unset|unset|2"]
    assert found["file, another argument"] == ["unset|unset|2"]
    assert found["package, no arguments"] == ["unset|unset|1"]
    # A package task still refuses an argument it does not take, and a missing task is still a load failure.
    refused = found["package, an argument the task does not take"]
    assert refused["code"] == "task_load_failed" and "no_such_argument" in refused["message"]
    assert found["package, no such task"]["code"] == "task_load_failed"
