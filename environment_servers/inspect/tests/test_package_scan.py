# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What is read from an eval's package without importing it: the extra it declares, and the modules it imports."""

import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from environment_servers.inspect.inspect_worker import package_scan
from environment_servers.inspect.tests.conftest import requires_worker, worker_python


SITE = Path(__file__).parent / "fixtures" / "site_with_extra"


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture distribution on the import path, as a worker environment that holds it has it."""
    monkeypatch.syspath_prepend(str(SITE))
    importlib.invalidate_caches()


def test_the_extra_named_after_the_tasks_eval_folder_is_found_without_importing_the_package(installed):
    assert package_scan.declared_extra("fixture_evals", "sums") == {
        "distribution": "fixture_evals",
        "extra": "arithmetic",
    }
    # A task registered under another name than its function is found by that name.
    assert package_scan.declared_extra("fixture_evals", "named_differently")["extra"] == "arithmetic"
    # An eval its distribution declares no extra for, and a task the package does not hold.
    assert package_scan.declared_extra("fixture_evals", "plain")["extra"] is None
    assert package_scan.declared_extra("fixture_evals", "no_such_task")["extra"] is None
    assert package_scan.declared_extra("no_such_package", "sums") == {"distribution": None, "extra": None}
    assert "fixture_evals" not in sys.modules


def test_imports_inside_functions_are_read_and_optional_ones_are_left_out(tmp_path: Path):
    source = tmp_path / "eval.py"
    source.write_text(
        """
import json
from typing import TYPE_CHECKING
from . import sibling
from .other import thing

if TYPE_CHECKING:
    import only_for_type_checkers

try:
    import an_optional_backend
except ImportError:
    an_optional_backend = None


def metric():
    def compute(scores):
        from needed_inside_a_metric.metrics import f1_score
        return f1_score(scores)
    return compute


async def solve():
    import needed.inside.a_solver
"""
    )

    assert package_scan.imported_modules(source) == {"json", "typing", "needed_inside_a_metric", "needed"}
    # Only what the environment lacks is reported, and nothing was imported to find out.
    assert package_scan.missing_modules([source]) == ["needed", "needed_inside_a_metric"]
    assert "needed" not in sys.modules


def test_only_the_evals_own_loaded_files_are_read(installed, tmp_path: Path):
    spec = {"kind": "package", "package": "fixture_evals", "name": "sums"}
    files = package_scan.eval_source_files(spec)
    # The task's file; the other eval of the distribution and unloaded files are not read.
    assert [path.relative_to(SITE).as_posix() for path in files] == ["fixture_evals/arithmetic/tasks.py"]

    # A task file at the top of a project: files below its folder (a virtual environment, say) are not its own.
    project = tmp_path / "project"
    (project / "venv" / "lib").mkdir(parents=True)
    task_file = project / "task.py"
    task_file.write_text("import json\n")
    deep = project / "venv" / "lib" / "third_party.py"
    deep.write_text("import something_its_extra_needs\n")
    module = type(sys)("third_party_for_test")
    module.__file__ = str(deep)
    sys.modules["third_party_for_test"] = module
    try:
        assert package_scan.eval_source_files({"kind": "file", "file": str(task_file)}) == [task_file.resolve()]
    finally:
        del sys.modules["third_party_for_test"]


def test_imports_a_run_on_this_machine_may_never_reach_are_left_out_and_a_handler_that_raises_keeps_its_import(
    tmp_path: Path,
):
    source = tmp_path / "eval.py"
    source.write_text(
        """
import os
import sys

if sys.platform == "win32":
    import only_on_windows
else:
    import only_elsewhere

if os.name == "nt":
    import also_only_on_windows

try:
    import required_with_a_hint
except ImportError:
    raise RuntimeError("pip install required-with-a-hint")

try:
    import required_reraised
except (ImportError, ValueError) as error:
    print(error)
    raise

try:
    import optional_with_a_fallback
except ModuleNotFoundError:
    optional_with_a_fallback = None

if __name__ == "__main__":
    import only_when_run_as_a_script
"""
    )

    # Of the branches on the operating system, only the one this machine runs is read.
    reached = {"only_on_windows", "also_only_on_windows"} if sys.platform == "win32" else {"only_elsewhere"}
    assert (
        package_scan.imported_modules(source) == {"os", "sys", "required_with_a_hint", "required_reraised"} | reached
    )


@pytest.mark.parametrize(
    "condition",
    [
        # Each is true on some machine and false on another; what this machine makes of it is computed below.
        'sys.platform == "linux"',
        'sys.platform == "darwin"',
        'sys.platform != "linux"',
        'sys.platform != "darwin"',
        'sys.platform.startswith("linux")',
        'sys.platform.startswith(("linux", "freebsd"))',
        'sys.platform in ("darwin", "win32")',
        'sys.platform not in ("darwin", "win32")',
        'sys.platform in ["linux"]',
        'os.name == "posix"',
        'os.name != "posix"',
        'os.name == "nt"',
        'platform.system() == "Linux"',
        'platform.system() == "Darwin"',
        'platform.system() in {"Linux", "Darwin"}',
        'platform.system() != "Darwin"',
        'not sys.platform == "linux"',
        'not sys.platform.startswith("darwin")',
        'sys.platform == "linux" or sys.platform == "darwin"',
        'sys.platform == "linux" and os.name == "posix"',
        'os.name == "posix" and not platform.system() == "Darwin"',
    ],
)
def test_under_a_condition_on_the_operating_system_the_branch_this_machine_runs_is_read(
    tmp_path: Path, condition: str
):
    source = tmp_path / "eval.py"
    source.write_text(
        f"""
import os
import platform
import sys

if {condition}:
    import when_it_holds
elif sys.platform == "no such system":
    import on_no_system
else:
    import when_it_does_not


def later():
    if not ({condition}):
        import inside_when_it_does_not
    else:
        import inside_when_it_holds
"""
    )
    holds = eval(condition, {"os": os, "platform": platform, "sys": sys})
    reached = {"when_it_holds", "inside_when_it_holds"} if holds else {"when_it_does_not", "inside_when_it_does_not"}

    assert package_scan.imported_modules(source) == {"os", "platform", "sys"} | reached


@pytest.mark.parametrize(
    "condition",
    [
        # The other side is not a string spelled out in the source.
        "sys.platform == TARGET",
        "sys.platform in SUPPORTED",
        "os.name == other.name",
        # Mixed with a condition the source does not settle.
        'sys.platform == "linux" and HAS_BACKEND',
        f'sys.platform == "{sys.platform}" or HAS_BACKEND',
        # Forms that are not read.
        'sys.platform < "m"',
        '"a" < sys.platform < "z"',
        'platform.system().lower() == "linux"',
        'platform.system("x") == "Linux"',
        'sys.platform.startswith("lin", 1)',
        'sys.platform in "linux darwin"',
    ],
)
def test_under_a_condition_on_the_operating_system_that_cannot_be_told_neither_branch_is_read(
    tmp_path: Path, condition: str
):
    source = tmp_path / "eval.py"
    source.write_text(f"import sys\n\nif {condition}:\n    import in_one_branch\nelse:\n    import in_the_other\n")

    assert package_scan.imported_modules(source) == {"sys"}


def test_a_condition_that_names_no_operating_system_has_both_branches_read(tmp_path: Path):
    source = tmp_path / "eval.py"
    source.write_text("if HAS_BACKEND:\n    import in_one_branch\nelse:\n    import in_the_other\n")

    assert package_scan.imported_modules(source) == {"in_one_branch", "in_the_other"}


def test_a_module_beside_the_importing_file_counts_as_there_before_it_is_loaded(tmp_path: Path):
    task_file = tmp_path / "task.py"
    task_file.write_text(
        "def solve():\n    import sibling_module\n    import sibling_package\n    import not_there_at_all\n"
    )
    (tmp_path / "sibling_module.py").write_text("")
    (tmp_path / "sibling_package").mkdir()
    (tmp_path / "sibling_package" / "__init__.py").write_text("")

    # A task file's folder is on the import path while it loads, so its siblings are there.
    assert package_scan.missing_modules([task_file], siblings_importable=True) == ["not_there_at_all"]


def test_inside_a_package_a_file_beside_the_importer_does_not_stand_in_for_a_package_of_the_same_name(
    tmp_path: Path,
):
    # As in an eval package whose main file is named after the eval and whose scorer imports the upstream
    # package of that same name: an absolute import never finds the file beside the importer.
    folder = tmp_path / "evals" / "kernel"
    folder.mkdir(parents=True)
    (folder / "kernel.py").write_text("from .scorer import score\n")
    scorer = folder / "scorer.py"
    scorer.write_text("def score():\n    import kernel.utils\n    import heavy_dependency\n")

    assert package_scan.missing_modules([scorer]) == ["heavy_dependency", "kernel"]


def test_a_task_file_the_caller_names_is_used_without_reading_the_package(installed, monkeypatch):
    spec = {"kind": "package", "package": "fixture_evals", "name": "sums"}
    known = SITE / "fixture_evals" / "arithmetic" / "tasks.py"
    monkeypatch.setattr(package_scan, "find_task_file", lambda root, name: pytest.fail("searched the package"))

    assert package_scan.eval_source_files(spec, known) == [known.resolve()]


def test_a_named_task_file_outside_the_package_falls_back_to_searching_the_package(installed):
    # What a wrapper's module would give: a file that is not the eval's own. The check is not skipped.
    spec = {"kind": "package", "package": "fixture_evals", "name": "sums"}

    files = package_scan.eval_source_files(spec, Path(__file__))

    assert files == [(SITE / "fixture_evals" / "arithmetic" / "tasks.py").resolve()]


@requires_worker
def test_the_loaded_task_function_names_the_file_that_defines_it(tmp_path: Path):
    script = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from inspect_worker.__main__ import _task_file
from inspect_worker.task_loading import load_task
found = {}
for name in ("sums", "named_differently", "plain"):
    spec = {"kind": "package", "package": "fixture_evals", "name": name, "task_args": {}}
    load_task(spec)
    found[name] = str(_task_file(spec))
found["file task"] = str(_task_file({"kind": "file", "file": "task.py", "name": "x"}))
print(json.dumps(found))
"""
    # Inspect registers a task under its package's name only for a package in a site-packages folder.
    site = tmp_path / "site-packages"
    shutil.copytree(SITE, site)
    done = subprocess.run(
        [str(worker_python()), "-c", script, str(site), str(Path(__file__).parents[1])],
        capture_output=True,
        cwd=tmp_path,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
    found = json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
    tasks = str(site / "fixture_evals" / "arithmetic" / "tasks.py")
    assert found == {
        "sums": tasks,
        "named_differently": tasks,
        "plain": str(site / "fixture_evals" / "plain" / "plain.py"),
        "file task": "None",
    }


SAME_NAME = "a_module_no_environment_has_either"
IMPORTS_INSIDE_A_FUNCTION = f"""
from inspect_ai import Task, task
from inspect_ai.dataset import Sample


def later():
    import {SAME_NAME}


@task
def beside() -> Task:
    return Task(dataset=[Sample(input="1 + 1", target="2")])
"""


@requires_worker
def test_a_worker_counts_a_module_beside_the_importer_as_there_for_a_file_task_and_not_inside_a_package(
    tmp_path: Path,
):
    """Through the worker's own load: the rule is chosen there, from the kind of task."""
    script = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from inspect_worker.__main__ import _load_checked

class Seen:
    findings = None
    def stopped(self, findings):
        self.findings = [[finding.code, finding.message] for finding in findings]
    def __getattr__(self, name):
        return lambda *args, **kwargs: None

found = {}
for label, spec in json.loads(sys.argv[3]).items():
    seen = Seen()
    loaded = _load_checked(seen, {"task": spec, "worker_location": "host", "trusted": True})
    found[label] = "loaded" if loaded is not None else seen.findings
print(json.dumps(found))
"""
    # The same source twice, each with a file beside it named like the module it imports inside a function.
    site = tmp_path / "site-packages"
    shutil.copytree(SITE, site)
    shadowed = site / "fixture_evals" / "shadowed"
    shadowed.mkdir()
    (shadowed / "__init__.py").write_text("")
    (shadowed / "tasks.py").write_text(IMPORTS_INSIDE_A_FUNCTION)
    (shadowed / f"{SAME_NAME}.py").write_text("")
    with (site / "fixture_evals" / "_registry.py").open("a") as registry:
        registry.write("from .shadowed.tasks import beside  # noqa: F401\n")
    folder = tmp_path / "file_task"
    folder.mkdir()
    (folder / "tasks.py").write_text(IMPORTS_INSIDE_A_FUNCTION)
    (folder / f"{SAME_NAME}.py").write_text("")
    specs = {
        "package": {"kind": "package", "package": "fixture_evals", "name": "beside", "task_args": {}},
        "file": {"kind": "file", "file": str(folder / "tasks.py"), "name": "beside", "task_args": {}},
    }

    done = subprocess.run(
        [str(worker_python()), "-c", script, str(site), str(Path(__file__).parents[1]), json.dumps(specs)],
        capture_output=True,
        cwd=tmp_path,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
    found = json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
    # A file task's folder is on the import path, so the file beside it is the module.
    assert found["file"] == "loaded"
    # Inside a package an absolute import never finds it: the module is missing, and the run stops.
    [[code, message]] = found["package"]
    assert code == "eval_module_missing" and SAME_NAME in message


def test_an_isolated_eval_is_read_from_its_packages_own_marker_with_what_installs_its_package(installed):
    assert package_scan.isolated_package("fixture_evals", "alone") == {
        "isolated": True,
        "eval": "standalone",
        "distribution": "fixture_evals",
        "version": "1.0",
        # The source repository among the project URLs, not the documentation.
        "source_url": "https://example.com/org/fixture-evals",
        "installed": False,
    }
    # An eval with no marker, one whose metadata does not set it, and a task the package does not hold.
    for task_name in ("sums", "plain", "no_such_task"):
        assert package_scan.isolated_package("fixture_evals", task_name)["isolated"] is False
    assert "fixture_evals" not in sys.modules


@pytest.mark.parametrize(
    ("folder", "files"),
    [
        # Named as the distribution names its eval packages.
        (
            "fixture_evals_standalone-0.1.dist-info",
            {"METADATA": "Metadata-Version: 2.1\nName: fixture-evals-standalone\n"},
        ),
        # Installed from the eval's folder of a repository, whatever it is called.
        (
            "anything-0.1.dist-info",
            {
                "METADATA": "Metadata-Version: 2.1\nName: anything\n",
                "direct_url.json": '{"url": "https://example.com/org/fixture-evals", "subdirectory": "packages/standalone"}',
            },
        ),
    ],
)
def test_an_isolated_evals_package_counts_as_installed_by_its_name_or_by_where_it_was_installed_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, files: dict[str, str]
):
    site = tmp_path / "site"
    shutil.copytree(SITE, site)
    (site / folder).mkdir()
    for name, text in files.items():
        (site / folder / name).write_text(text)
    monkeypatch.syspath_prepend(str(site))
    importlib.invalidate_caches()

    assert package_scan.isolated_package("fixture_evals", "alone")["installed"] is True


@pytest.mark.parametrize("direct_url", ["[]", '"a string"', "null", '{"subdirectory": 3}', "{not json"])
def test_another_distributions_direct_url_file_that_is_not_as_expected_is_passed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct_url: str
):
    site = tmp_path / "site"
    shutil.copytree(SITE, site)
    other = site / "anything-0.1.dist-info"
    other.mkdir()
    (other / "METADATA").write_text("Metadata-Version: 2.1\nName: anything\n")
    (other / "direct_url.json").write_text(direct_url)
    monkeypatch.syspath_prepend(str(site))
    importlib.invalidate_caches()

    found = package_scan.isolated_package("fixture_evals", "alone")

    assert found["isolated"] is True and found["installed"] is False


@pytest.mark.parametrize(
    "condition",
    [
        "sys.version_info >= (3, 11)",
        "sys.version_info < (3, 11)",
        "sys.version_info >= (3, 99)",
        "sys.version_info <= (2, 7)",
        "sys.version_info > (3,)",
        "not sys.version_info >= (3, 11)",
        'sys.version_info >= (3, 11) and sys.platform != "no such system"',
    ],
)
def test_under_a_condition_on_the_python_version_the_branch_this_python_runs_is_read(tmp_path: Path, condition: str):
    source = tmp_path / "eval.py"
    source.write_text(
        f"""
import sys

if {condition}:
    import when_it_holds
else:
    import when_it_does_not
"""
    )
    holds = eval(condition, {"sys": sys})

    assert package_scan.imported_modules(source) == {"sys", "when_it_holds" if holds else "when_it_does_not"}


def test_under_a_version_condition_that_cannot_be_told_from_the_source_both_branches_are_read(tmp_path: Path):
    source = tmp_path / "eval.py"
    source.write_text(
        """
import sys

if sys.version_info[0] == 3 and sys.version_info[1] < 11:
    import backport
else:
    import standard
"""
    )

    # Unlike a condition on the operating system, a version condition is nearly always true for one branch that
    # runs here, so a module under it stays required.
    assert package_scan.imported_modules(source) == {"sys", "backport", "standard"}
