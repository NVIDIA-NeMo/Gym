# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""`scripts/harbor_task_format_snapshot.py` records a Harbor checkout's task format and reports a change."""

import importlib.util
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "harbor_task_format_snapshot.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "harbor-task-format-drift.yml"
CICD_MAIN_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "cicd-main.yml"
_spec = importlib.util.spec_from_file_location("harbor_task_format_snapshot", SCRIPT)
snapshot_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(snapshot_script)

TASK_CONFIG = """
import toml  # as Harbor's module does, to write task.toml files; the script must not need it installed
from pydantic import BaseModel, Field


class EnvironmentConfig(BaseModel):
    docker_image: str | None = Field(default=None, description="The image.")
    description: str = ""
    {extra_field}


class TaskConfig(BaseModel):
    environment: EnvironmentConfig = Field(default_factory={environment_default})
"""


def write_checkout(
    root: Path,
    *,
    extra_field: str = "",
    sanitizer_body: str = "return name.lower()",
    image_prefix: str = "hb__",
    image_suffix: str = "",
    environment_default: str = "EnvironmentConfig",
) -> Path:
    """A folder with the files the script reads from a Harbor checkout, at a commit of its own."""
    files = {
        "pyproject.toml": '[project]\nversion = "9.9.9"\n',
        "src/harbor/__init__.py": "raise RuntimeError('the package itself is never imported')\n",
        "src/harbor/models/__init__.py": "",
        "src/harbor/models/task/__init__.py": "",
        "src/harbor/models/task/config.py": TASK_CONFIG.format(
            extra_field=extra_field, environment_default=environment_default
        ),
        "src/harbor/environments/definition.py": (
            "_CONTENT_HASH_IGNORE_NAMES = frozenset({'.git'})\n\n\n"
            "def environment_content_hash(environment_dir):\n    return 'hash'\n"
        ),
        "src/harbor/environments/docker/docker.py": (
            f"def _sanitize_docker_image_name(name):\n    {sanitizer_body}\n\n\n"
            "def main_image_name(self):\n"
            "    # Harbor's image name.\n"
            f'    return _sanitize_docker_image_name(f"{image_prefix}{{self.environment_id}}"){image_suffix}\n'
        ),
        "examples/tasks/plain/task.toml": '[environment]\ndocker_image = "ubuntu:24.04"\n',
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "checkout"], check=True)
    return root


@pytest.fixture(autouse=True)
def forget_harbor_modules():
    """The script imports the checkout's task model as ``harbor``; each test reads its own checkout."""
    yield
    for name in [name for name in sys.modules if name == "harbor" or name.startswith("harbor.")]:
        del sys.modules[name]


@pytest.fixture
def snapshot_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "harbor_task_format.json"
    monkeypatch.setattr(snapshot_script, "SNAPSHOT_PATH", path)
    monkeypatch.setattr(snapshot_script, "REPOSITORY_ROOT", tmp_path)
    return path


def test_definition_hash_ignores_layout_and_a_functions_name():
    upstream = "def _sanitize(name):\n    # lower-case it\n    return name.lower()\n"
    copy = "import re\n\n\ndef sanitize(name):\n    return name.lower()\n"
    assert snapshot_script.definition_hash(upstream, "_sanitize") == snapshot_script.definition_hash(copy, "sanitize")
    changed = copy.replace("lower", "upper")
    assert snapshot_script.definition_hash(changed, "sanitize") != snapshot_script.definition_hash(copy, "sanitize")
    assert snapshot_script.definition_hash("A = 1\nB = 2\n", "B") != snapshot_script.definition_hash("B = 3\n", "B")
    # An annotated assignment is found too, and is a change of the definition.
    assert snapshot_script.definition_hash("B: int = 2\n", "B") != snapshot_script.definition_hash("B = 2\n", "B")
    with pytest.raises(LookupError, match="No top-level definition of missing"):
        snapshot_script.definition_hash(copy, "missing")


def test_snapshot_records_the_revision_and_the_schema_without_prose(tmp_path, snapshot_path, capsys):
    checkout = write_checkout(tmp_path / "harbor")

    assert snapshot_script.main([str(checkout)]) == 0

    snapshot = json.loads(snapshot_path.read_text())
    commit = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert (snapshot["version"], snapshot["commit"]) == ("9.9.9", commit)
    # No release tag in this checkout: the revision falls back to the abbreviated commit.
    assert commit.startswith(snapshot["revision"])
    environment = snapshot["task_config_schema"]["$defs"]["EnvironmentConfig"]
    # The field named `description` stays; the description of `docker_image` and every title go.
    assert sorted(environment["properties"]) == ["description", "docker_image"]
    assert environment["properties"]["docker_image"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "default": None,
    }
    assert "title" not in environment
    assert sorted(snapshot["vendored_definitions"]) == sorted(snapshot_script.VENDORED_DEFINITIONS)
    assert snapshot["image_name_expressions"] == ["_sanitize_docker_image_name(f'hb__{self.environment_id}')"]
    # A default a factory builds is recorded as the model it builds and what it sets beyond that model's defaults.
    assert snapshot["resolved_defaults"] == {
        "TaskConfig": {"environment": {"$model": "EnvironmentConfig", "set": {}}},
        "EnvironmentConfig": {"docker_image": None, "description": ""},
    }
    # Reading the checkout leaves nothing in it, and the stand-in for `toml` does not outlive the read.
    assert not list(checkout.rglob("__pycache__"))
    assert ("toml" in sys.modules) == (importlib.util.find_spec("toml") is not None)
    assert "Harbor 9.9.9" in capsys.readouterr().out


def test_check_passes_on_the_recorded_format_and_at_a_later_commit(tmp_path, snapshot_path, capsys):
    snapshot_script.main([str(write_checkout(tmp_path / "harbor"))])
    recorded = snapshot_path.read_text()
    later = write_checkout(tmp_path / "later")
    (later / "README.md").write_text("unrelated\n")
    subprocess.run(["git", "-C", str(later), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(later), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "more"],
        check=True,
    )

    assert snapshot_script.main([str(later), "--check"]) == 0
    assert "matches the committed snapshot" in capsys.readouterr().out
    assert snapshot_path.read_text() == recorded


def test_check_fails_and_names_a_field_harbor_added(tmp_path, snapshot_path, capsys):
    snapshot_script.main([str(write_checkout(tmp_path / "harbor"))])
    recorded = snapshot_path.read_text()
    changed = write_checkout(tmp_path / "changed", extra_field="tpu: str | None = None")

    assert snapshot_script.main([str(changed), "--check"]) == 1

    out = capsys.readouterr().out
    assert "Harbor's task format changed since 9.9.9" in out
    assert '+          "tpu": {' in out
    assert snapshot_path.read_text() == recorded


def test_check_fails_when_a_vendored_definition_changed(tmp_path, snapshot_path, capsys):
    snapshot_script.main([str(write_checkout(tmp_path / "harbor"))])
    changed = write_checkout(tmp_path / "changed", sanitizer_body="return name.upper()")

    assert snapshot_script.main([str(changed), "--check"]) == 1
    out = capsys.readouterr().out
    assert '"sanitize_docker_image_name"' in out and '"task_config_schema"' not in out


@pytest.mark.parametrize(
    ("change", "now"),
    [
        ({"image_prefix": "harbor__"}, "[]"),
        # The old expression is still in the text; the name Harbor produces is not the old one.
        ({"image_suffix": ' + "-amd64"'}, """_sanitize_docker_image_name(f'hb__{self.environment_id}') + '-amd64'"""),
        ({"image_suffix": ".upper()"}, """_sanitize_docker_image_name(f'hb__{self.environment_id}').upper()"""),
    ],
)
def test_check_fails_when_harbor_names_the_task_image_another_way(tmp_path, snapshot_path, capsys, change, now):
    snapshot_script.main([str(write_checkout(tmp_path / "harbor"))])
    changed = write_checkout(tmp_path / "changed", **change)

    assert snapshot_script.main([str(changed), "--check"]) == 1
    out = capsys.readouterr().out
    assert '"image_name_expressions"' in out and '"task_config_schema"' not in out
    assert snapshot_script.image_name_expressions((changed / snapshot_script.IMAGE_NAME_SOURCE).read_text()) == (
        [] if now == "[]" else [now]
    )


def test_image_name_expressions_ignore_comments_and_layout():
    plain = 'def name(self):\n    return _sanitize(f"hb__{self.environment_id}")\n'
    spaced = (
        "def name(self):\n"
        '    # was: _sanitize(f"hb__{self.id}") + "-old"\n'
        "    return _sanitize(\n"
        '        f"hb__{self.environment_id}"\n'
        "    )\n"
    )
    assert snapshot_script.image_name_expressions(plain) == snapshot_script.image_name_expressions(spaced)
    # A keyword argument is recorded, not the call it is passed to; a name without the prefix is not recorded.
    call = 'infra = Infra(main_image_name=_sanitize(f"hb__{self.environment_id}"), other=f"sb__{self.id}")\n'
    assert snapshot_script.image_name_expressions(call) == ["_sanitize(f'hb__{self.environment_id}')"]


@pytest.mark.parametrize(
    "second_producer",
    [
        'name = "hb__{}".format(self.environment_id)',
        'name = "hb__%s" % self.environment_id',
        'name = "hb__" + self.environment_id',
        'name = f"{registry}/hb__{self.environment_id}"',
        'push(f"hb__{self.environment_id}")',
        'name += "-hb__"',
    ],
)
def test_image_name_expressions_record_every_way_a_prefixed_name_is_built(second_producer):
    """A name Harbor starts to build beside the first one, however it is written, is a change."""
    first = 'def name(self):\n    return _sanitize(f"hb__{self.environment_id}")\n'
    both = first + f"\n\ndef other(self, registry):\n    {second_producer}\n    return name\n"
    assert len(snapshot_script.image_name_expressions(both)) == len(snapshot_script.image_name_expressions(first)) + 1


def test_a_set_default_is_recorded_in_one_order():
    class Model(snapshot_script.BaseModel):
        tags: frozenset[str] = frozenset({"b", "a", "c"})

    assert snapshot_script.resolved_defaults(Model) == {"Model": {"tags": ["a", "b", "c"]}}


def test_check_fails_when_a_factory_default_changes_and_the_schema_does_not(tmp_path, snapshot_path, capsys):
    snapshot_script.main([str(write_checkout(tmp_path / "harbor"))])
    changed = write_checkout(
        tmp_path / "changed", environment_default='lambda: EnvironmentConfig(docker_image="ubuntu:24.04")'
    )
    assert snapshot_script.task_config_schema(changed) == snapshot_script.task_config_schema(tmp_path / "harbor")

    assert snapshot_script.main([str(changed), "--check"]) == 1
    out = capsys.readouterr().out
    assert '"$model": "EnvironmentConfig"' in out and '+          "docker_image": "ubuntu:24.04"' in out
    assert '"properties"' not in out


def test_prose_is_stripped_from_the_schema_but_not_from_literal_values():
    schema = {
        "title": "Model",
        "properties": {
            "title": {"title": "Title", "type": "string", "description": "prose"},
            "labels": {
                "description": "prose",
                "default": {"description": "first", "title": "first"},
                "examples": [{"title": "kept"}],
                "enum": [{"description": "kept"}],
            },
        },
    }
    assert snapshot_script._without_prose(schema) == {
        "properties": {
            "title": {"type": "string"},
            "labels": {
                "default": {"description": "first", "title": "first"},
                "examples": [{"title": "kept"}],
                "enum": [{"description": "kept"}],
            },
        },
    }
    # A field or a model named like a literal keyword is still a schema, and loses its prose.
    named = {
        "properties": {"default": {"title": "Default", "type": "string"}},
        "$defs": {"enum": {"title": "E"}},
        # A pattern or a model named like an annotation is a name, and what it maps to is a schema.
        "patternProperties": {"title": {"title": "T", "type": "string"}},
    }
    assert snapshot_script._without_prose(named) == {
        "properties": {"default": {"type": "string"}},
        "$defs": {"enum": {}},
        "patternProperties": {"title": {"type": "string"}},
    }


def test_check_fails_when_the_mirror_does_not_read_an_example_task(tmp_path, snapshot_path, capsys):
    checkout = write_checkout(tmp_path / "harbor")
    snapshot_script.main([str(checkout)])
    (checkout / "examples" / "tasks" / "next").mkdir()
    (checkout / "examples" / "tasks" / "next" / "task.toml").write_text(
        textwrap.dedent("""
            [environment]
            cpus = "many"
            teleport = true
        """)
    )

    assert snapshot_script.main([str(checkout), "--check"]) == 1

    out = capsys.readouterr().out
    assert "examples/tasks/next/task.toml: unknown key `environment.teleport`" in out
    assert "examples/tasks/next/task.toml: " in out and "environment.cpus" in out
    assert "examples/tasks/plain" not in out

    # A file that is not TOML is a named problem too, not a traceback.
    (checkout / "examples" / "tasks" / "next" / "task.toml").write_text("[environment\n")
    assert snapshot_script.main([str(checkout), "--check"]) == 1
    assert (
        "Gym's mirror does not read Harbor's example tasks: examples/tasks/next/task.toml: " in capsys.readouterr().out
    )


def test_a_folder_that_is_not_a_harbor_checkout_is_refused(tmp_path, snapshot_path):
    with pytest.raises(SystemExit, match="is not a Harbor checkout"):
        snapshot_script.task_config_schema(tmp_path)


def test_check_fails_when_harbor_has_no_example_tasks_where_they_are_expected(tmp_path, snapshot_path, capsys):
    checkout = write_checkout(tmp_path / "harbor")
    snapshot_script.main([str(checkout)])
    (checkout / "examples").rename(checkout / "samples")

    assert snapshot_script.main([str(checkout), "--check"]) == 1
    assert "no task.toml under examples/tasks" in capsys.readouterr().out


def test_a_checkout_without_git_history_or_a_vendored_definition_is_refused_by_name(tmp_path, snapshot_path):
    checkout = write_checkout(tmp_path / "harbor")
    (checkout / "src" / "harbor" / "environments" / "docker" / "docker.py").write_text("def renamed(name): ...\n")
    with pytest.raises(SystemExit, match="no longer defines `_sanitize_docker_image_name` in src/harbor/environments"):
        snapshot_script.read_snapshot(checkout)

    export = tmp_path / "export"
    shutil.copytree(write_checkout(tmp_path / "other"), export, ignore=shutil.ignore_patterns(".git"))
    with pytest.raises(SystemExit, match="must be a git checkout of Harbor"):
        snapshot_script.read_snapshot(export)


def test_scheduled_workflow_checks_harbors_default_branch_and_alerts_like_the_nightly_run():
    # PyYAML reads the `on` key as True.
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert set(workflow[True]) == {"schedule", "workflow_dispatch"}
    # No token permission by default; the one job that reads the repository asks for that alone.
    assert workflow["permissions"] == {}
    assert workflow["jobs"]["harbor-task-format"]["permissions"] == {"contents": "read"}

    steps = workflow["jobs"]["harbor-task-format"]["steps"]
    (harbor,) = (step for step in steps if step.get("with", {}).get("repository"))
    # No `ref`: Harbor's default branch, where a change of format lands first.
    assert harbor["with"] == {
        "repository": "harbor-framework/harbor",
        "path": "harbor-upstream",
        "persist-credentials": False,
    }
    # The job runs Harbor's code, so it holds no token and no secret, and cannot run for long.
    assert all(step["with"]["persist-credentials"] is False for step in steps if "checkout" in step.get("uses", ""))
    assert "secrets." not in json.dumps(workflow["jobs"]["harbor-task-format"])
    assert workflow["jobs"]["harbor-task-format"]["timeout-minutes"] <= 15
    # Gym's locked dependencies and nothing else, so only a change in Harbor can turn the run red.
    assert f"uv run --locked --managed-python python scripts/{SCRIPT.name} harbor-upstream --check" in steps[-1]["run"]

    # A scheduled run has no author to see it fail: it alerts the same way the nightly run does.
    notify = workflow["jobs"]["notify-failure"]
    nightly_workflow = yaml.safe_load(CICD_MAIN_WORKFLOW.read_text())
    nightly = nightly_workflow["jobs"]["notify-failure"]
    assert notify["needs"] == ["harbor-task-format"]
    assert notify["steps"] == nightly["steps"]
    assert (notify["environment"], notify["permissions"]) == (nightly["environment"], nightly["permissions"])
    # The whole condition, not parts of it: a negated `failure()` or a trailing `&& false` would silence the alert
    # while still naming both.
    assert notify["if"].split() == nightly["if"].split()
    assert "failure()" in notify["if"] and "github.event_name == 'schedule'" in notify["if"]
    # The condition reads `inputs.send_notification`, so a dispatch declares it as the nightly run does.
    declared = workflow[True]["workflow_dispatch"]["inputs"]["send_notification"]
    assert declared == nightly_workflow[True]["workflow_dispatch"]["inputs"]["send_notification"]
    assert (declared["type"], declared["default"]) == ("boolean", True)
