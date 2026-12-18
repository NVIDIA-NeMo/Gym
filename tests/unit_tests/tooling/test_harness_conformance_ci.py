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

"""Check CI routing and distinguish evidence gaps from failed measurements."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml
from scripts.check_suites.github_actions import COMPARE_COMMIT
from scripts.harness_conformance.ci import changed_harnesses, report, select_harnesses
from scripts.harness_conformance.registry import HARNESSES


@pytest.mark.parametrize("harness", HARNESSES)
def test_adapter_changes_select_only_that_harness(harness):
    assert select_harnesses([f"responses_api_agents/{harness}_agent/requirements.txt", "fern/docs.yml"]) == [harness]


@pytest.mark.parametrize(
    "path",
    [
        "nemo_gym/rollouts/rollout_collection.py",
        "nemo_gym/telemetry/gym_metrics.py",
        "nemo_gym/agents/utils/sandbox_session.py",
        "nemo_gym/sandbox/local.py",
        "nemo_gym/utils/compat.py",
        "nemo_gym/prompts/system.md",
        "environment_servers/legacy_agent/app.py",
        "environment_servers/single_agent_turn/app.py",
        "environment_servers/single_agent_turn_legacy/app.py",
        "scripts/harness_conformance/registry.py",
        "scripts/run_harness_conformance.py",
        "scripts/inspect_harness_conformance.py",
        "scripts/ci/setup_dev.sh",
        "tests/__init__.py",
        "tests/conftest.py",
        "tests/unit_tests/__init__.py",
        "tests/unit_tests/conftest.py",
        "tests/unit_tests/rollouts/harness_capabilities/test_checker.py",
        "tests/unit_tests/tooling/test_harness_conformance_checks.py",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".github/workflows/harness-conformance.yml",
        ".github/workflows/cicd-main.yml",
        "new_shared_module.py",
    ],
)
def test_shared_or_unknown_dependencies_run_all(path):
    assert select_harnesses([path]) == list(HARNESSES)
    assert select_harnesses(["responses_api_agents/pi_agent/app.py", path]) == list(HARNESSES)
    assert select_harnesses([path, "responses_api_agents/pi_agent/app.py"]) == list(HARNESSES)


@pytest.mark.parametrize(
    "paths",
    [
        ["resources_servers/ether0/.gitignore", "tests/unit_tests/config/test_global_config.py"],
        ["resources_servers/sav_tracks/app.py", "resources_servers/sav_tracks/README.md"],
        ["resources_servers/aviary/hypotest_app.py", "responses_api_agents/aviary_agent/app.py"],
        [
            ".gitignore",
            "nemo_gym/cli/main.py",
            "nemo_gym/data/tasks/harbor/hub.py",
            "tests/unit_tests/data/tasks/harbor/test_harbor_tasks.py",
        ],
        ["responses_api_agents/opencode_sandboxed_agent/app.py"],
        ["responses_api_models/vllm_model/app.py"],
        ["environment_servers/unrelated/app.py"],
        ["benchmarks/example/config.yaml"],
        ["scripts/environment_server_compliance/rules.py"],
        ["nemo_gym/orchestration/api.py"],
        ["nemo_gym/cli/__init__.py", "nemo_gym/cli/utils.py"],
        ["nemo_gym/eval/comparison/__init__.py"],
        ["nemo_gym/environment/registry.py"],
        ["environments/arc_agi/app.py"],
        ["docker/Dockerfile"],
        [".agents/skills/example/SKILL.md"],
        [".github/workflows/unit-tests.yml"],
        ["responses_api_agents/shared/prompts.md"],
    ],
)
def test_unrelated_components_do_not_expand_adapter_selection(paths):
    assert select_harnesses(paths) == []
    assert select_harnesses([*paths, "responses_api_agents/pi_agent/app.py"]) == ["pi"]
    assert select_harnesses(["responses_api_agents/pi_agent/app.py", *paths]) == ["pi"]


def test_documentation_only_and_multiple_adapters():
    assert select_harnesses(["README.md", "fern/assets/example.png", "LICENSE"]) == []
    assert set(
        select_harnesses(["responses_api_agents/pi_agent/app.py", "responses_api_agents/codex_agent/app.py"])
    ) == {
        "pi",
        "codex",
    }


def test_full_branch_diff_includes_earlier_commits_and_deleted_paths(tmp_path):
    # A disposable Git repo models GitHub's checkout; no user repository is touched.
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "CI test")
    git("config", "user.email", "ci@example.invalid")
    adapter = tmp_path / "responses_api_agents/pi_agent/app.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("original\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    adapter.unlink()
    git("add", "-u")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "remove adapter")
    (tmp_path / "README.md").write_text("later docs commit\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "docs")
    assert changed_harnesses(base, root=tmp_path) == ["pi"]
    # Renaming out of an adapter must retain the source path in change selection.
    git("mv", "README.md", "responses_api_agents/pi_agent/README.md")
    git("-c", "commit.gpgsign=false", "commit", "-qam", "move docs")
    before_move = git("rev-parse", "HEAD")
    git("mv", "responses_api_agents/pi_agent/README.md", "README.md")
    git("-c", "commit.gpgsign=false", "commit", "-qam", "move docs out")
    assert changed_harnesses(before_move, root=tmp_path) == ["pi"]


def test_a_base_branch_that_only_exists_as_a_remote_tracking_ref_is_resolved(tmp_path):
    # GitHub's checkout holds the other branches only as origin/<name>.
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "CI test")
    git("config", "user.email", "ci@example.invalid")
    (tmp_path / "README.md").write_text("docs\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "base")
    git("update-ref", "refs/remotes/origin/release", "HEAD")
    adapter = tmp_path / "responses_api_agents/pi_agent/app.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("new\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "adapter")
    assert changed_harnesses("release", root=tmp_path) == ["pi"]


def _repository_with_adapter_commit(path):
    """A repository whose base commit has only docs and whose next commit adds the Pi adapter."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=path, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "CI test")
    git("config", "user.email", "ci@example.invalid")
    (path / "README.md").write_text("docs\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    adapter = path / "responses_api_agents/pi_agent/app.py"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("new\n")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "adapter")
    return git, base


def test_a_base_commit_is_compared_directly_so_a_rewind_selects_what_it_removed(tmp_path):
    git, base = _repository_with_adapter_commit(tmp_path)
    before = git("rev-parse", "HEAD")
    assert changed_harnesses(base, root=tmp_path, compare=COMPARE_COMMIT) == ["pi"]
    git("reset", "-q", "--hard", base)
    assert changed_harnesses(before, root=tmp_path, compare=COMPARE_COMMIT) == ["pi"]
    # The merge base of a rewound branch is the new head, so a branch comparison sees nothing.
    assert changed_harnesses(before, root=tmp_path) == []


def test_a_detached_head_is_compared_like_a_branch(tmp_path):
    git, base = _repository_with_adapter_commit(tmp_path)
    git("checkout", "-q", "--detach")
    assert changed_harnesses(base, root=tmp_path) == ["pi"]
    assert changed_harnesses(base, root=tmp_path, compare=COMPARE_COMMIT) == ["pi"]


def test_missing_base_runs_all(tmp_path, capsys):
    assert changed_harnesses("", root=tmp_path) == list(HARNESSES)
    assert changed_harnesses("missing-base", root=tmp_path) == list(HARNESSES)
    assert "::warning::" in capsys.readouterr().out


@pytest.mark.parametrize("exit_code", [0, 1, 2])
def test_completed_report_distinguishes_failure_classes(tmp_path, capsys, exit_code):
    (tmp_path / "conformance_summary.json").write_text(
        json.dumps({"runner_status": "completed", "full_suite": True, "harnesses": {"pi": {}}})
    )
    (tmp_path / "conformance_report.md").write_text("| pi | FAIL |\n")
    text = report("pi", output=tmp_path, exit_code=exit_code)
    annotations = capsys.readouterr().out
    assert "| pi | FAIL |" in text
    if exit_code == 0:
        assert "::warning" not in annotations
        assert "are fulfilled" in text
    elif exit_code == 1:
        assert "::warning title=Harness conformance::" in annotations
        assert "not fulfilled" in text
    else:
        assert "::warning title=Harness conformance unavailable::" in annotations
        assert "could not be evaluated" in text


@pytest.mark.parametrize(
    "summary",
    [
        None,
        "broken json",
        '{"runner_status": "running"}',
        '{"runner_status": "completed", "full_suite": false, "harnesses": {"pi": {}}}',
        '{"runner_status": "completed", "full_suite": true, "harnesses": {"codex": {}}}',
    ],
)
def test_missing_or_partial_results_never_pass(tmp_path, capsys, summary):
    if summary is not None:
        (tmp_path / "conformance_summary.json").write_text(summary)
    assert "could not be evaluated" in report("pi", output=tmp_path, exit_code=0)
    assert "::warning title=Harness conformance unavailable::" in capsys.readouterr().out


def test_custom_check_is_separate_from_required_ci_and_probe_permissions():
    root = Path(__file__).resolve().parents[3]
    main = yaml.safe_load((root / ".github/workflows/cicd-main.yml").read_text())["jobs"]
    workflow = yaml.safe_load((root / ".github/workflows/harness-conformance.yml").read_text())
    assert main["harness_conformance"]["needs"] == ["pre-flight", "classify_changes"]
    assert main["harness_conformance"]["name"] == "Harness conformance (non-blocking)"
    assert "harness_conformance" not in main["Nemo_CICD_Test"]["needs"]
    assert "harness_conformance" not in main["notify-failure"]["needs"]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["env"]["TESTED_SHA"] == "${{ inputs.checkout-ref || github.sha }}"
    renderer = [step for job in workflow["jobs"].values() for step in job.get("steps", [])]
    assert any('--commit "$TESTED_SHA"' in step.get("run", "") for step in renderer)
    assert workflow["defaults"]["run"]["shell"] == "bash"
    assert not workflow["jobs"]["probe"].get("continue-on-error", False)
    assert workflow["jobs"]["probe"]["strategy"]["fail-fast"] is False
    assert "permissions" not in workflow["jobs"]["probe"]
    assert (
        workflow["jobs"]["report"]["permissions"]
        == main["harness_conformance"]["permissions"]
        == {"contents": "read", "actions": "read", "checks": "write"}
    )
    assert workflow["jobs"]["report"]["if"] == "always()"
    assert workflow["jobs"]["report"]["name"] == "Publish check"
    assert set(workflow["jobs"]["report"]["needs"]) == {"select", "probe"}


@pytest.mark.parametrize("harness", ["hermes", "stirrup"])
def test_install_runtime_syncs_committed_lock_in_job_environment(monkeypatch, harness):
    import sys

    from scripts.harness_conformance import ci

    calls = []
    monkeypatch.setattr(ci.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    ci.install_runtime(harness)
    command, options = calls[0]
    adapter = ci.ROOT / "responses_api_agents" / f"{harness}_agent"
    assert command == ["uv", "sync", "--locked", "--inexact", "--no-dev", "--project", str(adapter)]
    assert options["env"]["UV_PROJECT_ENVIRONMENT"] == sys.prefix
    assert options["check"] is True
    assert options["cwd"] == adapter


def test_selection_emits_runtime_requirements_before_dependencies_are_installed(tmp_path):
    import os
    import sys

    output = tmp_path / "outputs"
    subprocess.run(
        [sys.executable, "-S", "-m", "scripts.harness_conformance.ci", "select", "--base", ""],
        env=os.environ | {"GITHUB_OUTPUT": str(output)},
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    matrix = json.loads(values["matrix"])["include"]
    assert [row["harness"] for row in matrix] == json.loads(values["harnesses"]) == list(HARNESSES)
    rows = {row["harness"]: row for row in matrix}
    assert rows["nooa"]["container"] == {"image": "python:3.13.14-slim", "options": "--init"}
    assert rows["nooa"]["packages"] == "git curl"
    assert rows["terminus_2_sandboxed"]["packages"] == "tmux"
    assert rows["terminus_2_sandboxed"]["requires_root"] is True
    assert rows["simple"]["container"] == rows["simple"]["packages"] == ""
    assert rows["simple"]["requires_root"] is False
