# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
CICD_MAIN_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "cicd-main.yml"
CLASSIFY_CHANGES_ACTION = REPO_ROOT / ".github" / "actions" / "classify-changes" / "action.yml"
COOKBOOK_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "cookbook.yml"
FULL_TEST_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "full-test-suite.yml"
GPU_E2E_CONFIG = REPO_ROOT / "tests" / "e2e" / "gpu_e2e.yaml"
GPU_E2E_DATASET = REPO_ROOT / "tests" / "e2e" / "gpu_smoke.jsonl"
GPU_E2E_VERIFIER = REPO_ROOT / "tests" / "e2e" / "verify_gpu_rollout.py"
GPU_E2E_SCRIPT = REPO_ROOT / "tests" / "e2e" / "gpu_e2e_test.sh"
INFERENCE_PROVIDER_E2E_SCRIPT = REPO_ROOT / "tests" / "e2e" / "run_inference_provider_e2e.sh"
INFERENCE_PROVIDER_ROLLOUT_VERIFIER = REPO_ROOT / "tests" / "e2e" / "verify_inference_provider_rollout.py"
GITLAB_PIPELINE = REPO_ROOT / ".gitlab-ci.yml"
IS_RETRYABLE_FULL_SUITE_FAILURE = REPO_ROOT / "scripts" / "ci" / "is_retryable_full_suite_failure.sh"
RECLAIM_RUNNER_DISK = REPO_ROOT / "scripts" / "ci" / "reclaim_runner_disk.sh"
RETRY_FULL_TEST_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "retry-full-test-suite.yml"
SANITIZER = REPO_ROOT / "scripts" / "ci" / "sanitize_env.sh"
SERVER_TESTS = REPO_ROOT / "scripts" / "ci" / "server_tests.sh"
SETUP_DEV = REPO_ROOT / "scripts" / "ci" / "setup_dev.sh"
TEST_TEMPLATE_ACTION = REPO_ROOT / ".github" / "actions" / "test-template" / "action.yml"
UNIT_TEST_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "unit-tests.yml"
QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# docker/Dockerfile is the source of truth for the uv pin; every other site must agree with it.
_V = r"(\d+\.\d+\.\d+)"
UV_PIN_SOURCES = {
    "docker/Dockerfile": rf"^ARG UV_VERSION={_V}$",
    "resources_servers/visual_browser/docker/visual-browser-runtime.Dockerfile": rf"ghcr\.io/astral-sh/uv:{_V}",
    "scripts/ci/setup_dev.sh": rf"astral\.sh/uv/{_V}/install\.sh|uv-{_V}\"|== \"{_V}\"|= \"{_V}\"",
    ".github/workflows/component-locks.yml": rf"astral\.sh/uv/{_V}/install\.sh",
    ".github/workflows/unit-tests.yml": rf"astral\.sh/uv/{_V}/install\.sh",
    ".github/workflows/full-test-suite.yml": rf"astral\.sh/uv/{_V}/install\.sh",
    "nemo_gym/orchestration/executors/script_templates.py": rf"astral\.sh/uv/{_V}/install\.sh",
}
[UV_PIN] = set(
    re.findall(UV_PIN_SOURCES["docker/Dockerfile"], (REPO_ROOT / "docker" / "Dockerfile").read_text(), re.M)
)


def test_uv_pin_is_identical_everywhere() -> None:
    found: dict[str, set[str]] = {}
    for rel, pattern in UV_PIN_SOURCES.items():
        text = (REPO_ROOT / rel).read_text()
        versions = {v for m in re.finditer(pattern, text, re.M) for v in m.groups() if v}
        assert versions, f"{rel}: no uv pin matched {pattern!r}"
        found[rel] = versions
    assert set().union(*found.values()) == {UV_PIN}, f"uv pin drift: {found}"


def test_every_uv_installer_of_the_script_templates_names_the_pin() -> None:
    """A job installs Gym with ``uv sync --locked``, so each installer line of the script templates names the
    pinned uv. An installer without a version gives the newest release, which can refuse the lock file."""
    templates = (REPO_ROOT / "nemo_gym" / "orchestration" / "executors" / "script_templates.py").read_text()
    # One entry for each installer line: its version, or an empty text for an installer without one.
    installers = re.findall(rf"astral\.sh/uv/(?:{_V}/)?install\.sh", templates)
    assert installers and set(installers) == {UV_PIN}, f"uv installers of the script templates: {installers}"


BEHAVIOR_CHANGING_ENV = {
    "GYM_CI_DEV_VENV_DIR": "/tmp/injected-driver-venv",
    "SKIP": "ruff",
    "NEMO_GYM_EXTRA_ROOTS": "/tmp/external-gym",
    "NEMO_GYM_CONFIG_DICT": '{"search_dir": "/tmp/external-gym"}',
    "NEMO_GYM_CONFIG_DICT_FILE": "/tmp/external-gym/config.yaml",
    "NEMO_GYM_ALLOW_PRERELEASE": "true",
    "PYTHONPATH": "/tmp/python",
    "PYTHONSAFEPATH": "1",
    "PYTEST_ADDOPTS": "-m injected-selection",
}


def _environment_after_sanitizing(stage: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(BEHAVIOR_CHANGING_ENV)
    env["GYM_CI_PRESERVED_SENTINEL"] = "preserved"
    command = f'source "{SANITIZER}"; gym_ci_sanitize_environment "{stage}"; env -0'
    result = subprocess.run(
        ["bash", "-c", command],
        check=True,
        capture_output=True,
        env=env,
    )
    return {
        key.decode(): value.decode()
        for item in result.stdout.split(b"\0")
        if item
        for key, value in [item.split(b"=", 1)]
    }


@pytest.mark.parametrize(
    ("stage", "removed"),
    [
        ("lint", {"SKIP"}),
        (
            "core",
            {
                "GYM_CI_DEV_VENV_DIR",
                "NEMO_GYM_EXTRA_ROOTS",
                "NEMO_GYM_CONFIG_DICT",
                "NEMO_GYM_CONFIG_DICT_FILE",
                "PYTHONPATH",
            },
        ),
        (
            "server",
            {
                "GYM_CI_DEV_VENV_DIR",
                "NEMO_GYM_EXTRA_ROOTS",
                "NEMO_GYM_CONFIG_DICT",
                "NEMO_GYM_CONFIG_DICT_FILE",
                "NEMO_GYM_ALLOW_PRERELEASE",
                "PYTHONPATH",
                "PYTHONSAFEPATH",
                "PYTEST_ADDOPTS",
            },
        ),
    ],
)
def test_ci_stage_removes_only_its_behavior_changing_environment(stage: str, removed: set[str]) -> None:
    sanitized = _environment_after_sanitizing(stage)

    assert removed.isdisjoint(sanitized)
    assert sanitized["GYM_CI_PRESERVED_SENTINEL"] == "preserved"
    for name, value in BEHAVIOR_CHANGING_ENV.items():
        if name not in removed:
            assert sanitized[name] == value


@pytest.mark.parametrize("stage", ["core", "server"])
def test_ci_stage_leaves_no_inherited_config(stage: str, tmp_path: Path) -> None:
    env = os.environ | {
        "NEMO_GYM_CONFIG_DICT": "sentinel: inherited",
        # A file that does not exist: reading it would raise.
        "NEMO_GYM_CONFIG_DICT_FILE": str(tmp_path / "inherited.yaml"),
    }
    read_config = "from nemo_gym.config.global_config import maybe_get_global_config_dict as read; print(read())"
    command = f'source "{SANITIZER}"; gym_ci_sanitize_environment "{stage}"; "{sys.executable}" -c "{read_config}"'

    result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True, env=env)

    assert result.stdout.strip() == "None"


def test_ci_environment_sanitizer_rejects_unknown_stage() -> None:
    result = subprocess.run(
        ["bash", "-c", f'source "{SANITIZER}"; gym_ci_sanitize_environment unknown'],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "unknown Gym CI stage: unknown" in result.stderr


@pytest.mark.parametrize("venv_dir", ["relative-driver-venv", "/"])
def test_setup_dev_rejects_unsafe_driver_venv(venv_dir: str) -> None:
    env = os.environ.copy()
    env["GYM_CI_DEV_VENV_DIR"] = venv_dir

    result = subprocess.run([str(SETUP_DEV)], capture_output=True, text=True, env=env)

    assert result.returncode == 2
    assert f"GYM_CI_DEV_VENV_DIR must be an absolute non-root path: {venv_dir}" in result.stderr


def test_gitlab_adapter_selects_current_contract_version() -> None:
    expected_version = (REPO_ROOT / "scripts" / "ci" / "contract-version").read_text().strip()

    assert f'GYM_CI_CONTRACT_VERSION: "{expected_version}"' in GITLAB_PIPELINE.read_text()


def test_gitlab_adapter_selects_cpu_short_partition() -> None:
    assert 'GYM_SLURM_PARTITION: "cpu_short"' in GITLAB_PIPELINE.read_text()


@pytest.mark.parametrize(
    "failure",
    [
        "fatal: server certificate verification failed. CAfile: none CRLfile: none",
        "fatal: unable to access repository: Could not resolve host: github.com",
        "error: No space left on device (os error 28)",
        "Insufficient runner disk space: 1024 KiB available; 10485760 KiB required",
        "The hosted runner lost communication with the server",
        "fatal: unable to access 'https://github.com/o/r/': Failed to connect to github.com port 443 after 9 ms",
        pytest.param("E   OSError: [Errno 28] No space left on device", id="traceback-line"),
        pytest.param(
            "tests/test_app.py::test_passes PASSED\nerror: RPC failed; curl 56 Recv failure: Connection reset by peer",
            id="after-a-pytest-line",
        ),
        pytest.param("binary \x00 output\nfatal: Could not resolve host: github.com", id="after-a-nul-byte"),
    ],
)
def test_full_suite_failure_classifier_accepts_infrastructure_failures(tmp_path: Path, failure: str) -> None:
    log_path = tmp_path / "failed.log"
    log_path.write_text(failure)

    result = subprocess.run([str(IS_RETRYABLE_FULL_SUITE_FAILURE), str(log_path)], capture_output=True, text=True)

    assert result.returncode == 0
    assert "recognized runner or transport failure" in result.stdout


@pytest.mark.parametrize(
    "failure",
    [
        "FAILED tests/unit_tests/cli/test_cli.py::test_command - AssertionError",
        "No matching distribution found for deterministic-package==1.2.3",
        "ruff check failed: unused import",
        "curl: (7) Failed to connect to localhost port 8000 after 0 ms: Connection refused",
        pytest.param(
            "tests/test_app.py::test_limit_is_not_graded[No space left on device] PASSED [ 41%]", id="pytest-node-id"
        ),
        pytest.param("____ test_limit_is_not_graded[No space left on device] ____", id="pytest-failure-header"),
        pytest.param(
            "WARNING  resources_servers.example.app:app.py:205 attempt 1/3 failed: Connection reset by peer",
            id="captured-log-record",
        ),
    ],
)
def test_full_suite_failure_classifier_rejects_deterministic_failures(tmp_path: Path, failure: str) -> None:
    log_path = tmp_path / "failed.log"
    log_path.write_text(failure)

    result = subprocess.run([str(IS_RETRYABLE_FULL_SUITE_FAILURE), str(log_path)], capture_output=True, text=True)

    assert result.returncode == 1
    assert "do not contain a recognized" in result.stdout


def test_full_suite_retry_is_bounded_and_reruns_only_failed_jobs() -> None:
    workflow = RETRY_FULL_TEST_WORKFLOW.read_text()
    parsed = yaml.safe_load(workflow)

    assert set(parsed[True]) == {"workflow_dispatch"}
    assert set(parsed[True]["workflow_dispatch"]["inputs"]) == {"run_id"}
    assert parsed["concurrency"]["group"] == "retry-full-test-suite-${{ inputs.run_id }}"
    assert ".run_attempt == 1" in workflow
    assert ".head_repository.full_name == $repository" in workflow
    assert ".head_branch == $branch" in workflow
    assert "is_retryable_full_suite_failure.sh" in workflow
    assert "rerun-failed-jobs" in workflow
    assert 'select(.conclusion == "failure" and .name != "Server suite")' in workflow
    assert "At least one failed job was deterministic" in workflow
    assert "actions: write" in workflow


RETRY_FAILED_JOBS_FILTER = '.jobs[] | select(.conclusion == "failure" and .name != "Server suite") | .id'
RETRY_RUN_FIELDS = (
    "name",
    "path",
    "run_attempt",
    "status",
    "conclusion",
    "head_branch",
    "head_sha",
    "head_repository",
)
RETRY_HEAD_SHA = "a" * 40
FAILED_FULL_SUITE_RUN = {
    "name": "Full test suite",
    "path": ".github/workflows/full-test-suite.yml",
    "run_attempt": 1,
    "status": "completed",
    "conclusion": "failure",
    "head_branch": "main",
    "head_sha": RETRY_HEAD_SHA,
    "head_repository": "NVIDIA-NeMo/Gym",
}


def test_full_suite_retry_confines_actions_write_to_the_retry_job() -> None:
    workflow = yaml.safe_load(RETRY_FULL_TEST_WORKFLOW.read_text())
    classify = workflow["jobs"]["classify-failed-jobs"]
    retry = workflow["jobs"]["retry-failed-jobs"]

    assert workflow["permissions"] == {}
    assert set(workflow["jobs"]) == {"classify-failed-jobs", "retry-failed-jobs"}
    assert classify["permissions"] == {"actions": "read", "contents": "read"}
    assert retry["permissions"] == {"actions": "write"}
    assert retry["name"] == "Retry failed jobs"
    assert retry["needs"] == ["classify-failed-jobs"]
    assert "if" not in classify
    assert retry["if"] == "!cancelled() && needs.classify-failed-jobs.outputs.head_sha != ''"
    read_run, classify_step = classify["steps"]
    assert read_run["id"] == "run"
    assert classify["outputs"]["head_sha"] == "${{ steps.run.outputs.head_sha }}"
    assert classify_step["if"] == "steps.run.outputs.head_sha != ''"
    assert classify_step["env"] == {"HEAD_SHA": "${{ steps.run.outputs.head_sha }}"}
    assert "is_retryable_full_suite_failure.sh?ref=${HEAD_SHA}" in classify_step["run"]
    assert RETRY_FAILED_JOBS_FILTER in classify_step["run"]
    assert classify["env"]["RUN_ID"] == "${{ inputs.run_id }}"
    assert retry["env"]["HEAD_SHA"] == "${{ needs.classify-failed-jobs.outputs.head_sha }}"
    assert retry["env"]["RUN_ID"] == "${{ inputs.run_id }}"
    assert retry["env"]["DEFAULT_BRANCH"] == "${{ github.event.repository.default_branch }}"
    assert retry["env"]["RETRYABLE"] == "${{ needs.classify-failed-jobs.outputs.retryable }}"
    assert retry["env"]["CLASSIFIED_JOB_IDS"] == "${{ needs.classify-failed-jobs.outputs.failed_job_ids }}"
    [step] = retry["steps"]
    assert set(step) == {"name", "run"}, "the retry job must not run actions or a checkout"
    for repository_code in ("/contents/", "is_retryable", "/tmp/", "source ", "bash "):
        assert repository_code not in step["run"], repository_code
    assert RETRY_FAILED_JOBS_FILTER in step["run"]
    assert f"[{', '.join(f'.{field}' for field in RETRY_RUN_FIELDS)}.full_name] | @tsv" in step["run"]


def _run_retry_job(
    tmp_path: Path, run: dict, failed_job_ids: list[int], **env: str
) -> tuple[subprocess.CompletedProcess, str]:
    job = yaml.safe_load(RETRY_FULL_TEST_WORKFLOW.read_text())["jobs"]["retry-failed-jobs"]
    values = {
        "GH_TOKEN": "token",
        "CLASSIFY_RESULT": "success",
        "CLASSIFIED_JOB_IDS": "7 11",
        "DEFAULT_BRANCH": "main",
        "HEAD_SHA": RETRY_HEAD_SHA,
        "REPOSITORY": "NVIDIA-NeMo/Gym",
        "RETRYABLE": "true",
        "RUN_ID": "99",
        **env,
    }
    assert set(values) == set(job["env"])
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$*" >> "$GH_CALLS"\n'
        'case "$*" in\n'
        '  "api repos/NVIDIA-NeMo/Gym/actions/runs/99 --jq "*) printf "%s\\n" "$RUN_TSV";;\n'
        '  "api --paginate repos/NVIDIA-NeMo/Gym/actions/runs/99/attempts/1/jobs?per_page=100 --jq "*)\n'
        '    printf "%s" "$FAILED_JOB_IDS";;\n'
        '  "api --method POST repos/NVIDIA-NeMo/Gym/actions/runs/99/rerun-failed-jobs") ;;\n'
        '  *) echo "unexpected gh call: $*" >&2; exit 99;;\n'
        "esac\n"
    )
    gh.chmod(0o755)
    calls = tmp_path / "calls"
    result = subprocess.run(
        ["bash", "-e", "-c", job["steps"][0]["run"]],
        env={
            **os.environ,
            **values,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GH_CALLS": str(calls),
            "RUN_TSV": "\t".join(str(run[field]) for field in RETRY_RUN_FIELDS),
            "FAILED_JOB_IDS": "".join(f"{job_id}\n" for job_id in failed_job_ids),
        },
        capture_output=True,
        text=True,
    )
    return result, calls.read_text() if calls.exists() else ""


@pytest.mark.parametrize(
    ("run_change", "failed_job_ids", "env", "outcome"),
    [
        ({}, [11, 7], {}, "retried"),
        ({"run_attempt": 2}, [11, 7], {}, "skipped"),
        ({"name": "Other workflow"}, [11, 7], {}, "skipped"),
        ({"path": ".github/workflows/other.yml"}, [11, 7], {}, "skipped"),
        ({"head_branch": "feature"}, [11, 7], {}, "skipped"),
        ({"head_sha": "b" * 40}, [11, 7], {}, "skipped"),
        ({"head_repository": "fork/Gym"}, [11, 7], {}, "skipped"),
        ({"status": "in_progress"}, [11, 7], {}, "skipped"),
        ({"conclusion": "success"}, [11, 7], {}, "skipped"),
        ({}, [11, 7, 3], {}, "failed"),
        ({}, [11], {}, "failed"),
        ({}, [], {"CLASSIFIED_JOB_IDS": ""}, "failed"),
        ({}, [11, 7], {"RETRYABLE": "false"}, "deterministic"),
        ({}, [11, 7], {"CLASSIFY_RESULT": "failure", "RETRYABLE": "", "CLASSIFIED_JOB_IDS": ""}, "failed"),
    ],
)
def test_full_suite_retry_rechecks_the_run_before_retrying(
    tmp_path: Path, run_change: dict, failed_job_ids: list[int], env: dict, outcome: str
) -> None:
    result, calls = _run_retry_job(tmp_path, {**FAILED_FULL_SUITE_RUN, **run_change}, failed_job_ids, **env)

    assert ("api --method POST" in calls) == (outcome == "retried"), calls
    assert (result.returncode == 0) == (outcome != "failed"), result.stdout + result.stderr
    if outcome == "skipped":
        assert "is no longer a failed first attempt of Full test suite on main; not retrying." in result.stdout
    if outcome == "deterministic":
        assert "At least one failed job was deterministic; not retrying the run." in result.stdout


def _run_read_run_step(tmp_path: Path, run: dict, run_id: str) -> tuple[subprocess.CompletedProcess, str]:
    job = yaml.safe_load(RETRY_FULL_TEST_WORKFLOW.read_text())["jobs"]["classify-failed-jobs"]
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$*" >> "$GH_CALLS"\n'
        '[[ "$*" == "api repos/NVIDIA-NeMo/Gym/actions/runs/99" ]] || { echo "unexpected gh call: $*" >&2; exit 99; }\n'
        'printf "%s\\n" "$RUN_JSON"\n'
    )
    gh.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-e", "-c", job["steps"][0]["run"]],
        env={
            **os.environ,
            "GH_TOKEN": "token",
            "DEFAULT_BRANCH": "main",
            "REPOSITORY": "NVIDIA-NeMo/Gym",
            "RUN_ID": run_id,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GH_CALLS": str(tmp_path / "calls"),
            "GITHUB_OUTPUT": str(output),
            "RUN_JSON": json.dumps(
                {**run, "head_repository": {"full_name": run["head_repository"]}, "id": 99, "event": "push"}
            ),
        },
        capture_output=True,
        text=True,
    )
    return result, output.read_text()


@pytest.mark.parametrize(
    ("run_change", "run_id", "outcome"),
    [
        ({}, "99", "eligible"),
        ({"run_attempt": 2}, "99", "skipped"),
        ({"name": "Other workflow"}, "99", "skipped"),
        ({"path": ".github/workflows/other.yml"}, "99", "skipped"),
        ({"head_branch": "feature"}, "99", "skipped"),
        ({"head_repository": "fork/Gym"}, "99", "skipped"),
        ({"status": "in_progress", "conclusion": None}, "99", "skipped"),
        ({"conclusion": "success"}, "99", "skipped"),
        ({"head_sha": "not-a-sha"}, "99", "failed"),
        ({}, "0", "failed"),
        ({}, "99; ls", "failed"),
        ({}, "1" * 19, "failed"),
    ],
)
def test_full_suite_retry_reads_the_dispatched_run_first(
    tmp_path: Path, run_change: dict, run_id: str, outcome: str
) -> None:
    result, output = _run_read_run_step(tmp_path, {**FAILED_FULL_SUITE_RUN, **run_change}, run_id)

    assert (result.returncode == 0) == (outcome != "failed"), result.stdout + result.stderr
    assert output == (f"head_sha={RETRY_HEAD_SHA}\n" if outcome == "eligible" else "")
    if outcome == "skipped":
        assert "is not a failed first attempt of Full test suite on main; not retrying." in result.stdout
    if run_id != "99":
        assert "::error::" in result.stdout
        assert run_id not in result.stdout
        assert not (tmp_path / "calls").exists()


def test_github_full_test_jobs_reclaim_disk_before_dependency_restore() -> None:
    for workflow_path, expected_jobs in [(FULL_TEST_WORKFLOW, 2), (UNIT_TEST_WORKFLOW, 5)]:
        jobs = yaml.safe_load(workflow_path.read_text())["jobs"]
        checked_jobs = 0
        for job in jobs.values():
            steps = job.get("steps", [])
            cleanup = [i for i, step in enumerate(steps) if step.get("run") == "./scripts/ci/reclaim_runner_disk.sh"]
            if not cleanup:
                continue
            assert len(cleanup) == 1
            checked_jobs += 1
            dependencies = [
                i
                for i, step in enumerate(steps)
                if step.get("uses", "").startswith("actions/cache@") or step.get("name", "").startswith("Install ")
            ]
            assert dependencies
            assert all(cleanup[0] < i for i in dependencies)
        assert checked_jobs == expected_jobs


def test_scheduled_cicd_runs_do_not_cancel_in_progress() -> None:
    cicd_workflow = CICD_MAIN_WORKFLOW.read_text()
    unit_workflow = UNIT_TEST_WORKFLOW.read_text()

    assert (
        "concurrency:\n"
        "  group: ${{ github.workflow }}-${{ github.ref }}-${{ github.event_name }}\n"
        "  cancel-in-progress: ${{ github.event_name != 'schedule' }}\n" in cicd_workflow
    )
    assert "concurrency:" not in unit_workflow


def test_coverage_gate_compares_fractional_percentages() -> None:
    import tomllib

    coverage_report = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["coverage"]["report"]

    assert coverage_report["precision"] == 2
    assert coverage_report["fail_under"] == 95.0


def test_full_test_server_setup_exposes_uv_in_current_and_later_steps(tmp_path: Path) -> None:
    workflow = yaml.safe_load(FULL_TEST_WORKFLOW.read_text())
    setup = next(step["run"] for step in workflow["jobs"]["server-suite"]["steps"] if step["name"] == "Setup for test")
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    github_path = tmp_path / "github-path"
    calls = tmp_path / "uv-calls"
    installer = tmp_path / "install-uv.sh"
    installer.write_text(
        'mkdir -p "$HOME/.local/bin"\n'
        "cat > \"$HOME/.local/bin/uv\" <<'UV'\n"
        "#!/bin/sh\n"
        'echo "$*" >> "$UV_TEST_CALLS"\n'
        'case "$1" in\n'
        f"  --version) echo 'uv {UV_PIN}' ;;\n"
        "  venv) mkdir -p .venv/bin; : > .venv/bin/activate ;;\n"
        "  sync) ;;\n"
        "  *) exit 2 ;;\n"
        "esac\n"
        "UV\n"
        'chmod +x "$HOME/.local/bin/uv"\n'
    )
    # Replace network and system package setup, not the workflow's PATH handling.
    for name, body in {"curl": 'cat "$UV_TEST_INSTALLER"', "bash": "exit 0"}.items():
        executable = bin_dir / name
        executable.write_text(f"#!/bin/sh\n{body}\n")
        executable.chmod(0o755)
    env = os.environ.copy()
    env.update(
        HOME=str(home),
        PATH=f"{bin_dir}:/usr/bin:/bin",
        GITHUB_ENV=str(tmp_path / "github-env"),
        GITHUB_PATH=str(github_path),
        UV_INSTALL_URL=workflow["env"]["UV_INSTALL_URL"],
        UV_TEST_INSTALLER=str(installer),
        UV_TEST_CALLS=str(calls),
    )
    bash = shutil.which("bash")
    assert bash is not None

    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", setup],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert calls.read_text().splitlines() == ["--version", "venv", "sync --extra dev"]
    assert github_path.read_text().splitlines() == [str(home / ".local" / "bin")]
    env["PATH"] = f"{github_path.read_text().strip()}:{env['PATH']}"
    later_step = subprocess.run(
        [bash, "--noprofile", "--norc", "-ec", "uv --version"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert later_step.returncode == 0, later_step.stderr
    assert later_step.stdout.strip() == f"uv {UV_PIN}"


def test_full_test_suite_installs_telemetry_extra_for_coverage_gate() -> None:
    # The full test suite measures coverage against the repo-wide gate
    # (pyproject.toml fail_under). The tests/unit_tests/telemetry tests are gated on
    # nemo-lens (requires_lens), which only the telemetry extra installs. If the
    # full-test-suite install omits that extra, those tests skip, the telemetry
    # modules count as uncovered, and the gate fails below its threshold.
    workflow = FULL_TEST_WORKFLOW.read_text()

    assert "uv sync" in workflow, "full test suite must install dependencies with uv sync"
    sync_lines = [line for line in workflow.splitlines() if "uv sync" in line]
    assert any("--extra telemetry" in line for line in sync_lines), (
        "full-test-suite.yml must sync the telemetry extra so the nemo-lens-gated "
        "telemetry tests run and the coverage gate is not starved: " + repr(sync_lines)
    )


def test_cicd_main_wires_preflight_cpu_and_gpu_workflows() -> None:
    workflow = CICD_MAIN_WORKFLOW.read_text()
    results_path = (
        "${{ runner.temp }}/nemo-gym-gpu-e2e/"
        "${{ github.run_id }}-${{ github.run_attempt }}/${{ matrix.artifact_name }}"
    )

    assert "      - main\n" in workflow
    assert '      - "pull-request/[0-9]+"\n' in workflow
    assert "deploy-release" not in workflow
    # container_build/gpu_e2e_tests/provider_e2e_tests run on a periodic
    # schedule (or on-demand via workflow_dispatch) instead of on every PR
    # push, since they compete for the shared, contention-prone
    # nemo-ci-aws-gpu-x2 runner pool.
    assert '    - cron: "0 */4 * * *"' in workflow
    assert "  workflow_dispatch:" in workflow
    assert "      send_notification:" in workflow
    assert "  contents: read\n" in workflow
    assert "  pull-requests: read\n" in workflow
    assert workflow.count("id-token:") == 2
    assert _cicd_main_jobs()["pre-flight"]["permissions"] == {
        "contents": "read",
        "pull-requests": "read",
        "id-token": "write",
    }
    assert "uses: $/.github/workflows/unit-tests.yml" in workflow
    jobs = _cicd_main_jobs()
    base_ref = "${{ needs.pre-flight.outputs.base_ref }}"
    assert jobs["unit_tests"]["with"]["base-ref"] == base_ref
    assert jobs["harness_conformance"]["with"]["base-ref"] == (
        "${{ github.event.merge_group.base_sha || "
        "(github.ref == 'refs/heads/main' && github.event.before) || needs.pre-flight.outputs.base_ref }}"
    )
    assert [
        step["with"]["base-ref"]
        for step in jobs["classify_changes"]["steps"]
        if step.get("uses") == "./.github/actions/classify-changes"
    ] == [base_ref]
    assert "uses: ./.github/actions/classify-changes" in workflow
    assert "uses: $/.github/actions/test-template" in workflow
    assert "base-ref: ${{ needs.pre-flight.outputs.base_ref }}" in workflow
    assert "needs: [pre-flight, classify_changes, cicd-wait-for-ci-command, unit_tests]" in workflow
    assert "needs: [pre-flight, classify_changes, unit_tests, container_build]" in workflow
    # Only unit_tests still uses the plain docs-only gate; container_build/
    # gpu_e2e_tests/provider_e2e_tests are schedule/workflow_dispatch-gated
    # instead (checked in test_cicd_nightly_jobs_require_upstream_success).
    assert workflow.count("if: needs.classify_changes.outputs.docs_only != 'true'") == 1
    assert "if: false" not in workflow
    assert "Temporarily disabled" not in workflow
    assert "needs.pre-flight.outputs.docs_only" not in workflow
    runner_label = (
        "runs-on: ${{ startsWith(needs.pre-flight.outputs.runner_prefix, 'ephe-v2-') "
        "&& format('{0}-a{1}', needs.pre-flight.outputs.runner_prefix, github.run_attempt) "
        "|| needs.pre-flight.outputs.runner_prefix }}"
    )
    assert runner_label in workflow
    assert "matrix:" in workflow
    assert "script: ${{ matrix.script }}" in workflow
    assert "test-type: ${{ matrix.test_type }}" in workflow
    assert "test-data-path: ${{ needs.pre-flight.outputs.test_data_path }}" in workflow
    assert "container-image: ${{ needs.container_build.outputs.image }}" in workflow
    assert "model: ${{ matrix.model }}" in workflow
    assert "model-revision: ${{ matrix.model_revision }}" in workflow
    assert "hf-cache-path:" not in workflow
    assert f"results-path: {results_path}" in workflow
    assert f"path: {results_path}" in workflow


def test_cicd_container_build_pushes_sha_image_after_unit_tests() -> None:
    workflow = CICD_MAIN_WORKFLOW.read_text()

    assert "name: Build Gym container" in workflow
    runner_label = (
        "runs-on: ${{ startsWith(needs.pre-flight.outputs.runner_prefix, 'ephe-v2-') "
        "&& format('{0}-a{1}', needs.pre-flight.outputs.runner_prefix, github.run_attempt) "
        "|| needs.pre-flight.outputs.runner_prefix }}"
    )
    assert runner_label in workflow
    assert "uses: docker/setup-buildx-action@8d2750c68a42422c14e847fe6c8ac0403b4cbd6f" in workflow
    assert "uses: docker/build-push-action@ca052bb54ab0790a636c9b5f226502c73d547a25" in workflow
    assert "build-contexts: nemo-gym=." in workflow
    assert "target: release" in workflow
    assert "push: true" in workflow
    assert 'echo "image=$REGISTRY/gym:$GITHUB_SHA"' in workflow
    assert "cache-from: type=registry" in workflow
    assert "cache-to: type=registry" in workflow
    assert "NEMO_GYM_PREFETCH_CONFIGS=tests/e2e/gpu_e2e.yaml" in workflow


def test_cicd_summary_accepts_only_expected_docs_only_skips() -> None:
    workflow = CICD_MAIN_WORKFLOW.read_text()

    assert (
        "needs: [pre-flight, classify_changes, cicd-wait-for-ci-command, component_locks, unit_tests, container_build, gpu_e2e_tests, provider_e2e_tests]"
        in workflow
    )
    assert "if: always() && !cancelled()" in workflow
    assert '"$PREFLIGHT_RESULT" != "success"' in workflow
    assert '"$CLASSIFY_RESULT" != "success"' in workflow
    assert '"$DOCS_ONLY" == "true"' in workflow
    assert '"$IS_NIGHTLY" == "true"' in workflow
    assert "PROVIDER_E2E_TEST_RESULT: ${{ needs.provider_e2e_tests.result }}" in workflow
    assert "COMPONENT_LOCKS_RESULT: ${{ needs.component_locks.result }}" in workflow
    assert '"$UNIT_TEST_RESULT" != "success" && "$UNIT_TEST_RESULT" != "skipped"' in workflow


def _cicd_main_jobs() -> dict:
    return yaml.safe_load(CICD_MAIN_WORKFLOW.read_text())["jobs"]


def _run_step(job_name: str, step_name: str, env_overrides: dict[str, str]) -> subprocess.CompletedProcess[str]:
    steps = _cicd_main_jobs()[job_name]["steps"]
    (script,) = (step["run"] for step in steps if step.get("name") == step_name)
    env = os.environ.copy()
    env.update(env_overrides)
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)


_ALL_SUCCESS_RESULTS = {
    "CI_COMMAND_RESULT": "success",
    "PREFLIGHT_RESULT": "success",
    "CLASSIFY_RESULT": "success",
    "COMPONENT_LOCKS_RESULT": "success",
    "DOCS_ONLY": "false",
    "UNIT_TEST_RESULT": "success",
    "CONTAINER_BUILD_RESULT": "success",
    "GPU_E2E_TEST_RESULT": "success",
    "PROVIDER_E2E_TEST_RESULT": "success",
}


@pytest.mark.parametrize(
    ("event_name", "overrides", "expect_success"),
    [
        # PR/push events never gate on the nightly-only jobs.
        ("pull_request", {}, True),
        ("push", {"CI_COMMAND_RESULT": "failure"}, False),
        ("push", {"CI_COMMAND_RESULT": "cancelled"}, False),
        ("push", {"CI_COMMAND_RESULT": "skipped"}, False),
        ("push", {"CI_COMMAND_RESULT": ""}, False),
        ("push", {"DOCS_ONLY": "true", "UNIT_TEST_RESULT": "skipped", "CI_COMMAND_RESULT": "failure"}, False),
        ("schedule", {"CI_COMMAND_RESULT": "failure"}, False),
        ("workflow_dispatch", {"CI_COMMAND_RESULT": "failure"}, False),
        ("pull_request", {"CONTAINER_BUILD_RESULT": "failure"}, True),
        ("pull_request", {"UNIT_TEST_RESULT": "failure"}, False),
        ("push", {"COMPONENT_LOCKS_RESULT": "failure"}, False),
        ("merge_group", {"COMPONENT_LOCKS_RESULT": "cancelled"}, False),
        ("push", {"COMPONENT_LOCKS_RESULT": "skipped"}, False),
        ("push", {"COMPONENT_LOCKS_RESULT": ""}, False),
        (
            "push",
            {"DOCS_ONLY": "true", "UNIT_TEST_RESULT": "skipped", "COMPONENT_LOCKS_RESULT": "failure"},
            False,
        ),
        (
            "pull_request",
            {"DOCS_ONLY": "true", "UNIT_TEST_RESULT": "skipped"},
            True,
        ),
        (
            "pull_request",
            {"DOCS_ONLY": "true", "UNIT_TEST_RESULT": "success"},
            False,
        ),
        # Nightly/manual runs: docs_only no longer short-circuits the
        # nightly-job check (the bug fixed in this PR).
        ("schedule", {}, True),
        ("schedule", {"CONTAINER_BUILD_RESULT": "failure"}, False),
        ("schedule", {"GPU_E2E_TEST_RESULT": "failure"}, False),
        ("schedule", {"PROVIDER_E2E_TEST_RESULT": "failure"}, False),
        ("schedule", {"PROVIDER_E2E_TEST_RESULT": "skipped"}, True),
        (
            "schedule",
            {"DOCS_ONLY": "true", "UNIT_TEST_RESULT": "skipped", "CONTAINER_BUILD_RESULT": "failure"},
            False,
        ),
        (
            "schedule",
            {"DOCS_ONLY": "true", "UNIT_TEST_RESULT": "skipped"},
            True,
        ),
        ("schedule", {"UNIT_TEST_RESULT": "failure"}, False),
        ("schedule", {"COMPONENT_LOCKS_RESULT": "failure"}, False),
        ("workflow_dispatch", {"CONTAINER_BUILD_RESULT": "failure"}, False),
        ("workflow_dispatch", {}, True),
    ],
)
def test_nemo_cicd_test_gate_matches_event_and_job_results(
    event_name: str, overrides: dict[str, str], expect_success: bool
) -> None:
    is_nightly = "true" if event_name in ("schedule", "workflow_dispatch") else "false"
    env = {"EVENT_NAME": event_name, "IS_NIGHTLY": is_nightly, **_ALL_SUCCESS_RESULTS, **overrides}

    result = _run_step("Nemo_CICD_Test", "Check test results", env)

    assert (result.returncode == 0) == expect_success, result.stdout + result.stderr


def test_component_lock_freshness_runs_in_required_pipeline() -> None:
    """Check every managed lock on Ubuntu before the required summary can pass."""
    jobs = _cicd_main_jobs()
    locks = jobs["component_locks"]
    assert locks["uses"] == "$/.github/workflows/component-locks.yml"
    assert "if" not in locks
    assert "component_locks" in jobs["Nemo_CICD_Test"]["needs"]
    workflow = yaml.load((REPO_ROOT / ".github/workflows/component-locks.yml").read_text(), Loader=yaml.BaseLoader)
    assert "workflow_call" in workflow["on"]
    check = workflow["jobs"]["check"]
    assert check["strategy"]["matrix"]["os"] == ["ubuntu-latest"]
    assert any("python scripts/component_locks.py" in step.get("run", "") for step in check["steps"])


def test_cicd_nightly_jobs_require_upstream_success() -> None:
    workflow = CICD_MAIN_WORKFLOW.read_text()

    # `is_nightly` is a single source of truth on classify_changes, referenced
    # by three downstream jobs (container_build, gpu_e2e_tests, and
    # provider_e2e_tests) instead of each re-deriving github.event_name.
    # notify-failure deliberately does NOT use it (see
    # test_notify_failure_fires_even_if_classify_changes_is_skipped for why).
    # Neither does publish_docs, which keeps the former workflow_run filter.
    assert workflow.count("needs.classify_changes.outputs.is_nightly == 'true'") == 3
    non_definition = workflow.replace(
        "is_nightly: ${{ github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' }}", ""
    )
    assert non_definition.count("github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'") == 2
    assert "needs.pre-flight.result == 'success' &&" in workflow
    assert workflow.count("needs.classify_changes.result == 'success' &&") == 3
    assert "(needs.unit_tests.result == 'success' || needs.unit_tests.result == 'skipped')" in workflow
    assert "needs.container_build.result == 'success'" in workflow


def test_cicd_docs_only_nightly_jobs_override_skipped_unit_status() -> None:
    jobs = _cicd_main_jobs()

    # Scheduled docs-only runs skip unit_tests. The explicit status function
    # makes GitHub evaluate each downstream condition instead of applying its
    # implicit success() check to the skipped dependency first.
    for job_name in ("container_build", "gpu_e2e_tests", "provider_e2e_tests"):
        condition = jobs[job_name]["if"]
        assert "always() && !cancelled() &&" in condition
        assert ("(needs.unit_tests.result == 'success' || needs.unit_tests.result == 'skipped')") in condition


@pytest.mark.parametrize(
    ("ref", "allowed"),
    [
        ("main", "true"),
        ("r0.5.1", "true"),
        ("r0.5.10", "true"),
        ("r1.0.0", "true"),
        ("feature-branch", "false"),
        ("gym-nightly-heavy-ci", "false"),
        ("r0.5", "false"),
    ],
)
def test_notify_failure_ref_check_allows_only_main_and_release_branches(
    ref: str, allowed: str, tmp_path: Path
) -> None:
    jobs = yaml.safe_load(CICD_MAIN_WORKFLOW.read_text())["jobs"]
    (script,) = (step["run"] for step in jobs["notify-failure"]["steps"] if step.get("id") == "ref_check")

    output_path = tmp_path / f"github_output_{ref}"
    output_path.write_text("")
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "REF": ref, "GITHUB_OUTPUT": str(output_path)},
    )

    assert f"allowed={allowed}" in output_path.read_text(), (result.stdout, result.stderr)


def test_notification_workflows_use_pinned_shared_summary_without_checkout() -> None:
    expected_action = (
        "NVIDIA-NeMo/FW-CI-templates/.github/actions/notify-ci-failure@60ab30e64eef6e68648a3c6c31c7521ac686420b"
    )
    ref_scripts = []
    for workflow_file in (CICD_MAIN_WORKFLOW, FULL_TEST_WORKFLOW, COOKBOOK_WORKFLOW):
        jobs = yaml.safe_load(workflow_file.read_text())["jobs"]
        notify = jobs["notify-failure"]
        steps = notify["steps"]
        (ref_step,) = (step for step in steps if step.get("id") == "ref_check")
        (notify_step,) = (step for step in steps if step.get("name") == "Notify Gym alerts channel")

        ref_scripts.append(ref_step["run"])
        assert ref_step["env"] == {"REF": "${{ github.ref_name }}"}
        assert notify_step["if"] == "steps.ref_check.outputs.allowed == 'true'"
        assert notify_step["uses"] == expected_action, workflow_file
        assert notify_step["with"] == {
            "needs-json": "${{ toJSON(needs) }}",
            "webhook": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
        }
        assert notify["environment"] == "main"
        assert notify["permissions"] == {}
        assert all("checkout" not in step.get("uses", "") for step in steps)
        excluded_jobs = {"notify-failure", "merge-queue-notification"}
        if workflow_file == CICD_MAIN_WORKFLOW:
            # Harness P0 and compliance are reported separately and are not part of Gym's nightly gate.
            # Docs publication runs after the notification.
            excluded_jobs |= {"harness_conformance", "environment_server_compliance", "publish_docs"}
        assert set(notify["needs"]) == set(jobs) - excluded_jobs
        assert "failure()" in notify["if"]
        assert "always() && !cancelled()" in notify["if"]
        assert "needs." not in notify["if"]
        assert "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'" in notify["if"]
    assert len(set(ref_scripts)) == 1


def test_full_test_suite_runs_on_schedule_and_dispatch_not_push() -> None:
    workflow = FULL_TEST_WORKFLOW.read_text()
    on_block = workflow.split("\non:", 1)[1].split("\nconcurrency:", 1)[0]

    assert '    - cron: "0 */4 * * *"' in on_block
    assert "  workflow_dispatch:" in on_block
    assert "      send_notification:" in on_block
    assert "push:" not in on_block


def test_full_test_suite_pushes_images_only_from_main() -> None:
    """Every ECR login and crane push is gated on exactly `refs/heads/main`."""
    jobs = yaml.safe_load(FULL_TEST_WORKFLOW.read_text())["jobs"]
    conditions = [jobs["offline-image"]["if"]]
    for name, job in jobs.items():
        for step in job.get("steps", []):
            if name != "offline-image" and (
                "amazon-ecr-login" in step.get("uses", "") or "crane" in step.get("run", "")
            ):
                conditions.append(step["if"])

    assert len(conditions) == 3
    for condition in conditions:
        assert "github.ref == 'refs/heads/main'" in condition
        assert condition.count("refs/") == 1, condition


def test_notify_failure_respects_send_notification_input() -> None:
    guard = "(github.event_name != 'workflow_dispatch' || inputs.send_notification)"
    for workflow_file in (CICD_MAIN_WORKFLOW, FULL_TEST_WORKFLOW, COOKBOOK_WORKFLOW):
        workflow = yaml.safe_load(workflow_file.read_text())
        assert guard in workflow["jobs"]["notify-failure"]["if"], workflow_file
        # PyYAML reads the `on` key as the boolean True.
        dispatch_input = workflow[True]["workflow_dispatch"]["inputs"]["send_notification"]
        assert (dispatch_input["type"], dispatch_input["default"]) == ("boolean", True), workflow_file


def test_notify_failure_fires_even_if_classify_changes_is_skipped() -> None:
    # classify_changes has no explicit `if:`, so it (and all its outputs,
    # including literal ones like is_nightly) is skipped whenever pre-flight
    # fails. notify-failure's *gating* condition must not depend on that
    # output, or a pre-flight failure on a nightly run would silently
    # suppress the alert; classify_changes may still appear in `needs:` for
    # message content (its always()/!cancelled() `if:` doesn't require it
    # to have succeeded).
    jobs = yaml.safe_load(CICD_MAIN_WORKFLOW.read_text())["jobs"]
    notify_if = jobs["notify-failure"]["if"]

    assert "needs.classify_changes" not in notify_if
    assert "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'" in notify_if
    assert "always()" in notify_if


def test_shared_change_classifier_matches_gym_docs_and_server_paths() -> None:
    action = CLASSIFY_CHANGES_ACTION.read_text()
    unit_workflow = UNIT_TEST_WORKFLOW.read_text()

    for path in ("**.md", "fern/**", "LICENSE"):
        assert path in action
    for path in (
        "resources_servers/**",
        "responses_api_agents/**",
        "responses_api_models/**",
        "environment_servers/**",
    ):
        assert path in action

    assert "uses: ./.github/actions/classify-changes" in unit_workflow
    assert "base-ref: ${{ inputs.base-ref || github.event.pull_request.base.sha || '' }}" in unit_workflow
    assert "force-run-all: ${{ inputs.base-ref == '' && github.event_name != 'pull_request' }}" in unit_workflow
    assert "gh pr view" not in action
    assert "DOCS_ONLY_LABEL" not in action


def test_test_template_runs_cpu_or_gpu_script_in_container() -> None:
    action = TEST_TEMPLATE_ACTION.read_text()

    assert '        case "$TEST_TYPE" in' in action
    assert "          cpu)" in action
    assert "          gpu)" in action
    assert "gpu_args=(--runtime=nvidia --gpus all)" in action
    assert 'docker pull "$CONTAINER_IMAGE"' in action
    assert '--volume "$TEST_DATA_PATH:/home/TestData"' in action
    assert '--env "TEST_DATA_PATH=/home/TestData"' in action
    assert '--env "HF_HOME=/home/TestData/HF_HOME"' in action
    assert '--volume "$RESULTS_PATH:$CONTAINER_RESULTS_DIR"' in action
    assert '--env "MODEL=$MODEL"' in action
    assert '--env "MODEL_REVISION=$MODEL_REVISION"' in action
    assert 'TEST_DATA_PATH="$(prepare_mount_source test-data-path "$TEST_DATA_PATH")"' in action
    assert '-e -u -o pipefail "$TEST_SCRIPT"' in action
    assert "continue-on-error: true" in action
    assert "      if: always()" in action
    assert "TEST_OUTCOME: ${{ steps.test.outcome }}" in action
    assert 'echo "::notice title=Test result::$TEST_SCRIPT — PASSED"' in action
    assert 'echo "::error title=Test result::$TEST_SCRIPT — FAILED"' in action
    assert '} >> "$GITHUB_STEP_SUMMARY"' in action
    assert "┌─ launching test ─" in action
    assert "║   ✅  PASSED" in action
    assert "║   ❌  FAILED" in action
    assert action.count("required: true") == 4


def test_gpu_e2e_matrix_uses_qwen_smoke_config() -> None:
    workflow = CICD_MAIN_WORKFLOW.read_text()
    config = GPU_E2E_CONFIG.read_text()
    dataset = json.loads(GPU_E2E_DATASET.read_text())

    assert "fail-fast: false" in workflow
    assert "- name: GPU E2E - Qwen vLLM rollout" in workflow
    assert "script: ./tests/e2e/gpu_e2e_test.sh" in workflow
    assert "test_type: gpu" in workflow

    assert "resources_servers/string_match/configs/string_match.yaml" in config
    assert "responses_api_models/vllm_model/configs/vllm_model.yaml" in config
    assert "skip_venv_if_present: true" in config
    assert QWEN_MODEL in config
    assert dataset["expected_answer"] == "Paris"
    assert dataset["extraction_mode"] == "final_answer"
    assert dataset["case_sensitive"] is False


def _valid_gpu_rollout() -> dict:
    return {
        "response": {
            "status": "completed",
            "error": None,
            "model": QWEN_MODEL,
            "usage": {"input_tokens": 12, "output_tokens": 6},
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Final answer: Paris"}],
                }
            ],
        },
        "reward": 1.0,
        "expected_answer": "Paris",
        "extracted_answer": "Paris",
        "agent_ref": {"name": "string_match_simple_agent"},
    }


def _run_gpu_rollout_verifier(tmp_path: Path, rollout: dict) -> subprocess.CompletedProcess[str]:
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(json.dumps(rollout) + "\n")
    return subprocess.run(
        [
            sys.executable,
            str(GPU_E2E_VERIFIER),
            "--rollouts",
            str(rollouts_path),
            "--expected-model",
            QWEN_MODEL,
            "--expected-answer",
            "Paris",
        ],
        capture_output=True,
        text=True,
    )


def test_gpu_e2e_verifier_accepts_successful_qwen_rollout(tmp_path: Path) -> None:
    result = _run_gpu_rollout_verifier(tmp_path, _valid_gpu_rollout())

    assert result.returncode == 0, result.stderr


def test_gpu_e2e_verifier_accepts_case_insensitive_reward(tmp_path: Path) -> None:
    rollout = _valid_gpu_rollout()
    rollout["response"]["output"][0]["content"][0]["text"] = "Final answer: paris"
    rollout["extracted_answer"] = "paris"

    result = _run_gpu_rollout_verifier(tmp_path, rollout)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("failure", ["wrong-model", "zero-reward"])
def test_gpu_e2e_verifier_rejects_vacuous_rollout(tmp_path: Path, failure: str) -> None:
    rollout = _valid_gpu_rollout()
    if failure == "wrong-model":
        rollout["response"]["model"] = "unexpected/model"
    else:
        rollout["reward"] = 0.0

    result = _run_gpu_rollout_verifier(tmp_path, rollout)

    assert result.returncode != 0


def test_provider_e2e_matrix_selects_config_model_and_secret_by_name() -> None:
    workflow = CICD_MAIN_WORKFLOW.read_text()

    assert "provider_e2e_tests:" in workflow
    assert "TEMPORARILY DISABLED: this live Fireworks smoke test is currently failing." in workflow
    assert "false &&" in workflow
    assert "name: ${{ matrix.provider }}-e2e" in workflow
    assert "timeout-minutes: 20" in workflow
    assert "provider: fireworks" in workflow
    assert "config: responses_api_models/inference_provider/configs/fireworks.yaml" in workflow
    assert "model: accounts/fireworks/models/gpt-oss-20b" in workflow
    assert "MODEL_API_KEY: ${{ secrets.FIREWORKS }}" in workflow
    assert "secrets[" not in workflow
    assert "model-api-key:" not in workflow
    assert "needs: [classify_changes, cicd-wait-for-ci-command, unit_tests]" in workflow
    assert "runs-on: ubuntu-latest" in workflow
    assert "UV_VERSION=\"$(sed -n 's/^ARG UV_VERSION=//p' docker/Dockerfile)\"" in workflow
    assert 'curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh' in workflow
    assert not re.search(r"astral\.sh/uv/\d", workflow)  # no hard-coded uv version; read from docker/Dockerfile
    assert "E2E_MODEL: ${{ matrix.model }}" in workflow
    assert "E2E_PROVIDER_CONFIG: ${{ matrix.config }}" in workflow
    assert "run: bash tests/e2e/run_inference_provider_e2e.sh" in workflow

    script = INFERENCE_PROVIDER_E2E_SCRIPT.read_text()
    assert "E2E_PROVIDER_CONFIG" in script
    assert "E2E_MODEL" in script
    assert "MODEL_API_KEY" in script
    assert "--model-api-key" not in script
    assert "tests/e2e/inference_provider_smoke.jsonl" in script
    assert "--max-output-tokens 4096" in script

    env_config = (REPO_ROOT / "tests" / "e2e" / "inference_provider_env.yaml").read_text()
    assert "max_policy_calls: 2" in env_config


def _valid_inference_provider_rollout() -> dict:
    return {
        "reward": 1.0,
        "response": {
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "usage": {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42},
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"city": "San Francisco"}',
                    "call_id": "weather-call",
                },
                {
                    "type": "function_call_output",
                    "call_id": "weather-call",
                    "output": (
                        '{"city": "San Francisco", "weather_description": "The weather in San Francisco is cold."}'
                    ),
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "It is cold in San Francisco."}],
                },
            ],
        },
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rollout: rollout["response"].update(status="incomplete"),
        lambda rollout: rollout["response"]["usage"].update(input_tokens=0),
        lambda rollout: rollout["response"]["usage"].update(output_tokens=0),
        lambda rollout: rollout["response"]["output"].__setitem__(slice(0, 1), []),
        lambda rollout: rollout["response"]["output"][1].update(call_id="wrong-call"),
        lambda rollout: rollout["response"]["output"][-1].update(content=[]),
    ],
)
def test_inference_provider_rollout_verifier_rejects_invalid_tool_loop(tmp_path: Path, mutate) -> None:
    rollout = _valid_inference_provider_rollout()
    mutate(rollout)
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(f"{json.dumps(rollout)}\n")

    result = subprocess.run(
        [sys.executable, str(INFERENCE_PROVIDER_ROLLOUT_VERIFIER), "--rollouts", str(rollouts_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0


def test_inference_provider_rollout_verifier_accepts_completed_tool_loop(tmp_path: Path) -> None:
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(f"{json.dumps(_valid_inference_provider_rollout())}\n")

    result = subprocess.run(
        [sys.executable, str(INFERENCE_PROVIDER_ROLLOUT_VERIFIER), "--rollouts", str(rollouts_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_inference_provider_rollout_verifier_reports_incomplete_reason(tmp_path: Path) -> None:
    rollout = _valid_inference_provider_rollout()
    rollout["response"].update(
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(f"{json.dumps(rollout)}\n")

    result = subprocess.run(
        [sys.executable, str(INFERENCE_PROVIDER_ROLLOUT_VERIFIER), "--rollouts", str(rollouts_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "max_output_tokens" in result.stderr


def test_runner_disk_reclamation_fails_fast_when_space_is_still_low(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "sudo", "#!/usr/bin/env bash\nexit 0\n")
    _write_executable(
        bin_dir / "df",
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "-Pk" ]]; then\n'
        "  printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n/dev/root 1000 901 99 91%% /\\n'\n"
        "else\n"
        "  printf 'Filesystem Size Used Avail Use%% Mounted on\\n/dev/root 1G 901M 99M 91%% /\\n'\n"
        "fi\n",
    )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "RUNNER_ENVIRONMENT": "github-hosted",
            "GITHUB_WORKSPACE": str(tmp_path),
            "GYM_CI_MIN_FREE_DISK_KB": "100",
        }
    )

    result = subprocess.run([str(RECLAIM_RUNNER_DISK)], capture_output=True, text=True, env=env)

    assert result.returncode == 1
    assert "Insufficient runner disk space: 99 KiB available; 100 KiB required" in result.stderr


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(contents)
    path.chmod(0o755)


@pytest.mark.parametrize(
    "failure", ["none", "interrupted", "permanent", "download_timeout", "index_failure", "git_ppa_unavailable"]
)
def test_system_dependency_install_recovers_interrupted_configuration(tmp_path: Path, failure: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    installed = tmp_path / "installed"
    _write_executable(bin_dir / "sudo", '#!/bin/sh\nexec "$@"\n')
    _write_executable(
        bin_dir / "timeout",
        '#!/bin/sh\nshift\nexport INSTALL_TEST_BOUNDED=1\nexec "$@"\n',
    )
    _write_executable(
        bin_dir / "dpkg",
        """#!/bin/sh
set -eu
test "$DEBIAN_FRONTEND" = noninteractive
test "$*" = '--configure -a'
test "${INSTALL_TEST_BOUNDED:-0}" = 0
rm -f "$INSTALL_TEST_STATE/interrupted"
""",
    )
    _write_executable(
        bin_dir / "apt-get",
        """#!/bin/sh
set -eu
if test "$1" = update; then
    test "$INSTALL_TEST_BOUNDED" = 1
    echo update >> "$INSTALL_TEST_STATE/calls"
    # Container APT update hooks may clear completed and partial downloads.
    rm -f "$INSTALL_TEST_STATE/downloaded" "$INSTALL_TEST_STATE/partial"
    if test "$INSTALL_TEST_FAILURE" = index_failure && ! test -f "$INSTALL_TEST_STATE/index-attempted"; then
        touch "$INSTALL_TEST_STATE/index-attempted"
        exit 100
    fi
    exit 0
fi
test "$1" = install
test "$DEBIAN_FRONTEND" = noninteractive
# An installed runner tool must not require its newer PPA candidate.
if test "$INSTALL_TEST_FAILURE" = git_ppa_unavailable; then
    case " $* " in
        *' --no-upgrade '*) ;;
        *) echo 'git-core PPA: 503 Service Unavailable' >&2; exit 100 ;;
    esac
fi
case " $* " in
    *' --download-only '*)
        test "$INSTALL_TEST_BOUNDED" = 1
        echo download >> "$INSTALL_TEST_STATE/calls"
        if test "$INSTALL_TEST_FAILURE" = download_timeout && ! test -f "$INSTALL_TEST_STATE/partial"; then
            touch "$INSTALL_TEST_STATE/partial"
            exit 124
        fi
        touch "$INSTALL_TEST_STATE/downloaded"
        exit 0
        ;;
esac
# Package configuration must never run under the per-attempt network timeout.
test "${INSTALL_TEST_BOUNDED:-0}" = 0
test -f "$INSTALL_TEST_STATE/downloaded"
case " $* " in *' --no-download '*) ;; *) exit 2 ;; esac
echo install >> "$INSTALL_TEST_STATE/calls"
if test "$INSTALL_TEST_FAILURE" = permanent; then exit 100; fi
if test "$INSTALL_TEST_FAILURE" = interrupted && ! test -f "$INSTALL_TEST_STATE/attempted"; then
    touch "$INSTALL_TEST_STATE/attempted" "$INSTALL_TEST_STATE/interrupted"
    exit 100
fi
if test -f "$INSTALL_TEST_STATE/interrupted"; then
    echo 'dpkg was interrupted' >&2
    exit 100
fi
printf '%s\\n' "$@" > "$INSTALL_TEST_STATE/installed"
""",
    )
    env = os.environ.copy()
    env.update(
        PATH=f"{bin_dir}:{env['PATH']}",
        RUNNER_TEMP=str(tmp_path / "runner"),
        GITHUB_ENV=str(tmp_path / "github-env"),
        INSTALL_TEST_STATE=str(tmp_path),
        INSTALL_TEST_FAILURE=failure,
        GYM_CI_APT_ETC=str(tmp_path / "no-apt-etc"),
    )

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "ci" / "install_test_dependencies.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )

    if failure == "permanent":
        assert result.returncode != 0
        assert not installed.exists()
        assert calls.read_text().splitlines().count("install") == 4
    else:
        assert result.returncode == 0, result.stderr
        assert {"--no-install-recommends", "--no-upgrade", "build-essential", "ffmpeg"} <= set(
            installed.read_text().splitlines()
        )
        assert not (tmp_path / "interrupted").exists()
        assert calls.read_text().splitlines().count("install") == (2 if failure == "interrupted" else 1)
    assert calls.read_text().splitlines().count("download") == (
        4 if failure == "permanent" else 2 if failure in {"interrupted", "download_timeout"} else 1
    )
    assert calls.read_text().splitlines().count("update") == (2 if failure == "index_failure" else 1)
    assert (tmp_path / "github-env").read_text() == f"UV_PYTHON_INSTALL_DIR={tmp_path}/runner/uv-python\n"


@pytest.mark.parametrize("mirror_works", [True, False])
def test_system_dependency_install_tries_the_aws_mirror_before_the_runner_sources(
    tmp_path: Path, mirror_works: bool
) -> None:
    apt_etc = tmp_path / "apt-etc"
    (apt_etc / "sources.list.d").mkdir(parents=True)
    runner_sources = "Types: deb\nURIs: http://archive.ubuntu.com/ubuntu/\nSuites: noble noble-updates\n"
    (apt_etc / "sources.list.d" / "ubuntu.sources").write_text(runner_sources)
    ppa = "deb https://ppa.launchpadcontent.net/git-core/ppa/ubuntu noble main\n"
    (apt_etc / "sources.list.d" / "git-core.list").write_text(ppa)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "sudo", '#!/bin/sh\nexec "$@"\n')
    _write_executable(bin_dir / "timeout", '#!/bin/sh\nshift\nexec "$@"\n')
    _write_executable(bin_dir / "dpkg", "#!/bin/sh\nexit 0\n")
    _write_executable(
        bin_dir / "apt-get",
        """#!/bin/sh
set -eu
sources=runner
if test -n "${APT_CONFIG:-}"; then
    parts=$(sed -n 's/^Dir::Etc::SourceParts "\\(.*\\)";$/\\1/p' "$APT_CONFIG")
    grep -q 'URIs: http://mirror.test/ubuntu/' "$parts/ubuntu.sources"
    grep -q 'ppa.launchpadcontent.net' "$parts/git-core.list"
    sources=mirror
fi
echo "$1 $sources" >> "$INSTALL_TEST_STATE/calls"
if test "$sources" = mirror && test "$INSTALL_TEST_MIRROR_WORKS" = 0; then exit 100; fi
""",
    )
    env = os.environ.copy()
    env.update(
        PATH=f"{bin_dir}:{env['PATH']}",
        RUNNER_TEMP=str(tmp_path / "runner"),
        GITHUB_ENV=str(tmp_path / "github-env"),
        INSTALL_TEST_STATE=str(tmp_path),
        INSTALL_TEST_MIRROR_WORKS="1" if mirror_works else "0",
        GYM_CI_APT_ETC=str(apt_etc),
        GYM_CI_APT_MIRROR="http://mirror.test/ubuntu",
    )

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "ci" / "install_test_dependencies.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    if mirror_works:
        assert calls == ["update mirror", "install mirror", "install mirror"]
    else:
        assert calls == ["update mirror", "update runner", "install runner", "install runner"]
        assert "Falling back to the runner's APT sources" in result.stdout
    assert (apt_etc / "sources.list.d" / "ubuntu.sources").read_text() == runner_sources


def test_server_tests_propagates_absolute_cache_and_venv_roots(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    ci_dir = repo_root / "scripts" / "ci"
    shutil.copytree(REPO_ROOT / "scripts" / "ci", ci_dir)
    shutil.copy2(REPO_ROOT / ".python-version", repo_root / ".python-version")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_path = tmp_path / "ng-test-all.args"

    # setup_dev.sh reuses a uv already on PATH when it is the pinned version, so the
    # test puts a fake pinned uv first. The fake uv's `sync` is a no-op so it works
    # against this bare repo (which intentionally has no pyproject.toml).
    _write_executable(
        bin_dir / "uv",
        """#!/usr/bin/env bash
set -eu
case "${1:-}" in
    --version) printf '%s\\n' 'uv __UV_PIN__' ;;
    cache) printf '%s\\n' "${UV_CACHE_DIR:-${HOME}/.cache/uv}" ;;
    venv)
        venv_dir="${@: -1}"
        mkdir -p "${venv_dir}/bin"
        : > "${venv_dir}/bin/activate"
        : > "${venv_dir}/bin/python"
        chmod +x "${venv_dir}/bin/python"
        ;;
    lock|sync) ;;
    *) printf 'unexpected fake uv command: %s\\n' "$*" >&2; exit 2 ;;
esac
""".replace("__UV_PIN__", UV_PIN),
    )
    _write_executable(
        bin_dir / "ng_test_all",
        """#!/usr/bin/env bash
set -eu
for arg; do
    case "$arg" in +shard_index=*) index=${arg#*=} ;; esac
done
capture="${GYM_CI_CAPTURE}.${index}"
printf 'UV_CACHE_DIR=%s\\n' "${UV_CACHE_DIR}" > "${capture}"
printf 'UV_LINK_MODE=%s\\n' "${UV_LINK_MODE:-}" >> "${capture}"
printf 'GYM_CI_DEV_VENV_DIR=%s\\n' "${GYM_CI_DEV_VENV_DIR:-}" >> "${capture}"
printf 'ARG=%s\\n' "$@" >> "${capture}"
""",
    )

    node_local_root = tmp_path / "node-local"
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "HOME": str(tmp_path / "home"),
            "UV_CACHE_DIR": "relative-cache",
            "GYM_CI_UV_VENV_DIR": str(node_local_root),
            "GYM_CI_CAPTURE": str(capture_path),
        }
    )
    subprocess.run([str(ci_dir / "server_tests.sh"), "2", "8"], check=True, env=env)

    captures = [Path(f"{capture_path}.{index}").read_text().splitlines() for index in (2, 10, 18, 26)]
    for captured in captures:
        assert "ARG=+num_shards=32" in captured
    captured = captures[0]
    assert f"UV_CACHE_DIR={repo_root}/relative-cache" in captured
    assert "UV_LINK_MODE=copy" in captured
    assert f"GYM_CI_DEV_VENV_DIR={node_local_root}/.driver-venv" in captured
    assert "ARG=+uv_cache_dir=" + str(repo_root / "relative-cache") in captured
    assert "ARG=+uv_venv_dir=" + str(node_local_root) in captured
    assert "ARG=+shard_index=2" in captured
    assert "ARG=+num_shards=32" in captured
    assert not (node_local_root / ".driver-venv").exists()


@pytest.mark.parametrize("venv_root", ["relative-venvs", "/"])
def test_server_tests_rejects_unsafe_venv_root(venv_root: str) -> None:
    env = os.environ.copy()
    env["GYM_CI_UV_VENV_DIR"] = venv_root

    result = subprocess.run([str(SERVER_TESTS), "0", "8"], capture_output=True, text=True, env=env)

    assert result.returncode == 2
    assert f"GYM_CI_UV_VENV_DIR must be an absolute non-root path: {venv_root}" in result.stderr


def test_setup_dev_reuses_pinned_uv_and_syncs_offline_in_container() -> None:
    # setup_dev.sh reuses a present uv when it is the pinned version (baked CI
    # image or a runner that ships it) and only downloads the pinned uv when it
    # is absent or wrong; in the container (NEMO_GYM_CONTAINER=1) it syncs
    # offline from the pre-populated cache.
    setup_dev = SETUP_DEV.read_text()

    assert "command -v uv >/dev/null 2>&1" in setup_dev
    assert "setup_uv_sync_args=(--offline)" in setup_dev
    assert "setup_uv_sync_args=()" in setup_dev


def test_lint_reuses_pre_commit_on_path() -> None:
    # lint.sh reuses a pre-commit already on PATH (the offline/container dev
    # environment); otherwise it installs the pinned pre-commit (version from
    # uv.lock) into an isolated venv. It does not use uv or setup_dev.sh.
    lint = (REPO_ROOT / "scripts" / "ci" / "lint.sh").read_text()

    assert "command -v pre-commit" in lint
    assert "uv.lock" in lint
    assert "uv sync" not in lint
    assert "setup_dev.sh" not in lint


def test_dockerfile_seeds_runtime_uv_cache_for_offline_ci() -> None:
    # The release image must pre-populate the runtime uv cache with the full
    # dependency set (project + dev extra) so setup_dev.sh's `uv sync --offline`
    # resolves entirely from the cache in a fresh venv (e.g. ray, pytest).
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text()

    assert "ENV UV_CACHE_DIR=/opt/nemo-gym/cache/uv" in dockerfile
    assert "--extra vllm --extra telemetry --extra dev" in dockerfile


def test_dockerfile_seeds_pre_commit_hook_cache_for_offline_lint() -> None:
    # lint.sh's offline branch reuses the baked pre-commit executable, but
    # `pre-commit run` also needs the hook repositories and per-hook
    # environments declared in .pre-commit-config.yaml: without a seeded
    # PRE_COMMIT_HOME, the first lint run in a clean container still clones
    # the hook repos from GitHub and pip-installs the local hooks'
    # dependencies from PyPI. The release image must seed the hook cache at
    # build time and leave it writable by the runtime UID (asserted by the
    # non-root smoke test).
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text()

    assert "ENV PRE_COMMIT_HOME=/opt/nemo-gym/cache/pre-commit" in dockerfile
    seed_cache_start = dockerfile.index("RUN git init --quiet")
    install_hooks = dockerfile.index("pre-commit install-hooks", seed_cache_start)
    remove_git_dir = dockerfile.index("rm -rf .git", install_hooks)
    assert seed_cache_start < install_hooks < remove_git_dir
    assert 'chown -R "${RUNTIME_UID}:${RUNTIME_GID}" "${PRE_COMMIT_HOME}"' in dockerfile
    assert 'test -w "${PRE_COMMIT_HOME}"' in dockerfile


@pytest.mark.parametrize("container", [False, True])
@pytest.mark.parametrize("lock_status", [0, 1])
def test_setup_dev_checks_lock_before_sync(tmp_path: Path, container: bool, lock_status: int) -> None:
    repo_root = tmp_path / "repo"
    ci_dir = repo_root / "scripts" / "ci"
    ci_dir.mkdir(parents=True)
    shutil.copy2(SETUP_DEV, ci_dir / "setup_dev.sh")
    shutil.copy2(REPO_ROOT / ".python-version", repo_root / ".python-version")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "uv.args"
    _write_executable(
        bin_dir / "uv",
        """#!/usr/bin/env bash
set -eu
case "$1" in
    --version) echo 'uv __UV_PIN__' ;;
    cache) echo "${UV_CACHE_DIR}" ;;
    lock) echo "$*" >> "${GYM_CI_CAPTURE}"; exit "${LOCK_STATUS}" ;;
    sync) echo "$*" >> "${GYM_CI_CAPTURE}" ;;
    *) echo "unexpected uv command: $*" >&2; exit 2 ;;
esac
""".replace("__UV_PIN__", UV_PIN),
    )
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _write_executable(venv / "bin" / "python", "#!/usr/bin/env bash\nexit 0\n")
    (venv / "bin" / "activate").write_text("")
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            "GYM_CI_DEV_VENV_DIR": str(venv),
            "UV_CACHE_DIR": str(tmp_path / "cache"),
            "GYM_CI_CAPTURE": str(capture),
            "LOCK_STATUS": str(lock_status),
            "NEMO_GYM_CONTAINER": "1" if container else "0",
        }
    )

    result = subprocess.run(["bash", str(ci_dir / "setup_dev.sh")], capture_output=True, text=True, env=env)

    assert result.returncode == lock_status, result.stderr
    offline = " --offline" if container else ""
    expected = [f"lock --check{offline}"]
    if lock_status == 0:
        expected.append(f"sync --extra dev{offline}")
    assert capture.read_text().splitlines() == expected


@pytest.mark.parametrize(
    ("required", "result", "success"),
    [
        ("true", "success", True),
        ("true", "failure", False),
        ("true", "cancelled", False),
        ("true", "skipped", False),
        ("false", "skipped", True),
        ("false", "failure", False),
    ],
)
def test_longmt_scoring_is_in_ci_aggregate(required: str, result: str, success: bool) -> None:
    jobs = yaml.safe_load(UNIT_TEST_WORKFLOW.read_text())["jobs"]
    aggregate = jobs["test-result"]
    assert "longmt-scoring" in aggregate["needs"]
    step = aggregate["steps"][0]
    assert step["env"]["RUN_LONGMT"] == "${{ " + jobs["longmt-scoring"]["if"] + " }}"
    assert step["env"]["LONGMT_RESULT"] == "${{ needs.longmt-scoring.result }}"
    env = dict(
        os.environ,
        DETECT_RESULT="success",
        RUN_FULL="false",
        RUN_SERVERS="false",
        RUN_LONGMT=required,
        LONGMT_RESULT=result,
    )
    completed = subprocess.run(["bash", "-c", step["run"]], env=env, timeout=10)
    assert (completed.returncode == 0) is success


def test_longmt_scoring_installs_native_build_tools_before_uv_run() -> None:
    steps = yaml.safe_load(UNIT_TEST_WORKFLOW.read_text())["jobs"]["longmt-scoring"]["steps"]
    install_index = next(
        i for i, step in enumerate(steps) if step.get("run") == "bash scripts/ci/install_test_dependencies.sh"
    )
    scoring_index = next(
        i
        for i, step in enumerate(steps)
        if "uv run --locked --project resources_servers/longmt_eval/scoring" in step.get("run", "")
    )
    assert install_index < scoring_index
    command = steps[scoring_index]["run"]
    assert "--managed-python --python 3.12" in command
