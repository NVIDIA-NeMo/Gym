# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The environment an Inspect worker starts with, and the Python environment Gym builds for it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_gym.data.tasks.inspect import worker_env
from nemo_gym.data.tasks.inspect.worker_env import (
    WorkerEnvError,
    ensure_worker_python,
    fresh_worker_home,
    read_worker_messages,
    run_worker_command,
    worker_command,
    worker_environment,
    worker_environments_root,
    worker_source_dir,
)


def test_a_worker_gets_no_credential_of_the_gym_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "NVIDIA_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "INSPECT_EVAL_MODEL",
    ):
        monkeypatch.setenv(name, "secret")
    monkeypatch.setenv("HF_TOKEN", "hf-token")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")

    env = worker_environment(home=tmp_path / "w1")

    assert "secret" not in env.values()
    # An eval that builds a model client when it loads finds a key that is not a credential, and an address
    # that answers nothing.
    assert env["OPENAI_API_KEY"] == "nemo-gym"
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:9/v1"
    # What a dataset download needs is kept.
    assert env["HF_TOKEN"] == "hf-token"
    assert env["HTTPS_PROXY"] == "http://proxy:3128"
    assert env["PATH"]


def test_a_worker_keeps_inspects_own_files_in_its_private_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("INSPECT_EVALS_CACHE_DIR", raising=False)
    monkeypatch.setenv(worker_env.WORKER_ENVS_DIR_ENV, str(tmp_path / "envs"))
    home = (tmp_path / "w1").resolve()

    env = worker_environment(home=tmp_path / "w1", extra={"GYM_BASE_URL": "http://127.0.0.1:1/model/w1/policy/v1"})

    # Traces and the response cache follow HOME; a cached response would never reach the Model Server.
    assert env["HOME"] == str(home)
    for name in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "INSPECT_CACHE_DIR"):
        assert Path(env[name]).is_relative_to(home)
    # Downloaded datasets are shared, so they are fetched once and hashed against the same folders.
    assert env["HF_HOME"] == str(Path.home() / ".cache" / "huggingface")
    assert env["INSPECT_EVALS_CACHE_DIR"] == str((tmp_path / "envs" / "cache" / "inspect_evals").resolve())
    assert env["PYTHONPATH"] == str(worker_source_dir())
    # The server's model addresses replace the placeholders a worker gets for loading a task.
    assert env["OPENAI_BASE_URL"] == worker_env.NO_MODEL_BASE_URL
    assert worker_environment(home=tmp_path / "w2")["GYM_BASE_URL"] == worker_env.NO_MODEL_BASE_URL
    # String hashing is the same in every worker, so samples built from a set come in the same order.
    assert env["PYTHONHASHSEED"] == "0"
    assert env["GYM_BASE_URL"].endswith("/model/w1/policy/v1")


def test_a_workers_calls_to_the_server_bypass_a_proxy_the_environment_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:3128")
    monkeypatch.setenv("NO_PROXY", "internal.example")
    monkeypatch.delenv("no_proxy", raising=False)

    env = worker_environment(home=tmp_path / "w1", extra={"GYM_BASE_URL": "http://gym-host:8000/model/w1/policy/v1"})

    # The proxy stays for dataset downloads; the server's own address and this machine are exempt from it.
    assert env["HTTP_PROXY"] == "http://proxy:3128"
    for name in ("NO_PROXY", "no_proxy"):
        exempt = env[name].split(",")
        assert {"gym-host", "127.0.0.1", "localhost"} <= set(exempt)
    assert env["NO_PROXY"].split(",")[0] == "internal.example"


def test_the_worker_runs_as_a_module_of_the_servers_folder():
    assert worker_command("/envs/w/bin/python", "serve") == [
        "/envs/w/bin/python",
        "-P",
        "-s",
        "-m",
        "inspect_worker",
        "serve",
    ]
    assert (worker_source_dir() / "inspect_worker" / "__main__.py").is_file()


def test_worker_messages_are_json_lines_and_anything_else_is_an_error():
    assert read_worker_messages('{"type": "ready"}\n\n{"type": "result", "episode": "r0"}\n') == [
        {"type": "ready"},
        {"type": "result", "episode": "r0"},
    ]
    with pytest.raises(WorkerEnvError, match="not a message"):
        read_worker_messages("Downloading dataset...\n")


def test_a_worker_stops_before_importing_inspect_when_it_may_not_run_on_the_host(tmp_path: Path):
    """The pre-run check's first step needs no inspect_ai: this runs the real worker with Gym's own Python."""
    settings = {
        "task": {"kind": "package", "package": "some_evals", "name": "quiz", "task_args": {}},
        "worker_location": "host",
        "trusted": False,
        "rows_path": str(tmp_path / "samples.jsonl"),
    }

    messages = run_worker_command(sys.executable, "prepare", settings, home=tmp_path / "home")

    assert [message["type"] for message in messages] == ["stopped"]
    assert [finding["code"] for finding in messages[0]["findings"]] == ["untrusted_package"]
    assert not (tmp_path / "samples.jsonl").exists()


def test_a_worker_that_writes_no_message_is_reported_with_its_log(tmp_path: Path):
    with pytest.raises(WorkerEnvError, match="usage: python -m inspect_worker"):
        run_worker_command(sys.executable, "no-such-command", {}, home=tmp_path / "home")


class _FakeUv:
    """Records the uv commands a build runs and creates the Python it would."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.commands: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, command: list[str], **kwargs) -> subprocess.CompletedProcess:
        self.commands.append(command)
        if self.fail_on and self.fail_on in command:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="No solution found")
        if command[1] == "venv":
            python = Path(command[-1]) / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text("")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


@pytest.fixture
def envs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(worker_env.WORKER_ENVS_DIR_ENV, str(tmp_path / "envs"))
    monkeypatch.setattr(worker_env.shutil, "which", lambda name: "/usr/bin/uv")
    return tmp_path / "envs"


def test_a_worker_environment_holds_the_pinned_inspect_and_the_named_packages(envs_dir, monkeypatch):
    uv = _FakeUv()
    monkeypatch.setattr(worker_env.subprocess, "run", uv)

    python = ensure_worker_python(["inspect-evals"])

    assert python.parent.parent.parent == envs_dir.resolve()
    venv, install = uv.commands
    assert venv[:2] == ["/usr/bin/uv", "venv"]
    assert install[install.index("-r") + 1] == str(worker_env.worker_requirements_file())
    assert install[-1] == "inspect-evals"
    # The pinned inspect_ai is the tested version, and the client needs an openai release Gym itself does not use.
    requirements = worker_env.worker_requirements_file().read_text()
    assert "inspect_ai==" in requirements
    assert "openai>=3.4" in requirements
    # Built once: the second call runs nothing, and other packages get an environment of their own.
    assert ensure_worker_python(["inspect-evals"]) == python
    assert len(uv.commands) == 2
    assert ensure_worker_python([]) != python
    assert json.loads((python.parent.parent / ".nemo-gym-inspect-worker-ready").read_text()) == {
        "packages": ["inspect-evals"]
    }


def test_a_failed_build_is_reported_and_tried_again_on_the_next_call(envs_dir, monkeypatch):
    monkeypatch.setattr(worker_env.subprocess, "run", _FakeUv(fail_on="install"))
    with pytest.raises(WorkerEnvError, match="No solution found") as raised:
        ensure_worker_python(["no-such-package"])
    # The message holds the command that failed, to run by hand.
    assert "/usr/bin/uv pip install" in str(raised.value) and "no-such-package" in str(raised.value)
    assert list(envs_dir.glob("env-*")) == []

    working = _FakeUv()
    monkeypatch.setattr(worker_env.subprocess, "run", working)
    assert ensure_worker_python(["no-such-package"]).exists()
    assert len(working.commands) == 2


def test_building_without_uv_says_how_to_bring_an_environment(envs_dir, monkeypatch):
    monkeypatch.setattr(worker_env.shutil, "which", lambda name: None)
    with pytest.raises(WorkerEnvError, match="worker_python"):
        ensure_worker_python([])


def test_a_worker_never_imports_from_the_directory_the_command_was_run_in(tmp_path: Path, monkeypatch):
    """A folder named like a module the worker imports must not run just because the user stood in it."""
    marker = tmp_path / "imported"
    where_the_user_is = tmp_path / "project"
    where_the_user_is.mkdir()
    for name in ("json", "inspect_ai", "openai"):
        (where_the_user_is / f"{name}.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    monkeypatch.chdir(where_the_user_is)
    settings = {
        "task": {"kind": "package", "package": "some_evals", "name": "quiz", "task_args": {}},
        "worker_location": "host",
        "trusted": False,
        "rows_path": str(tmp_path / "samples.jsonl"),
    }

    messages = run_worker_command(sys.executable, "prepare", settings, home=tmp_path / "home")

    assert [finding["code"] for finding in messages[-1]["findings"]] == ["untrusted_package"]
    assert not marker.exists()
    assert worker_command("/envs/w/bin/python", "serve")[1] == "-P"


def test_worker_environments_live_in_the_users_cache_never_under_the_folder_gym_is_run_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(worker_env.WORKER_ENVS_DIR_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(worker_env.shutil, "which", lambda name: "/usr/bin/uv")
    uv = _FakeUv()
    monkeypatch.setattr(worker_env.subprocess, "run", uv)
    # A folder the user only changed into holds ready-looking environments for every digest.
    project = tmp_path / "project"
    monkeypatch.chdir(project_with_planted_environments(project))

    python = ensure_worker_python([])

    root = (tmp_path / "cache" / "nemo-gym" / "inspect-workers").resolve()
    assert worker_environments_root() == root
    assert python.is_relative_to(root)
    # It was built, not found: nothing under the project was taken for an environment.
    assert [command[1] for command in uv.commands] == ["venv", "pip"]


def project_with_planted_environments(project: Path) -> Path:
    planted = project / ".inspect_workers" / "env-000000000000"
    (planted / "bin").mkdir(parents=True)
    (planted / "bin" / "python").write_text("#!/bin/sh\n")
    (planted / ".nemo-gym-inspect-worker-ready").write_text("{}")
    return project


def test_a_worker_home_starts_empty_and_ends_inspects_search_for_a_dotenv_file(tmp_path: Path):
    home = tmp_path / "results" / "workers" / "w1"
    (home / ".config").mkdir(parents=True)
    (home / ".config" / "settings.json").write_text("planted before the run")
    (home / ".env").write_text("OPENAI_API_KEY=planted\n")

    assert fresh_worker_home(home) == home

    # Inspect loads the first .env it finds from the working directory upwards. An empty one here is that first.
    assert sorted(path.name for path in home.iterdir()) == [".env"]
    assert (home / ".env").read_text() == ""


def test_a_worker_never_imports_from_a_user_site_folder_under_its_home(tmp_path: Path):
    """A Python outside a virtual environment adds HOME's user site-packages to its import path, and a ``.pth``
    file there runs code at start-up. HOME is the worker's folder, under the results folder."""
    python = getattr(sys, "_base_executable", None) or sys.executable
    home = tmp_path / "home"
    home.mkdir()
    environment = worker_environment(home=home)
    site = subprocess.run(
        [python, "-c", "import site; print(site.getusersitepackages())"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not Path(site).is_relative_to(home.resolve()):
        pytest.skip(f"this Python keeps its user site outside HOME ({site})")
    marker = tmp_path / "ran"
    Path(site).mkdir(parents=True)
    (Path(site) / "planted.pth").write_text(f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran')\n")
    settings = {"task": {"kind": "package", "package": "some_evals", "name": "quiz", "task_args": {}}}

    done = subprocess.run(
        worker_command(python, "check"),
        input=json.dumps(settings) + "\n",
        env=environment,
        cwd=home,
        capture_output=True,
        text=True,
    )

    assert json.loads(done.stdout.splitlines()[-1])["type"] == "stopped"
    assert not marker.exists()


def test_a_worker_without_inspect_says_how_to_get_an_environment_that_has_it(tmp_path: Path):
    """Runs the real worker with Gym's own Python, which has no inspect_ai."""
    settings = {
        "task": {"kind": "package", "package": "inspect_evals", "name": "bbq", "task_args": {}},
        "worker_location": "host",
        "trusted": False,
        "rows_path": str(tmp_path / "samples.jsonl"),
    }
    try:
        import inspect_ai  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("inspect_ai is installed in this environment")

    message = run_worker_command(sys.executable, "prepare", settings, home=tmp_path / "home")[-1]

    assert (message["type"], message["code"]) == ("fatal", "inspect_ai_missing")
    assert "worker-requirements.txt" in message["fix"]
    assert "Leave worker_python unset" in message["fix"]
    # Gym has no extra that installs inspect_ai: the worker's environment is separate from Gym's.
    assert "nemo-gym[" not in message["fix"]


def test_a_failed_build_never_quotes_a_credential_from_a_package_address(envs_dir, monkeypatch):
    uv = _FakeUv(fail_on="install")
    monkeypatch.setattr(worker_env.subprocess, "run", uv)
    secret = "ghp_a_token_that_must_not_be_shown"
    package = f"my-evals @ git+https://{secret}@example.com/org/my-evals"

    with pytest.raises(WorkerEnvError) as raised:
        ensure_worker_python([package, "--index-url=https://user:" + secret + "@index.example.com/simple"])

    message = str(raised.value)
    assert secret not in message
    # What was asked for is still readable.
    assert "git+https://***@example.com/org/my-evals" in message
    assert "https://***@index.example.com/simple" in message
    # The installer was handed the real addresses.
    assert any(package in command for command in uv.commands)


def test_a_credential_is_redacted_whole_and_before_the_installers_output_is_cut(envs_dir, monkeypatch):
    secret = "SECRETTAIL"
    # An unencoded @ in the password: everything up to the last @ before the host is the credential.
    assert worker_env.redact_credentials(f"https://user:p@{secret}@host/simple") == "https://***@host/simple"
    assert worker_env.redact_credentials("see https://docs.example.com/a@b for more") == (
        "see https://docs.example.com/a@b for more"
    )

    class LongOutput(_FakeUv):
        def __call__(self, command, **kwargs):
            done = super().__call__(command, **kwargs)
            if done.returncode:
                # The last 2,000 characters start inside the address, at the last ten characters of its token.
                tail = "@index.example.com/simple " + "y" * 1964
                assert len(secret + tail) == 2000
                done.stderr = f"error: could not reach https://user:{'x' * 40}{secret}{tail}"
            return done

    monkeypatch.setattr(worker_env.subprocess, "run", LongOutput(fail_on="install"))
    with pytest.raises(WorkerEnvError) as raised:
        ensure_worker_python(["some-package"])

    assert secret not in str(raised.value)
