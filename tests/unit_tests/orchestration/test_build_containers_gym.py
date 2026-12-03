# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

import nemo_gym.orchestration.build_containers as build_containers
from nemo_gym.cli.main import main as cli_main
from nemo_gym.orchestration.build_containers import BuildContainerConfig, BuildContainerHelper, GymBuilder, GymConfig


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("args", ["", [], "  "])
def test_gym_requires_config_arguments(args: str | list[str]) -> None:
    with pytest.raises(ValidationError):
        GymConfig(args=args)


@pytest.mark.parametrize("path", ["env:bad.yaml", "env,bad.yaml", "env\nbad.yaml"])
def test_gym_rejects_mount_delimiters(path: str) -> None:
    with pytest.raises(ValidationError, match="gym.env_yaml"):
        GymConfig(args=["--config", "config.yaml"], env_yaml=path)


async def test_gym_preflight_validates_mount_and_clears_failed_resolution(tmp_path: Path) -> None:
    env_yaml = tmp_path / "env.yaml"
    stage = GymBuilder(
        config=GymConfig(args="--config config.yaml", env_yaml=env_yaml), log_file=tmp_path / "build.log"
    )
    with pytest.raises(FileNotFoundError, match="env.yaml"):
        await stage.perform_preflight_checks()
    with pytest.raises(RuntimeError, match="preflight"):
        stage.get_srun_command_str()
    env_yaml.write_text("{}")
    stage._preflight_check_git_repo = AsyncMock(return_value="a" * 40)
    await stage.perform_preflight_checks()
    stage._preflight_check_git_repo.assert_awaited_once_with(stage.config.repo, stage.config.branch)
    assert stage._head_sha == "a" * 40
    stage._preflight_check_git_repo.side_effect = RuntimeError("branch missing")
    with pytest.raises(RuntimeError, match="branch missing"):
        await stage.perform_preflight_checks()
    with pytest.raises(RuntimeError, match="preflight"):
        stage.get_srun_env_vars(BuildContainerConfig(input_container_fpath="base", output_container_fpath="out"))


@pytest.mark.parametrize("with_mount", [False, True])
async def test_gym_srun_uses_build_slurm_and_stage_only_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_mount: bool
) -> None:
    config = BuildContainerConfig(
        input_container_fpath=tmp_path / "base.sqsh",
        output_container_fpath=tmp_path / "output.sqsh",
        python_executable="/opt/vllm-worker/bin/python",
        slurm={
            "account": "build-account",
            "qos": "interactive",
            "partition": "build-partition",
            "gres": "gpu:4",
            "cpus-per-task": "32",
            "time": "02:00:00",
            "container-mounts": "/shared:/shared",
        },
        slurm_run={"account": "run-account", "qos": "normal"},
    )
    env_file = tmp_path / "config with spaces" / "env.yaml"
    stage = GymBuilder(
        config=GymConfig(args=["--config", "config.yaml"], env_yaml=env_file if with_mount else None),
        log_file=config.log_file,
    )
    stage._head_sha = "a" * 40
    command = AsyncMock(return_value=build_containers.CommandOutput(returncode=0, output_lines=[]))
    monkeypatch.setattr(build_containers, "_run_command", command)
    await BuildContainerHelper(config=config)._run_single_srun(
        stage.get_srun_command_str(), stage.get_srun_env_vars(config), stage.get_srun_slurm_vars(config)
    )
    argv = shlex.split(command.call_args.args[0])
    for flag in (
        "account=build-account",
        "qos=interactive",
        "partition=build-partition",
        "gres=gpu:4",
        "cpus-per-task=32",
        "time=02:00:00",
    ):
        assert f"--{flag}" in argv
    for flag in ("container-image", "container-save"):
        assert f"--{flag}={config.output_container_fpath}" in argv
    mounts = "/shared:/shared"
    if with_mount:
        mounts += f",{env_file}:/opt/Gym/env.yaml:x-create=file"
    assert f"--container-mounts={mounts}" in argv
    assert config.slurm["container-mounts"] == "/shared:/shared"
    assert "BUILD_PYTHON" not in stage.get_srun_env_vars(config)


@pytest.mark.skipif(shutil.which("git") is None, reason="Requires git")
@pytest.mark.parametrize(
    "existing_checkout,skip_prepare,failure",
    [
        (False, False, None),
        (False, True, None),
        (True, False, None),
        (True, True, None),
        (True, False, "sync"),
        (True, False, "prepare"),
        (True, True, "prefetch"),
    ],
)
async def test_gym_build_updates_checkout_and_prefetches_literal_args(
    tmp_path: Path, existing_checkout: bool, skip_prepare: bool, failure: str | None
) -> None:
    # Execute the generated shell with real git and stub only installation tools.
    repo = tmp_path / "source repo"
    repo.mkdir()

    def git(*args: str, cwd: Path = repo) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
            cwd=cwd,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()

    git("init")
    git("checkout", "-b", "gym-dev")
    (repo / "version.txt").write_text("first")
    git("add", ".")
    git("commit", "-m", "first")
    opt = tmp_path / "opt"
    opt.mkdir()
    checkout = opt / "Gym"
    if existing_checkout:
        git("clone", str(repo), str(checkout))
        git("remote", "set-url", "origin", "stale-repo", cwd=checkout)
    else:
        checkout.mkdir()  # A mounted env.yaml makes even a fresh checkout nonempty.
    (checkout / "env.yaml").write_text("mounted configuration")
    (repo / "version.txt").write_text("second")
    git("commit", "-am", "second")
    args = [
        "--config",
        "config with spaces.yaml",
        "--config",
        "extra.yaml",
        '++example="$(touch INJECTED) `touch ALSO_INJECTED`"',
    ]
    stage = GymBuilder(
        config=GymConfig(repo=str(repo), branch="gym-dev", args=shlex.join(args), skip_prepare=skip_prepare),
        log_file=tmp_path / "build.log",
    )
    await stage.perform_preflight_checks()
    pinned = stage._head_sha
    (repo / "version.txt").write_text("third")
    git("commit", "-am", "third")  # A queued build must still install the checked revision.

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    driver = bin_dir / "driver"
    driver.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json, os, shlex, sys
from pathlib import Path
tool, args = Path(sys.argv[0]).name, sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps({"tool": tool, "args": args, "cwd": os.getcwd(), "venv": os.environ.get("VIRTUAL_ENV"), "link_mode": os.environ.get("UV_LINK_MODE")}) + "\n")
if (tool == "uv" and args[0] == "sync" and os.environ["FAILURE"] == "sync") or (
    tool == "gym" and args[1] == os.environ["FAILURE"]
):
    sys.exit(42)
if tool == "uv" and args[0] == "venv":
    venv = Path(args[-1]).absolute()
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "bin/activate").write_text(f"export VIRTUAL_ENV={shlex.quote(str(venv))}\nexport PATH={shlex.quote(str(venv / 'bin'))}:$PATH\n")
    (venv / "bin/gym").symlink_to(Path(sys.argv[0]).resolve())
"""
    )
    driver.chmod(0o755)
    for tool in ("python3", "uv", "apt-get"):
        (bin_dir / tool).symlink_to(driver)
    argv = shlex.split(stage.get_srun_command_str())
    subprocess.run(["bash", "-n", "-c", argv[2]], check=True)
    argv[2] = argv[2].replace("/opt", str(opt)).replace("/var/lib/apt/lists", str(tmp_path / "apt-lists"))
    config = BuildContainerConfig(input_container_fpath="base", output_container_fpath="out")
    capture = tmp_path / "calls.jsonl"
    result = subprocess.run(
        argv,
        env={
            **os.environ,
            **stage.get_srun_env_vars(config),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "CALLS": str(capture),
            "FAILURE": failure or "",
        },
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == (42 if failure else 0), result.stdout + result.stderr
    assert git("rev-parse", "HEAD", cwd=checkout) == pinned
    assert (checkout / "version.txt").read_text() == "second"
    assert (checkout / "env.yaml").read_text() == "mounted configuration"
    assert not list(tmp_path.rglob("*INJECTED*"))
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    sync = next(c for c in calls if c["tool"] == "uv" and c["args"][0] == "sync")
    assert sync["args"] == ["sync", "--active", "--extra", "all"]
    assert sync["venv"] == str(opt / "Gym_venv")
    assert sync["link_mode"] == "hardlink"
    if failure == "sync":
        assert calls[-1] == sync
        return
    assert any(
        c["args"] == ["pip", "install", "--python", str(opt / "Gym_venv/bin/python"), "prometheus-client>=0.23.1"]
        for c in calls
    )
    commands = [c for c in calls if c["tool"] == "gym"]
    expected = [] if skip_prepare else [["eval", "prepare", "+num_prepare_benchmark_processes=4", *args]]
    if failure != "prepare":
        expected.append(["env", "prefetch", *args, "++uv_venv_dir=" + str(opt / "uv_venvs")])
    assert [c["args"] for c in commands] == expected
    assert all(c["cwd"] == str(checkout) and c["venv"] == str(opt / "Gym_venv") for c in commands)


def test_gym_cli_example_and_argument_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured = []

    async def build(helper: BuildContainerHelper) -> None:
        captured.append(helper.config)

    monkeypatch.setattr(BuildContainerHelper, "run", build)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gym",
            "build-containers",
            "--config",
            "benchmarks/nemotron_3.5_super/build_container_configs/gym.yaml",
            f"++output_container_fpath={tmp_path / 'out.sqsh'}",
            "++gym.args='--config first.yaml \\\n--config second.yaml ++example=1'",
        ],
    )
    cli_main()
    (config,) = captured
    assert config.gym.args == ["--config", "first.yaml", "--config", "second.yaml", "++example=1"]
    assert config.gym.env_yaml == ROOT / "env.yaml"
    assert config.gym.skip_prepare
    assert config.slurm["account"] == "nemotron_n4_post"
    assert all(
        stage is None for stage in (config.vllm, config.flashinfer, config.vllm_router, config.mooncake, config.warmup)
    )
