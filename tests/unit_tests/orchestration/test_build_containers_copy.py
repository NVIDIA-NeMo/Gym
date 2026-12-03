# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shlex
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

import nemo_gym.orchestration.build_containers as build_containers
from nemo_gym.cli.main import main as cli_main
from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.orchestration.build_containers import (
    BaseBuilder,
    BuildContainerConfig,
    BuildContainerHelper,
    CommandOutput,
    MooncakeConfig,
    VLLMConfig,
)


@pytest.mark.parametrize("source", ["missing", "same", "different"])
@pytest.mark.parametrize("warmup_status", [0, 7])
@pytest.mark.parametrize("submit_run", [False, True])
def test_skip_copy_cli_warms_existing_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, warmup_status: int, submit_run: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output.sqsh"
    output.write_bytes(b"built image")
    input_image = output if source == "same" else tmp_path / "input.sqsh"
    if source == "different":
        input_image.write_bytes(b"unused input")
    config = tmp_path / "build.yaml"
    config.write_text(
        f"input_container_fpath: {input_image}\noutput_container_fpath: {output}\n"
        "warmup:\n  env:\n    MODEL: /models/test\nrun:\n  env: {}\n"
    )
    launcher = tmp_path / "benchmarks/nemotron_3.5_super/sbatch_external_vllm.sh"
    launcher.parent.mkdir(parents=True)
    launcher.touch()
    monkeypatch.setattr(
        build_containers,
        "get_global_config_dict",
        lambda: GlobalConfigDictParser().parse(GlobalConfigDictParserConfig(skip_load_from_dotenv=True, offline=True)),
    )
    copy = Mock(side_effect=AssertionError("Container must not be copied"))
    monkeypatch.setattr(build_containers.shutil, "copy", copy)
    events = []

    async def command(command: str, log_file: Path) -> CommandOutput:
        events.append("warmup")
        argv = shlex.split(command)
        env = dict(arg.split("=", 1) for arg in argv[1 : argv.index("bash")])
        assert env["CONTAINER"] == str(output)
        assert env["SBATCH_WAIT"] == "1"
        assert output.read_bytes() == b"built image"
        warmed = Path(env["SAVE_WARMED_CONTAINER"])
        assert warmed != output and not warmed.exists()
        warmed.write_bytes(b"warmed image" if warmup_status == 0 else b"incomplete export")
        return CommandOutput(returncode=warmup_status, output_lines=[])

    async def run(helper: BuildContainerHelper) -> None:
        events.append("run")
        assert helper.config.output_container_fpath.read_bytes() == b"warmed image"

    monkeypatch.setattr(build_containers, "_run_command", command)
    monkeypatch.setattr(BuildContainerHelper, "_run_container", run)
    args = ["gym", "build-containers", "--config", str(config), "--skip-container-copy", "--overwrite-existing"]
    if submit_run:
        args.append("--run")
    monkeypatch.setattr(sys, "argv", args)
    if warmup_status:
        with pytest.raises(RuntimeError, match="Warmup failed with returncode 7"):
            cli_main()
        assert output.read_bytes() == b"built image"
    else:
        cli_main()
        assert output.read_bytes() == b"warmed image"
    assert events == ["warmup"] + (["run"] if submit_run and not warmup_status else [])
    copy.assert_not_called()
    assert not list(tmp_path.glob(".vllm-warmup-*"))
    if source == "different":
        assert input_image.read_bytes() == b"unused input"
    elif source == "missing":
        assert not input_image.exists()


@pytest.mark.parametrize("destination", ["missing", "directory", "unapproved"])
async def test_skip_copy_checks_output_before_mutating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str
) -> None:
    output = tmp_path / "output.sqsh"
    if destination == "directory":
        output.mkdir()
    elif destination == "unapproved":
        output.write_bytes(b"existing image")
    config = BuildContainerConfig(
        input_container_fpath=tmp_path / "unused.sqsh",
        output_container_fpath=output,
        skip_container_copy=True,
        overwrite_existing=destination != "unapproved",
    )
    config.log_file.write_text("existing log")
    stages = AsyncMock()
    monkeypatch.setattr(BuildContainerHelper, "_run", stages)
    error, message = {
        "missing": (FileNotFoundError, "requires an existing output container"),
        "directory": (IsADirectoryError, "is a directory"),
        "unapproved": (FileExistsError, "Pass --overwrite-existing"),
    }[destination]
    with pytest.raises(error, match=message):
        await BuildContainerHelper(config=config).run()
    stages.assert_not_awaited()
    assert config.log_file.read_text() == "existing log"
    assert output.exists() == (destination != "missing")
    if destination == "unapproved":
        assert output.read_bytes() == b"existing image"


@pytest.mark.parametrize("stage", ["vllm", "mooncake"])
@pytest.mark.parametrize("status", [0, 7])
async def test_skip_copy_runs_builds_and_preserves_output_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stage: str, status: int
) -> None:
    output = tmp_path / "output.sqsh"
    output.write_bytes(b"existing image")
    config = BuildContainerConfig(
        input_container_fpath=tmp_path / "unused.sqsh",
        output_container_fpath=output,
        skip_container_copy=True,
        overwrite_existing=True,
        **{
            stage: VLLMConfig(repo="repo", branch="dev", version="0.32.0", precompiled_wheel_commit="wheel")
            if stage == "vllm"
            else MooncakeConfig(repo="repo", branch="dev", cpus_per_task=4, build_parallel_level=4)
        },
    )
    monkeypatch.setattr(BaseBuilder, "_preflight_check_git_repo", AsyncMock(return_value="a" * 40))

    async def build(
        *, builder_command_str: str, builder_env_vars: dict[str, str], builder_srun_slurm_vars: dict[str, str]
    ) -> CommandOutput:
        assert builder_env_vars["BASE_IMAGE"] == str(output)
        assert builder_srun_slurm_vars["container-image"] == str(output)
        assert builder_srun_slurm_vars["container-save"] == str(output)
        assert output.read_bytes() == b"existing image"
        output.write_bytes(b"stage output")
        return CommandOutput(returncode=status, output_lines=[])

    execute = AsyncMock(side_effect=build)
    monkeypatch.setattr(BuildContainerHelper, "_run_single_srun", execute)
    if status:
        with pytest.raises(RuntimeError, match="Command failed with returncode 7"):
            await BuildContainerHelper(config=config).run()
    else:
        await BuildContainerHelper(config=config).run()
    execute.assert_awaited_once()
    assert output.read_bytes() == b"stage output"
    assert not config.input_container_fpath.exists()
    assert "[Copy container] Skipped" in capsys.readouterr().out
