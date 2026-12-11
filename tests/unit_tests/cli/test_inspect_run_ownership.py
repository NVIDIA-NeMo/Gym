# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One ``gym eval run inspect:...`` owns the task's results folder from before it prepares until it ends."""

import json
import sys
from pathlib import Path

import pytest
import yaml

import nemo_gym.cli.main as cli_main
import nemo_gym.data.tasks.inspect.prepare as inspect_prepare


TARGET = "inspect:inspect_evals/bbq"


def _worker(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the worker with one that lists samples 1 and 2; returns the worker commands that ran."""
    commands: list[str] = []

    def run(python, command, settings, *, home, timeout_s=None):
        commands.append(command)
        if command == "check":
            return [{"type": "ok"}]
        if command == "extra":
            return [{"type": "extra", "distribution": None, "extra": None, "isolated": None}]
        Path(settings["rows_path"]).parent.mkdir(parents=True, exist_ok=True)
        samples = [{"sample_id": sample_id, "sample_hash": f"{sample_id:064x}"} for sample_id in (1, 2)]
        Path(settings["rows_path"]).write_text("".join(json.dumps(sample) + "\n" for sample in samples))
        return [{"type": "prepared", "count": 2}]

    monkeypatch.setattr(inspect_prepare, "run_worker_command", run)
    return commands


def _command(root: Path, *, sample: int, output: Path, extra: tuple[str, ...] = ()) -> list[str]:
    return [
        "gym",
        "eval",
        "run",
        TARGET,
        "--only-tasks",
        str(sample),
        "--output",
        str(output),
        "+inspect.worker_location=host",
        "+inspect.worker_python=/envs/w/bin/python",
        f"+inspect.output_root={root}",
        *extra,
    ]


def _prepared_sample_ids(folder: Path) -> list[int]:
    return [json.loads(line)["task_input"]["sample_id"] for line in (folder / "tasks.jsonl").read_text().splitlines()]


def _files(folder: Path) -> dict[str, str]:
    return {path.name: path.read_text() for path in folder.iterdir() if path.is_file() and path.suffix != ".lock"}


def test_a_second_run_of_a_task_is_refused_before_it_changes_the_folder_of_the_run_in_progress(
    monkeypatch, tmp_path, capsys
):
    commands = _worker(monkeypatch)
    folder = tmp_path / "inspect_evals_bbq"
    seen: dict[str, object] = {}

    def collect_first_run(target, overrides):
        """The first run, between preparing its rows and reading them: a second command starts now."""
        before = _files(folder)
        ran = len(commands)
        monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=2, output=tmp_path / "B.jsonl"))
        with pytest.raises(SystemExit) as exited:
            cli_main.main()
        seen["exit_code"] = exited.value.code
        seen["message"] = capsys.readouterr().err
        # Refused before any worker ran for it, and the first run's rows and run config are untouched.
        seen["second_run_started_a_worker"] = len(commands) != ran
        seen["unchanged"] = _files(folder) == before
        seen["collected"] = _prepared_sample_ids(folder)

    monkeypatch.setattr(cli_main, "dispatch", collect_first_run)
    monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=1, output=tmp_path / "A.jsonl"))
    cli_main.main()

    assert seen["exit_code"] == 2
    assert "holds one run of inspect:inspect_evals/bbq at a time" in seen["message"]
    assert "+inspect.output_root=" in seen["message"]
    assert seen["second_run_started_a_worker"] is False
    assert seen["unchanged"] is True
    assert seen["collected"] == [1]


def test_a_run_with_its_own_output_root_runs_beside_the_run_in_progress_and_each_keeps_its_samples(
    monkeypatch, tmp_path
):
    _worker(monkeypatch)
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    seen: dict[str, object] = {}

    def collect_first_run(target, overrides):
        before = _files(first_root / "inspect_evals_bbq")
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", _command(second_root, sample=2, output=tmp_path / "B.jsonl"))
        cli_main.main()
        seen["first_unchanged"] = _files(first_root / "inspect_evals_bbq") == before

    monkeypatch.setattr(cli_main, "dispatch", collect_first_run)
    monkeypatch.setattr(sys, "argv", _command(first_root, sample=1, output=tmp_path / "A.jsonl"))
    cli_main.main()

    assert seen["first_unchanged"] is True
    assert _prepared_sample_ids(first_root / "inspect_evals_bbq") == [1]
    assert _prepared_sample_ids(second_root / "inspect_evals_bbq") == [2]
    # Each run's captured model calls and worker folders are under its own results folder.
    for root in (first_root, second_root):
        config = yaml.safe_load((root / "inspect_evals_bbq" / "run_config.yaml").read_text())
        server = config["inspect_environment_server"]["environment_servers"]["inspect"]
        assert Path(config["model_call_capture_dir"]).is_relative_to(root.resolve())
        assert Path(server["artifacts_dir"]).is_relative_to(root.resolve())


def test_the_folder_is_free_again_when_the_run_ends_so_the_same_command_can_resume(monkeypatch, tmp_path):
    _worker(monkeypatch)
    dispatched = []
    monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: dispatched.append(overrides))
    folder = tmp_path / "inspect_evals_bbq"

    monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=1, output=tmp_path / "A.jsonl"))
    cli_main.main()
    first = _files(folder)
    monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=1, output=tmp_path / "A.jsonl", extra=("--resume",)))
    cli_main.main()

    # The resumed command prepares the same rows and run config, and collects into the same output.
    assert _files(folder) == first
    assert _prepared_sample_ids(folder) == [1]
    assert len(dispatched) == 2
    assert all(any(str(tmp_path / "A.jsonl") in token for token in overrides) for overrides in dispatched)


def test_a_run_that_stops_while_preparing_frees_the_folder(monkeypatch, tmp_path, capsys):
    _worker(monkeypatch)
    monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)

    monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=7, output=tmp_path / "A.jsonl"))
    with pytest.raises(SystemExit):
        cli_main.main()
    assert "leave none" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=1, output=tmp_path / "A.jsonl"))
    cli_main.main()

    assert _prepared_sample_ids(tmp_path / "inspect_evals_bbq") == [1]


def test_a_task_file_saved_while_the_run_starts_stops_the_run_before_rows_of_another_file_are_written(
    monkeypatch, tmp_path, capsys
):
    import nemo_gym.rollouts.rollout_recovery as rollout_recovery

    commands = _worker(monkeypatch)
    task_file = tmp_path / "quiz.py"
    task_file.write_text("# first\n")
    locked: list[Path] = []
    real_lock = rollout_recovery.run_lock

    def lock_then_save(path):
        """The task file is saved right after the run locked the folder named by its earlier content."""
        entered = real_lock(path)
        locked.append(Path(path).parent)
        task_file.write_text("# saved again\n")
        return entered

    monkeypatch.setattr(rollout_recovery, "run_lock", lock_then_save)
    monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: pytest.fail("the run went on"))
    command = _command(tmp_path / "root", sample=1, output=tmp_path / "A.jsonl")
    command[3] = f"inspect:{task_file}@quiz"
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as exited:
        cli_main.main()

    (folder,) = locked
    # The folder is named for the file as it was. Rows of the saved file belong in another folder, which this run
    # does not own, so nothing is prepared in either and the command says to run again.
    assert exited.value.code == 2
    assert "changed while the run was starting" in capsys.readouterr().err
    assert commands == []
    assert not (folder / "tasks.jsonl").exists()
    assert [path.name for path in (tmp_path / "root").iterdir()] == [folder.name]


@pytest.mark.parametrize("name", [".inspect.jsonl", ".inspect.json", ".INSPECT.jsonl"])
def test_an_output_whose_lock_is_the_folders_own_is_refused_before_anything_is_written(
    monkeypatch, tmp_path, capsys, name
):
    commands = _worker(monkeypatch)
    folder = tmp_path / "inspect_evals_bbq"
    monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: pytest.fail("the run went on"))
    monkeypatch.setattr(sys, "argv", _command(tmp_path, sample=1, output=folder / name))

    with pytest.raises(SystemExit) as exited:
        cli_main.main()

    # Said before the run starts, by name, in place of "another collector owns this run" from the run's own lock.
    assert exited.value.code == 2
    message = capsys.readouterr().err
    assert "would share the lock that keeps the folder to one run" in message and "another name" in message
    assert "Another collector owns this run" not in message
    assert commands == [] and not folder.exists()
