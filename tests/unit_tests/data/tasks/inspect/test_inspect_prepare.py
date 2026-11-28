# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preparing an ``inspect:`` reference: the rows, the run configuration and the command's settings."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from hydra.core.override_parser.overrides_parser import OverridesParser

from nemo_gym import PARENT_DIR
from nemo_gym.data.tasks.inspect import prepare
from nemo_gym.data.tasks.inspect.prepare import (
    build_run,
    prepare_target,
    run_config,
    settings_from_overrides,
    without_settings,
    worker_packages,
)
from nemo_gym.data.tasks.inspect.reference import InspectTargetError, parse_ref
from nemo_gym.data.tasks.inspect.worker_env import WorkerEnvError


OVERRIDES = [
    "+inspect.worker_location=host",
    "+inspect.task_args.subsets=Age",
    "+inspect.limit=8",
    "+inspect.samples_per_worker=32",
    "+policy_model_name=some-model",
    "+num_repeats=2",
]


def test_run_settings_are_the_inspect_block_of_the_command():
    assert settings_from_overrides(OVERRIDES) == {
        "worker_location": "host",
        "task_args": {"subsets": "Age"},
        "limit": 8,
        "samples_per_worker": 32,
    }
    assert settings_from_overrides(["+limit=3"]) == {}
    # The block travels in the run config, so it is not passed on as global configuration.
    assert without_settings(OVERRIDES) == ["+policy_model_name=some-model", "+num_repeats=2"]


def test_gym_installs_only_the_curated_suite_on_its_own():
    assert worker_packages(parse_ref("inspect:inspect_evals/bbq"), {}) == ["inspect-evals"]
    assert worker_packages(parse_ref("inspect:some_evals/quiz"), {}) == []
    named = {"worker_packages": ["inspect-evals[healthbench]"]}
    assert worker_packages(parse_ref("inspect:inspect_evals/healthbench"), named) == ["inspect-evals[healthbench]"]


def _fake_worker(monkeypatch: pytest.MonkeyPatch, reply: dict, samples: list[dict] = ()) -> list[dict]:
    """Replace the worker: it writes ``samples`` where prepare asked and answers ``reply``."""
    seen: list[dict] = []

    def run(python, command, settings, *, home, timeout_s=None):
        seen.append({"python": str(python), "command": command, "timeout_s": timeout_s, **settings})
        if command == "check":
            return [{"type": "ok"}]
        if command == "extra":
            return [{"type": "extra", "distribution": None, "extra": None, "isolated": None}]
        Path(settings["rows_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(settings["rows_path"]).write_text("".join(json.dumps(sample) + "\n" for sample in samples))
        return [reply]

    monkeypatch.setattr(prepare, "run_worker_command", run)
    return seen


def test_prepare_writes_one_row_per_sample_with_the_task_its_arguments_the_id_and_the_hash(tmp_path, monkeypatch):
    samples = [{"sample_id": "Age_00000", "sample_hash": "a" * 64}, {"sample_id": 7, "sample_hash": "b" * 64}]
    reply = {
        "type": "prepared",
        "count": 2,
        "facts": {"sample_count": 3680},
        "versions": {"inspect_ai": "0.3.292"},
        "notices": [{"code": "inspect_ai_above_tested", "message": "untested version"}],
    }
    seen = _fake_worker(monkeypatch, reply, samples)
    settings = {
        "worker_location": "host",
        "worker_python": "/envs/w/bin/python",
        "task_args": {"subsets": "Age"},
        "limit": 2,
        "output_root": str(tmp_path / "out"),
        "samples_per_worker": 32,
    }

    prepared = prepare_target("inspect:inspect_evals/bbq", settings)

    rows = [json.loads(line) for line in prepared.rows_path.read_text().splitlines()]
    assert rows == [
        {
            "task_id": {"taskset": prepared.taskset, "task_id": task_id},
            "task_input": {
                "task": "inspect:inspect_evals/bbq",
                "task_args": {"subsets": "Age"},
                "load_seed": 0,
                **sample,
            },
        }
        for sample, task_id in zip(samples, ["Age_00000", "7"])
    ]
    assert prepared.count == 2
    assert prepared.output_dir.parent == (tmp_path / "out").resolve()
    assert prepared.notices == reply["notices"]
    # The worker got the task, the limit and the settings its pre-run check needs.
    assert [call["command"] for call in seen] == ["check", "extra", "prepare"]
    # The settings check runs with Gym's own Python, before any worker environment exists.
    assert seen[0]["python"] == sys.executable
    assert seen[-1]["python"] == "/envs/w/bin/python"
    assert seen[-1]["task"]["task_args"] == {"subsets": "Age"}
    assert (seen[-1]["limit"], seen[-1]["worker_location"], seen[-1]["trusted"]) == (2, "host", False)
    # Listing samples downloads a dataset, so it is bounded.
    assert seen[-1]["timeout_s"] == prepare.DEFAULT_PREPARE_TIMEOUT_S
    # Settings that only shape the rows stay out of the server's block.
    assert prepared.server_settings == {
        "worker_location": "host",
        "worker_python": "/envs/w/bin/python",
        "samples_per_worker": 32,
        "load_seed": 0,
    }


def test_a_stop_of_the_pre_run_check_is_raised_with_its_reason_and_fix_and_writes_no_rows(tmp_path):
    """Runs the real worker with Gym's Python: the default worker location stops before inspect_ai is needed."""
    settings = {"worker_python": sys.executable, "output_root": str(tmp_path / "out")}

    with pytest.raises(InspectTargetError) as raised:
        prepare_target("inspect:inspect_evals/bbq", settings)

    assert "The pre-run check stopped inspect:inspect_evals/bbq" in str(raised.value)
    assert "Set worker_location: host" in str(raised.value)
    assert list((tmp_path / "out").rglob("tasks.jsonl")) == []


def test_a_worker_failure_is_raised_with_what_the_worker_said(tmp_path, monkeypatch):
    reply = {"type": "fatal", "code": "inspect_ai_missing", "message": "inspect_ai is not installed", "fix": "pip ..."}
    _fake_worker(monkeypatch, reply)
    settings = {"worker_python": "/envs/w/bin/python", "output_root": str(tmp_path)}
    with pytest.raises(InspectTargetError, match="inspect_ai is not installed pip"):
        prepare_target("inspect:inspect_evals/bbq", settings)


def _prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **settings) -> prepare.PreparedInspectTask:
    _fake_worker(monkeypatch, {"type": "prepared", "count": 1}, [{"sample_id": 1, "sample_hash": "a" * 64}])
    base = {"worker_python": "/envs/w/bin/python", "output_root": str(tmp_path / "out"), "worker_location": "host"}
    return prepare_target("inspect:inspect_evals/bbq", {**base, **settings})


def test_the_run_config_routes_the_taskset_to_the_inspect_server_with_this_runs_settings(tmp_path, monkeypatch):
    prepared = _prepared(tmp_path, monkeypatch, samples_per_worker=32, limit=1)

    config = run_config(prepared)

    assert config["environment_routing_mode"] == "taskset"
    assert config["environment_server_routes"] == {"inspect:inspect_evals/bbq": "inspect_environment_server"}
    server = config["inspect_environment_server"]["environment_servers"]["inspect"]
    assert server == {
        "worker_location": "host",
        "samples_per_worker": 32,
        # The run loads the samples with the seed and the environment that hashed them.
        "load_seed": 0,
        "worker_python": "/envs/w/bin/python",
        "artifacts_dir": str(prepared.output_dir / "inspect"),
    }
    assert config["input_jsonl_fpath"] == str(prepared.rows_path)
    assert config["output_jsonl_fpath"] == str(prepared.output_dir / "rollouts.jsonl")
    # The captured model calls are this path's trajectory.
    assert config["observability_enabled"] is True
    assert Path(config["model_call_capture_dir"]).is_relative_to(prepared.output_dir)


def _paths(tokens: list[str]) -> list[str]:
    return json.loads(tokens[0].removeprefix("+config_paths="))


def test_the_run_config_follows_the_servers_defaults_and_the_commands_files_follow_both(tmp_path, monkeypatch):
    prepared = _prepared(tmp_path, monkeypatch)

    judge = tmp_path / "judge.yaml"
    judge.write_text(
        yaml.safe_dump({"judge_model": {"responses_api_models": {"openai_model": {"entrypoint": "app.py"}}}})
    )
    config_path, tokens = build_run(prepared, [*OVERRIDES, f"+config_paths=[{judge}]"])

    assert yaml.safe_load(config_path.read_text()) == run_config(prepared)
    # Later files win: shipped defaults, then this run's settings; the command's own files come after, in tokens.
    assert _paths(tokens) == [
        str(PARENT_DIR / "environment_servers/inspect/configs/inspect.yaml"),
        str(PARENT_DIR / "responses_api_models/openai_model/configs/openai_model.yaml"),
        str(config_path),
    ]
    assert tokens[1:] == ["+policy_model_name=some-model", "+num_repeats=2", f"+config_paths=[{judge}]"]
    for path in _paths(tokens):
        assert Path(path).is_file()


def test_nothing_is_installed_for_an_untrusted_package_before_the_trust_check(tmp_path, monkeypatch):
    """Runs the real settings check. Building a worker environment would pip-install the package, which runs its
    build code on the host."""
    monkeypatch.setattr(prepare, "ensure_worker_python", lambda packages: pytest.fail(f"installed {packages}"))
    settings = {
        "worker_location": "host",
        "worker_packages": ["some-evals"],
        "output_root": str(tmp_path / "out"),
    }

    with pytest.raises(InspectTargetError, match="outside the curated suite"):
        prepare_target("inspect:some_evals/quiz", settings)


def test_packages_the_run_adds_to_the_worker_environment_need_the_trust_flag_before_they_are_installed(
    tmp_path, monkeypatch
):
    """Runs the real settings check for a task of the curated suite: the task is trusted, the added package is not."""
    monkeypatch.setattr(prepare, "ensure_worker_python", lambda packages: pytest.fail(f"installed {packages}"))
    settings = {"worker_location": "host", "output_root": str(tmp_path / "out")}

    for packages in (["some-plugin"], ["inspect-evals @ git+https://example.com/fork.git"]):
        with pytest.raises(InspectTargetError, match="worker_packages names"):
            prepare_target("inspect:inspect_evals/bbq", {**settings, "worker_packages": packages})


def test_a_release_of_the_curated_suite_is_installed_without_the_trust_flag(tmp_path, monkeypatch):
    installed = []
    monkeypatch.setattr(prepare, "ensure_worker_python", lambda packages: installed.append(packages) or "python")
    real = prepare.run_worker_command

    def run(python, command, settings, *, home, timeout_s=None):
        if command == "check":
            return real(python, command, settings, home=home, timeout_s=timeout_s)
        return [{"type": "fatal", "message": "stop here"}]

    monkeypatch.setattr(prepare, "run_worker_command", run)
    settings = {"worker_location": "host", "output_root": str(tmp_path), "worker_packages": ["inspect-evals==0.30.0"]}

    with pytest.raises(InspectTargetError, match="stop here"):
        prepare_target("inspect:inspect_evals/bbq", settings)

    assert installed == [["inspect-evals==0.30.0"]]


def test_the_trust_check_runs_outside_the_results_folder(tmp_path, monkeypatch):
    homes = {}

    def run(python, command, settings, *, home, timeout_s=None):
        homes[command] = Path(home)
        return [{"type": "ok"}] if command == "check" else [{"type": "fatal", "message": "stop here"}]

    monkeypatch.setattr(prepare, "run_worker_command", run)
    settings = {"worker_python": "/envs/w/bin/python", "output_root": str(tmp_path / "out")}

    with pytest.raises(InspectTargetError, match="stop here"):
        prepare_target("inspect:inspect_evals/bbq", settings)

    # Until the check has passed, nothing under the results folder is a worker's home.
    assert not homes["check"].is_relative_to(tmp_path)
    assert homes["prepare"].is_relative_to(tmp_path / "out")


def test_the_load_seed_goes_to_the_worker_into_every_row_and_into_the_run_config(tmp_path, monkeypatch):
    seen = _fake_worker(monkeypatch, {"type": "prepared", "count": 1}, [{"sample_id": 1, "sample_hash": "a" * 64}])
    base = {"worker_python": "/envs/w/bin/python", "worker_location": "host"}

    default = prepare_target("inspect:inspect_evals/bbq", {**base, "output_root": str(tmp_path / "default")})
    named = prepare_target(
        "inspect:inspect_evals/bbq", {**base, "output_root": str(tmp_path / "named"), "load_seed": 7}
    )

    # Prepare loads the task with the seed, and the worker that runs a row loads it with the row's.
    assert [call["load_seed"] for call in seen if call["command"] == "prepare"] == [0, 7]
    for prepared, seed in ((default, 0), (named, 7)):
        row = json.loads(prepared.rows_path.read_text().splitlines()[0])
        assert row["task_input"]["load_seed"] == seed
        server = run_config(prepared)["inspect_environment_server"]["environment_servers"]["inspect"]
        assert server["load_seed"] == seed


def test_sample_ids_1_and_the_string_1_get_different_task_ids():
    assert prepare.row_task_id(1) == "1"
    assert prepare.row_task_id("1") == '"1"'
    assert prepare.row_task_id("Age_00000") == "Age_00000"
    assert len({prepare.row_task_id(sample_id) for sample_id in (1, "1", -3, "-3", "q1")}) == 5


def test_a_model_server_defined_in_any_config_file_keeps_the_default_one_out(tmp_path, monkeypatch):
    prepared = _prepared(tmp_path, monkeypatch)
    # Nothing in this path says it configures a Model Server; its content does.
    mine = tmp_path / "my_configs" / "endpoint.yaml"
    mine.parent.mkdir()
    mine.write_text(
        yaml.safe_dump(
            {
                "policy_model": {
                    "responses_api_models": {"vllm_model": {"entrypoint": "app.py", "base_url": "http://x"}}
                }
            }
        )
    )

    _, tokens = build_run(prepared, [f"+config_paths=[{mine}]"])
    assert not any("openai_model" in path for path in _paths(tokens))

    # A config file that defines something else leaves the default Model Server in.
    other = tmp_path / "my_configs" / "judge.yaml"
    other.write_text(
        yaml.safe_dump({"judge_model": {"responses_api_models": {"openai_model": {"entrypoint": "app.py"}}}})
    )
    _, tokens = build_run(prepared, [f"+config_paths=[{other}]"])
    assert any("openai_model" in path for path in _paths(tokens))


def test_only_and_exclude_patterns_select_samples_by_id_and_the_limit_counts_what_they_keep(tmp_path, monkeypatch):
    samples = [{"sample_id": name, "sample_hash": "a" * 64} for name in ("Age_1", "Age_2", "Race_1", "Age_3")]
    seen = _fake_worker(monkeypatch, {"type": "prepared", "count": 4}, samples)
    settings = {"worker_python": "/envs/w/bin/python", "worker_location": "host", "limit": 2}

    prepared = prepare_target(
        "inspect:inspect_evals/bbq",
        {**settings, "output_root": str(tmp_path / "a")},
        only=["Age_*"],
        exclude=["Age_2"],
    )

    rows = [json.loads(line) for line in prepared.rows_path.read_text().splitlines()]
    assert [row["task_id"]["task_id"] for row in rows] == ["Age_1", "Age_3"]
    assert prepared.count == 2
    # The worker listed every sample: the limit applies to the selection, not to the dataset's first samples.
    assert [call["limit"] for call in seen if call["command"] == "prepare"] == [None]

    with pytest.raises(InspectTargetError, match="leave none of the 4 samples"):
        prepare_target("inspect:inspect_evals/bbq", {**settings, "output_root": str(tmp_path / "b")}, only=["Sex_*"])


def _extra_worker(monkeypatch: pytest.MonkeyPatch, extra: dict) -> tuple[list[list[str]], list[dict]]:
    """Replace the environment builder and the worker: ``extra`` is the worker's reply about the declared extra."""
    built: list[list[str]] = []
    commands: list[dict] = []

    def build(packages):
        built.append(list(packages))
        return Path(f"/environments/{len(built)}/bin/python")

    def run(python, command, settings, *, home, timeout_s=None):
        commands.append({"python": str(python), "command": command})
        if command == "check":
            return [{"type": "ok"}]
        if command == "extra":
            return [{"type": "extra", **extra}]
        Path(settings["rows_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(settings["rows_path"]).write_text(json.dumps({"sample_id": 1, "sample_hash": "a" * 64}) + "\n")
        return [{"type": "prepared", "count": 1}]

    monkeypatch.setattr(prepare, "ensure_worker_python", build)
    monkeypatch.setattr(prepare, "run_worker_command", run)
    return built, commands


EXTRA = {"distribution": "inspect-evals", "extra": "bbq"}


def test_the_extra_a_distribution_declares_for_the_eval_is_installed_and_the_run_uses_that_environment(
    tmp_path, monkeypatch
):
    built, commands = _extra_worker(monkeypatch, EXTRA)

    prepared = prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path)})

    # The environment with the package is built first, to read what the package declares; then one with the extra.
    assert built == [["inspect-evals"], ["inspect-evals", "inspect-evals[bbq]"]]
    # The task is loaded, and the run's workers are started, with the environment that holds the extra.
    assert [(call["command"], call["python"]) for call in commands[1:]] == [
        ("extra", "/environments/1/bin/python"),
        ("prepare", "/environments/2/bin/python"),
    ]
    server = run_config(prepared)["inspect_environment_server"]["environment_servers"]["inspect"]
    assert server["worker_python"] == "/environments/2/bin/python"
    # install_eval_extra is prepare's own setting: the server is not handed it.
    assert "install_eval_extra" not in server
    [notice] = prepared.notices
    assert notice["code"] == "eval_extra_installed"
    assert "inspect-evals[bbq]" in notice["message"] and "install_eval_extra=false" in notice["fix"]


@pytest.mark.parametrize(
    ("extra", "settings"),
    [
        # Turned off.
        (EXTRA, {"install_eval_extra": False}),
        # The distribution declares no extra for this eval.
        ({"distribution": "inspect-evals", "extra": None}, {}),
        # The run already asks for it, under another spelling of the names.
        (EXTRA, {"worker_packages": ["Inspect_Evals[other, BBQ]==0.30.0"]}),
    ],
)
def test_no_second_environment_is_built_when_there_is_no_extra_to_add(tmp_path, monkeypatch, extra, settings):
    built, _ = _extra_worker(monkeypatch, extra)

    prepared = prepare_target(
        "inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path), **settings}
    )

    assert len(built) == 1
    assert prepared.notices == []


def test_an_environment_the_user_built_is_left_as_it_is(tmp_path, monkeypatch):
    built, commands = _extra_worker(monkeypatch, EXTRA)

    prepare_target(
        "inspect:inspect_evals/bbq",
        {"worker_location": "host", "output_root": str(tmp_path), "worker_python": "/mine/bin/python"},
    )

    # Nothing is built or installed; the package in it is only read, for an isolated eval's check.
    assert built == []
    assert [call["command"] for call in commands] == ["check", "extra", "prepare"]
    assert {call["python"] for call in commands[1:]} == {"/mine/bin/python"}


def test_an_extra_that_cannot_be_installed_is_noted_and_the_run_goes_on_with_the_package_alone(tmp_path, monkeypatch):
    built, commands = _extra_worker(monkeypatch, EXTRA)

    def build(packages):
        if len(packages) > 1:
            raise WorkerEnvError("This command failed:\n  uv pip install inspect-evals 'inspect-evals[bbq]'")
        built.append(list(packages))
        return Path("/environments/1/bin/python")

    monkeypatch.setattr(prepare, "ensure_worker_python", build)

    prepared = prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path)})

    # The environment without the extra is used; the pre-run check in it names a module that is missing.
    assert commands[-1] == {"python": "/environments/1/bin/python", "command": "prepare"}
    assert str(prepared.worker_python) == "/environments/1/bin/python"
    [notice] = prepared.notices
    assert notice["code"] == "eval_extra_not_installed"
    assert "inspect-evals[bbq]" in notice["message"] and "uv pip install" in notice["message"]
    assert "install_eval_extra=false" in notice["fix"] and "worker_packages" in notice["fix"]


@pytest.mark.parametrize(
    "extra",
    [
        {"distribution": "inspect-evals", "extra": "--index-url=https://example.com"},
        {"distribution": "-e", "extra": "bbq"},
    ],
)
def test_a_name_from_metadata_that_is_not_a_plain_name_is_never_handed_to_the_installer(tmp_path, monkeypatch, extra):
    built, _ = _extra_worker(monkeypatch, extra)

    prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path)})

    assert built == [["inspect-evals"]]


ISOLATED = {
    "isolated": True,
    "eval": "bbq",
    "distribution": "inspect_evals",
    "version": "0.30.0",
    "source_url": "https://example.com/org/evals",
    "installed": False,
}


def _isolated_worker(
    monkeypatch: pytest.MonkeyPatch, isolated: dict, tags: dict | None = None
) -> tuple[list[dict], list[tuple[str, str]]]:
    """Replace the builder, the worker and the tag lookup: ``isolated`` is what the worker reads about the eval."""
    built, commands = _extra_worker(
        monkeypatch, {"distribution": "inspect_evals", "extra": None, "isolated": isolated}
    )
    asked: list[tuple[str, str]] = []

    def tag(source_url: str, version: str) -> str | None:
        asked.append((source_url, version))
        return (tags or {}).get(version)

    monkeypatch.setattr(prepare, "find_release_tag", tag)
    return commands, asked


def _pasted_worker_packages(message: str) -> list[str]:
    """The ``worker_packages`` list a run gets when the line the message prints is pasted after the command."""
    printed = next(line.strip() for line in message.splitlines() if "inspect.worker_packages=" in line)
    words = shlex.split(printed)
    # One word for the shell, with nothing left for it to expand or match against file names.
    assert len(words) == 1 and printed[0] in "\"'"
    override = OverridesParser.create().parse_overrides(words)[0]
    assert override.key_or_group == "inspect.worker_packages" and override.is_add()
    assert settings_from_overrides(words)["worker_packages"] == override.value()
    return override.value()


def test_an_isolated_eval_without_its_package_stops_before_any_sample_with_the_line_to_add(tmp_path, monkeypatch):
    commands, asked = _isolated_worker(monkeypatch, ISOLATED, tags={"0.30.0": "v0.30.0"})

    with pytest.raises(InspectTargetError) as raised:
        prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path)})

    message = str(raised.value)
    line = "git+https://example.com/org/evals@v0.30.0#subdirectory=packages/bbq"
    # The whole setting to paste, with what the run already installs: one shell word that Hydra reads as the list.
    assert _pasted_worker_packages(message) == ["inspect-evals", line]
    assert "metadata of inspect_evals" in message
    assert "trust_unreviewed_packages=true" in message and "torch" in message
    assert "check_isolated_package=false" in message
    # The task was not loaded and no rows were written.
    assert [call["command"] for call in commands] == ["check", "extra"]
    assert not (tmp_path / "inspect_evals_bbq" / "tasks.jsonl").exists()
    assert asked == [("https://example.com/org/evals", "0.30.0")]


@pytest.mark.parametrize(
    ("isolated", "settings"),
    [
        # Its package is in the worker environment.
        ({**ISOLATED, "installed": True}, {}),
        # Not an isolated eval.
        ({**ISOLATED, "isolated": False}, {}),
        # The check is turned off.
        (ISOLATED, {"check_isolated_package": False}),
    ],
)
def test_prepare_goes_on_when_the_isolated_package_is_installed_or_the_check_is_off(
    tmp_path, monkeypatch, isolated, settings
):
    commands, _ = _isolated_worker(monkeypatch, isolated)

    prepared = prepare_target(
        "inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path), **settings}
    )

    assert prepared.count == 1 and prepared.notices == []
    assert [call["command"] for call in commands] == ["check", "extra", "prepare"]
    # check_isolated_package is prepare's own setting.
    server = run_config(prepared)["inspect_environment_server"]["environment_servers"]["inspect"]
    assert "check_isolated_package" not in server


@pytest.mark.parametrize(
    ("isolated", "expected"),
    [
        # The distribution's metadata names no repository.
        ({**ISOLATED, "source_url": None}, "names no source repository"),
        # The repository has no tag for the installed version (or could not be asked).
        (ISOLATED, "no tag for version 0.30.0 was found in https://example.com/org/evals"),
    ],
)
def test_an_install_line_that_cannot_be_worked_out_is_said_plainly_and_never_guessed(
    tmp_path, monkeypatch, isolated, expected
):
    _isolated_worker(monkeypatch, isolated, tags={})

    with pytest.raises(InspectTargetError) as raised:
        prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path)})

    message = str(raised.value)
    assert "Gym could not work out the line that installs it" in message and expected in message
    assert "packages/bbq" in message and "check_isolated_package=false" in message
    assert "+inspect.worker_packages=" not in message


@pytest.mark.parametrize(
    "packages",
    [
        ["inspect-evals[bbq]", "git+https://example.com/org/dep@v1#subdirectory=a b"],
        # Characters the shell expands inside double quotes, and both kinds of quote.
        ["a$HOME`id`", 'it\'s "x" \\ !', "ends in a backslash\\", "one before a quote \\' here"],
    ],
)
def test_the_printed_worker_packages_setting_survives_the_shell_and_hydra(packages):
    assert _pasted_worker_packages("  " + prepare.worker_packages_override(packages)) == packages


def test_the_stop_does_not_repeat_a_credential_in_an_address_the_run_already_names(tmp_path, monkeypatch):
    _isolated_worker(monkeypatch, ISOLATED, tags={"0.30.0": "v0.30.0"})
    settings = {
        "worker_location": "host",
        "output_root": str(tmp_path),
        "trust_unreviewed_packages": True,
        "worker_packages": [
            "inspect-evals",
            "git+https://user:a_secret@example.com/org/private-dep",  # pragma: allowlist secret
        ],
    }

    with pytest.raises(InspectTargetError) as raised:
        prepare_target("inspect:inspect_evals/bbq", settings)

    message = str(raised.value)
    assert "a_secret" not in message and "user:" not in message
    assert _pasted_worker_packages(message) == [
        "inspect-evals",
        "git+https://***@example.com/org/private-dep",
        "git+https://example.com/org/evals@v0.30.0#subdirectory=packages/bbq",
    ]
    # The line is not paste-ready for that entry, and the message says so.
    assert "shown with *** held a credential" in message


def test_with_a_worker_python_of_the_runs_own_the_stop_says_to_install_into_it(tmp_path, monkeypatch):
    commands, _ = _isolated_worker(monkeypatch, ISOLATED, tags={"0.30.0": "v0.30.0"})
    settings = {"worker_location": "host", "output_root": str(tmp_path), "worker_python": "/my env/bin/python"}

    with pytest.raises(InspectTargetError) as raised:
        prepare_target("inspect:inspect_evals/bbq", settings)

    message = str(raised.value)
    command = next(line.strip() for line in message.splitlines() if "pip install" in line)
    assert shlex.split(command) == [
        "uv",
        "pip",
        "install",
        "--python",
        "/my env/bin/python",
        "git+https://example.com/org/evals@v0.30.0#subdirectory=packages/bbq",
    ]
    # Gym installs nothing into that environment, so neither setting would help.
    assert "worker_packages=" not in message and "trust_unreviewed_packages" not in message
    assert "check_isolated_package=false" in message
    assert [call["command"] for call in commands] == ["check", "extra"]


def test_a_worker_that_cannot_read_the_package_is_reported_and_the_run_goes_on(tmp_path, monkeypatch):
    built, commands = _extra_worker(
        monkeypatch, {"type": "fatal", "code": "worker_crashed", "message": "AttributeError: no attribute 'get'"}
    )

    prepared = prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path)})

    assert [call["command"] for call in commands] == ["check", "extra", "prepare"]
    assert built == [["inspect-evals"]]
    [notice] = prepared.notices
    assert notice["code"] == "eval_package_not_read"
    assert "the isolated-eval check and the install of the eval's extra did not run" in notice["message"]
    assert "AttributeError: no attribute 'get'" in notice["message"]


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        # Neither step is wanted.
        ({"check_isolated_package": False, "install_eval_extra": False}, ["check", "prepare"]),
        # Gym installs nothing into the run's own environment, so only the check needs the package read.
        ({"check_isolated_package": False, "worker_python": "/my/python"}, ["check", "prepare"]),
        ({"install_eval_extra": False, "worker_python": "/my/python"}, ["check", "extra", "prepare"]),
    ],
)
def test_the_package_is_not_read_when_no_step_that_is_on_needs_it(tmp_path, monkeypatch, settings, expected):
    _, commands = _extra_worker(monkeypatch, {"distribution": None, "extra": None, "isolated": None})

    prepare_target("inspect:inspect_evals/bbq", {"worker_location": "host", "output_root": str(tmp_path), **settings})

    assert [call["command"] for call in commands] == expected


def test_a_development_or_local_version_is_said_to_have_no_release_tag(monkeypatch):
    asked = []
    monkeypatch.setattr(prepare, "find_release_tag", lambda url, version: asked.append(version))

    for version in ("0.30.1.dev3+g1a2b3c4", "0.31.0.dev0", "0.30.0+local"):
        line, reason = prepare.isolated_package_requirement({**ISOLATED, "version": version})
        assert line is None
        assert f"{version}, is a development or local build, which has no release tag" in reason
        assert "from the same source inspect_evals was installed from" in reason and "packages/bbq" in reason
    # No repository is asked for a tag that cannot exist.
    assert asked == []


def test_the_requirement_for_an_isolated_package_is_one_function_of_what_the_worker_read(monkeypatch):
    monkeypatch.setattr(prepare, "find_release_tag", lambda url, version: version)

    assert prepare.isolated_package_requirement(ISOLATED) == (
        "git+https://example.com/org/evals@0.30.0#subdirectory=packages/bbq",
        "",
    )
    # A folder name that is not a plain name is never put into a requirement.
    line, reason = prepare.isolated_package_requirement({**ISOLATED, "eval": "bbq --index-url=https://x"})
    assert line is None and "could not be read" in reason


def test_a_release_tag_is_looked_up_in_the_repository_with_or_without_a_leading_v(monkeypatch):
    seen: list[list[str]] = []

    def git(command, **kwargs):
        seen.append(command)
        out = "abc\trefs/tags/v1.2.0\n" if "refs/tags/v1.2.0" in command else ""
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")

    monkeypatch.setattr(prepare.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(prepare.subprocess, "run", git)

    assert prepare.find_release_tag("https://example.com/org/evals", "1.2.0") == "v1.2.0"
    assert seen[0][:5] == ["/usr/bin/git", "ls-remote", "--tags", "--", "https://example.com/org/evals"]
    # The repository has neither spelling of the tag, and no git at all: nothing is made up.
    monkeypatch.setattr(
        prepare.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "", "")
    )
    assert prepare.find_release_tag("https://example.com/org/evals", "9.9.9") is None
    monkeypatch.setattr(prepare.shutil, "which", lambda name: None)
    assert prepare.find_release_tag("https://example.com/org/evals", "1.2.0") is None


def test_the_run_config_holds_no_credential_of_a_package_address(tmp_path, monkeypatch):
    packages = ["inspect-evals", "git+https://someone:secret-token@example.com/org/dep"]  # pragma: allowlist secret
    prepared = _prepared(tmp_path, monkeypatch, worker_packages=packages, trust_unreviewed_packages=True)

    config_path, _ = build_run(prepared, [])

    assert "secret-token" not in config_path.read_text()
    server = run_config(prepared)["inspect_environment_server"]["environment_servers"]["inspect"]
    assert server["worker_packages"] == ["inspect-evals", "git+https://***@example.com/org/dep"]


def test_a_relative_worker_python_is_made_absolute_from_the_folder_the_command_runs_in(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    prepared = _prepared(tmp_path, monkeypatch, worker_python="envs/w/bin/python")

    assert prepared.worker_python == Path.cwd() / "envs" / "w" / "bin" / "python"
    assert prepared.worker_python.is_absolute()


@pytest.mark.parametrize(
    "source_url",
    [
        "--upload-pack=touch /tmp/ran #",
        "-o=x",
        "ext::sh -c 'touch /tmp/ran'",
        "file:///etc",
        "http://example.com/org/evals",
        "https://example.com/org/evals --upload-pack=x",
    ],
)
def test_a_source_address_that_is_not_an_https_repository_never_reaches_git(monkeypatch, source_url):
    ran: list[list[str]] = []
    monkeypatch.setattr(prepare.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(
        prepare.subprocess,
        "run",
        lambda command, **kwargs: ran.append(command) or subprocess.CompletedProcess(command, 0, "", ""),
    )

    # What a worker reports is checked again by Gym: by the step that asks for the tag and by the one before it.
    assert prepare.find_release_tag(source_url, "1.2.0") is None
    line, reason = prepare.isolated_package_requirement({**ISOLATED, "source_url": source_url})

    assert ran == []
    assert line is None and "not an https repository address" in reason


def test_the_tag_lookup_gives_git_no_model_credential(monkeypatch):
    environments: list[dict[str, str]] = []

    def git(command, **kwargs):
        environments.append(kwargs["env"])
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")  # pragma: allowlist secret
    monkeypatch.setenv("POLICY_API_KEY", "not-a-real-key")  # pragma: allowlist secret
    monkeypatch.setenv("GIT_SSL_CAINFO", "/etc/ssl/company-bundle.pem")
    monkeypatch.setenv("UV_INDEX_URL", "https://user:index-password@index.example/simple")  # pragma: allowlist secret
    monkeypatch.setattr(prepare.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(prepare.subprocess, "run", git)

    prepare.find_release_tag("https://example.com/org/evals", "1.2.0")

    (environment,) = environments
    assert "OPENAI_API_KEY" not in environment and "POLICY_API_KEY" not in environment
    # A package index address can hold a credential, and git has no use for it.
    assert "UV_INDEX_URL" not in environment
    assert environment["GIT_TERMINAL_PROMPT"] == "0" and "PATH" in environment
    # Git's own settings still reach it: a machine that needs its certificate bundle can look the tag up.
    assert environment["GIT_SSL_CAINFO"] == "/etc/ssl/company-bundle.pem"
