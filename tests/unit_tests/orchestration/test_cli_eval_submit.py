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
import argparse
import json
import re
import sys

import pytest
import yaml
from hydra.errors import ConfigCompositionException
from pytest import MonkeyPatch

import nemo_gym.orchestration.submit as submit_module
from nemo_gym.cli.main import _eval_submit, build_parser, main
from nemo_gym.config.config_types import ConfigError
from nemo_gym.orchestration.api import SlurmComputeConfig, SubmitConfig
from nemo_gym.orchestration.executors.base import BaseExecutor
from nemo_gym.orchestration.jobs import RESOLVED_CONFIG_NAME, BenchmarkJob, SubmissionRecord


COMPUTE = {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}}
SERVICE = {"container": "gym:latest", "type": "vllm", "model": "org/model"}
DRIVER = {"container": "gym:latest", "benchmarks": {"gsm8k": {}}}
JOB = {"output_path": "/tmp/gym-jobs"}


def _args(
    config_path,
    *,
    dry_run: bool = False,
    resolve_only: bool = False,
    json_output: bool = False,
    select: str | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        config=str(config_path), dry_run=dry_run, resolve_only=resolve_only, json=json_output, select=select
    )


def _capture_submit(monkeypatch: MonkeyPatch) -> dict:
    captured: dict = {}

    def fake_submit(config, *, dry_run: bool = False) -> None:
        captured["config"] = config
        captured["dry_run"] = dry_run

    monkeypatch.setattr(submit_module, "submit", fake_submit)
    return captured


class TestEvalSubmitFlatConfig:
    def test_flat_config_validates_and_submits(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB})
        )

        _eval_submit(_args(config_path), overrides=[])

        assert captured["config"].job.output_path == "/tmp/gym-jobs"
        assert captured["dry_run"] is False

    def test_dry_run_flag_is_forwarded(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB})
        )

        _eval_submit(_args(config_path, dry_run=True), overrides=[])

        assert captured["dry_run"] is True

    def test_bare_override_replaces_existing_key(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB})
        )

        _eval_submit(_args(config_path), overrides=["job.output_path=/tmp/other"])

        assert captured["config"].job.output_path == "/tmp/other"

    def test_plus_prefix_rejects_override_of_existing_key(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB})
        )

        with pytest.raises(ConfigCompositionException):
            _eval_submit(_args(config_path), overrides=["+job.output_path=/tmp/other"])

    def test_plus_prefix_adds_new_key(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB})
        )

        _eval_submit(_args(config_path), overrides=["+driver.env.FOO=lit:bar"])

        assert captured["config"].driver.env == {"FOO": "bar"}


class TestEvalSubmitSelect:
    MULTI_DRIVER = {"container": "gym:latest", "benchmarks": {"gsm8k": {}, "aime": {}, "math": {}}}

    def _write_config(self, tmp_path):
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump(
                {"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": self.MULTI_DRIVER, "job": JOB},
                sort_keys=False,
            )
        )
        return config_path

    def test_select_keeps_only_named_benchmark(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)

        _eval_submit(_args(self._write_config(tmp_path), select="aime"), overrides=[])

        assert list(captured["config"].driver.benchmarks) == ["aime"]

    def test_select_accepts_comma_separated_names(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)

        _eval_submit(_args(self._write_config(tmp_path), select="gsm8k, math"), overrides=[])

        assert list(captured["config"].driver.benchmarks) == ["gsm8k", "math"]

    def test_no_select_keeps_all_benchmarks(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)

        _eval_submit(_args(self._write_config(tmp_path)), overrides=[])

        assert list(captured["config"].driver.benchmarks) == ["gsm8k", "aime", "math"]

    def test_select_is_reflected_in_resolve_only_output(self, tmp_path, capsys) -> None:
        _eval_submit(_args(self._write_config(tmp_path), select="math", resolve_only=True, json_output=True), [])

        assert list(json.loads(capsys.readouterr().out)["driver"]["benchmarks"]) == ["math"]

    def test_select_unknown_name_lists_available(self, tmp_path, monkeypatch: MonkeyPatch, capsys) -> None:
        _capture_submit(monkeypatch)

        with pytest.raises(SystemExit):
            _eval_submit(_args(self._write_config(tmp_path), select="aime,nope"), overrides=[])

        output = " ".join(capsys.readouterr().out.split())
        assert re.search(r"nope.*Available: gsm8k, aime, math", output)

    @pytest.mark.parametrize("value", ["", " ", ","])
    def test_select_with_no_names_is_an_error_not_submit_all(
        self, tmp_path, monkeypatch: MonkeyPatch, capsys, value: str
    ) -> None:
        captured = _capture_submit(monkeypatch)

        with pytest.raises(SystemExit):
            _eval_submit(_args(self._write_config(tmp_path), select=value), overrides=[])

        assert "no benchmark names" in capsys.readouterr().out
        assert "config" not in captured

    def test_empty_benchmarks_is_a_validation_error_even_with_select(
        self, tmp_path, monkeypatch: MonkeyPatch, capsys
    ) -> None:
        _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        driver = {"container": "gym:latest", "benchmarks": {}}
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": driver, "job": JOB})
        )

        with pytest.raises(SystemExit):
            _eval_submit(_args(config_path, select="aime"), overrides=[])

        assert "driver.benchmarks" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("driver", "select", "expected"),
        [
            ("oops", None, "driver"),
            ("oops", "aime", "driver"),
            ({"container": "gym:latest", "benchmarks": ["aime"]}, "aime", "driver.benchmarks"),
            ({"container": "gym:latest", "benchmarks": {1: {}}}, "nope", "driver.benchmarks"),
        ],
    )
    def test_malformed_driver_shapes_reach_schema_validation(
        self, tmp_path, monkeypatch: MonkeyPatch, capsys, driver, select, expected: str
    ) -> None:
        monkeypatch.setenv("COLUMNS", "1000")  # rich soft-wraps at 80 columns off-TTY, splitting the message
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": driver, "job": JOB})
        )

        with pytest.raises(SystemExit):
            _eval_submit(_args(config_path, select=select), overrides=[])

        output = capsys.readouterr().out
        assert "is invalid" in output
        assert expected in output
        assert "Traceback" not in output
        assert "config" not in captured


class TestEvalSubmitScratchNamespace:
    """Root-level keys prefixed with `_` are scratch namespaces: not part of SubmitConfig's schema, only
    present so other fields can interpolate into them. They must be fully defined in the config file
    itself (only pre-existing leaves may be overridden, and only with a bare `key=value`), and get
    resolved-then-stripped before validation instead of tripping SubmitConfig's `extra="forbid"`."""

    def _write_config(self, tmp_path, **extra):
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB, **extra})
        )
        return config_path

    def test_scratch_namespace_is_stripped_before_validation(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = self._write_config(tmp_path, _my_env_space={"tag": "default-tag"})

        _eval_submit(_args(config_path), overrides=[])

        assert not hasattr(captured["config"], "_my_env_space")

    def test_scratch_namespace_is_resolved_before_being_stripped(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """A field can interpolate into the scratch namespace; the interpolated value must survive even
        though the scratch namespace itself gets dropped afterwards."""
        captured = _capture_submit(monkeypatch)
        config_path = self._write_config(
            tmp_path,
            _my_env_space={"tag": "default-tag"},
            driver={**DRIVER, "container": "gym:${_my_env_space.tag}"},
        )

        _eval_submit(_args(config_path), overrides=[])

        assert captured["config"].driver.container == "gym:default-tag"
        assert not hasattr(captured["config"], "_my_env_space")

    def test_bare_override_of_existing_scratch_leaf(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = self._write_config(
            tmp_path,
            _my_env_space={"tag": "default-tag"},
            driver={**DRIVER, "container": "gym:${_my_env_space.tag}"},
        )

        _eval_submit(_args(config_path), overrides=["_my_env_space.tag=nightly"])

        assert captured["config"].driver.container == "gym:nightly"

    def test_bare_override_of_typo_scratch_leaf_fails(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """Hydra itself rejects a bare override of a key that doesn't already exist, for free."""
        config_path = self._write_config(tmp_path, _my_env_space={"tag": "default-tag"})

        with pytest.raises(ConfigCompositionException):
            _eval_submit(_args(config_path), overrides=["_my_env_space.tagg=nightly"])

    def test_plus_override_into_scratch_namespace_is_rejected(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """`+`/`++` could silently create an unused, typo'd field in a scratch namespace; refuse it
        outright instead of letting it through."""
        config_path = self._write_config(tmp_path, _my_env_space={"tag": "default-tag"})

        with pytest.raises(ValueError, match="scratch namespace"):
            _eval_submit(_args(config_path), overrides=["+_my_env_space.tagg=nightly"])

    def test_typo_in_top_level_key_is_rejected(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """A root key that isn't `_`-prefixed and isn't a SubmitConfig field is a real typo, not a scratch
        namespace — it must still hit SubmitConfig's strict validation instead of being silently dropped."""
        config_path = self._write_config(tmp_path, drivver=DRIVER)

        with pytest.raises(ConfigError, match=r"drivver \(Extra inputs are not permitted\)"):
            _eval_submit.__wrapped__(_args(config_path), overrides=[])

    def test_without_scratch_namespace_still_validates(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        config_path = self._write_config(tmp_path)

        _eval_submit(_args(config_path), overrides=[])

        assert captured["config"].job.output_path == "/tmp/gym-jobs"


class TestEvalSubmitConfigFileErrors:
    """A missing or invalid `--config` is a user mistake, not a bug (#2688): it must surface as one actionable
    `ConfigError` naming the offending path — which `exit_cleanly_on_config_error` turns into a single
    `Error:` line and exit 1 — never as a Hydra `MissingConfigException` or pydantic `ValidationError`
    traceback. Messages are asserted on the undecorated function so the checks are about content;
    `TestEvalSubmitThroughTheRealCli` covers the exit contract."""

    def test_missing_file_names_the_path_and_submits_nothing(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)
        missing = tmp_path / "missing.yaml"

        with pytest.raises(ConfigError, match="was not found") as exc_info:
            _eval_submit.__wrapped__(_args(missing), overrides=[])

        assert str(missing) in str(exc_info.value)
        assert captured == {}

    def test_directory_is_reported_as_a_directory(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        _capture_submit(monkeypatch)

        with pytest.raises(ConfigError, match="is a directory, not a file") as exc_info:
            _eval_submit.__wrapped__(_args(tmp_path), overrides=[])

        assert str(tmp_path) in str(exc_info.value)

    def test_wrong_shape_lists_missing_and_unknown_fields(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(yaml.dump({"foo": 1}))

        with pytest.raises(ConfigError, match="is invalid") as exc_info:
            _eval_submit.__wrapped__(_args(config_path), overrides=[])

        message = str(exc_info.value)
        assert str(config_path) in message
        assert "missing required configuration: services, compute, driver, job" in message
        assert "invalid configuration: foo (Extra inputs are not permitted)" in message

    def test_nested_field_error_carries_its_dotted_path(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "services": {"svc": SERVICE},
                    "compute": COMPUTE,
                    "driver": DRIVER,
                    "job": {**JOB, "output_path": 123},
                }
            )
        )

        with pytest.raises(ConfigError, match=r"job\.output_path \(Input should be a valid string\)"):
            _eval_submit.__wrapped__(_args(config_path), overrides=[])

    def test_cross_field_validator_error_is_rendered_cleanly(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """`SubmitConfig`'s own `@model_validator` rejects inconsistent-but-well-typed configs with a bare
        `ValueError`; pydantic reports those with an empty location, which must still read as a config
        problem (not a traceback) and carry the validator's explanation."""
        _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "services": {"svc": SERVICE},
                    "compute": COMPUTE,
                    "driver": {**DRIVER, "policy_model": "nope"},
                    "job": JOB,
                }
            )
        )

        with pytest.raises(ConfigError, match="is invalid") as exc_info:
            _eval_submit.__wrapped__(_args(config_path), overrides=[])

        assert "driver.policy_model 'nope' does not match any service (svc)" in str(exc_info.value)


class TestEvalSubmitConfigGroupComposition:
    def test_defaults_list_pulls_in_config_group(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """A `defaults:` list should compose config-group files the same way real Hydra does."""
        captured = _capture_submit(monkeypatch)

        compute_dir = tmp_path / "compute"
        compute_dir.mkdir()
        (compute_dir / "slurm.yaml").write_text(yaml.dump(COMPUTE))

        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "defaults": [{"compute": "slurm"}, "_self_"],
                    "services": {"svc": SERVICE},
                    "driver": DRIVER,
                    "job": JOB,
                }
            )
        )

        _eval_submit(_args(config_path), overrides=[])

        assert captured["config"].compute["cluster"].account == "my-account"
        assert captured["config"].compute["cluster"].hostname == "foo"

    def test_config_group_can_be_overridden_from_cli(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        captured = _capture_submit(monkeypatch)

        compute_dir = tmp_path / "compute"
        compute_dir.mkdir()
        (compute_dir / "slurm.yaml").write_text(yaml.dump(COMPUTE))
        other_compute = {"cluster": {"type": "slurm", "account": "other-account", "hostname": "bar"}}
        (compute_dir / "other.yaml").write_text(yaml.dump(other_compute))

        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "defaults": [{"compute": "slurm"}, "_self_"],
                    "services": {"svc": SERVICE},
                    "driver": DRIVER,
                    "job": JOB,
                }
            )
        )

        _eval_submit(_args(config_path), overrides=["compute=other"])

        assert captured["config"].compute["cluster"].account == "other-account"
        assert captured["config"].compute["cluster"].hostname == "bar"

    def test_repeated_calls_do_not_leak_global_hydra_state(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """GlobalHydra must be reset between calls or the second `initialize_config_dir` raises."""
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(
            yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB})
        )

        _eval_submit(_args(config_path), overrides=[])
        _eval_submit(_args(config_path), overrides=[])

        assert captured["config"].job.output_path == "/tmp/gym-jobs"


def _record(*, failed: bool = False) -> SubmissionRecord:
    return SubmissionRecord(
        gym_job_id="gym-job-20260909T100203Z-abc123",
        gym_version="0.6.0",
        submitted_at="2026-09-09T10:02:03Z",
        run_dir="/jobs/gym-job-20260909T100203Z-abc123",
        cluster="hsg",
        executor="slurm",
        submitted_by="wprazuch",
        hostname="login-01",
        benchmarks=[
            BenchmarkJob(
                benchmark="gsm8k",
                job_dir="/jobs/gym-job-20260909T100203Z-abc123/gsm8k",
                job_id=None if failed else "12345",
                error="sbatch: error: bad account" if failed else None,
            )
        ],
    )


def _returning(monkeypatch: MonkeyPatch, record):
    monkeypatch.setattr(submit_module, "submit", lambda config, *, dry_run=False: record)


def _config_file(tmp_path):
    path = tmp_path / "submit.yaml"
    path.write_text(yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB}))
    return path


class TestEvalSubmitOutput:
    def test_human_output_names_each_benchmark_and_job(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, _record())

        _eval_submit(_args(_config_file(tmp_path)), overrides=[])

        out = capsys.readouterr().out
        assert "gsm8k" in out and "12345" in out
        assert "/jobs/gym-job-20260909T100203Z-abc123" in out

    def test_human_output_ends_with_the_id_and_the_command_to_look_at_it(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, _record())

        _eval_submit(_args(_config_file(tmp_path)), overrides=[])

        lines = capsys.readouterr().out.splitlines()
        assert lines[-3:] == [
            "Submission: gym-job-20260909T100203Z-abc123",
            "Check on it: gym job status gym-job-20260909T100203Z-abc123",
            "All job commands: gym job --help",
        ]

    def test_the_commands_the_hint_names_exist(self, capsys):
        parser = build_parser()

        args = parser.parse_args(["job", "status", "gym-job-20260909T100203Z-abc123"])
        assert args.gym_job_ids == ["gym-job-20260909T100203Z-abc123"]
        with pytest.raises(SystemExit) as exit_info:
            parser.parse_args(["job", "--help"])
        assert exit_info.value.code == 0
        assert "usage: gym job" in capsys.readouterr().out

    def test_the_hint_is_not_part_of_json_output(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, _record())

        _eval_submit(_args(_config_file(tmp_path), json_output=True), overrides=[])

        out = capsys.readouterr().out
        assert "gym job" not in out
        json.loads(out)

    def test_nothing_is_suggested_when_nothing_was_submitted(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, _record(failed=True))

        with pytest.raises(SystemExit):
            _eval_submit(_args(_config_file(tmp_path)), overrides=[])

        assert "gym job" not in capsys.readouterr().out

    def test_nothing_is_suggested_for_an_executor_the_job_commands_cannot_look_at(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, _record().model_copy(update={"executor": "kubernetes"}))

        _eval_submit(_args(_config_file(tmp_path)), overrides=[])

        assert "gym job" not in capsys.readouterr().out

    def test_json_output_is_the_record_and_nothing_else(self, tmp_path, monkeypatch, capsys):
        record = _record()
        _returning(monkeypatch, record)

        _eval_submit(_args(_config_file(tmp_path), json_output=True), overrides=[])

        assert json.loads(capsys.readouterr().out) == json.loads(record.model_dump_json())

    def test_a_failed_benchmark_exits_non_zero(self, tmp_path, monkeypatch):
        _returning(monkeypatch, _record(failed=True))

        with pytest.raises(SystemExit) as exit_info:
            _eval_submit(_args(_config_file(tmp_path)), overrides=[])

        assert exit_info.value.code == 1

    def test_a_failed_benchmark_still_emits_json(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, _record(failed=True))

        with pytest.raises(SystemExit):
            _eval_submit(_args(_config_file(tmp_path), json_output=True), overrides=[])

        assert json.loads(capsys.readouterr().out)["benchmarks"][0]["job_id"] is None

    def test_dry_run_prints_nothing_extra_and_does_not_exit(self, tmp_path, monkeypatch, capsys):
        _returning(monkeypatch, None)

        _eval_submit(_args(_config_file(tmp_path), dry_run=True, json_output=True), overrides=[])

        assert capsys.readouterr().out == ""


class TestEvalSubmitResolveOnly:
    """`--resolve-only` is the compose + resolve + validate half of `eval submit` on its own: the
    `SubmitConfig` that `submit()` would have received is printed instead, and nothing past that
    point runs. It exists so a caller can obtain the resolved config -- and diff it against the
    RESOLVED_CONFIG_NAME a real submission persisted -- without queueing a job or opening a
    connection to the cluster."""

    def test_prints_the_resolved_config_and_never_calls_submit(self, tmp_path, monkeypatch, capsys):
        captured = _capture_submit(monkeypatch)

        _eval_submit(_args(_config_file(tmp_path), resolve_only=True), overrides=[])

        resolved = yaml.safe_load(capsys.readouterr().out)
        assert resolved["job"]["output_path"] == "/tmp/gym-jobs"
        assert resolved["compute"]["cluster"]["account"] == "my-account"
        assert captured == {}

    def test_output_is_what_persist_writes_for_a_real_submission(self, tmp_path, monkeypatch, capsys):
        """Asserted against BaseExecutor.persist() itself rather than a re-derivation of its
        serialization: the value of the YAML form is that it diffs cleanly against a run
        directory's RESOLVED_CONFIG_NAME, and only the real writer can vouch for that."""
        _capture_submit(monkeypatch)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))  # keeps write_local_index() inside tmp_path
        written = {}

        class _NoRunExecutor(BaseExecutor):
            def run(self, config, *, dry_run: bool = False):
                raise AssertionError("persist() does not go through run()")

            def resubmit(self, record, benchmark):  # pragma: no cover - unused
                raise NotImplementedError

        config = SubmitConfig.model_validate(
            {"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB}
        )
        _NoRunExecutor().persist(_record(), config, lambda path, text, **_: written.__setitem__(path.name, text))
        capsys.readouterr()

        _eval_submit(_args(_config_file(tmp_path), resolve_only=True), overrides=[])

        assert capsys.readouterr().out == written[RESOLVED_CONFIG_NAME] + "\n"

    def test_host_env_is_a_reference_in_the_record_and_in_resolve_only(self, tmp_path, monkeypatch, capsys):
        """The record may be read by another account (certification), so a `host:` value is written
        as its reference, never the resolved secret, and --resolve-only prints the same form."""
        _capture_submit(monkeypatch)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        monkeypatch.setenv("GYM_TEST_SECRET", "s3cr3t-value")
        env = {"API_KEY": "host:GYM_TEST_SECRET", "MODE": "lit:fast", "LATE": "runtime:LATE"}
        raw = {
            "services": {"svc": {**SERVICE, "env": env}},
            "compute": COMPUTE,
            "driver": {**DRIVER, "env": env},
            "job": JOB,
        }
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(yaml.dump(raw))
        config = SubmitConfig.model_validate(yaml.safe_load(config_path.read_text()))
        assert config.driver.env["API_KEY"] == "s3cr3t-value"  # job.sh still gets the real value
        written = {}

        class _NoRunExecutor(BaseExecutor):
            def run(self, config, *, dry_run: bool = False):
                raise AssertionError("persist() does not go through run()")

            def resubmit(self, record, benchmark):  # pragma: no cover - unused
                raise NotImplementedError

        _NoRunExecutor().persist(
            _record(), config, lambda path, text, **kw: written.__setitem__(path.name, (text, kw))
        )
        record_text, record_kwargs = written[RESOLVED_CONFIG_NAME]
        record = yaml.safe_load(record_text)

        assert "s3cr3t-value" not in record_text
        assert record_kwargs.get("private") is not True
        for env_out in (record["driver"]["env"], record["services"]["svc"]["env"]):
            assert env_out == env

        capsys.readouterr()
        _eval_submit(_args(config_path, resolve_only=True), overrides=[])
        assert capsys.readouterr().out == record_text + "\n"

        _eval_submit(_args(config_path, resolve_only=True, json_output=True), overrides=[])
        json_out = capsys.readouterr().out
        assert "s3cr3t-value" not in json_out
        assert json.loads(json_out)["driver"]["env"]["API_KEY"] == "host:GYM_TEST_SECRET"

    def test_overrides_are_applied_before_printing(self, tmp_path, monkeypatch, capsys):
        _capture_submit(monkeypatch)

        _eval_submit(_args(_config_file(tmp_path), resolve_only=True), overrides=["job.output_path=/tmp/other"])

        assert yaml.safe_load(capsys.readouterr().out)["job"]["output_path"] == "/tmp/other"

    def test_json_flag_emits_the_resolved_config_as_json(self, tmp_path, monkeypatch, capsys):
        _capture_submit(monkeypatch)

        _eval_submit(_args(_config_file(tmp_path), resolve_only=True, json_output=True), overrides=[])

        assert json.loads(capsys.readouterr().out)["job"]["output_path"] == "/tmp/gym-jobs"

    def test_an_invalid_config_is_rejected_exactly_as_on_submit(self, tmp_path, monkeypatch):
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(yaml.dump({"services": {"svc": SERVICE}}))

        with pytest.raises(ConfigError, match="missing required configuration: compute, driver, job"):
            _eval_submit.__wrapped__(_args(config_path, resolve_only=True), overrides=[])

        assert captured == {}


class TestEvalSubmitThroughTheRealCli:
    """Drive `gym eval submit` the way a caller does: `main()` with argv, and
    nothing between it and the code under test but a fake executor.

    Every other test in this file monkeypatches `submit_module.submit`, which
    replaces the function the `@experimental` decorator wraps -- so the
    decorator never runs, and anything it writes to stdout is invisible. That
    is how a warning printed in front of the JSON shipped: EFB does
    `json.loads(result.stdout)` on the whole stream and gets a JSONDecodeError,
    so no run is ever recorded. These tests parse the *entire* stdout.
    """

    def _fake_executor(self, monkeypatch, record):
        class _FakeExecutor:
            supports_resumable = False

            def run(self, config, *, dry_run: bool = False):
                return record

        monkeypatch.setattr(submit_module, "_EXECUTORS", {SlurmComputeConfig: _FakeExecutor})

    def _argv(self, monkeypatch, config_path, *extra):
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "submit", "--config", str(config_path), *extra])

    def test_json_stdout_parses_whole(self, tmp_path, monkeypatch, capsys):
        record = _record()
        self._fake_executor(monkeypatch, record)
        self._argv(monkeypatch, _config_file(tmp_path), "--json")

        main()

        captured = capsys.readouterr()
        assert json.loads(captured.out) == json.loads(record.model_dump_json())

    def test_the_experimental_warning_goes_to_stderr(self, tmp_path, monkeypatch, capsys):
        self._fake_executor(monkeypatch, _record())
        self._argv(monkeypatch, _config_file(tmp_path), "--json")

        main()

        captured = capsys.readouterr()
        assert "experimental" in captured.err
        assert "experimental" not in captured.out

    def test_json_stdout_parses_whole_when_a_benchmark_failed(self, tmp_path, monkeypatch, capsys):
        # The partial-failure path still has to hand EFB a parseable record:
        # that is what keeps the siblings that did queue from being stranded.
        self._fake_executor(monkeypatch, _record(failed=True))
        self._argv(monkeypatch, _config_file(tmp_path), "--json")

        with pytest.raises(SystemExit) as exit_info:
            main()

        assert exit_info.value.code == 1
        assert json.loads(capsys.readouterr().out)["benchmarks"][0]["job_id"] is None

    def test_a_missing_config_exits_one_with_a_message_and_no_traceback(self, tmp_path, monkeypatch, capsys):
        # Rich soft-wraps at 80 columns when stdout is not a TTY, which would split the path mid-token.
        monkeypatch.setenv("COLUMNS", "1000")
        missing = tmp_path / "missing.yaml"
        self._argv(monkeypatch, missing, "--dry-run")

        with pytest.raises(SystemExit) as exit_info:
            main()

        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert f"Error: Submit config '{missing}' was not found" in captured.out
        assert "Traceback" not in captured.out + captured.err

    def test_an_invalid_config_exits_one_with_a_message_and_no_traceback(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("COLUMNS", "1000")
        config_path = tmp_path / "submit.yaml"
        config_path.write_text(yaml.dump({"services": {"svc": SERVICE}}))
        self._argv(monkeypatch, config_path, "--dry-run")

        with pytest.raises(SystemExit) as exit_info:
            main()

        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert f"Error: Submit config '{config_path}' is invalid" in captured.out
        assert "missing required configuration: compute, driver, job" in captured.out
        assert "Traceback" not in captured.out + captured.err

    def test_human_output_survives_an_error_containing_markup(self, tmp_path, monkeypatch, capsys):
        # An sbatch message with square brackets is markup to rich: without
        # escaping it is either eaten or raises MarkupError mid-report.
        record = _record(failed=True)
        record.benchmarks[0].error = "sbatch: error: Invalid account [dev] for user"
        self._fake_executor(monkeypatch, record)
        self._argv(monkeypatch, _config_file(tmp_path))

        with pytest.raises(SystemExit):
            main()

        assert "[dev]" in capsys.readouterr().out

    @pytest.mark.parametrize("as_json", [False, True])
    def test_a_job_slurm_may_have_queued_is_not_called_failed(self, tmp_path, monkeypatch, capsys, as_json):
        monkeypatch.setenv("COLUMNS", "1000")
        record = _record(failed=True)
        record.benchmarks[0].error = "sbatch: error: Batch job submission failed: Socket timed out on send/recv"
        self._fake_executor(monkeypatch, record)
        self._argv(monkeypatch, _config_file(tmp_path), *(["--json"] if as_json else []))

        with pytest.raises(SystemExit) as exit_info:
            main()

        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert "failed to submit" not in captured.err
        assert f"check `gym job status {record.gym_job_id}`" in captured.err
        if not as_json:
            assert f"unknown {record.benchmarks[0].benchmark}: sbatch: error" in captured.out

    def test_resolve_only_stdout_parses_whole_and_no_executor_runs(self, tmp_path, monkeypatch, capsys):
        class _NeverExecutor:
            def run(self, config, *, dry_run: bool = False):
                raise AssertionError("--resolve-only reached an executor")

        monkeypatch.setattr(submit_module, "_EXECUTORS", {SlurmComputeConfig: _NeverExecutor})
        self._argv(monkeypatch, _config_file(tmp_path), "--resolve-only")

        main()

        assert yaml.safe_load(capsys.readouterr().out)["job"]["output_path"] == "/tmp/gym-jobs"

    def test_dry_run_is_redundant_under_resolve_only(self, tmp_path, monkeypatch, capsys):
        """Both flags mean "do not submit"; --resolve-only stops earlier, so adding --dry-run changes
        nothing -- the same way --json is accepted and inert under --dry-run."""

        class _NeverExecutor:
            def run(self, config, *, dry_run: bool = False):
                raise AssertionError("--resolve-only reached an executor")

        monkeypatch.setattr(submit_module, "_EXECUTORS", {SlurmComputeConfig: _NeverExecutor})
        self._argv(monkeypatch, _config_file(tmp_path), "--resolve-only", "--dry-run")

        main()

        assert yaml.safe_load(capsys.readouterr().out)["job"]["output_path"] == "/tmp/gym-jobs"


def _config_with(tmp_path, *, run=None, env=None, benchmarks=None):
    driver = {**DRIVER, "benchmarks": benchmarks or {"gsm8k": {"run": run or {}}}}
    if env is not None:
        driver["env"] = env
    path = tmp_path / "submit.yaml"
    path.write_text(yaml.dump({"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": driver, "job": JOB}))
    return path


class TestEvalSubmitHostResolvedValues:
    """A whole `${oc.env:VAR}` resolves on the submitting machine, so its value lands in the run's shareable record:
    submit refuses one that is named like a secret and notes the others."""

    SECRET = "sk-" + "a1B2" * 6

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.setenv("GYM_TEST_SECRET", self.SECRET)
        monkeypatch.setenv("GYM_TEST_API_KEY", self.SECRET)
        # Named like nothing, so only the key decides.
        monkeypatch.setenv("GYM_TEST_VALUE", self.SECRET)
        monkeypatch.setenv("GYM_TEST_SELECTOR", "GYM_TEST_VALUE")

    @pytest.mark.parametrize(
        "run,env",
        [
            pytest.param({"judge.api_key": "${oc.env:GYM_TEST_SECRET}"}, None, id="key-names-a-credential"),
            pytest.param({"judge.endpoint": "${oc.env:GYM_TEST_API_KEY}"}, None, id="variable-names-a-secret"),
            pytest.param({"tool_access": {"cookies": {"sid": "${oc.env:GYM_TEST_VALUE}"}}}, None, id="parent-key"),
            pytest.param({"judge.api_keys": ["${oc.env:GYM_TEST_VALUE}"]}, None, id="list-under-a-credential-key"),
            pytest.param({}, {"JUDGE_API_KEY": "${oc.env:GYM_TEST_SECRET}"}, id="env-mapping"),
            pytest.param({"judge.api_key": "${oc.env: 'GYM_TEST_VALUE' , unset}"}, None, id="spaces-quotes-default"),
            pytest.param({"judge.api_key": "${oc.env:GYM_TEST_VALUE,'{}'}"}, None, id="default-with-braces"),
            pytest.param({"judge.api_key": "${_judge.key}"}, None, id="through-a-scratch-value"),
            pytest.param({"judge.api_key": "${_values[0]}"}, None, id="through-a-bracket-path"),
            pytest.param({"judge.api_key": "${_values[-1]}"}, None, id="through-a-negative-index"),
            pytest.param({"judge.api_key": "${ _judge.key }"}, None, id="spaces-in-a-reference"),
            pytest.param({"judge.api_key": "${_alias.key}"}, None, id="through-an-alias"),
            pytest.param(
                {"judge": {"api_key": "${.raw}", "raw": "${oc.env:GYM_TEST_VALUE}"}}, None, id="relative-path"
            ),
            pytest.param(
                {"judge.header_value": "${oc.env:GYM_TEST_UNSET,${oc.env:GYM_TEST_API_KEY}}"},
                None,
                id="nested-default",
            ),
            pytest.param({"judge.api_key": "${oc.env:${oc.env:GYM_TEST_SELECTOR}}"}, None, id="name-read-from-env"),
            pytest.param(
                {"judge.payload": "${oc.env:GYM_TEST_UNSET,[${oc.env:GYM_TEST_API_KEY}]}"}, None, id="list-default"
            ),
            pytest.param(
                {"limit": "${oc.decode:${oc.env:GYM_TEST_UNSET,'4'}}", "judge.api_key": "${oc.env:GYM_TEST_SECRET}"},
                None,
                id="next-to-a-decoded-number",
            ),
            pytest.param(
                {"judge.api_key": "${oc.env:${oc.${_resolver}:GYM_TEST_API_KEY},harmless}"},
                None,
                id="resolver-name-built-by-interpolation",
            ),
            pytest.param(
                {"judge.api_key": "${_choice.${oc.env:GYM_TEST_UNSET,first}}"}, None, id="variable-in-a-reference-path"
            ),
            pytest.param({"judge.api_key": "Bearer ${oc.env:GYM_TEST_VALUE}"}, None, id="inside-a-longer-value"),
            pytest.param(
                {"code_interpreter": {"domain_secrets": [{"name": "AUTH", "value": "${oc.env:GYM_TEST_VALUE}"}]}},
                None,
                id="mapping-in-a-credential-list",
            ),
        ],
    )
    @pytest.mark.parametrize("resolve_only", [False, True])
    def test_a_secret_read_from_the_submitting_machine_is_refused(
        self, tmp_path, monkeypatch, capsys, run, env, resolve_only
    ):
        captured = _capture_submit(monkeypatch)
        config_path = _config_with(tmp_path, run=run, env=env)
        config_path.write_text(
            config_path.read_text()
            + "_judge:\n  key: ${oc.env:GYM_TEST_VALUE}\n_alias: ${_judge}\n_values:\n- ${oc.env:GYM_TEST_VALUE}\n"
            + "_resolver: env\n_choice:\n  first: ${oc.env:GYM_TEST_VALUE}\n"
        )

        with pytest.raises(SystemExit):
            _eval_submit(_args(config_path, resolve_only=resolve_only), overrides=[])

        streams = capsys.readouterr()
        out = " ".join(streams.out.split())
        assert "reads secrets from this machine's environment" in out and "host:VAR" in out
        assert "gym job resubmit <id> <benchmark>" in out
        assert "${oc.env:GYM_TEST_" in out and self.SECRET not in streams.out + streams.err
        assert captured == {}

    @pytest.mark.parametrize(
        "run",
        [
            pytest.param({"judge": "${oc.select:${oc.env:GYM_TEST_UNSET,_judge},null}"}, id="mapping-chosen-by-it"),
            pytest.param({"limit": "${oc.decode:${oc.env:GYM_TEST_UNSET,'4'}}"}, id="decoded-by-a-resolver"),
            pytest.param(
                {"judge.label": "${oc.select:_choice.${oc.env:GYM_TEST_UNSET,first},none}:${oc.env:GYM_TEST_UNSET,x}"},
                id="also-shown-elsewhere-in-the-value",
            ),
        ],
    )
    def test_a_variable_used_where_submit_cannot_follow_it_is_refused(self, tmp_path, monkeypatch, capsys, run):
        captured = _capture_submit(monkeypatch)
        config_path = _config_with(tmp_path, run=run)
        config_path.write_text(
            config_path.read_text()
            + "_judge:\n  key: ${oc.env:GYM_TEST_VALUE}\n_choice:\n  first: ${oc.env:GYM_TEST_VALUE}\n"
        )

        with pytest.raises(SystemExit):
            _eval_submit(_args(config_path), overrides=[])

        streams = capsys.readouterr()
        out = " ".join(streams.out.split())
        assert "submit cannot tell what it writes" in out and "(${oc.env:GYM_TEST_UNSET})" in out
        assert self.SECRET not in streams.out + streams.err
        assert captured == {}

    def test_a_secret_given_as_an_override_is_refused(self, tmp_path, monkeypatch, capsys):
        captured = _capture_submit(monkeypatch)

        with pytest.raises(SystemExit):
            _eval_submit(
                _args(_config_with(tmp_path)),
                overrides=["++driver.benchmarks.gsm8k.run.api_key=${oc.env:GYM_TEST_SECRET}"],
            )

        assert "driver.benchmarks.gsm8k.run.api_key" in " ".join(capsys.readouterr().out.split())
        assert captured == {}

    @pytest.mark.parametrize(
        "run,env",
        [
            pytest.param({"judge.api_key": "\\${oc.env:GYM_TEST_SECRET}"}, None, id="escaped-resolves-in-the-job"),
            pytest.param({}, {"JUDGE_API_KEY": "host:GYM_TEST_SECRET"}, id="host-reference"),
            pytest.param({}, {"IMAGE": "lit:${oc.env:GYM_TEST_UNSET,image}"}, id="part-of-an-env-value"),
            pytest.param({"judge.base_url": "http://${oc.env:GYM_TEST_UNSET,localhost}:8000/v1"}, None, id="in-a-url"),
        ],
    )
    def test_a_reference_or_part_of_a_value_is_submitted_without_a_note(self, tmp_path, monkeypatch, capsys, run, env):
        captured = _capture_submit(monkeypatch)

        _eval_submit(_args(_config_with(tmp_path, run=run, env=env)), overrides=[])

        assert capsys.readouterr().err == ""
        submitted = captured["config"].model_dump()
        assert self.SECRET not in json.dumps(submitted) or env == {"JUDGE_API_KEY": "host:GYM_TEST_SECRET"}
        if "judge.api_key" in run:
            assert submitted["driver"]["benchmarks"]["gsm8k"]["run"]["judge.api_key"] == "${oc.env:GYM_TEST_SECRET}"

    def test_a_value_not_named_like_a_secret_is_submitted_with_a_note(self, tmp_path, monkeypatch, capsys):
        captured = _capture_submit(monkeypatch)
        monkeypatch.setenv("GYM_TEST_ROOT", "/data/root")

        _eval_submit(_args(_config_with(tmp_path, run={"data_root": "${oc.env:GYM_TEST_ROOT}"})), overrides=[])

        assert captured["config"].driver.benchmarks["gsm8k"].run["data_root"] == "/data/root"
        err = capsys.readouterr().err
        assert "driver.benchmarks.gsm8k.run.data_root (${oc.env:GYM_TEST_ROOT})" in err
        assert "/data/root" not in err

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param({"run": {"judge.api_key": "${oc.env:GYM_TEST_SECRET}"}}, id="own-value"),
            pytest.param({"run": {"judge.api_key": "${_judge.key}"}}, id="scratch-value-it-uses"),
        ],
    )
    def test_a_benchmark_left_out_by_select_is_not_checked(self, tmp_path, monkeypatch, other):
        captured = _capture_submit(monkeypatch)
        config_path = _config_with(tmp_path, benchmarks={"gsm8k": {}, "other": other})
        config_path.write_text(config_path.read_text() + "_judge:\n  key: ${oc.env:GYM_TEST_SECRET}\n")

        _eval_submit(_args(config_path, select="gsm8k"), overrides=[])

        assert list(captured["config"].driver.benchmarks) == ["gsm8k"]

    @pytest.mark.parametrize("select,refused", [("keep", False), ("skip", True)])
    def test_select_applies_where_an_interpolated_benchmark_mapping_lands(
        self, tmp_path, monkeypatch, capsys, select, refused
    ):
        captured = _capture_submit(monkeypatch)
        config_path = tmp_path / "submit.yaml"
        config = {
            "services": {"svc": SERVICE},
            "compute": COMPUTE,
            "driver": {**DRIVER, "benchmarks": "${_b}"},
            "job": JOB,
        }
        scratch = {"_b": {"keep": {}, "skip": {"run": {"judge.api_key": "${oc.env:GYM_TEST_SECRET}"}}}}
        config_path.write_text(yaml.dump({**config, **scratch}))

        if refused:
            with pytest.raises(SystemExit):
                _eval_submit(_args(config_path, select=select), overrides=[])
            assert "driver.benchmarks.skip.run.judge.api_key" in " ".join(capsys.readouterr().out.split())
        else:
            _eval_submit(_args(config_path, select=select), overrides=[])
            assert list(captured["config"].driver.benchmarks) == ["keep"]
