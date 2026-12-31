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
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from hydra.errors import ConfigCompositionException
from pytest import MonkeyPatch

import nemo_gym.orchestration.submit as submit_module
from nemo_gym.cli.main import _eval_submit, _eval_sweep, build_parser, main
from nemo_gym.config.config_types import ConfigError
from nemo_gym.orchestration.api import SlurmComputeConfig, SubmitConfig
from nemo_gym.orchestration.executors.base import BaseExecutor
from nemo_gym.orchestration.executors.kubernetes import executor as kubernetes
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


def _kubernetes_config(tmp_path):
    return {
        "services": {},
        "compute": {"cluster": {"type": "kubernetes", "namespace": "test", "pvc_name": "workspace"}},
        "driver": DRIVER,
        "job": {"output_path": str(tmp_path / "jobs")},
        "otel": {"enabled": False},
    }


@pytest.mark.parametrize(
    ("benchmarks", "telemetry", "message"),
    [
        ({"BAD": {}}, False, "Invalid benchmark name"),
        ({"gsm8k": {}}, True, "otel is enabled"),
        ({"gsm8k": {"resumable": True}}, False, "does not support resumable"),
    ],
)
def test_sweep_rejects_invalid_second_cell_before_any_apply(
    tmp_path, monkeypatch, capsys, benchmarks, telemetry, message
) -> None:
    apply = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(kubernetes, "_kubectl", apply)
    monkeypatch.setattr(kubernetes.shutil, "which", lambda name: "/usr/bin/kubectl")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    base = _kubernetes_config(tmp_path)
    (tmp_path / "valid.yaml").write_text(yaml.safe_dump(base))
    invalid = dict(base, driver=dict(DRIVER, benchmarks=benchmarks), otel={"enabled": telemetry})
    (tmp_path / "invalid.yaml").write_text(yaml.safe_dump(invalid))
    manifest = tmp_path / "sweep.yaml"
    manifest.write_text("cells:\n  first: {config: valid.yaml}\n  second: {config: invalid.yaml}\n")

    with pytest.raises(SystemExit) as error:
        _eval_sweep(_args(manifest), [])
    assert error.value.code == 1
    apply.assert_not_called()
    assert not list(tmp_path.glob("sweep-*.jsonl"))
    output = capsys.readouterr().out
    assert "second" in output and message in output


def test_sweep_distinguishes_a_kubernetes_timeout_from_a_refusal(tmp_path, monkeypatch) -> None:
    apply = Mock(
        side_effect=[
            subprocess.TimeoutExpired(["kubectl", "apply"], timeout=60),
            SimpleNamespace(returncode=1, stderr="forbidden"),
        ]
    )
    monkeypatch.setattr(kubernetes, "_kubectl", apply)
    monkeypatch.setattr(kubernetes.shutil, "which", lambda name: "/usr/bin/kubectl")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "submit.yaml").write_text(yaml.safe_dump(_kubernetes_config(tmp_path)))
    manifest = tmp_path / "sweep.yaml"
    manifest.write_text("cells:\n  first: {config: submit.yaml}\n  second: {config: submit.yaml}\n")

    with pytest.raises(SystemExit) as error:
        _eval_sweep(_args(manifest), [])

    assert error.value.code == 1
    (journal,) = tmp_path.glob("sweep-*.jsonl")
    receipts = [json.loads(line) for line in journal.read_text().splitlines()]
    outcomes = [row for row in receipts if row["status"] != "submitting"]
    assert [(row["cell"], row["status"]) for row in outcomes] == [("first", "unknown"), ("second", "failed")]
    assert len({row["gym_job_id"] for row in outcomes}) == 2


def test_sweep_validates_before_dispatch_and_tracks_cells(tmp_path, monkeypatch: MonkeyPatch) -> None:
    base = {"services": {"svc": SERVICE}, "compute": COMPUTE, "driver": DRIVER, "job": JOB}
    base["otel"] = {"enabled": False}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    manifest = tmp_path / "sweep.yaml"
    cells = {
        "first": {"config": "base.yaml"},
        "second": {"config": "base.yaml", "overrides": ["services.svc.model=other"]},
    }
    manifest.write_text(yaml.safe_dump({"cells": cells}))
    seen = []

    def submit(config):
        seen.append(config.services["svc"].model)
        return SimpleNamespace(gym_job_id=f"job-{len(seen)}", failed=[])

    monkeypatch.setattr(submit_module, "submit", submit)
    _eval_sweep(_args(manifest, resolve_only=True), [])
    assert not seen
    _eval_sweep(_args(manifest), [])
    assert seen == ["org/model", "other"]
    (journal,) = tmp_path.glob("sweep-*.jsonl")
    receipts = [json.loads(line) for line in journal.read_text().splitlines()]
    assert {row["sweep_id"] for row in receipts} == {journal.stem}
    assert [(row["cell"], row["gym_job_id"]) for row in receipts if row["status"] == "submitted"] == [
        ("first", "job-1"),
        ("second", "job-2"),
    ]
    cells["second"]["select"] = "absent"
    manifest.write_text(yaml.safe_dump({"cells": cells}))
    with pytest.raises((ConfigError, SystemExit)):
        _eval_sweep(_args(manifest), [])
    assert seen == ["org/model", "other"]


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


@pytest.mark.parametrize("unanswered", [True, False])
def test_sweep_preserves_the_job_id_for_reconciliation(tmp_path, monkeypatch, unanswered):
    record = _record(failed=True)
    if unanswered:
        record.benchmarks[0].error = "sbatch: error: Batch job submission failed: Socket timed out on send/recv"
    _returning(monkeypatch, record)
    manifest = tmp_path / "sweep.yaml"
    cell = {"config": _config_file(tmp_path).name, "overrides": ["+otel.enabled=false"]}
    manifest.write_text(yaml.safe_dump({"cells": {"first": cell}}))

    with pytest.raises(SystemExit) as exit_info:
        _eval_sweep(_args(manifest), [])

    assert exit_info.value.code != 0
    (journal,) = tmp_path.glob("sweep-*.jsonl")
    receipt = json.loads(journal.read_text().splitlines()[-1])
    assert receipt["gym_job_id"] == record.gym_job_id
    assert receipt["status"] == ("unknown" if unanswered else "failed")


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
