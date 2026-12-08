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

from typing import ClassVar

import pytest
from omegaconf import OmegaConf
from pytest import MonkeyPatch

import nemo_gym.orchestration.submit as submit_module
from nemo_gym.orchestration.api import SlurmComputeConfig, SubmitConfig
from nemo_gym.orchestration.executors.base import BaseExecutor
from nemo_gym.orchestration.jobs import BenchmarkJob, SubmissionRecord


COMPUTE = {"cluster": {"type": "slurm", "account": "my-account", "hostname": "foo"}}
SERVICE = {"container": "gym:latest", "type": "vllm", "model": "org/model"}
JOB = {"output_path": "/tmp/gym-jobs"}


def _config(benchmarks: dict) -> SubmitConfig:
    return SubmitConfig.model_validate(
        {
            "services": {"svc": SERVICE},
            "compute": COMPUTE,
            "driver": {"container": "gym:latest", "benchmarks": benchmarks},
            "job": JOB,
        }
    )


class _StubExecutor(BaseExecutor):
    """Fake executor standing in for one that hasn't implemented resumability."""

    supports_resumable: ClassVar[bool] = False
    last_run_config: ClassVar[SubmitConfig | None] = None

    def run(self, config: SubmitConfig, *, dry_run: bool = False) -> SubmissionRecord | None:
        type(self).last_run_config = config
        return None

    def resubmit(self, record: SubmissionRecord, benchmark: str) -> BenchmarkJob:  # pragma: no cover - unused
        raise NotImplementedError


def test_submit_raises_when_resumable_on_unsupported_executor(monkeypatch: MonkeyPatch):
    monkeypatch.setitem(submit_module._EXECUTORS, SlurmComputeConfig, _StubExecutor)
    config = _config({"gsm8k": {"resumable": True}})

    with pytest.raises(ValueError, match=r"gsm8k.*does not support resumable"):
        submit_module.submit(config)


def test_submit_lists_all_resumable_benchmarks_in_error(monkeypatch: MonkeyPatch):
    monkeypatch.setitem(submit_module._EXECUTORS, SlurmComputeConfig, _StubExecutor)
    config = _config({"gsm8k": {"resumable": True}, "mmlu": {"resumable": {"max_retries": 2}}, "other": {}})

    with pytest.raises(ValueError) as exc_info:
        submit_module.submit(config)
    assert "gsm8k" in str(exc_info.value)
    assert "mmlu" in str(exc_info.value)
    assert "other" not in str(exc_info.value)


def test_submit_proceeds_when_not_resumable_on_unsupported_executor(monkeypatch: MonkeyPatch):
    monkeypatch.setitem(submit_module._EXECUTORS, SlurmComputeConfig, _StubExecutor)
    config = _config({"gsm8k": {}})

    submit_module.submit(config)

    assert _StubExecutor.last_run_config is config


def test_submit_allows_resumable_on_supporting_executor(monkeypatch: MonkeyPatch):
    class _ResumableStubExecutor(_StubExecutor):
        supports_resumable: ClassVar[bool] = True

    monkeypatch.setitem(submit_module._EXECUTORS, SlurmComputeConfig, _ResumableStubExecutor)
    config = _config({"gsm8k": {"resumable": True}})

    submit_module.submit(config)

    assert _ResumableStubExecutor.last_run_config is config


@pytest.mark.parametrize(
    "value,found",
    [
        ("${oc.env:VAR}", "VAR"),
        ("${oc.env: VAR }", "VAR"),
        ("${oc.env:'VAR'}", "VAR"),
        ("${oc.env:VAR,fallback}", "VAR"),
        ("${oc.env:VAR,'{}'}", "VAR"),
        ("${oc.env:VAR,${oc.env:OTHER}}", "VAR"),
        ("\\${oc.env:VAR}", None),
        ("lit:${oc.env:VAR}", None),
        ("http://${oc.env:VAR}:8000", None),
        ("${oc.env:VAR}${oc.env:OTHER}", None),
        ("${oc.decode:VAR}", None),
    ],
)
def test_only_a_whole_unescaped_env_reference_is_resolved_on_the_submitting_machine(value, found):
    values = submit_module.host_resolved_values({"driver": {"benchmarks": {"b": {"run": {"x": value}}}}})

    assert [entry.variable for entry in values] == ([found] if found else [])


@pytest.mark.parametrize(
    "key,variable,secret",
    [
        ("judge.api_key", "VAR", True),
        ("judge.endpoint", "JUDGE_API_KEY", True),
        ("hf_token", "VAR", True),
        ("max_tokens", "MAX_RESPONSE_TOKENS", False),
        ("data_root", "DATA_ROOT", False),
    ],
)
def test_a_host_resolved_value_is_secret_by_its_key_or_its_variable(key, variable, secret):
    [value] = submit_module.host_resolved_values({"run": {key: f"${{oc.env:{variable}}}"}})

    assert value.secret is secret


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(
            {"tool": {"domain_secrets": [{"name": "AUTH", "value": "${oc.env:NEUTRAL}"}]}}, id="list-of-mappings"
        ),
        pytest.param({"cookies": [["${oc.env:NEUTRAL}"]]}, id="nested-lists"),
    ],
)
def test_a_credential_key_reaches_values_inside_its_lists(run):
    [value] = submit_module.host_resolved_values({"run": run})

    assert (value.variable, value.secret) == ("NEUTRAL", True)


def test_a_value_counts_when_the_submitted_config_uses_it():
    raw = {
        "_judge": {"key": "${oc.env:JUDGE}", "unused": "${oc.env:UNUSED_KEY}"},
        "_plain": {"root": "${oc.env:ROOT}"},
        "driver": {
            "benchmarks": {
                "kept": {
                    "run": {"judge.api_key": "${_judge.key}", "data": "${_plain}", "escaped": "\\${_judge.unused}"}
                },
                "left_out": {"run": {"judge.api_key": "${oc.env:LEFT_OUT_KEY}", "own": "${_judge.unused}"}},
            }
        },
    }

    values = submit_module.host_resolved_values(raw, selected={"kept"})

    kept = ("driver", "benchmarks", "kept", "run")
    assert [(value.path, value.variable, value.secret) for value in values] == [
        ((*kept, "judge.api_key"), "JUDGE", True),
        ((*kept, "data", "root"), "ROOT", False),
    ]
    assert {value.variable for value in submit_module.host_resolved_values(raw)} == {
        "JUDGE",
        "ROOT",
        "LEFT_OUT_KEY",
        "UNUSED_KEY",
    }


def test_a_use_is_followed_through_brackets_relative_paths_and_mappings_to_where_it_lands():
    raw = {
        "_values": ["${oc.env:LISTED}"],
        "_b": {"keep": {"run": {"x": "1"}}, "skip": {"run": {"judge.api_key": "${oc.env:SKIPPED}"}}},
        "driver": {
            "benchmarks": "${_b}",
            "env": {"API_KEY": "${_values[0]}"},
            "judge": {"api_key": "${.raw}", "raw": "${oc.env:SIBLING}"},
            "header_value": "${oc.env:NEUTRAL,${oc.env:HIDDEN_API_KEY}}",
        },
    }

    def found(selected):
        return {(value.variable, value.secret) for value in submit_module.host_resolved_values(raw, selected=selected)}

    # `driver.judge.raw` lands twice: under its own key, and under `api_key`, which uses it.
    assert found({"keep"}) == {("LISTED", True), ("SIBLING", True), ("SIBLING", False), ("NEUTRAL", True)}
    assert ("SKIPPED", True) in found({"skip"})


@pytest.mark.parametrize(
    "reference",
    ["${ _base.value }", "${_alias.value}", "${_list[-1]}", "${_list[00]}", "${ _list[0] }"],
)
def test_any_reference_omegaconf_resolves_is_followed(reference):
    raw = {
        "_base": {"value": "${oc.env:NEUTRAL}"},
        "_alias": "${_base}",
        "_list": ["${oc.env:NEUTRAL}"],
        "driver": {"benchmarks": {"b": {"run": {"judge.api_key": reference}}}},
    }

    [value] = submit_module.host_resolved_values(raw)

    assert (value.path[-1], value.variable, value.secret) == ("judge.api_key", "NEUTRAL", True)


@pytest.mark.parametrize(
    "unresolvable,reported",
    [
        pytest.param("${_loop}", [], id="cycle-through-a-parent"),
        pytest.param("${_a}", [], id="cycle-through-siblings"),
        pytest.param(
            "${oc.decode:${oc.env:COUNT,'4'}}", [("x", "COUNT", False, False)], id="resolver-that-cannot-take-a-mark"
        ),
    ],
)
def test_a_value_that_does_not_resolve_leaves_the_others_checked(unresolvable, reported):
    raw = {
        "_loop": {"child": "${_loop}"},
        "_a": {"b": "${_c}"},
        "_c": {"d": "${_a}"},
        "driver": {"benchmarks": {"b": {"run": {"x": unresolvable, "judge.api_key": "${oc.env:NEUTRAL}"}}}},
    }

    values = submit_module.host_resolved_values(raw)

    assert [(value.path[-1], value.variable, value.secret, value.followed) for value in values] == [
        *reported,
        ("judge.api_key", "NEUTRAL", True, True),
    ]


def test_a_resolver_name_built_by_interpolation_is_traced_without_reading_the_environment(monkeypatch: MonkeyPatch):
    monkeypatch.setenv("NEUTRAL", "value-of-neutral")
    raw = {"_resolver": "env", "run": {"payload": "${oc.env:${oc.${_resolver}:NEUTRAL},harmless}"}}

    [value] = submit_module.host_resolved_values(raw)

    assert (value.variable, value.secret, value.followed) == ("${oc.env:NEUTRAL}", True, True)
    assert "value-of-neutral" not in repr(value)


@pytest.mark.parametrize(
    "run,variable,secret",
    [
        pytest.param(
            {"judge.api_key": "${_values.${oc.env:CHOICE,first}}"},
            "CHOICE",
            True,
            id="reference-path-under-a-credential",
        ),
        pytest.param(
            {"judge": "${oc.select:${oc.env:CHOICE,_judge},null}"}, "CHOICE", False, id="mapping-chosen-by-it"
        ),
        pytest.param({"limit": "${oc.coerce:int,${oc.env:COUNT,4}}"}, "COUNT", False, id="converted-by-a-resolver"),
        pytest.param(
            {"payload": "${oc.select:_values.${oc.env:CHOICE,first},fallback}:${oc.env:CHOICE,first}"},
            "CHOICE",
            False,
            id="also-shown-elsewhere-in-the-value",
        ),
    ],
)
def test_a_variable_used_where_the_check_cannot_follow_it_is_reported_as_not_followed(run, variable, secret):
    raw = {"_values": {"first": "${oc.env:NEUTRAL}"}, "_judge": {"api_key": "${oc.env:NEUTRAL}"}, "run": run}

    [value] = submit_module.host_resolved_values(raw)

    assert (value.variable, value.secret, value.followed) == (variable, secret, False)


@pytest.mark.parametrize(
    "key,value,reported",
    [
        ("judge.api_key", "Bearer ${oc.env:NEUTRAL}", [("NEUTRAL", True)]),
        ("judge.header", "Bearer ${oc.env:JUDGE_API_KEY}", [("JUDGE_API_KEY", True)]),
        ("judge.base_url", "http://${oc.env:HOST}:8000", []),
    ],
)
def test_a_secret_inside_a_longer_value_is_reported(key, value, reported):
    values = submit_module.host_resolved_values({"run": {key: value}})

    assert [(entry.variable, entry.secret) for entry in values] == reported


def test_oc_env_reads_the_environment_again_after_the_check(monkeypatch: MonkeyPatch):
    monkeypatch.setenv("NEUTRAL", "value-of-neutral")

    submit_module.host_resolved_values({"run": {"x": "${oc.env:NEUTRAL}", "y": "${oc.decode:${oc.env:COUNT}}"}})

    assert OmegaConf.create({"x": "${oc.env:NEUTRAL}"}).x == "value-of-neutral"


@pytest.mark.parametrize(
    "value,variable,secret",
    [
        # The variable's name is read from the environment, so it could be a secret's.
        ("${oc.env:${oc.env:SELECTOR,API_KEY}}", "${oc.env:SELECTOR}", True),
        ("${oc.env:NEUTRAL,${oc.env:${oc.env:SELECTOR}}}", "NEUTRAL", True),
        ("${oc.env:${oc.env:OUTER,${oc.env:INNER_TOKEN}}}", "${oc.env:OUTER}", True),
        ("${oc.env:NEUTRAL,${oc.env:OTHER}}", "NEUTRAL", False),
        ("${oc.env:NEUTRAL,[${oc.env:API_KEY}]}", "NEUTRAL", True),
        ("${oc.env:NEUTRAL,{k: [${oc.env:API_KEY}]}}", "NEUTRAL", True),
    ],
)
def test_variables_in_a_name_read_from_env_or_a_container_default_are_carried(value, variable, secret):
    [found] = submit_module.host_resolved_values({"run": {"payload": value}})

    assert (found.path, found.variable, found.secret) == (("run", "payload"), variable, secret)
