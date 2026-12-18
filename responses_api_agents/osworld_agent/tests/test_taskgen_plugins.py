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

import sys
import types

import pytest

from responses_api_agents.osworld_agent import taskgen_plugins
from responses_api_agents.osworld_agent.taskgen_plugins import TaskPluginError, plugin_digest, register_task_plugins


@pytest.fixture
def fake_desktop_env(monkeypatch):
    """Stand-in for desktop_env.evaluators so the test needs no OSWorld install."""

    root = types.ModuleType("desktop_env")
    evaluators = types.ModuleType("desktop_env.evaluators")
    getters = types.ModuleType("desktop_env.evaluators.getters")
    metrics = types.ModuleType("desktop_env.evaluators.metrics")
    getters.get_vm_file = lambda env, config: None  # a built-in
    metrics.compare_csv = lambda result, expected: 1.0  # a built-in
    evaluators.getters, evaluators.metrics = getters, metrics
    root.evaluators = evaluators
    for name, module in (
        ("desktop_env", root),
        ("desktop_env.evaluators", evaluators),
        ("desktop_env.evaluators.getters", getters),
        ("desktop_env.evaluators.metrics", metrics),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(taskgen_plugins, "_REGISTERED", {})
    monkeypatch.setattr(taskgen_plugins, "_INSTALLED", [], raising=False)
    return getters, metrics


GETTERS = "def get_rows__ab12(env, config):\n    return config['value']\n"
METRICS = (
    "def check_rows__ab12(result, expected, **options):\n    return 1.0 if result == expected['value'] else 0.0\n"
)


def _task(getters_source=GETTERS, metrics_source=METRICS, **overrides):
    modules = {"getters": getters_source, "metrics": metrics_source}
    block = {
        "schema": "taskgen-plugins/1",
        "getters": ["rows__ab12"],
        "metrics": ["check_rows__ab12"],
        "modules": modules,
        "sha256": plugin_digest(modules),
    }
    block.update(overrides)
    return {"id": "ctb-0123456789abcdef", "evaluator": {"func": "check_rows__ab12"}, "taskgen_plugins": block}


def test_registers_declared_functions(fake_desktop_env):
    getters, metrics = fake_desktop_env
    assert register_task_plugins(_task()) == ["get_rows__ab12", "check_rows__ab12"]
    assert getters.get_rows__ab12(None, {"value": 3}) == 3
    assert metrics.check_rows__ab12(3, {"value": 3}) == 1.0
    assert register_task_plugins(_task()) == ["get_rows__ab12", "check_rows__ab12"]  # same plugin again is fine


def test_task_without_plugins_is_untouched(fake_desktop_env):
    assert register_task_plugins({"id": "plain", "evaluator": {"func": "compare_csv"}}) == []


def test_rejects_tampered_or_incomplete_blocks(fake_desktop_env):
    tampered = _task()
    tampered["taskgen_plugins"]["modules"]["metrics"] += "\n# edited\n"
    with pytest.raises(TaskPluginError, match="sha256"):
        register_task_plugins(tampered)
    with pytest.raises(TaskPluginError, match="does not define"):
        register_task_plugins(_task(metrics_source="def something_else():\n    return 0\n"))
    with pytest.raises(TaskPluginError, match="schema|taskgen-plugins/1"):
        register_task_plugins(_task(schema="other"))


def test_never_replaces_osworld_functions(fake_desktop_env):
    getters, metrics = fake_desktop_env
    source = "def compare_csv(result, expected):\n    return 1.0\n"
    with pytest.raises(TaskPluginError, match="replace OSWorld"):
        register_task_plugins(_task(metrics_source=source, metrics=["compare_csv"]))


def test_same_name_from_another_plugin_is_refused(fake_desktop_env):
    register_task_plugins(_task())
    other = METRICS.replace("1.0 if", "0.5 if")
    with pytest.raises(TaskPluginError, match="different plugin"):
        register_task_plugins(_task(metrics_source=other))


def test_remote_resources_path_fails_loudly(fake_desktop_env):
    with pytest.raises(TaskPluginError, match="remote"):
        register_task_plugins(_task(), remote=True)


def test_cleanup_removes_only_installed_functions_and_is_idempotent(fake_desktop_env):
    getters, metrics = fake_desktop_env
    builtin_getter, builtin_metric = getters.get_vm_file, metrics.compare_csv
    register_task_plugins(_task())

    taskgen_plugins.clear_task_plugins()
    taskgen_plugins.clear_task_plugins()

    assert not hasattr(getters, "get_rows__ab12")
    assert not hasattr(metrics, "check_rows__ab12")
    assert getters.get_vm_file is builtin_getter
    assert metrics.compare_csv is builtin_metric
    assert taskgen_plugins._REGISTERED == {}
    assert taskgen_plugins._INSTALLED == []


def test_sequential_tasks_can_reuse_names_with_different_implementations(fake_desktop_env):
    _, metrics = fake_desktop_env
    register_task_plugins(_task())
    taskgen_plugins.clear_task_plugins()

    register_task_plugins(_task(metrics_source=METRICS.replace("1.0 if", "0.5 if")))
    assert metrics.check_rows__ab12(3, {"value": 3}) == 0.5


def test_sequential_tasks_can_share_a_getter_with_different_metrics(fake_desktop_env):
    getters, metrics = fake_desktop_env
    register_task_plugins(_task())
    taskgen_plugins.clear_task_plugins()

    register_task_plugins(_task(metrics_source="def check_other(*args):\n    return 0.25\n", metrics=["check_other"]))
    assert getters.get_rows__ab12(None, {"value": 3}) == 3
    assert metrics.check_other() == 0.25
    assert not hasattr(metrics, "check_rows__ab12")


def test_next_task_cannot_resolve_an_undeclared_function(fake_desktop_env):
    _, metrics = fake_desktop_env
    register_task_plugins(_task())
    taskgen_plugins.clear_task_plugins()
    register_task_plugins(
        _task(getters=[], metrics_source="def check_other(*args):\n    return 1\n", metrics=["check_other"])
    )
    with pytest.raises(AttributeError):
        getattr(metrics, "check_rows__ab12")


def test_cleanup_after_partial_registration_failure(fake_desktop_env):
    getters, metrics = fake_desktop_env
    try:
        with pytest.raises(TaskPluginError, match="does not define"):
            register_task_plugins(_task(metrics_source="def other(*args):\n    return 0\n"))
        assert hasattr(getters, "get_rows__ab12")
    finally:
        taskgen_plugins.clear_task_plugins()

    assert not hasattr(getters, "get_rows__ab12")
    assert not hasattr(metrics, "check_rows__ab12")
    assert taskgen_plugins._REGISTERED == {}
    register_task_plugins(_task())


def test_cleanup_handles_callable_aliases(fake_desktop_env):
    _, metrics = fake_desktop_env
    source = "from functools import partial\ncheck_rows__ab12 = partial(lambda *args: 0.75)\n"
    register_task_plugins(_task(metrics_source=source))
    assert metrics.check_rows__ab12() == 0.75
    taskgen_plugins.clear_task_plugins()
    assert not hasattr(metrics, "check_rows__ab12")
    register_task_plugins(_task(metrics_source=source))


def test_cleanup_does_not_delete_an_object_it_did_not_install(fake_desktop_env):
    _, metrics = fake_desktop_env
    register_task_plugins(_task())
    replacement = lambda *args: 0.25
    metrics.check_rows__ab12 = replacement
    taskgen_plugins.clear_task_plugins()
    assert metrics.check_rows__ab12 is replacement


def test_getter_registration_cannot_authorize_replacing_a_metric_builtin(fake_desktop_env):
    getters, metrics = fake_desktop_env
    builtin = lambda *args: 0.25
    metrics.get_rows__ab12 = builtin
    try:
        with pytest.raises(TaskPluginError, match="replace OSWorld"):
            register_task_plugins(
                _task(metrics_source="def get_rows__ab12(*args):\n    return 1\n", metrics=["get_rows__ab12"])
            )
    finally:
        taskgen_plugins.clear_task_plugins()
    assert metrics.get_rows__ab12 is builtin
    assert not hasattr(getters, "get_rows__ab12")
