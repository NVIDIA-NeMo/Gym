# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from nemo_gym.utils.network_policy import load_egress_allow_list, task_egress_policy


ALLOW_LISTS = Path(__file__).resolve().parents[3] / "benchmarks" / "egress_allow_lists"
ALLOW_LIST = {
    "version": 1,
    "all_tasks": [".github.com"],
    "tasks": {"build": [".pypi.org", "cdn.example.org"]},
    "grading": {"tasks": {"build": [".golang.org"]}},
}


def _targets(policy: dict[str, object]) -> list[str]:
    assert policy["defaultAction"] == "deny"
    assert all(rule["action"] == "allow" for rule in policy["egress"])
    return [rule["target"] for rule in policy["egress"]]


def test_task_policy_opens_dotted_hosts_with_subdomains_and_other_hosts_exactly():
    policy = task_egress_policy(ALLOW_LIST, "terminal-bench/build", extra_hosts=["model.internal"])
    assert _targets(policy) == [
        "*.github.com",
        "*.pypi.org",
        "cdn.example.org",
        "github.com",
        "model.internal",
        "pypi.org",
    ]


def test_unlisted_task_reaches_only_all_tasks_hosts():
    assert _targets(task_egress_policy(ALLOW_LIST, "unlisted")) == ["*.github.com", "github.com"]


def test_grading_uses_the_grading_section_when_the_file_has_one():
    assert _targets(task_egress_policy(ALLOW_LIST, "build", grading=True)) == ["*.golang.org", "golang.org"]
    without_grading = {key: value for key, value in ALLOW_LIST.items() if key != "grading"}
    assert task_egress_policy(without_grading, "build", grading=True) == task_egress_policy(without_grading, "build")


@pytest.mark.parametrize("content", ["version: 2\n", "- a\n"])
def test_a_file_that_is_not_a_version_1_allow_list_is_rejected(tmp_path, content):
    path = tmp_path / "allow.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match="version 1 egress allow-list"):
        load_egress_allow_list(path)


@pytest.mark.parametrize("path", sorted(ALLOW_LISTS.glob("*.yaml")), ids=lambda path: path.stem)
def test_every_vendored_allow_list_yields_host_rules_for_each_task(path):
    allow_list = load_egress_allow_list(path)
    for grading in (False, True):
        section = allow_list.get("grading", allow_list) if grading else allow_list
        for task in section.get("tasks", {}):
            targets = _targets(task_egress_policy(allow_list, task, grading=grading))
            assert targets and not any(target.startswith(".") or not target.strip("*.") for target in targets)
