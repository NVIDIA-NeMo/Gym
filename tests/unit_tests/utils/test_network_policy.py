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


def test_server_urls_allow_each_servers_host_with_or_without_an_allow_list():
    urls = ["http://10.0.0.7:8000/v1"]
    assert _targets(task_egress_policy(ALLOW_LIST, "unlisted", server_urls=urls)) == [
        "*.github.com",
        "10.0.0.7",
        "github.com",
    ]
    assert _targets(task_egress_policy(None, "build", extra_hosts=["mirror.internal"], server_urls=urls)) == [
        "10.0.0.7",
        "mirror.internal",
    ]


def test_a_server_the_sandbox_cannot_reach_is_refused():
    with pytest.raises(ValueError, match="sandbox-reachable host"):
        task_egress_policy(ALLOW_LIST, "build", server_urls=["http://127.0.0.1:8000"])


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
