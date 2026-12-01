# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from pydantic import ValidationError

from nemo_gym.utils.egress_allow_list import (
    EgressAllowList,
    egress_allow_policy,
    egress_targets,
    load_egress_allow_list,
    short_task_name,
)


ALLOW_LISTS = Path(__file__).resolve().parents[3] / "benchmarks" / "egress_allow_lists"


def _allow_list(**overrides) -> EgressAllowList:
    raw = {
        "version": 1,
        "all_tasks": [".github.com"],
        "tasks": {"build": [".pypi.org", "cdn.example.org"]},
        "grading": {"all_tasks": [], "tasks": {"build": [".golang.org"]}},
    }
    return EgressAllowList.model_validate(raw | overrides)


def test_dotted_host_opens_apex_and_subdomains_and_bare_host_only_itself():
    assert egress_targets([".pypi.org", "Cdn.Example.org", ".pypi.org", ""]) == [
        "pypi.org",
        "*.pypi.org",
        "cdn.example.org",
    ]


def test_policy_denies_by_default_and_allows_exactly_the_hosts_and_extras():
    policy = egress_allow_policy([".pypi.org"], ["10.1.2.3", "model.internal"])
    assert policy["defaultAction"] == "deny"
    assert sorted(rule["target"] for rule in policy["egress"]) == [
        "*.pypi.org",
        "10.1.2.3",
        "model.internal",
        "pypi.org",
    ]
    assert all(rule["action"] == "allow" for rule in policy["egress"])


def test_task_hosts_merge_all_tasks_and_the_task_entry_under_its_short_name():
    allow_list = _allow_list()
    assert allow_list.task_hosts("terminal-bench/build") == [".github.com", ".pypi.org", "cdn.example.org"]
    assert allow_list.task_hosts("unlisted") == [".github.com"]
    assert short_task_name("a/b/c") == "c"


def test_grading_hosts_use_only_the_grading_section_when_present():
    allow_list = _allow_list()
    assert allow_list.grading_hosts("build") == [".golang.org"]
    assert allow_list.grading_hosts("unlisted") == []
    assert _allow_list(grading=None).grading_hosts("build") == allow_list.task_hosts("build")


@pytest.mark.parametrize("raw", [{"version": 2}, {"tasks": {"t": ["."]}}, {"unknown": 1}])
def test_malformed_allow_list_is_rejected(raw):
    with pytest.raises(ValidationError):
        _allow_list(**raw)


@pytest.mark.parametrize("path", sorted(ALLOW_LISTS.glob("*.yaml")), ids=lambda path: path.stem)
def test_every_vendored_allow_list_parses_and_yields_valid_rules(path):
    allow_list = load_egress_allow_list(path)
    assert allow_list.tasks or allow_list.grading
    hosts = {host for group in allow_list.tasks.values() for host in group} | set(allow_list.all_tasks)
    for target in egress_targets(hosts):
        assert target and not target.startswith(".") and not target.endswith(".")
