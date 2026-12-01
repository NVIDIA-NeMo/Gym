# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-task egress allow-lists: the hosts a benchmark's tasks may reach under the deny-all default.

An allow-list file (``benchmarks/egress_allow_lists/*.yaml``) maps task names to host names. Its format is
the Model Factory eval allow-list format (``version: 1``):

* ``all_tasks``: hosts every task may reach.
* ``tasks``: task name to the hosts that task's agent and grading may reach.
* ``grading.tasks``: task name to the hosts only its verifier may reach (some files carry only this section).

A host written ``.example.com`` means ``example.com`` and every subdomain of it. A task with no entry reaches only
``all_tasks`` and the hosts the caller adds (the model server, the package mirror). The result is an OpenSandbox
egress policy (``defaultAction: deny``) that the E2B provider also accepts.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nemo_gym.utils.network_policy import allowlist_policy


class GradingAllowList(BaseModel):
    """The ``grading`` section: hosts a task's verifier alone reaches."""

    model_config = ConfigDict(extra="forbid")

    all_tasks: list[str] = Field(default_factory=list)
    tasks: dict[str, list[str]] = Field(default_factory=dict)


class EgressAllowList(BaseModel):
    """One benchmark's per-task allow-list."""

    model_config = ConfigDict(extra="forbid")

    version: int
    all_tasks: list[str] = Field(default_factory=list)
    tasks: dict[str, list[str]] = Field(default_factory=dict)
    grading: GradingAllowList | None = None

    @model_validator(mode="after")
    def _check_version_and_hosts(self) -> Self:
        if self.version != 1:
            raise ValueError(f"Unsupported egress allow-list version {self.version}; expected 1")
        groups = [self.all_tasks, *self.tasks.values()]
        if self.grading is not None:
            groups += [self.grading.all_tasks, *self.grading.tasks.values()]
        for host in (host for group in groups for host in group):
            if not host.strip("."):
                raise ValueError(f"Egress allow-list host {host!r} is empty")
        return self

    def task_hosts(self, task_name: str) -> list[str]:
        """Hosts the task's agent (and, unless :meth:`grading_hosts` is used, its grading) may reach."""
        return [*self.all_tasks, *self.tasks.get(short_task_name(task_name), ())]

    def grading_hosts(self, task_name: str) -> list[str]:
        """Hosts the task's separate verifier sandbox may reach.

        Files with a ``grading`` section list what each verifier reached in oracle runs, so only those hosts open;
        a file without one has no grading data, and the verifier gets the task's own hosts.
        """
        if self.grading is None:
            return self.task_hosts(task_name)
        return [*self.grading.all_tasks, *self.grading.tasks.get(short_task_name(task_name), ())]


def short_task_name(task_name: str) -> str:
    """The task name as allow-list files key it: ``terminal-bench/foo`` is ``foo``."""
    return task_name.rsplit("/", 1)[-1]


def load_egress_allow_list(path: str | Path) -> EgressAllowList:
    """Parse an allow-list file; a malformed file raises rather than falling back to fewer rules."""
    with open(path, encoding="utf-8") as handle:
        return EgressAllowList.model_validate(yaml.safe_load(handle))


def egress_targets(hosts: Iterable[str]) -> list[str]:
    """Egress rule targets for allow-list ``hosts``: ``.example.com`` becomes ``example.com`` and ``*.example.com``.

    A host without a leading dot names that host only. Order is first appearance, without repeats.
    """
    targets: dict[str, None] = {}
    for host in hosts:
        host = host.strip().lower()
        if host.startswith("."):
            apex = host.lstrip(".").rstrip(".")
            targets[apex] = None
            targets[f"*.{apex}"] = None
        elif host:
            targets[host] = None
    return list(targets)


def egress_allow_policy(hosts: Iterable[str], extra_hosts: Sequence[str] = ()) -> dict[str, object]:
    """The deny-by-default egress policy that opens ``hosts`` (allow-list spelling) and ``extra_hosts`` (exact)."""
    return allowlist_policy([*egress_targets(hosts), *(host.strip() for host in extra_hosts)])
