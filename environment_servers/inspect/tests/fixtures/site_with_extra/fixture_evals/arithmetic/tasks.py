# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An eval whose folder name is an extra of its distribution, and whose task has another name."""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample


@task
def sums() -> Task:
    return Task(dataset=[Sample(input="1 + 1", target="2")])


@task(name="named_differently")
def registered_under_another_name() -> Task:
    return Task(dataset=[Sample(input="1 + 1", target="2")])
