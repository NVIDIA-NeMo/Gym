# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An eval its distribution declares no extra for."""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample


@task
def plain() -> Task:
    return Task(dataset=[Sample(input="1 + 1", target="2")])
