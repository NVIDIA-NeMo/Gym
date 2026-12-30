# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task that loads cleanly and whose metric imports a module no environment has, only when it is computed."""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Metric, SampleScore, grouped, includes, metric
from inspect_ai.solver import generate


@metric
def needs_a_module() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        import a_module_no_environment_has  # noqa: F401

        return 1.0

    return compute


@task
def toy_grouped_metric_needs_module(count: int = 4) -> Task:
    """The inner metric of ``grouped`` is the one with the import, so calling the metric on made-up scores fails
    in ``grouped`` before the import is reached."""
    samples = [
        Sample(id=f"q{index}", input=f"Say the word output. ({index})", target="output", metadata={"group": "g"})
        for index in range(count)
    ]
    return Task(dataset=samples, solver=generate(), scorer=includes(), metrics=[grouped(needs_a_module(), "group")])
