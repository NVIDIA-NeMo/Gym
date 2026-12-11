# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect tasks whose metrics must stay apart in one set of rows. They run in an Inspect worker."""

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, includes, scorer
from inspect_ai.solver import generate, solver


def _samples(count: int) -> list[Sample]:
    return [Sample(id=f"q{index}", input=f"Say the word output. ({index})", target="output") for index in range(count)]


@scorer(metrics=[accuracy()])
def fixed(correct: bool):
    async def score(state, target):
        return Score(value=CORRECT if correct else INCORRECT, answer=state.output.completion)

    return score


@task
def toy_fixed(correct: bool = True, count: int = 2) -> Task:
    """Every sample gets the score the task argument names, so two sets of arguments have different metrics."""
    return Task(dataset=_samples(count), solver=generate(), scorer=fixed(correct))


@solver
def attempt():
    async def solve(state, generate):
        # Each attempt asks in its own words, so the two attempts of a sample can get different answers.
        state.messages[-1].content = f"{state.messages[-1].content} attempt {state.epoch}"
        return await generate(state)

    return solve


@task
def toy_two_reducers(count: int = 6) -> Task:
    """Two attempts per sample, reduced twice: by the best attempt and by the mean of both."""
    return Task(dataset=_samples(count), solver=attempt(), scorer=includes(), epochs=Epochs(2, ["max", "mean"]))
