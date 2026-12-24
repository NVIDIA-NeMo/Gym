# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small Inspect tasks for the server's tests. They run in an Inspect worker, never in the test process."""

import importlib.util
from pathlib import Path

from inspect_ai import Epochs, SampleSource, Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    accuracy,
    at_least,
    grouped,
    includes,
    mean_score,
    metric,
    model_graded_qa,
    score_reducer,
    scorer,
    stderr,
)
from inspect_ai.solver import generate, solver, use_tools
from inspect_ai.tool import tool
from inspect_ai.util import SandboxEnvironmentSpec


def _samples(count: int) -> list[Sample]:
    return [
        Sample(
            id=f"q{index}",
            input=f"Say the word output. ({index})",
            target="output",
            metadata={"group": f"g{index % 2}"},
        )
        for index in range(count)
    ]


@task
def toy(count: int = 6) -> Task:
    """One model call per sample, scored by a substring match, with a grouped metric."""
    return Task(
        dataset=_samples(count),
        solver=generate(),
        scorer=includes(),
        metrics=[accuracy(), stderr(), grouped(accuracy(), "group")],
    )


@task
def toy_no_ids(count: int = 3) -> Task:
    """Samples without ids; prepare numbers them by position."""
    return Task(
        dataset=[Sample(input=f"Say the word output. ({index})", target="output") for index in range(count)],
        solver=generate(),
        scorer=includes(),
    )


@task
def toy_pattern_ids() -> Task:
    """Ids that are also fnmatch patterns: ``q*`` matches every id and ``q[1]`` matches ``q1``."""
    ids = ["q*", "q[1]", "q1", "q?", "q2"]
    return Task(
        dataset=[Sample(id=name, input=f"Say the word output. ({name})", target="output") for name in ids],
        solver=generate(),
        scorer=includes(),
    )


@solver
def attempt():
    async def solve(state, generate):
        # Each attempt asks in its own words, so the two attempts of a sample can get different answers.
        state.messages[-1].content = f"{state.messages[-1].content} attempt {state.epoch}"
        return await generate(state)

    return solve


@task
def toy_epochs(count: int = 2, reducer: str = "max") -> Task:
    """Two attempts per sample, combined by the task's own rule: with "max" a sample passes when either does."""
    return Task(dataset=_samples(count), solver=attempt(), scorer=includes(), epochs=Epochs(2, reducer))


@task
def toy_role_judge(count: int = 3) -> Task:
    """Graded by a model the eval asks for through the ``grader`` role."""
    return Task(dataset=_samples(count), solver=generate(), scorer=model_graded_qa())


@scorer(metrics=[accuracy()])
def named_judge(judge: str):
    async def score(state, target):
        try:
            verdict = await get_model(judge).generate(
                f"Is this answer right? {state.output.completion}\nReply GRADE: C or GRADE: I."
            )
        except Exception:
            # As some evals do: a judge that fails counts against the answer instead of failing the sample.
            return Score(value=INCORRECT, answer=state.output.completion, explanation="judge failed")
        return Score(value=CORRECT if "GRADE: C" in verdict.completion else INCORRECT, answer=state.output.completion)

    return score


@task
def toy_named_judge(count: int = 3, judge: str = "openai/gpt-4o-mini") -> Task:
    """Graded by a model the scorer looks up by name, outside any model role."""
    return Task(dataset=_samples(count), solver=generate(), scorer=named_judge(judge))


@task
def toy_sandbox() -> Task:
    return Task(dataset=_samples(1), solver=generate(), scorer=includes(), sandbox=SandboxEnvironmentSpec("docker"))


@task
def toy_task_role() -> Task:
    """Sets a model role itself, to a provider Gym does not route."""
    return Task(dataset=_samples(1), solver=generate(), scorer=includes(), model_roles={"critic": "ollama/some-model"})


@solver
def ask_with_the_sdk():
    """Calls a model with the OpenAI SDK itself, as some evals do, then lets the model under test answer."""

    async def solve(state, generate):
        import openai

        await openai.AsyncOpenAI().chat.completions.create(
            model="direct-model", messages=[{"role": "user", "content": state.input_text}]
        )
        return await generate(state)

    return solve


@task
def toy_direct_sdk(count: int = 1) -> Task:
    return Task(dataset=_samples(count), solver=ask_with_the_sdk(), scorer=includes())


@solver
def ask_over_plain_http(wait: float):
    """Calls the model endpoint with another HTTP client, which no hook or SDK setting of the worker reaches."""

    async def solve(state, generate):
        import asyncio
        import json
        import os
        import urllib.request

        await asyncio.sleep(wait)

        request = urllib.request.Request(
            os.environ["OPENAI_BASE_URL"] + "/chat/completions",
            data=json.dumps(
                {"model": "plain-http-model", "messages": [{"role": "user", "content": state.input_text}]}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=60).read())
        return await generate(state)

    return solve


@task
def toy_plain_http(count: int = 1, wait: float = 0.0) -> Task:
    return Task(dataset=_samples(count), solver=ask_over_plain_http(wait), scorer=includes())


@solver
def crash():
    async def solve(state, generate):
        raise ValueError("the eval's own code failed")

    return solve


@task
def toy_crash() -> Task:
    return Task(dataset=_samples(1), solver=crash(), scorer=includes())


class _Generated(SampleSource):
    def initial_samples(self) -> list[Sample]:
        return _samples(1)


@task
def toy_generated() -> Task:
    """Produces its samples while it runs, so they cannot be listed up front."""
    return Task(dataset=_Generated(), solver=generate(), scorer=includes())


@task
def toy_cached() -> Task:
    """Two samples with the same prompt, generated with Inspect's response cache on."""
    return Task(
        dataset=[Sample(id=name, input="Say the word output. (same)", target="output") for name in ("a", "b")],
        solver=generate(cache=True),
        scorer=includes(),
    )


@tool
def add():
    async def execute(x: int, y: int) -> int:
        """Add two numbers.

        Args:
            x: First number.
            y: Second number.
        """
        return x + y

    return execute


@task
def toy_tool_use() -> Task:
    """The model calls a tool that runs in the worker, without a sandbox, then answers."""
    return Task(dataset=_samples(1), solver=[use_tools(add()), generate()], scorer=includes())


@solver
def ask_opponent():
    async def solve(state, generate):
        # A second model takes a turn: its reply becomes the next message the model under test sees.
        reply = await get_model(role="opponent").generate(state.messages)
        state.messages.append(ChatMessageUser(content=f"Your opponent said: {reply.completion}. Say the word output."))
        return await generate(state)

    return solve


@task
def toy_two_models() -> Task:
    """Two models interact: an ``opponent`` role and the model under test."""
    return Task(dataset=_samples(1), solver=ask_opponent(), scorer=includes())


@task
def toy_flaky_load(marker: str) -> Task:
    """Loads only while the file ``marker`` exists; otherwise fails as a dataset download that lost its connection."""
    import os

    if not os.path.exists(marker):
        raise ConnectionError("the dataset host closed the connection")
    return Task(dataset=_samples(3), solver=generate(), scorer=includes())


@scorer(metrics=[accuracy()])
def variable_is_unset(name: str):
    async def score(state, target):
        import os

        return Score(value=CORRECT if os.environ.get(name) is None else INCORRECT, answer=os.environ.get(name))

    return score


@task
def toy_reads_environment(name: str) -> Task:
    """Scores a sample as correct when the worker's environment has no variable ``name``."""
    return Task(dataset=_samples(1), solver=generate(), scorer=variable_is_unset(name))


@task
def toy_unseeded_shuffle(count: int = 6) -> Task:
    """Shuffles at load without a seed and names each sample after what the shuffle gave it, as some evals do."""
    import hashlib
    import random

    samples = []
    for index in range(count):
        choices = ["alpha", "beta", "gamma", "delta", "epsilon"]
        random.shuffle(choices)
        text = f"Say the word output. ({index}) {' '.join(choices)}"
        samples.append(Sample(id=hashlib.sha256(text.encode()).hexdigest()[:12], input=text, target="output"))
    random.shuffle(samples)
    return Task(dataset=samples, solver=generate(), scorer=includes())


@scorer(metrics=[accuracy()])
def draws_at_run_time():
    async def score(state, target):
        import random

        import numpy

        return Score(value=CORRECT, answer=f"{random.random()} {numpy.random.rand()}")

    return score


@task
def toy_draws(count: int = 4) -> Task:
    """Draws from Python's and NumPy's module-level generators while a sample runs, as a shuffling solver does."""
    return Task(dataset=_samples(count), solver=generate(), scorer=draws_at_run_time())


@task
def toy_model_at_load() -> Task:
    """Builds a model client while the task loads, before any sample runs, as some evals do for their judges."""
    get_model("openai/gpt-4o-mini")
    return Task(dataset=_samples(1), solver=generate(), scorer=includes())


@solver
def ask_the_same_thing_twice():
    async def solve(state, generate):
        for _ in range(2):
            await get_model().generate("Say the word output. (rubric item)", cache=True)
        return await generate(state)

    return solve


@task
def toy_repeats_a_call() -> Task:
    """Makes the same cached model call twice within one sample."""
    return Task(dataset=_samples(1), solver=ask_the_same_thing_twice(), scorer=includes())


@task
def toy_unreadable_grades(count: int = 12) -> Task:
    """Graded by a model whose reply sometimes holds no grade; Inspect leaves such a sample unscored."""
    grader = model_graded_qa(instructions="Reply GRADE: C or GRADE: I. (The stub replies with no grade at times.)")
    return Task(dataset=_samples(count), solver=generate(), scorer=grader)


def _eval_module(folder: str):
    """Import ``<folder>/metrics.py`` beside this file, as an eval of a package imports its own metrics module."""
    path = Path(__file__).parent / folder / "metrics.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@task
def toy_same_name_metric(count: int = 6) -> Task:
    """Uses its own ``precision`` metric while another eval's metric of that name is registered after it."""
    own = _eval_module("first_eval")
    # As when a package registers every eval it holds: the name ``precision`` now resolves to the other metric.
    _eval_module("second_eval")
    return Task(dataset=_samples(count), solver=generate(), scorer=includes(), metrics=[own.precision()])


@scorer(metrics=[accuracy()])
def judge_with_a_tool(judge: str):
    async def score(state, target):
        # A judge the scorer looks up by name and hands a tool, as an agentic grader does.
        await get_model(judge).generate("Add 2 and 2.", tools=[add()])
        return Score(value=CORRECT, answer=state.output.completion)

    return score


@task
def toy_judge_with_tool(judge: str = "openai-api/gymjudge/some-judge") -> Task:
    """The model under test is given a tool, and so is a judge looked up by name."""
    return Task(
        dataset=[Sample(id="t0", input="Use the add tool to add 2 and 2.", target="4")],
        solver=[use_tools(add()), generate()],
        scorer=judge_with_a_tool(judge),
    )


@scorer(metrics=[accuracy()])
def judge_built_at_load(judge: str):
    # Built when the task loads, before any sample runs, as some evals build their judge in the scorer's factory.
    model = get_model(judge)

    async def score(state, target):
        await model.generate("Add 2 and 2.", tools=[add()])
        return Score(value=CORRECT, answer=state.output.completion)

    return score


@task
def toy_judge_built_at_load(judge: str = "openai-api/gymjudge/early-judge") -> Task:
    """The judge is built while the task loads, and is given a tool."""
    return Task(
        dataset=[Sample(id="t0", input="Say the word output. (0)", target="output")],
        solver=generate(),
        scorer=judge_built_at_load(judge),
    )


@scorer(metrics=[accuracy()])
def includes_naming_the_sample(unserializable: bool = False):
    """A substring match whose score names its sample; with ``unserializable``, q0's score holds a value JSON cannot."""

    async def score(state, target):
        metadata = {"sample": state.sample_id}
        if unserializable and state.sample_id == "q0":
            metadata["handle"] = object()
        value = CORRECT if target.text in state.output.completion else INCORRECT
        return Score(value=value, answer=state.output.completion, metadata=metadata)

    return score


@score_reducer(name="refuses_q0")
def refuses_q0():
    def reduce(scores):
        if any((score.metadata or {}).get("sample") == "q0" for score in scores):
            raise ValueError("the reducer refuses this sample")
        return mean_score()(scores)

    return reduce


@task
def toy_reducer_raises(count: int = 2) -> Task:
    """Two attempts per sample, combined by a reducer that raises for sample q0 and takes the mean of the others."""
    return Task(
        dataset=_samples(count), solver=attempt(), scorer=includes_naming_the_sample(), epochs=Epochs(2, refuses_q0())
    )


@task
def toy_unserializable_score(count: int = 2) -> Task:
    """Sample q0's score holds a value that cannot be written as JSON; the other samples' scores are plain."""
    return Task(dataset=_samples(count), solver=generate(), scorer=includes_naming_the_sample(unserializable=True))


@scorer(metrics=[accuracy()])
def partial_credit():
    async def score(state, target):
        return Score(value=0.6 if target.text in state.output.completion else 0.2, answer=state.output.completion)

    return score


@task
def toy_single_epoch_reducer(count: int = 6) -> Task:
    """One attempt per sample, and a reducer that changes its one score: 0.6 passes the 0.5 mark and becomes 1."""
    return Task(
        dataset=_samples(count), solver=attempt(), scorer=partial_credit(), epochs=Epochs(1, at_least(1, value=0.5))
    )


@task
def toy_ids_alike_as_text() -> Task:
    """The integer 1 and the string "1": two samples to Gym, and one id to an Inspect eval call that is running."""
    ids = [1, "1"]
    return Task(
        dataset=[
            Sample(id=name, input=f"Say the word output. ({position})", target="output")
            for position, name in enumerate(ids)
        ],
        solver=generate(),
        scorer=includes(),
    )


@scorer(metrics=[accuracy()])
def skips_the_first_sample():
    async def score(state, target):
        return None if state.sample_id == "q0" else Score(value=CORRECT)

    return score


@scorer(metrics=[accuracy()])
def always_a_quarter():
    async def score(state, target):
        return Score(value=0.25)

    return score


@task
def toy_first_scorer_skips(count: int = 2) -> Task:
    """Two scorers; the first gives sample ``q0`` no score."""
    return Task(dataset=_samples(count), solver=generate(), scorer=[skips_the_first_sample(), always_a_quarter()])


class _NotCopyable(dict):
    def __deepcopy__(self, memo):
        raise RuntimeError("this metadata cannot be copied")


@task
def toy_first_sample_cannot_start(count: int = 3) -> Task:
    """Sample ``q0`` is listed and hashed, but the worker cannot hand it to Inspect."""
    samples = _samples(count)
    samples[0].metadata = _NotCopyable(group="g0")
    return Task(dataset=samples, solver=generate(), scorer=includes())


@metric
def never_returns():
    def compute(scores):
        import time

        while True:
            time.sleep(1)

    return compute


@task
def toy_metric_never_returns(count: int = 1) -> Task:
    """Scores at once; its metric hangs when the task's metrics are computed."""
    return Task(dataset=_samples(count), solver=generate(), scorer=includes(), metrics=[never_returns()])


@scorer(metrics=[])
def scores_without_metrics():
    async def score(state, target):
        return Score(value=CORRECT)

    return score


@task
def toy_scorer_without_metrics(count: int = 2) -> Task:
    """Every sample is scored; the scorer defines no metric."""
    return Task(dataset=_samples(count), solver=generate(), scorer=scores_without_metrics())
