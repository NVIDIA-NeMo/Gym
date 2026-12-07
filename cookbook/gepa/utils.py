# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recipe-local Gym evaluation helpers for the optional GEPA API."""

import asyncio
import json
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from threading import get_ident
from typing import TypedDict

from nemo_gym.client import get_global_aiohttp_client, is_global_aiohttp_client_setup
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import PromptConfig, apply_prompt_to_row
from nemo_gym.environment import TaskRunner


class EvaluationInfo(TypedDict):
    """Public episode evidence accompanying a candidate's verifier reward."""

    task_id: str
    prompt: str | None
    output: str | None
    reward: float


@contextmanager
def candidate_evaluator[Example](
    *,
    registry_server: BaseServerConfig,
    prepare_row: Callable[[dict[str, str], Example], Mapping[str, object]],
) -> Iterator[Callable[[dict[str, str], Example], tuple[float, EvaluationInfo]]]:
    """Yield a synchronous candidate evaluator attached to already running Gym servers.

    ``prepare_row(candidate, example)`` applies the candidate and returns one complete Gym row, including a
    supported task identity and its routing. It receives deep copies; the returned row is copied before dispatch.
    Candidate injection is environment-specific, including for task folders: this helper supplies no injection rule.
    The callable returns the verifier's finite, unmasked reward and public prompt/output, and raises on ungraded
    outcomes. Add environment-specific diagnostics outside this helper.

    Use in a standalone synchronous process, on the entering thread. This context owns one event loop and closes
    the data HTTP client used by this recipe on exit; do not share it with unrelated Gym HTTP work. It neither starts servers
    nor runs an optimizer. For GEPA's optional ``optimize_anything``, use ``parallel=False`` and
    ``raise_on_exception=True``.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Use candidate_evaluator from a synchronous process outside a running event loop.")

    owner_thread = get_ident()
    closed = False

    async def run(candidate: dict[str, str], example: Example) -> tuple[float, EvaluationInfo]:
        row = deepcopy(dict(prepare_row(deepcopy(candidate), deepcopy(example))))
        task_runner = TaskRunner([row], registry_server=registry_server)
        (task_id,) = task_runner.task_ids()
        outcome = await task_runner.run_task(task_id)
        reward = outcome.reward
        if outcome.failure is not None or outcome.masked or reward is None or not math.isfinite(reward):
            raise RuntimeError(
                f"Task {task_id!r} has no valid candidate score: "
                f"failure={outcome.failure!r}, masked={outcome.masked}, reward={reward!r}. "
                "Resolve the ungraded episode before continuing; do not replace it with zero."
            )
        return reward, EvaluationInfo(
            task_id=task_id,
            prompt=outcome.prompt,
            output=outcome.output,
            reward=reward,
        )

    with asyncio.Runner() as loop:

        def evaluate(candidate: dict[str, str], example: Example) -> tuple[float, EvaluationInfo]:
            if closed:
                raise RuntimeError(
                    "The candidate_evaluator context has closed; create a fresh context before evaluating."
                )
            if get_ident() != owner_thread:
                raise RuntimeError("Call the evaluator on its owning thread; set GEPA EngineConfig(parallel=False).")
            return loop.run(run(candidate, example))

        try:
            yield evaluate
        finally:
            closed = True
            loop.run(_close_client())


async def _close_client() -> None:
    """Close the data HTTP session used by this standalone recipe."""
    if is_global_aiohttp_client_setup():
        await get_global_aiohttp_client().close()


class DateExample(TypedDict):
    """The saved date-row fields consumed by this evaluator and verifier."""

    id: str
    date_text: str
    expected_answer: str
    extraction_mode: str
    case_sensitive: bool


class DateEvaluationInfo(TypedDict):
    """Concise reflection feedback; ``output`` is assistant text, rather than response JSON."""

    task_id: str
    input: str
    output: str
    expected_answer: str
    reward: float
    feedback: str


_OUTPUT_LIMIT = 2_000
_TRUNCATION_MARKER = "\n...[truncated]"


def _assistant_text(public_output: str | None) -> tuple[str, str]:
    """Display assistant text without grading it or reproducing the verifier's answer extraction."""
    if public_output is None:
        return "", "No public output was recorded."
    try:
        items = json.loads(public_output)
    except json.JSONDecodeError:
        return "", "Public output was not valid JSON."
    if not isinstance(items, list):
        return "", "Public output was not an output-item list."
    texts = []
    for item in items:
        if not isinstance(item, dict):
            return "", "Public output contained a malformed item."
        if item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        if not isinstance(content, list):
            return "", "Public assistant output contained malformed content."
        for part in content:
            if not isinstance(part, dict):
                return "", "Public assistant output contained a malformed content part."
            if part.get("type") in {"input_text", "output_text"}:
                text = part.get("text")
                if not isinstance(text, str):
                    return "", "Public assistant output contained a non-text text part."
                texts.append(text)
    text = "\n".join(texts)
    return text, "" if text else "No assistant output text was recorded."


def _date_feedback(example: DateExample, info: EvaluationInfo) -> DateEvaluationInfo:
    output, diagnostic = _assistant_text(info["output"])
    feedback = f"Exact-match verifier reward: {info['reward']:g}. Surrounding whitespace is ignored."
    if diagnostic:
        feedback += f" {diagnostic}"
    if len(output) > _OUTPUT_LIMIT:
        output = output[: _OUTPUT_LIMIT - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
        feedback += " Assistant output was truncated for feedback."
    return DateEvaluationInfo(
        task_id=info["task_id"],
        input=example["date_text"],
        output=output,
        expected_answer=example["expected_answer"],
        reward=info["reward"],
        feedback=feedback,
    )


@contextmanager
def date_evaluator(
    *, registry_server: BaseServerConfig, user_template: str
) -> Iterator[Callable[[dict[str, str], DateExample], tuple[float, DateEvaluationInfo]]]:
    """Yield the date evaluator with concise feedback for GEPA reflection.

    Pass the user template from the prompt config to keep it fixed across candidates.
    The verifier's score remains authoritative. Feedback displays assistant text capped at 2,000 characters,
    with explicit truncation or missing/malformed-output diagnostics. ``feedback`` is a recipe-authored reward
    summary, not a verifier-authored message. The full policy prompt and response JSON stay out of the record.

    Use in a standalone synchronous process with GEPA's ``parallel=False`` and
    ``raise_on_exception=True``. This context owns one event loop and closes the
    data HTTP client used by this recipe on exit; do not share it with unrelated Gym HTTP work.
    It does not start/stop servers or invoke GEPA's optimization/reflection loop.
    """
    prompt = PromptConfig(system="{_candidate_system_prompt}", user=user_template)

    def prepare_row(candidate: dict[str, str], example: DateExample) -> dict[str, object]:
        row = apply_prompt_to_row({**example, "_candidate_system_prompt": candidate["system_prompt"]}, prompt)
        row.pop("_candidate_system_prompt")
        row["task_id"] = example["id"]
        row["agent_ref"] = {"name": "house_style_dates_simple_agent"}
        return row

    with candidate_evaluator(registry_server=registry_server, prepare_row=prepare_row) as base_evaluate:

        def evaluate(candidate: dict[str, str], example: DateExample) -> tuple[float, DateEvaluationInfo]:
            reward, info = base_evaluate(candidate, example)
            return reward, _date_feedback(example, info)

        yield evaluate
