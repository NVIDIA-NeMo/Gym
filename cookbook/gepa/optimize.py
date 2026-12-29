# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize a date-normalization prompt with GEPA and running Gym servers."""

import asyncio
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import yaml
from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

from nemo_gym.client import ModelServerClient, close_global_aiohttp_client
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import load_prompt_config
from nemo_gym.environment import TaskRunner, plan_benchmark


_PROMPT = Path(__file__).resolve().parents[2] / "benchmarks/house_style_dates/prompt.yaml"


def place_candidate(candidate: str, row: dict[str, object]) -> dict[str, object]:
    """Replace the system message of a planned task, preserving its identity and other inputs."""
    placed = deepcopy(row)
    messages = placed["task_input"]["responses_create_params"]["input"]
    system = next(message for message in messages if message["role"] == "system")
    system["content"] = candidate
    return placed


async def evaluate_task(
    row: dict[str, object], *, registry_server: BaseServerConfig
) -> tuple[float, dict[str, object]]:
    """Score one candidate/task, retrying only a confirmed never-sent episode once."""
    retried_failures = []
    for attempt in range(2):
        try:
            task = TaskRunner([deepcopy(row)], registry_server=registry_server)
            outcome = await task.run_task(row["task_id"]["task_id"])
        except Exception as error:
            if retried_failures:
                error.add_note(
                    f"Task {row['task_id']}, attempt {attempt + 1}/2; previous retries={retried_failures!r}"
                )
            raise
        finally:
            # Release owner-loop pools before backoff, reflection, or exception propagation.
            await close_global_aiohttp_client()
        score, failure = outcome.reward, outcome.failure
        diagnostic = (
            f"Task {row['task_id']} has no valid score after {attempt + 1}/2 attempts: {outcome!r}; "
            f"previous retries={retried_failures!r}. Check deployment/settings and failure cause; "
            "verification faults need saved-answer regrading, not a fresh policy answer."
        )
        if outcome.masked or (score is not None and not math.isfinite(score)):
            raise RuntimeError(diagnostic)
        feedback = {"input": outcome.prompt, "output": outcome.output, "reward": score}
        if retried_failures:
            feedback["retried_failures"] = retried_failures
        if failure is not None:
            feedback["failure"] = asdict(failure)

        if failure is None and score is not None:
            return score, feedback  # A measured wrong-answer zero is final too.
        # Only these explicit policy outcomes permit zero; known non-agent stages/statuses veto it.
        if (
            failure is not None
            and failure.kind
            in {"model_context_limit", "model_policy_response_timeout", "agent_limit", "agent_invalid_output"}
            and failure.source == "environment"
            and failure.delivery == "delivered"
            and failure.stage in (None, "agent")
            and failure.http_status is None
            and score in (None, 0.0)
        ):
            return 0.0, {**feedback, "reward": 0.0}
        # Replay only a confirmed never-sent connector failure, within the one-retry budget.
        if (
            failure is not None
            and failure.kind == "agent_request_failed"
            and failure.exception_type in ("ClientConnectorError", "ConnectionTimeoutError")
            and failure.source == "collector"
            and failure.delivery == "not_sent"
            and not failure.terminal
            and failure.stage is None
            and failure.http_status is None
            and score is None
            and attempt == 0
        ):
            retried_failures.append(asdict(failure))
            await asyncio.sleep(1.0)
            continue
        raise RuntimeError(diagnostic)


def optimize(*, output_dir: Path, registry_server: BaseServerConfig) -> Path:
    """Run up to three GEPA proposals and save the selected prompt and search result.

    Policy and reflection calls use the running Gym deployment at ``registry_server``.
    """
    prompt = load_prompt_config(str(_PROMPT))
    if prompt.system is None:
        raise ValueError("prompt.yaml must contain a system prompt")
    planned = plan_benchmark("house_style_dates/search")
    train = [row for row in planned.rows if row["task_input"]["split"] == "train"]
    validation = [row for row in planned.rows if row["task_input"]["split"] == "validation"]
    output_dir.mkdir(parents=True)  # A fresh search avoids accidentally resuming GEPA state.

    with asyncio.Runner() as loop:

        def evaluate(candidate: str, example: dict[str, object]) -> tuple[float, dict[str, object]]:
            row = place_candidate(candidate, example)
            return loop.run(evaluate_task(row, registry_server=registry_server))

        try:
            with ModelServerClient("reflection_model", head_server=registry_server) as reflect:
                result = optimize_anything(
                    seed_candidate=prompt.system,
                    evaluator=evaluate,
                    dataset=train,
                    valset=validation,
                    objective="Improve exact date-normalization accuracy; return only the date.",
                    config=GEPAConfig(
                        # Keep evaluations and reflection sequential: aiohttp pools rebind on loop changes.
                        engine=EngineConfig(
                            parallel=False,
                            max_candidate_proposals=3,
                            run_dir=str(output_dir),
                            # GEPA 0.1.4 cache IDs collide across train and validation.
                            cache_evaluation=False,
                        ),
                        reflection=ReflectionConfig(reflection_lm=reflect),
                    ),
                )
        finally:
            # Close the reflector first: its client closes pools owned by its background loop.
            # Any remaining pools belong to the evaluator's loop.
            loop.run(close_global_aiohttp_client())

    best = result.best_candidate
    if not isinstance(best, str):
        raise TypeError("Expected a string candidate")
    # Gym prompt configs are templates: preserve literal braces in the selected text.
    selected = {"system": best.replace("{", "{{").replace("}", "}}"), "user": prompt.user}
    path = output_dir / "best_prompt.yaml"
    path.write_text(yaml.safe_dump(selected, allow_unicode=True, sort_keys=False))
    (output_dir / "search_history.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    return path


if __name__ == "__main__":
    print(
        optimize(
            output_dir=Path("results/gepa-house-style-dates/search"),
            registry_server=BaseServerConfig(host="127.0.0.1", port=11000),
        )
    )
