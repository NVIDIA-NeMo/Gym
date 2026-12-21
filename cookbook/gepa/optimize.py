# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize a date-normalization prompt with GEPA and running Gym servers."""

import asyncio
import json
import math
from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import yaml
from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

from nemo_gym.client import ModelServerClient, close_global_aiohttp_client
from nemo_gym.config import BaseServerConfig
from nemo_gym.core import FailureClass, classify_failure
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


def optimize(
    *, output_dir: Path, registry_server: BaseServerConfig, reflection_lm: Callable[[str], str] | None = None
) -> Path:
    """Run one GEPA proposal and save the selected prompt and search result.

    Policy and reflection calls use the running Gym deployment at ``registry_server``.
    Tests can supply a callable reflector without making model calls.
    """
    prompt = load_prompt_config(str(_PROMPT))
    if prompt.system is None:
        raise ValueError("prompt.yaml must contain a system prompt")
    planned = plan_benchmark("house_style_dates/search")
    train = [row for row in planned.rows if row["task_input"]["split"] == "train"]
    validation = [row for row in planned.rows if row["task_input"]["split"] == "validation"]
    runner_rows = deepcopy(train + validation)
    task = TaskRunner(runner_rows, registry_server=registry_server)
    rows_by_id = {row["task_id"]["task_id"]: row for row in runner_rows}
    output_dir.mkdir(parents=True, exist_ok=True)

    with asyncio.Runner() as loop:

        def evaluate(candidate: str, example: dict[str, object]) -> tuple[float, dict[str, object]]:
            task_id = example["task_id"]["task_id"]
            # TaskRunner retains these row mappings. Only sequential evaluations may replace their inputs;
            # keep GEPA's examples unchanged so its evaluation cache remains keyed by the original task.
            rows_by_id[task_id]["task_input"] = place_candidate(candidate, example)["task_input"]
            for _ in range(3):
                outcome = loop.run(task.run_task(task_id))
                score = outcome.reward
                feedback = {"input": outcome.prompt, "output": outcome.output, "reward": score}
                if outcome.masked:
                    continue
                failure = outcome.failure
                if failure is None and score is not None and math.isfinite(score):
                    return score, feedback
                if (
                    failure is not None
                    and classify_failure(
                        failure_kind=failure.kind, stage=failure.stage, http_status=failure.http_status
                    )
                    is FailureClass.MODEL
                ):
                    return 0.0, {**feedback, "reward": 0.0, "error": failure.reason or failure.kind}
            raise RuntimeError(
                f"Task {task_id} has no valid score after 3 tries: "
                f"score={score!r}, masked={outcome.masked}, failure={outcome.failure!r}"
            )

        try:
            with ExitStack() as clients:
                reflect = reflection_lm
                if reflect is None:
                    reflect = clients.enter_context(ModelServerClient("reflection_model", head_server=registry_server))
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
                            max_candidate_proposals=1,
                            run_dir=str(output_dir),
                            cache_evaluation=True,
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
