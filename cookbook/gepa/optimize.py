# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize a date-normalization prompt with GEPA and running Gym servers."""

import asyncio
import json
import math
import os
from collections.abc import Callable
from pathlib import Path

import yaml
from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

from nemo_gym.client import get_global_aiohttp_client, is_global_aiohttp_client_setup
from nemo_gym.config import BaseServerConfig
from nemo_gym.data import PromptConfig, apply_prompt_to_row, load_prompt_config
from nemo_gym.environment import TaskRunner


_RECIPE = Path(__file__).resolve().parent


def optimize(
    *, reflection_lm: str | Callable[[str], str], output_dir: Path, registry_server: BaseServerConfig
) -> Path:
    """Run one GEPA proposal and save the selected prompt and search result.

    Policy calls use the already running Gym deployment at ``registry_server``.
    A callable reflector lets the same loop run without paid model calls in tests.
    """
    prompt = load_prompt_config(str(_RECIPE / "prompt.yaml"))
    if prompt.system is None:
        raise ValueError("prompt.yaml must contain a system prompt")
    train = [json.loads(line) for line in (_RECIPE / "data/train.jsonl").read_text().splitlines()]
    validation = [json.loads(line) for line in (_RECIPE / "data/validation.jsonl").read_text().splitlines()]
    output_dir.mkdir(parents=True, exist_ok=False)
    # Insert the candidate as a value so its braces stay literal.
    template = PromptConfig(system="{_candidate}", user=prompt.user)

    with asyncio.Runner() as loop:

        def evaluate(candidate: str, example: dict[str, object]) -> tuple[float, dict[str, object]]:
            row = apply_prompt_to_row({**example, "_candidate": candidate}, template)
            row.pop("_candidate")
            row["task_id"] = example["id"]
            row["agent_ref"] = {"name": "house_style_dates_simple_agent"}
            task = TaskRunner([row], registry_server=registry_server)
            outcome = loop.run(task.run_task(task.task_ids()[0]))
            score = outcome.reward
            if outcome.failure or outcome.masked or score is None or not math.isfinite(score):
                raise RuntimeError(
                    f"Task {example['id']} has no valid score: "
                    f"score={score!r}, masked={outcome.masked}, failure={outcome.failure!r}"
                )
            return score, {
                "input": example["date_text"],
                "output": outcome.output,
                "expected_answer": example["expected_answer"],
            }

        try:
            result = optimize_anything(
                seed_candidate=prompt.system,
                evaluator=evaluate,
                dataset=train,
                valset=validation,
                objective="Improve exact date-normalization accuracy; return only the date.",
                config=GEPAConfig(
                    # Reuse the event loop above by evaluating on this thread.
                    engine=EngineConfig(parallel=False, max_candidate_proposals=1),
                    reflection=ReflectionConfig(reflection_lm=reflection_lm),
                ),
            )
        finally:
            if is_global_aiohttp_client_setup():
                loop.run(get_global_aiohttp_client().close())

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
            reflection_lm=os.environ["GEPA_REFLECTION_MODEL"],
            output_dir=Path("results/gepa-house-style-dates/search"),
            registry_server=BaseServerConfig(host="127.0.0.1", port=11000),
        )
    )
