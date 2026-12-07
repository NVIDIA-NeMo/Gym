# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize the date example's system prompt with GEPA against running NeMo Gym servers."""

import argparse
import json
import os
from collections.abc import Callable, Sequence
from importlib.util import find_spec
from pathlib import Path
from shlex import quote
from sys import executable

import yaml

from nemo_gym.config import BaseServerConfig
from nemo_gym.data import load_prompt_config

from .utils import DateExample, date_evaluator


_RECIPE = Path(__file__).resolve().parent
_INSTALL = f"uv pip install --python {quote(executable)} 'gepa==0.1.4' 'litellm>=1.83.0,<1.92'"


def run_optimization(
    *,
    registry_server: BaseServerConfig,
    reflection_lm: str | Callable[[object], str],
    output_dir: Path,
    max_evals: int = 160,
    max_proposals: int = 3,
) -> Path:
    """Run GEPA, save its retained-candidate history, and return the best prompt-config path.

    String reflection models use GEPA's direct LiteLLM integration. A callable permits CPU-only testing.
    ``max_evals`` is GEPA's stopping threshold, not a hard call or spending cap: initial validation and
    complete evaluation batches can exceed it. The output directory must not already exist, so GEPA
    cannot silently resume an earlier run. Servers are supplied by the caller and are not started here.
    """
    try:
        from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything
    except ModuleNotFoundError as error:
        if error.name == "gepa":
            raise ModuleNotFoundError(f"Install this recipe's optional dependencies first: {_INSTALL}") from error
        raise

    if isinstance(reflection_lm, str):
        if find_spec("litellm") is None:
            raise ModuleNotFoundError(f"Direct-provider reflection needs LiteLLM. Install it with: {_INSTALL}")
        if reflection_lm.startswith("openai/") and not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY for direct OpenAI reflection; Gym's env.yaml does not set it.")

    def read_rows(split: str) -> list[DateExample]:
        return [json.loads(line) for line in (_RECIPE / "data" / f"{split}.jsonl").read_text().splitlines()]

    train, validation = read_rows("train"), read_rows("validation")
    if max_evals <= len(validation):
        raise ValueError(f"max_evals must exceed the initial {len(validation)}-task validation pass.")
    if max_proposals < 1:
        raise ValueError("max_proposals must be at least 1.")
    prompt = load_prompt_config(str(_RECIPE / "prompt.yaml"))
    if prompt.system is None:
        raise ValueError("The recipe's baseline prompt.yaml must contain a system prompt.")
    output_dir.mkdir(parents=True, exist_ok=False)

    with date_evaluator(registry_server=registry_server, user_template=prompt.user) as evaluate:
        result = optimize_anything(
            seed_candidate={"system_prompt": prompt.system},
            evaluator=evaluate,
            dataset=train,
            valset=validation,
            objective="Improve exact date-normalization accuracy using the task feedback; return only the date.",
            config=GEPAConfig(
                engine=EngineConfig(
                    run_dir=str(output_dir),
                    max_metric_calls=max_evals,
                    max_candidate_proposals=max_proposals,
                    parallel=False,
                    raise_on_exception=True,
                    use_cloudpickle=False,
                    seed=0,
                ),
                reflection=ReflectionConfig(reflection_lm=reflection_lm, reflection_minibatch_size=3),
            ),
        )

    best = result.best_candidate
    if not isinstance(best, dict) or not isinstance(best.get("system_prompt"), str):
        raise TypeError("GEPA did not return the named system_prompt candidate.")
    # Prompt configs use format_map: preserve candidate braces as literal text when evaluated later.
    system = best["system_prompt"].replace("{", "{{").replace("}", "}}")
    best_prompt = output_dir / "best_prompt.yaml"
    best_prompt.write_text(
        yaml.safe_dump({"system": system, "user": prompt.user}, allow_unicode=True, sort_keys=False)
    )
    serialized = result.to_dict()
    history = {
        key: serialized[key]
        for key in (
            "candidates",
            "parents",
            "val_aggregate_scores",
            "discovery_eval_counts",
            "total_metric_calls",
            "best_idx",
            "seed",
        )
    }
    (output_dir / "search_history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    return best_prompt


def main(argv: Sequence[str] | None = None) -> None:
    """Run this recipe's optimizer against an already running registry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-host", default="127.0.0.1")
    parser.add_argument("--registry-port", type=int, default=11000)
    parser.add_argument("--reflection-model", required=True, help="LiteLLM provider/model identifier.")
    parser.add_argument("--max-evals", type=int, default=160, help="Metric-call stopping threshold, not a hard cap.")
    parser.add_argument("--max-proposals", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("results/gepa-house-style-dates/search"))
    args = parser.parse_args(argv)
    try:
        best_prompt = run_optimization(
            registry_server=BaseServerConfig(host=args.registry_host, port=args.registry_port),
            reflection_lm=args.reflection_model,
            output_dir=args.output_dir,
            max_evals=args.max_evals,
            max_proposals=args.max_proposals,
        )
    except (ModuleNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Best prompt: {best_prompt}")
    print(f"Retained-candidate history: {best_prompt.parent / 'search_history.json'}")


if __name__ == "__main__":
    main()
