# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grade one perception answer in the Gym-managed verifier sandbox.

Source: https://github.com/zelaix/VS-Bench, MIT, revision
2c3531cdf91d1b620b4a9015126a242eb305a4d0. Three original scorers execute
model text with eval. This worker is NOT a sandbox. A caller handling model
output must first establish a credential-free, network-denied isolation boundary.
"""

import importlib
import json
import math
import os
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path


if __package__:
    from .reference_reasoning import GAMES
else:
    from reference_reasoning import GAMES


BOARD_GAMES = {"coin_dilemma", "monster_hunt", "battle_of_the_colors"}
BOARD_SCORING_VARIANT = "literal_numeric_board_v1"


def canonical_board(answer: str | None, size: int) -> str | None:
    """Accept exactly one finite numeric square board, with an optional JSON fence."""
    if answer is None or len(answer) > 65536:
        return None
    text = answer.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[0] not in ("```", "```json") or lines[-1] != "```":
            return None
        text = "\n".join(lines[1:-1])

    def unique_object(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate board keys")
        return value

    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None
    if isinstance(value, dict) and set(value) == {"board"}:
        value = value["board"]
    if not isinstance(value, list) or len(value) != size:
        return None
    if any(
        not isinstance(row, list)
        or len(row) != size
        or any(type(cell) not in (int, float) or (type(cell) is float and not math.isfinite(cell)) for cell in row)
        for row in value
    ):
        return None
    return json.dumps({"board": value}, allow_nan=False)


def score(author_root: Path, dataset_root: Path, request: dict) -> float:
    game = request["game"]
    row_index = request["row_index"]
    if game not in GAMES or not isinstance(row_index, int) or isinstance(row_index, bool) or not 0 <= row_index < 400:
        raise ValueError("Invalid source dataset identity")
    answer = request["answer"]
    if answer is not None and not isinstance(answer, str):
        raise ValueError("Answer must be text or null")
    for name in ("envs",):
        package = types.ModuleType(name)
        package.__path__ = [str(author_root / name)]
        sys.modules[name] = package
    sys.path.insert(0, str(author_root))
    import pandas as pd
    import yaml
    from envs.base_env import BaseEnv

    importlib.import_module("envs." + game)
    with (author_root / "configs/env_configs" / f"{game}.yaml").open() as stream:
        config = yaml.safe_load(stream)
    config.setdefault("params", {})["image_dir"] = ""
    os.chdir(author_root)
    env = BaseEnv.from_config(config)
    if game in BOARD_GAMES:
        # The author scorer evaluates this representation. Only our serializer's
        # literal numbers and delimiters can reach it.
        answer = canonical_board(answer, env.grid_size)
        if answer is None:
            return 0.0
    # The author loads parquet through pandas and calls to_dict(orient="index").
    # Preserve these label types; the converted JSON label is only metadata.
    rows = pd.read_parquet(dataset_root / "perception" / f"{game}.parquet", columns=["label"]).to_dict(orient="index")
    result = float(env.get_perception_reward(answer, rows[str(row_index)]["label"]))
    if not math.isfinite(result):
        raise ValueError("Non-finite author reward")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: reference_perception_score.py <upstream-root> <dataset-root>")
    with redirect_stdout(sys.stderr):
        request = json.load(sys.stdin)
        result = score(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), request)
    print(
        json.dumps(
            {
                "reward": result,
                "scoring_variant": BOARD_SCORING_VARIANT if request["game"] in BOARD_GAMES else "author",
            },
            allow_nan=False,
        )
    )
