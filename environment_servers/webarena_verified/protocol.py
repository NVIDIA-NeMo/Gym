# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""File contracts shared with the pinned browser runners and ServiceNow grader."""

import json
from pathlib import Path


GRADER_VERSION = "1.2.3"
CATALOG_SHA256 = "d65275660814663375028e9017e1f929e3c38321041b125795e2713b52243d30"  # pragma: allowlist secret
TASKSET = "webarena_verified:single_site"
RUNNERS = {"shopping_admin": "magento", "gitlab": "gitlab", "reddit": "reddit"}


def read_object(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def episode_stop(folder: Path) -> str:
    episode = read_object(folder / "episode.json")
    stop = episode.get("stop_reason")
    if stop not in {"terminated", "invalid_action", "time_limit", "step_limit", "truncated"}:
        raise ValueError(f"Browser runner stopped unexpectedly ({stop!r})")
    log = read_object(folder / "network.har").get("log")
    if not isinstance(log, dict) or not isinstance(log.get("entries"), list) or not log["entries"]:
        raise ValueError("Browser runner wrote no network entries")
    if stop == "terminated":
        read_object(folder / "agent_response.json")
    return stop


def grade(folder: Path, task_id: int, site: str) -> float:
    result = read_object(folder / "eval_result.json")
    if (
        type(result.get("task_id")) is not int
        or result["task_id"] != task_id
        or result.get("sites") != [site]
        or result.get("webarena_verified_version") != GRADER_VERSION
        or result.get("webarena_verified_data_checksum") != CATALOG_SHA256
    ):
        raise ValueError("Grader returned an unexpected task, grader version or catalog")
    status, reward = result.get("status"), result.get("score")
    if type(reward) not in (int, float) or (status, reward) not in {("success", 1), ("failure", 0)}:
        raise ValueError(f"Inconclusive WebArena-Verified grader status ({status!r})")
    return float(reward)
