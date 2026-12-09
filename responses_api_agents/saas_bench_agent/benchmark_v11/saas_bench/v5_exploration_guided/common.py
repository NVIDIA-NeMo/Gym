# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/common.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/common.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_ids(items, key="id"):
    require(isinstance(items, list) and items, "nonempty list required: " + key)
    ids = [x.get(key) for x in items if isinstance(x, dict)]
    require(len(ids) == len(items) and all(isinstance(x, str) and x for x in ids), "invalid IDs: " + key)
    require(len(set(ids)) == len(ids), "duplicate IDs: " + key)
    return set(ids)


def public_workflow(workflow):
    # Deep positive allowlists: unknown nested model fields cannot carry private checks.
    pick = lambda value, keys: {k: value[k] for k in keys if k in value}
    value = pick(
        workflow,
        (
            "workflow_id",
            "workflow_type",
            "apps",
            "theme_ids",
            "objective",
            "final_goal_state",
            "serial_handoff_contract",
            "dependent_handoff_contract",
        ),
    )
    references = lambda rows: [pick(r, ("trajectory_id", "tool_call_id", "step", "action_index")) for r in rows]
    value["prerequisites"] = []
    for p in workflow["prerequisites"]:
        item = pick(p, ("id", "app", "object", "origin", "setup_steps"))
        item["evidence"] = references(p["evidence"])
        value["prerequisites"].append(item)
    value["steps"] = []
    for step in workflow["steps"]:
        item = pick(step, ("id", "app", "instruction", "kind", "action_type", "purpose", "depends_on"))
        item["source_refs"] = references(step["source_refs"])
        item["inputs"] = [
            pick(x, ("name", "datatype", "source", "value", "step_id", "output", "prerequisite_id"))
            for x in step["inputs"]
        ]
        item["outputs"] = [pick(x, ("name", "datatype", "origin", "description")) for x in step["outputs"]]
        value["steps"].append(item)
    value["handoff"] = (
        pick(workflow["handoff"], ("producer_step", "output", "consumer_step", "input", "description"))
        if workflow.get("handoff") is not None
        else None
    )
    if "handoffs" in workflow:
        value["handoffs"] = [
            pick(h, ("producer_step", "output", "consumer_step", "input", "description")) for h in workflow["handoffs"]
        ]
    if "subtasks" in workflow:
        value["subtasks"] = [pick(t, ("id", "app", "objective", "step_ids")) for t in workflow["subtasks"]]
    return value


def indexed(items, index):
    require(type(index) is int and 0 <= index < len(items), "job index out of bounds")
    return items[index]


def diagnostic(exc):
    result = {"type": type(exc).__name__, "code": getattr(exc, "code", "validation_or_runtime_error")}
    if getattr(exc, "status", None) is not None:
        result["http_status"] = exc.status
    if getattr(exc, "diagnostics", None):
        result["diagnostics"] = exc.diagnostics
    if isinstance(exc, ValueError):
        result["validation_error"] = str(exc)[:1500]
    return result
