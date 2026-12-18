# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare Toolathlon-Verified rows from a Toolathlon checkout and a tool catalog.

Gym ships no Toolathlon task. This script reads the tasks of https://github.com/hkust-nlp/Toolathlon at the
pinned commit, from Gym's clone of it or from the operator's checkout (``TOOLATHLON_CHECKOUT``), and the tool catalog
that ``resources_servers/toolathlon_verified/export_tool_catalog.py`` captured from the task image
(``TOOLATHLON_TOOL_CATALOG``, default ``data/tool_catalog.json``).

Each row gives the model the task's system prompt and task text as the upstream harness renders them, and as
function tools the tools of the task's MCP servers and local tools.

By default the rows are the 73 tasks that need no service deployed beside the task container. The other 35
need a mail server, Canvas, WooCommerce or a Kubernetes cluster that the upstream harness deploys with Docker;
set ``TOOLATHLON_INCLUDE_LOCAL_SERVICE_TASKS=1`` on a host that runs them. ``TOOLATHLON_TASKS`` names a file
with one task per line to restrict the rows further. A task is also left out when the catalog lacks one of its
MCP servers. Every task left out is printed with its reason, never dropped silently.

The checkout and the catalog must both be at the pinned commit, and every row records it. To prepare rows from
another commit, set ``TOOLATHLON_ALLOW_OTHER_COMMIT=1``: the rows then record the commit they came from, and
their scores are not comparable with the benchmark's.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from resources_servers.toolathlon_verified.checkout import (
    PINNED_COMMIT,
    TASK_COLLECTION,
    clone_pinned_commit,
    head_commit,
)


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "toolathlon_verified_benchmark.jsonl"
DEFAULT_CATALOG = BENCHMARK_DIR / "data" / "tool_catalog.json"
EXPECTED_TASKS = 108
# Where the task image keeps a rollout's workspace; the system prompt names it.
AGENT_WORKSPACE = "/workspace/dumps/workspace"
# The local tools that edit the upstream scaffold's own conversation state; a Gym agent has none of it.
CONTEXT_TOOLS = frozenset({"manage_context", "history", "handle_overlong_tool_outputs"})
# Appended by the upstream harness in its single-turn mode, which is the mode the benchmark runs in.
SINGLE_TURN_SUFFIX = (
    "\nPlease complete the given task independently. Do not seek confirmation or additional feedback from the "
    "user. You should handle all situations on your own, as the user will not provide any further information."
)
# The MCP servers that talk to a service the upstream harness deploys beside the task container.
LOCAL_SERVICE_SERVERS = frozenset({"canvas", "emails", "k8s", "woocommerce"})
# Tasks on these servers create or reset fixed names in one external account, so two rollouts of the same
# task on one account set must not overlap.
SHARED_ACCOUNT_SERVERS = frozenset(
    {
        "canvas",
        "emails",
        "github",
        "google-cloud",
        "google_calendar",
        "google_forms",
        "google_sheet",
        "huggingface",
        "k8s",
        "notion",
        "snowflake",
        "wandb",
        "woocommerce",
    }
)


def render_system_prompt(template: str, *, launch_time: str, aliases: dict[str, str]) -> str:
    """The upstream harness's system prompt: its placeholders filled in and tool names as the model sees them."""
    prompt = template.replace("!!<<<<||||current_working_dir||||>>>>!!", AGENT_WORKSPACE)
    prompt = prompt.replace("!!<<<<||||workspace_dir||||>>>>!!", AGENT_WORKSPACE)
    prompt = prompt.replace("!!<<<<||||workspace_dir_rela||||>>>>!!", ".")
    prompt = prompt.replace("!!<<<<||||time||||>>>>!!", launch_time) + SINGLE_TURN_SUFFIX
    for raw_name in sorted(aliases, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(raw_name)}(?![A-Za-z0-9_-])"
        prompt = re.sub(pattern, lambda _: aliases[raw_name], prompt)
    return prompt


def account_lock(task: str, servers: list[str], conflict_groups: list[list[str]]) -> str | None:
    """The lock a task's rollouts share: its upstream conflict group, or itself when it changes an account."""
    for group in conflict_groups:
        if task in group:
            return "+".join(sorted(group))
    return task if SHARED_ACCOUNT_SERVERS & set(servers) else None


def build_row(
    task_dir: Path,
    catalog: dict[str, Any],
    *,
    launch_time: str,
    conflict_groups: list[list[str]],
    include_local_service_tasks: bool = False,
    checkout_commit: str | None = PINNED_COMMIT,
) -> dict[str, Any] | str:
    """One task's row, or the reason it cannot be prepared."""
    task = task_dir.name
    config = json.loads((task_dir / "task_config.json").read_text())
    # The checkout's harness skips a server name it has no configuration for, with a warning. The catalog names
    # every configured server, under "servers" or under "errors".
    configured = set(catalog["servers"]) | set(catalog.get("errors") or {})
    servers = [name for name in config.get("needed_mcp_servers") or [] if name in configured]
    local_tools = [name for name in config.get("needed_local_tools") or [] if name not in CONTEXT_TOOLS]
    local_services = sorted(LOCAL_SERVICE_SERVERS & set(servers))
    if local_services and not include_local_service_tasks:
        return f"needs the local services of {local_services}"
    unavailable = sorted(set(servers) - set(catalog["servers"]))
    if unavailable:
        return f"the tool catalog has no tools for {unavailable}"
    unknown = sorted(set(local_tools) - set(catalog["local_tools"]))
    if unknown:
        return f"the tool catalog has no local tools {unknown}"
    entries = [tool for server in servers for tool in catalog["servers"][server]]
    entries += [tool for name in local_tools for tool in catalog["local_tools"][name]]
    names = [tool["name"] for tool in entries]
    if len(set(names)) != len(names):
        return f"duplicate tool names {sorted({name for name in names if names.count(name) > 1})}"
    tools = [
        {
            "type": "function",
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            "strict": False,
        }
        for tool in entries
    ]
    system_prompt = render_system_prompt(
        (task_dir / "docs" / "agent_system_prompt.md").read_text(encoding="utf-8"),
        launch_time=launch_time,
        aliases=catalog.get("local_tool_aliases", {}),
    )
    return {
        "task_id": task,
        "responses_create_params": {
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": (task_dir / "docs" / "task.md").read_text(encoding="utf-8")},
            ],
            "tools": tools,
            "parallel_tool_calls": True,
        },
        "verifier_metadata": {
            "task_id": task,
            "tools": names,
            "mcp_servers": servers,
            "local_tools": local_tools,
            "local_services": local_services,
            "account_lock": account_lock(task, servers, conflict_groups),
            "checkout_commit": checkout_commit,
        },
    }


def prepare(
    checkout: str | Path | None = None,
    catalog_path: str | Path | None = None,
    output: Path = OUTPUT_FPATH,
    tasks_file: str | Path | None = None,
    include_local_service_tasks: bool | None = None,
    allow_other_commit: bool | None = None,
) -> Path:
    checkout = checkout or os.environ.get("TOOLATHLON_CHECKOUT") or clone_pinned_commit()
    if allow_other_commit is None:
        allow_other_commit = os.environ.get("TOOLATHLON_ALLOW_OTHER_COMMIT") == "1"
    commit = head_commit(Path(checkout).expanduser())
    if commit != PINNED_COMMIT and not allow_other_commit:
        raise SystemExit(
            f"{checkout} is at commit {commit or 'unknown'}, not the pinned {PINNED_COMMIT}; check that commit out, "
            "or set TOOLATHLON_ALLOW_OTHER_COMMIT=1 to prepare rows whose scores are not comparable"
        )
    collection = Path(checkout).expanduser() / "tasks" / TASK_COLLECTION
    task_dirs = sorted(path.parent for path in collection.glob("*/task_config.json"))
    if len(task_dirs) != EXPECTED_TASKS:
        raise SystemExit(
            f"expected {EXPECTED_TASKS} tasks in {collection} at commit {PINNED_COMMIT}, got {len(task_dirs)}"
        )
    catalog_path = Path(catalog_path or os.environ.get("TOOLATHLON_TOOL_CATALOG") or DEFAULT_CATALOG)
    if not catalog_path.is_file():
        raise SystemExit(
            f"no tool catalog at {catalog_path}; capture it from the task image with "
            "resources_servers/toolathlon_verified/export_tool_catalog.py"
        )
    catalog = json.loads(catalog_path.read_text())
    if catalog.get("checkout_commit") != commit and not allow_other_commit:
        raise SystemExit(
            f"the tool catalog {catalog_path} was captured at commit {catalog.get('checkout_commit') or 'unknown'}, "
            f"not at the checkout's {commit}; capture it again with export_tool_catalog.py"
        )
    tasks_file = tasks_file or os.environ.get("TOOLATHLON_TASKS")
    selected = None
    if tasks_file:
        lines = (line.strip() for line in Path(tasks_file).read_text().splitlines())
        selected = {line for line in lines if line and not line.startswith("#")}
        unknown = sorted(selected - {path.name for path in task_dirs})
        if unknown:
            raise SystemExit(f"{tasks_file} names tasks the checkout does not have: {unknown}")
    conflict_file = collection / "task_conflict.json"
    conflict_groups = json.loads(conflict_file.read_text())["conflict_groups"] if conflict_file.is_file() else []
    if include_local_service_tasks is None:
        include_local_service_tasks = os.environ.get("TOOLATHLON_INCLUDE_LOCAL_SERVICE_TASKS") == "1"
    launch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S %A")

    rows, left_out = [], {}
    for task_dir in task_dirs:
        if selected is not None and task_dir.name not in selected:
            continue
        row = build_row(
            task_dir,
            catalog,
            launch_time=launch_time,
            conflict_groups=conflict_groups,
            include_local_service_tasks=include_local_service_tasks,
            checkout_commit=commit,
        )
        if isinstance(row, str):
            left_out[task_dir.name] = row
        else:
            rows.append(row)
    if not rows:
        raise SystemExit(f"no task could be prepared; reasons: {left_out}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as output_stream:
        for row in rows:
            output_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Gym keeps dataset statistics beside the rows and refuses to run when they describe other rows.
    for stale in (f"{output.stem}_metrics.json", f"{output.stem}_metrics_conflict.json"):
        output.with_name(stale).unlink(missing_ok=True)
    print(f"wrote {len(rows)} of {len(task_dirs)} tasks to {output}")
    for task, reason in left_out.items():
        print(f"left out {task}: {reason}")
    return output


if __name__ == "__main__":
    prepare()
