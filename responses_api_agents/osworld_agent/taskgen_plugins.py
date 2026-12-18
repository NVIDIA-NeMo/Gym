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
"""Evaluator plugins that an OSWorld task carries in its own config.

Generated tasks (cua-research/taskgen, e.g. from VeriGen) often judge with getters and metrics that OSWorld does
not ship. taskgen lowers them into the task config as one self-contained block::

    "taskgen_plugins": {
        "schema": "taskgen-plugins/1",
        "getters": ["<type>", ...],          # getter types, looked up as get_<type>
        "metrics": ["<function>", ...],      # metric function names
        "modules": {"getters": "<python source>", "metrics": "<python source>"},
        "sha256": "<plugin_digest(modules)>"
    }

DesktopEnv resolves ``evaluator.func`` and getter types by name on ``desktop_env.evaluators.metrics`` and
``desktop_env.evaluators.getters`` when ``reset()`` reads the task, so the declared functions are set on those
modules first. Built-in OSWorld functions are never replaced. DesktopEnv ignores the extra config key.
"""

from __future__ import annotations

import hashlib
import json
import types
from typing import Any, Dict, List, Mapping


SCHEMA = "taskgen-plugins/1"
_REGISTERED: Dict[tuple[types.ModuleType, str], str] = {}  # module/name -> plugin digest within this task
_INSTALLED: List[tuple[types.ModuleType, str, object]] = []


class TaskPluginError(ValueError):
    """The task's evaluator plugin block is malformed, tampered with, or cannot be used here."""


def plugin_digest(modules: Mapping[str, str]) -> str:
    canonical = json.dumps(dict(modules), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def register_task_plugins(task_config: Mapping[str, Any], *, remote: bool = False) -> List[str]:
    """Install one task's functions; the caller must clear them in its task-level finally block."""

    block = task_config.get("taskgen_plugins")
    if not block:
        return []
    if remote:
        raise TaskPluginError(
            "task carries evaluator plugins, which the remote Resources Server path cannot load yet; "
            "run it with the in-process environment"
        )
    if not isinstance(block, Mapping) or block.get("schema") != SCHEMA:
        raise TaskPluginError(f"taskgen_plugins must be a {SCHEMA} object")
    modules = block.get("modules") or {}
    if not isinstance(modules, Mapping) or set(modules) - {"getters", "metrics"}:
        raise TaskPluginError("taskgen_plugins.modules may only hold 'getters' and 'metrics' sources")
    digest = plugin_digest(modules)
    if digest != block.get("sha256"):
        raise TaskPluginError("taskgen_plugins.sha256 does not match its modules")

    from desktop_env.evaluators import getters as getter_module
    from desktop_env.evaluators import metrics as metric_module

    task_id = str(task_config.get("id") or "task")
    registered: List[str] = []
    for kind, target, prefix in (("getters", getter_module, "get_"), ("metrics", metric_module, "")):
        names = [prefix + str(name) for name in block.get(kind) or []]
        if not names:
            continue
        source = modules.get(kind)
        if not source:
            raise TaskPluginError(f"taskgen_plugins declares {kind} {names} but has no {kind} source")
        namespace = types.ModuleType(f"taskgen_plugin_{kind}_{digest[:12]}")
        exec(compile(source, f"<taskgen plugin {kind} of {task_id}>", "exec"), namespace.__dict__)  # noqa: S102
        for name in names:
            function = getattr(namespace, name, None)
            if not callable(function):
                raise TaskPluginError(f"taskgen plugin {kind} source does not define {name}")
            registry_key = (target, name)
            previous = _REGISTERED.get(registry_key)
            if previous is None and hasattr(target, name):
                raise TaskPluginError(f"taskgen plugin would replace OSWorld's own {name}")
            if previous is not None and previous != digest:
                raise TaskPluginError(f"taskgen plugin {name} is already registered from a different plugin")
            setattr(target, name, function)
            _REGISTERED[registry_key] = digest
            _INSTALLED.append((target, name, function))
            registered.append(name)
    return registered


def clear_task_plugins() -> None:
    """Undo this task's registrations before a Ray worker runs another task.

    Compare object identity rather than ``__module__``: declared callables may
    be aliases or partials. Do not delete built-ins or later replacements.
    This also clears functions installed before registration raised.
    """

    for target, name, function in reversed(_INSTALLED):
        if getattr(target, name, None) is function:
            delattr(target, name)
    _INSTALLED.clear()
    _REGISTERED.clear()
