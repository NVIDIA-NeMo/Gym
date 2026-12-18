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
"""Evaluator modules frozen with an RLVR task snapshot.

An RLVR snapshot (VeriGen/Astra task bundles) keeps each task's own getters and metrics
as files under ``<root>/<task_id>/{getters,metrics}/*.py``. The modules may import
task-local helpers relatively or by bare name, so they are loaded as files with their
directory on the import path. Every function they define is set on
``desktop_env.evaluators.getters`` / ``.metrics``, replacing a built-in of the same
name as the snapshot's own evaluator did. ``clear_frozen_evaluators`` undoes all of it
before a Ray worker runs another task. This uses process-wide import and evaluator state:
only one task may be active per process. Bare names share one cache across getters and
metrics; use relative imports when both roles have helpers with the same name.

Snapshot tasks may also set ``metadata.binary_final_reward``: only a full score counts
(``apply_task_reward_contract``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import numbers
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any


_MISSING = object()
_ATTRIBUTES: list[tuple[ModuleType, str, object]] = []
_PACKAGE_PATHS: list[tuple[ModuleType, list[str]]] = []
_SYS_PATH_ENTRIES: list[str] = []
_MODULE_ROOTS: set[str] = set()
_SHADOWED_MODULES: dict[str, ModuleType | None] = {}


def install_run_command_compat() -> None:
    """Give ``PythonController`` the ``run_command`` API frozen evaluators call.

    The pinned OSWorld controller only has specialized helpers such as
    ``execute_python_command``; snapshot evaluators use the older generic call. Both go
    through the guest's ``/execute``.
    """

    import requests
    from desktop_env.controllers.python import PythonController

    if callable(getattr(PythonController, "run_command", None)):
        return

    def run_command(self: Any, command: str | list[str], shell: bool = False, timeout: int = 120) -> dict[str, Any]:
        payload = {"command": command, "shell": shell}
        last_error = "unknown error"
        retry_times = max(1, int(getattr(self, "retry_times", 3)))
        retry_interval = float(getattr(self, "retry_interval", 5))
        for attempt in range(retry_times):
            try:
                response = requests.post(self.http_server + "/execute", json=payload, timeout=timeout)
                if response.status_code == 200:
                    result = response.json()
                    if isinstance(result, dict):
                        return result
                    last_error = f"guest returned non-object JSON: {result!r}"
                else:
                    last_error = f"guest execute returned HTTP {response.status_code}: {response.text[:500]}"
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except (TypeError, ValueError) as exc:
                last_error = f"invalid guest execute response: {exc}"
            if attempt + 1 < retry_times:
                time.sleep(retry_interval)
        return {"status": "error", "output": "", "error": last_error, "returncode": -1}

    PythonController.run_command = run_command


def _is_module_under(name: str, roots: set[str]) -> bool:
    # Include descendants so a cached package's children cannot bypass the task's package.
    while name:
        if name in roots:
            return True
        name = name.rpartition(".")[0]
    return False


def _shadow_task_helpers(role_root: Path, package: ModuleType) -> None:
    names = {path.stem for path in role_root.glob("*.py") if path.is_file() and path.name != "__init__.py"}
    names.update(path.parent.name for path in role_root.glob("*/__init__.py") if path.is_file())
    roots = names | {f"{package.__name__}.{name}" for name in names}
    new_roots = roots - _MODULE_ROOTS
    for name in list(sys.modules):
        if _is_module_under(name, new_roots):
            _SHADOWED_MODULES[name] = sys.modules.pop(name)
    _MODULE_ROOTS.update(new_roots)
    # ``from . import helper`` can resolve via the package attribute without checking sys.modules.
    for name in names:
        _ATTRIBUTES.append((package, name, vars(package).pop(name, _MISSING)))


def _load_module(path: Path, package: ModuleType, task_id: str) -> list[str]:
    module_name = f"{package.__name__}._rlvr_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{task_id}: cannot load evaluator module {path}")
    module = importlib.util.module_from_spec(spec)
    if module_name in sys.modules:
        _SHADOWED_MODULES[module_name] = sys.modules[module_name]
    sys.modules[module_name] = module
    _MODULE_ROOTS.add(module_name)
    spec.loader.exec_module(module)
    exported = []
    for name, value in vars(module).items():
        if callable(value) and getattr(value, "__module__", None) == module_name:
            _ATTRIBUTES.append((package, name, getattr(package, name, _MISSING)))
            setattr(package, name, value)
            exported.append(name)
    if not exported:
        raise ImportError(f"{task_id}: {path} exports no evaluator functions")
    return exported


def register_frozen_evaluators(task_config: Mapping[str, Any], root: str) -> list[str]:
    """Install one task's frozen evaluators, rolling back partial registration on failure."""

    task_id = task_config.get("id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("RLVR task has no non-empty id")
    functions_root = Path(root).resolve()
    task_root = (functions_root / task_id).resolve()
    if not task_root.is_relative_to(functions_root):
        raise ValueError(f"frozen evaluator path escapes its root: {task_root}")
    if not functions_root.is_dir():
        raise FileNotFoundError(f"frozen_evaluator_root is not a directory: {functions_root}")
    if not task_root.is_dir():
        return []

    from desktop_env.evaluators import getters, metrics

    install_run_command_compat()
    packages = {"getters": getters, "metrics": metrics}
    loaded: list[str] = []
    try:
        for role, package in packages.items():
            role_root = task_root / role
            _shadow_task_helpers(role_root, package)
            original_path = package.__path__
            _PACKAGE_PATHS.append((package, original_path))
            package.__path__ = [str(role_root), *original_path]
            sys.path.insert(0, str(role_root))
            _SYS_PATH_ENTRIES.append(str(role_root))
            # Task bundles may carry validation scripts next to the evaluators.
            paths = sorted(
                path
                for path in role_root.glob("*.py")
                if path.name != "__init__.py" and not path.name.startswith("selftest_")
            )
            for path in paths:
                loaded.extend(f"{role}:{name}" for name in _load_module(path, package, task_id))
        if not loaded:
            raise FileNotFoundError(f"{task_id}: frozen evaluator modules not found")

        metadata = task_config.get("metadata")
        routes = metadata.get("evaluator_routes") if isinstance(metadata, Mapping) else None
        for record in routes if isinstance(routes, list) else []:
            route = record.get("route") if isinstance(record, Mapping) else None
            if not isinstance(route, str) or ":" not in route:
                raise ValueError(f"{task_id}: invalid frozen evaluator route record")
            role, symbol = route.split(":", 1)
            package = packages.get(role)
            if package is None or not callable(getattr(package, symbol, None)):
                raise ImportError(f"{task_id}: selected evaluator route was not loaded: {route}")
    except BaseException:
        clear_frozen_evaluators()
        raise
    return loaded


def clear_frozen_evaluators() -> None:
    """Restore the evaluator packages, import path and module cache; safe to call repeatedly."""

    for package, name, previous in reversed(_ATTRIBUTES):
        if previous is _MISSING:
            if hasattr(package, name):
                delattr(package, name)
        else:
            setattr(package, name, previous)
    for package, path in reversed(_PACKAGE_PATHS):
        package.__path__ = path
    for entry in _SYS_PATH_ENTRIES:
        if entry in sys.path:
            sys.path.remove(entry)
    if _MODULE_ROOTS:
        for name in list(sys.modules):
            if _is_module_under(name, _MODULE_ROOTS):
                sys.modules.pop(name, None)
        sys.modules.update(_SHADOWED_MODULES)
    _ATTRIBUTES.clear()
    _PACKAGE_PATHS.clear()
    _SYS_PATH_ENTRIES.clear()
    _MODULE_ROOTS.clear()
    _SHADOWED_MODULES.clear()


def apply_task_reward_contract(task_config: Mapping[str, Any], score: Any) -> float:
    """Map a score to 1.0 or 0.0 for tasks whose metadata sets ``binary_final_reward``."""

    metadata = task_config.get("metadata")
    if not (isinstance(metadata, Mapping) and metadata.get("binary_final_reward") is True):
        return float(score)
    if not isinstance(score, numbers.Real):
        raise TypeError("binary evaluator must return a real scalar score")
    value = float(score)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("binary evaluator score must be finite and in [0, 1]")
    return float(value == 1.0)
