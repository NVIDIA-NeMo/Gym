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
"""Reading literal class flags, such as `ray_enabled`, from a server entrypoint's source without importing it."""

import ast
import warnings
from pathlib import Path


def _declared_class_flag(class_node: ast.ClassDef, name: str) -> bool | None:
    """The literal boolean assigned to `name` in a class body, annotated or not, or None when there is none."""
    for item in class_node.body:
        if isinstance(item, ast.Assign):
            targets = item.targets
        elif isinstance(item, ast.AnnAssign):
            targets = [item.target]
        else:
            continue
        if not any(isinstance(target, ast.Name) and target.id == name for target in targets):
            continue
        if isinstance(item.value, ast.Constant) and isinstance(item.value.value, bool):
            return item.value.value
    return None


def _parse_entrypoint(entrypoint_fpath: Path) -> ast.Module | None:
    try:
        source = entrypoint_fpath.read_text()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(source)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def _run_webserver_class_names(tree: ast.Module) -> set[str]:
    return {
        node.func.value.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run_webserver"
        and isinstance(node.func.value, ast.Name)
    }


def entrypoint_server_class_names(entrypoint_fpath: Path) -> set[str]:
    """The names of the classes an entrypoint calls `run_webserver()` on, read from source; empty if unreadable."""
    tree = _parse_entrypoint(entrypoint_fpath)
    return _run_webserver_class_names(tree) if tree is not None else set()


def entrypoint_class_flag(entrypoint_fpath: Path, name: str) -> bool | None:
    """The boolean class attribute `name` declared by the server an entrypoint starts, read from source.

    Gym settles some things before any server exists, and each server runs in its own venv, so this reads the
    source instead of importing it. It finds the classes the entrypoint calls `run_webserver()` on and checks
    their literal `name` declarations (`name = True` or `name: ClassVar[bool] = True` in the class body).

    Returns True when any of them declares True, False when all of them declare False, and None when that can't
    be settled from the source alone, such as an inherited declaration, a class imported from another module, or
    an unreadable entrypoint.
    """
    tree = _parse_entrypoint(entrypoint_fpath)
    if tree is None:
        return None

    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    invoked_class_names = _run_webserver_class_names(tree)
    if not invoked_class_names:
        return None
    declarations = [
        _declared_class_flag(classes[class_name], name) if class_name in classes else None
        for class_name in invoked_class_names
    ]
    if True in declarations:
        return True
    if all(declaration is False for declaration in declarations):
        return False
    return None


_NO_LITERAL = object()


def _literal_default(value: ast.expr | None) -> object:
    """The literal default of a field declaration's value (`= 3600`, `= None` or `= Field(default=3600, ...)`), or
    `_NO_LITERAL` when the source does not give one."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "Field":
        default = next((keyword.value for keyword in value.keywords if keyword.arg == "default"), None)
        if default is None and value.args:
            default = value.args[0]
        value = default
    if value is None:
        return _NO_LITERAL
    try:
        literal = ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return _NO_LITERAL
    return literal if literal is not Ellipsis else _NO_LITERAL


def _field_default(classes: dict[str, ast.ClassDef], class_name: str, field: str, seen: set[str]) -> object:
    """The literal default of `field` on `class_name` or the first base in this module that declares it."""
    if class_name in seen or class_name not in classes:
        return _NO_LITERAL
    seen.add(class_name)
    node = classes[class_name]
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == field:
            return _literal_default(item.value)
    for base in node.bases:
        if isinstance(base, ast.Name):
            default = _field_default(classes, base.id, field, seen)
            if default is not _NO_LITERAL:
                return default
    return _NO_LITERAL


def entrypoint_config_default(entrypoint_fpath: Path, field: str) -> tuple[bool, object]:
    """The default of config field `field` of the server an entrypoint starts, read from source: `(True, value)`, or
    `(False, None)` when the source does not settle it.

    The config class is the one the server class annotates (`config: AgentConfig`), searched with its bases defined
    in the same module. When that cannot be followed, one literal default shared by every class in the module that
    declares the field is taken.
    """
    tree = _parse_entrypoint(entrypoint_fpath)
    if tree is None:
        return False, None
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for server_name in _run_webserver_class_names(tree):
        server = classes.get(server_name)
        for item in server.body if server is not None else ():
            if (
                isinstance(item, ast.AnnAssign)
                and isinstance(item.target, ast.Name)
                and item.target.id == "config"
                and isinstance(item.annotation, ast.Name)
            ):
                default = _field_default(classes, item.annotation.id, field, set())
                if default is not _NO_LITERAL:
                    return True, default
    declared = {
        repr(default): default
        for node in classes.values()
        for item in node.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == field
        if (default := _literal_default(item.value)) is not _NO_LITERAL
    }
    if len(declared) == 1:
        return True, next(iter(declared.values()))
    return False, None
