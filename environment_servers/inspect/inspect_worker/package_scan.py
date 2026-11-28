# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Facts about an eval's package read from its files and metadata, without importing or running any of it.

Two questions are answered here. Which extra of its distribution an eval declares for itself (a distribution
often names one extra per eval folder), so the worker environment can hold it. And which modules the eval's own
source imports that the environment lacks, including imports inside functions, which a task that loads cleanly
only reaches after every model call has been made.

Standard library only: it runs in a worker environment and in Gym's own Python.
"""

import ast
import importlib.metadata
import importlib.util
import json
import operator
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any


def package_dir(package: str) -> Path | None:
    """The folder of an installed top-level package; finding it does not import the package."""
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return None
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    return Path(locations[0]) if locations else None


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    return target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return None


def find_task_file(root: Path, task_name: str) -> Path | None:
    """The file under ``root`` that defines the task: a function with that name, or registered under that name,
    decorated with ``@task``."""
    for path in sorted(root.rglob("*.py")):
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if _decorator_name(decorator) != "task":
                    continue
                named = next(
                    (
                        keyword.value.value
                        for keyword in getattr(decorator, "keywords", [])
                        if keyword.arg == "name" and isinstance(keyword.value, ast.Constant)
                    ),
                    None,
                )
                if task_name in (node.name, named):
                    return path
    return None


def eval_folder(root: Path, task_file: Path) -> Path:
    """The eval's own folder: the first folder under the package that holds the task's file, or the file itself
    when it sits in the package's top folder."""
    parts = task_file.relative_to(root).parts
    return root / parts[0] if len(parts) > 1 else task_file


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def declared_extra(package: str, task_name: str, *, task_file: Path | None = None) -> dict[str, Any]:
    """The extra the package's distribution declares under the name of the task's eval folder, if it does.

    Returns ``distribution`` and ``extra``; either is ``None`` when there is nothing to install. Only metadata and
    source text are read. ``task_file`` is the file that defines the task when the caller has found it already.
    """
    found: dict[str, Any] = {"distribution": None, "extra": None}
    names = importlib.metadata.packages_distributions().get(package) or []
    root = package_dir(package)
    if not names or root is None:
        return found
    found["distribution"] = names[0]
    extras = {
        _normalized(extra): extra
        for extra in importlib.metadata.distribution(names[0]).metadata.get_all("Provides-Extra") or []
    }
    task_file = task_file or find_task_file(root, task_name)
    candidates = [task_name]
    if task_file is not None:
        candidates.insert(0, eval_folder(root, task_file).stem)
    for candidate in candidates:
        if _normalized(candidate) in extras:
            found["extra"] = extras[_normalized(candidate)]
            break
    return found


# Labels a distribution uses for its source repository among its project URLs, most specific first.
_SOURCE_LABELS = ("source code", "source", "repository", "code", "homepage", "home")


def _source_url(distribution: importlib.metadata.Distribution) -> str | None:
    """The distribution's source repository, from its own metadata; ``None`` when it names none."""
    urls: dict[str, str] = {}
    for entry in distribution.metadata.get_all("Project-URL") or []:
        label, _, url = entry.partition(",")
        urls.setdefault(label.strip().lower(), url.strip())
    home = distribution.metadata.get("Home-page")
    if home:
        urls.setdefault("homepage", home.strip())
    for label in _SOURCE_LABELS:
        url = urls.get(label, "")
        if re.fullmatch(r"https://[A-Za-z0-9.-]+/[A-Za-z0-9._/-]+", url):
            return url.removesuffix("/").removesuffix(".git")
    return None


def isolated_package(package: str, task_name: str, *, task_file: Path | None = None) -> dict[str, Any]:
    """Whether the task's eval is marked as isolated by its own package, and what is needed to install its package.

    An isolated eval ships in the distribution without its dependencies; they are declared by a package of the
    eval's own in the source repository, under ``packages/<eval folder>``. The marker is ``isolated: true`` in the
    ``eval.yaml`` of the eval's folder. ``installed`` says whether that package is in this environment: a
    distribution installed from that folder of a repository, or one named ``<distribution>-<eval folder>``.
    Only metadata and files are read. ``task_file`` is the file that defines the task when the caller has found it
    already.
    """
    found: dict[str, Any] = {
        "isolated": False,
        "eval": None,
        "distribution": None,
        "version": None,
        "source_url": None,
        "installed": False,
    }
    names = importlib.metadata.packages_distributions().get(package) or []
    root = package_dir(package)
    if task_file is None and root is not None:
        task_file = find_task_file(root, task_name)
    if not names or root is None or task_file is None:
        return found
    folder = eval_folder(root, task_file)
    marker = folder / "eval.yaml"
    if not folder.is_dir() or not marker.is_file():
        return found
    text = marker.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"(?mi)^isolated:\s*true\s*(#.*)?$", text):
        return found
    distribution = importlib.metadata.distribution(names[0])
    found.update(
        isolated=True,
        eval=folder.name,
        distribution=names[0],
        version=distribution.version,
        source_url=_source_url(distribution),
    )
    subdirectory = f"packages/{folder.name}"
    conventional = _normalized(f"{names[0]}-{folder.name}")
    for other in importlib.metadata.distributions():
        name = other.metadata.get("Name") or ""
        direct = other.read_text("direct_url.json")
        try:
            origin = json.loads(direct) if direct else None
        except ValueError:
            origin = None
        # Another distribution's file, which may hold anything.
        where = origin.get("subdirectory") if isinstance(origin, dict) else None
        if _normalized(name) == conventional or (where if isinstance(where, str) else "").strip("/") == subdirectory:
            found["installed"] = True
            break
    return found


_IMPORT_ERRORS = ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")


def _is_optional(handlers: list[ast.ExceptHandler]) -> bool:
    """Whether a ``try`` makes the imports in its body optional: a handler catches a failed import and goes on.

    A handler that ends in ``raise`` (with a hint to install the package, say) leaves the module required.
    """
    catching = []
    for handler in handlers:
        types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        if handler.type is None or any(
            getattr(item, "id", getattr(item, "attr", "")) in _IMPORT_ERRORS for item in types
        ):
            catching.append(handler)
    return any(not (handler.body and isinstance(handler.body[-1], ast.Raise)) for handler in catching)


def _names(test: ast.expr) -> set[str]:
    """Dotted names a condition reads, such as ``sys.platform`` or ``__name__``."""
    found = set()
    for node in ast.walk(test):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            found.add(f"{node.value.id}.{node.attr}")
        elif isinstance(node, ast.Name):
            found.add(node.id)
    return found


def _operating_system_value(node: ast.expr) -> str | None:
    """This machine's value of ``sys.platform``, ``os.name`` or ``platform.system()`` when ``node`` reads one."""
    called = isinstance(node, ast.Call) and not node.args and not node.keywords
    target = node.func if called else node
    if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)):
        return None
    name = f"{target.value.id}.{target.attr}"
    if called:
        return platform.system() if name == "platform.system" else None
    return {"sys.platform": sys.platform, "os.name": os.name}.get(name)


def _strings(node: ast.expr) -> list[str] | None:
    """The string, or the strings of a tuple, list or set, that ``node`` spells out; ``None`` for anything else."""
    items = node.elts if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else [node]
    if all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in items):
        return [item.value for item in items]
    return None


def _version_guard(test: ast.Compare) -> bool | None:
    """Whether ``sys.version_info`` compared with a tuple of numbers holds for this Python; ``None`` for any other
    comparison."""
    left, right = test.left, test.comparators[0]
    reads_version = (
        isinstance(left, ast.Attribute)
        and left.attr == "version_info"
        and isinstance(left.value, ast.Name)
        and left.value.id == "sys"
    )
    if not reads_version or not isinstance(right, ast.Tuple):
        return None
    if not all(isinstance(item, ast.Constant) and type(item.value) is int for item in right.elts):
        return None
    wanted = tuple(item.value for item in right.elts)
    compare = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}.get(
        type(test.ops[0])
    )
    return None if compare is None else compare(tuple(sys.version_info), wanted)


def _operating_system_guard(test: ast.expr) -> bool | None:
    """Whether a condition on the operating system or the Python version holds on this machine; ``None`` when it
    cannot be told.

    Told: ``sys.platform``, ``os.name`` or ``platform.system()`` compared with ``==``, ``!=``, ``in`` or ``not in``
    to strings spelled out in the source, ``.startswith()`` of such strings, ``sys.version_info`` compared with
    ``<``, ``<=``, ``>`` or ``>=`` to a tuple of numbers, and those joined by ``not``, ``and``
    and ``or``. Anything else is not: a name bound elsewhere, a mix with another condition, a chained comparison.
    """
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _operating_system_guard(test.operand)
        return None if inner is None else not inner
    if isinstance(test, ast.BoolOp):
        parts = [_operating_system_guard(value) for value in test.values]
        if any(part is None for part in parts):
            return None
        return all(parts) if isinstance(test.op, ast.And) else any(parts)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        version = _version_guard(test)
        if version is not None:
            return version
        value, expected = _operating_system_value(test.left), _strings(test.comparators[0])
        operator, compared = test.ops[0], test.comparators[0]
        if value is None or expected is None:
            return None
        if isinstance(operator, (ast.Eq, ast.NotEq)) and isinstance(compared, ast.Constant):
            return (value == expected[0]) == isinstance(operator, ast.Eq)
        if isinstance(operator, (ast.In, ast.NotIn)) and not isinstance(compared, ast.Constant):
            return (value in expected) == isinstance(operator, ast.In)
        return None
    if (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == "startswith"
        and len(test.args) == 1
        and not test.keywords
        and not isinstance(test.args[0], (ast.List, ast.Set))
    ):
        value, prefixes = _operating_system_value(test.func.value), _strings(test.args[0])
        if value is not None and prefixes is not None:
            return value.startswith(tuple(prefixes))
    return None


def _is_skipped_condition(test: ast.expr) -> bool:
    """Whether an ``if`` guards code a run on this machine may never reach, so its imports are not required:
    type-checking only, the module run as a script, or a condition on the operating system that
    ``_operating_system_guard`` cannot tell."""
    names = _names(test)
    return bool(
        names
        & {
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
            "sys.platform",
            "os.name",
            "platform.system",
            "__name__",
        }
    )


def imported_modules(path: Path) -> set[str]:
    """Top-level modules the file imports anywhere, inside functions too.

    Under an ``if`` on the operating system (``sys.platform``, ``os.name``, ``platform.system()``) that compares it
    with strings, the branch that runs on this machine is read and the other is left out. Also left out: imports
    in a ``try`` that catches a failed import and goes on, relative imports, and both branches of an ``if`` on
    ``TYPE_CHECKING``, on ``__name__``, or on the operating system in a form that cannot be told from the source.
    A module reported as missing stops the run, so an import that may never run is not reported.
    """
    tree = _parse(path)
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
        elif isinstance(node, ast.Try) and _is_optional(node.handlers):
            # The body's imports may fail by design; the handlers and what follows are still read.
            for child in [*node.handlers, *node.orelse, *node.finalbody]:
                visit(child)
            return
        elif isinstance(node, ast.If):
            holds = _operating_system_guard(node.test)
            if holds is not None:
                # Only the branch this machine runs; an ``elif`` is an ``if`` in the other branch.
                for child in node.body if holds else node.orelse:
                    visit(child)
                return
            if _is_skipped_condition(node.test):
                # Neither branch is certain to run here.
                return
        for child in ast.iter_child_nodes(node):
            visit(child)

    if tree is not None:
        visit(tree)
    return found


def is_available(module: str) -> bool:
    """Whether a top-level module can be found, without importing it."""
    if module in sys.builtin_module_names or module in sys.modules:
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def eval_source_files(spec: dict[str, Any], task_file: Path | None = None) -> list[Path]:
    """The eval's own source files that the loaded task uses.

    ``task_file`` is the file that defines the task when the caller knows it (from the loaded task function);
    without it a package is searched for the task by reading its files.

    For a task of a package: the files of the eval's folder that are imported once the task has loaded. A module
    of the folder that the task never imports is left out, so an optional script beside it is not read. For a
    task defined in a file: that file, and the imported files beside it.
    """
    if spec.get("kind") == "package":
        root = package_dir(str(spec.get("package") or ""))
        if root is None:
            return []
        if task_file is None or root.resolve() not in task_file.resolve().parents:
            # Not known, or not a file of this package (a wrapper's module, say): search the package for it.
            task_file = find_task_file(root, str(spec.get("name") or ""))
        if task_file is None:
            return []
        root, task_file = root.resolve(), task_file.resolve()
        folder = eval_folder(root, task_file)
        always = [task_file]
        recursive = True
    else:
        task_file = Path(str(spec.get("file") or "")).resolve()
        folder = task_file.parent
        always = [task_file]
        recursive = False
    if folder.is_file():
        return always
    loaded = []
    for module in list(sys.modules.values()):
        origin = getattr(module, "__file__", None)
        if not origin or not origin.endswith(".py"):
            continue
        path = Path(origin).resolve()
        # A file task's folder may hold a whole project, a virtual environment included: only its own files count.
        if path.parent == folder.resolve() or (recursive and folder.resolve() in path.parents):
            loaded.append(path)
    return sorted({*always, *loaded})


def missing_modules(files: list[Path], *, siblings_importable: bool = False) -> list[str]:
    """Top-level modules the files import that the environment does not have.

    ``siblings_importable`` is for a task defined in a file: its folder is on the import path while it loads, so a
    module or package beside the importing file counts as there, even one it imports only inside a function and
    has not loaded yet. Inside a package an absolute import never finds a file beside the importer: an eval file
    named like a third-party package it imports does not stand in for that package.
    """
    missing: set[str] = set()
    for path in files:
        for module in imported_modules(path):
            if is_available(module):
                continue
            beside = path.parent / f"{module}.py", path.parent / module / "__init__.py"
            if siblings_importable and any(candidate.is_file() for candidate in beside):
                continue
            missing.add(module)
    return sorted(missing)
