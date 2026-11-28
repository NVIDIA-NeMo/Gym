# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load an Inspect task in a worker, list its samples, and hash them.

Runs in the worker process only: it imports ``inspect_ai`` and the eval package, which run that package's code.
"""

import fnmatch
import hashlib
import importlib.metadata
import json
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class TaskLoadError(Exception):
    """The task could not be loaded or its samples could not be listed; ``code`` names the pre-run check reason."""

    def __init__(self, code: str, message: str, fix: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.fix = fix


# Set by Gym to a folder every worker on this machine shares. Unset: loads are not serialized.
LOAD_LOCK_DIR_ENV = "NEMO_GYM_INSPECT_LOAD_LOCK_DIR"


@contextmanager
def task_load_lock(
    spec: dict[str, Any],
    *,
    on_wait: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Hold this machine's lock for loading the task ``spec`` names, so workers load one task one at a time.

    ``inspect eval`` loads a task once, in one process. Gym loads it in every worker, and workers start together.
    An eval whose loader writes to a cache folder the workers share (a download, a file it rewrites on every
    load) is not written for that: a worker can read the file while another is rewriting it. Workers of
    different tasks do not wait for each other, and task arguments do not matter: one eval's loader writes the
    same files whatever its arguments.

    ``on_wait`` is called when another worker holds the lock, so the wait is not counted as this worker's own
    start-up time. A lock that cannot be opened (a folder this user cannot write to) is not the task's fault:
    the load goes on without it.
    """
    folder = os.environ.get(LOAD_LOCK_DIR_ENV)
    try:
        import fcntl
    except ImportError:
        fcntl = None
    held = None
    if folder and fcntl is not None:
        source = spec.get("package") if spec.get("kind") == "package" else spec.get("file")
        key = hashlib.sha256(f"{spec.get('kind')}:{source}:{spec.get('name')}".encode()).hexdigest()[:16]
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
            held = open(Path(folder) / f"{key}.lock", "w")
        except OSError as error:
            print(f"Loading without the task load lock: {error}", file=sys.stderr)
    if held is None:
        yield
        return
    with held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if on_wait is not None:
                on_wait()
            fcntl.flock(held, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(held, fcntl.LOCK_UN)


def import_task_package(spec: dict[str, Any], *, seed: int | None = None) -> None:
    """Import the code of the package that registers the task, before the task itself is loaded.

    Importing an eval package takes seconds and touches nothing workers share, so workers do it side by side and
    hold the load lock only while the task's own loader runs. The random number generators are seeded first, as
    they are for the load: a package that draws random numbers when it is imported builds the same samples in
    every worker. A package that cannot be imported is reported by the load that follows, not here.
    """
    if spec.get("kind") != "package":
        return
    seed_generators(DEFAULT_LOAD_SEED if seed is None else seed)
    try:
        from inspect_ai._util.entrypoints import ensure_entry_points

        ensure_entry_points(spec["package"])
    except Exception:
        pass


# The seed the random number generators get before a task is loaded, unless the run names another.
DEFAULT_LOAD_SEED = 0


def seed_generators(seed: int) -> None:
    """Seed the generators eval code commonly draws from while it builds its samples: Python's and NumPy's.

    Some evals shuffle without a seed when they load, and some derive sample ids from the shuffled text. An
    `inspect eval` run then sees different samples every time. Gym loads a task once to prepare its rows and again in every
    worker, so each load must produce the same samples: every load starts from the same seed.
    """
    import importlib.util
    import random

    random.seed(seed)
    if importlib.util.find_spec("numpy") is not None:
        import numpy

        numpy.random.seed(seed)


def reseed_from_entropy() -> None:
    """Give the generators ``seed_generators`` fixed a fresh state from the operating system.

    The load seed fixes how a task builds its samples, nothing else. Left in place it would make every worker draw
    the same numbers at run time: a solver that shuffles options, a scorer that samples. `inspect eval` draws
    those independently, so the worker reseeds once the task has loaded and again before each sample.
    """
    import random

    random.seed()
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy.random.seed()


def load_task(spec: dict[str, Any], *, seed: int = DEFAULT_LOAD_SEED) -> Any:
    """Instantiate the task that ``spec`` names (``kind`` ``package`` or ``file``) with its task arguments, after
    seeding the random number generators with ``seed``."""
    args = dict(spec.get("task_args") or {})
    seed_generators(seed)
    try:
        if spec["kind"] == "package":
            # Inspect's own creation function, which takes the task arguments as one dict. The public
            # ``registry_create`` takes them as keywords beside its own ``type`` and ``name`` parameters, so a
            # task argument with either name never reaches the task.
            from inspect_ai._util.registry import create_registry_object

            return create_registry_object("task", f"{spec['package']}/{spec['name']}", args)
        # A task file has no public loader that returns the Task object, so this uses Inspect's own.
        from inspect_ai._eval.loader import load_tasks

        tasks = load_tasks([f"{spec['file']}@{spec['name']}"], args)
        if len(tasks) != 1:
            raise TaskLoadError("task_not_found", f"{spec['file']} defines no task named {spec['name']!r}")
        return tasks[0]
    except TaskLoadError:
        raise
    except Exception as error:
        raise load_failure(error) from error


# Class-name fragments of errors that come from a network, a remote service or a download cut short, and may clear
# on another try.
_TRANSIENT_NAMES = (
    "Timeout",
    "Disconnected",
    "Payload",
    "MaxRetry",
    "ProxyError",
    "Connect",
    "HTTP",
    "Network",
    "Unavailable",
    "RateLimit",
    "Hub",
    "ReadError",
    "WriteError",
    "Protocol",
    "IncompleteRead",
    "JSONDecodeError",
    "BadZipFile",
)
# Failures of the local file system that repeat for every sample. Exact types only: libraries subclass them for
# errors of their own, such as a download that could not be made.
_PERMANENT_TYPES = (FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError)


def is_transient(error: BaseException) -> bool:
    """Whether a load failure is worth another try: the error, or a cause of it, is a network, remote-service or
    interrupted-download failure.

    An import error, a missing or unreadable file, a missing task or a bad argument fails the same way for every
    sample; a dataset download that timed out does not. The environment server bounds how often it tries again.
    """
    seen: BaseException | None = error
    while seen is not None:
        if isinstance(seen, (ImportError, SyntaxError)) or type(seen) in _PERMANENT_TYPES:
            return False
        if isinstance(seen, (OSError, TimeoutError)) or any(name in type(seen).__name__ for name in _TRANSIENT_NAMES):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def load_failure(error: BaseException) -> TaskLoadError:
    """The reason a task did not load: gated dataset, a failure that may clear, or one that will repeat."""
    gated = _gated_dataset(error)
    if gated is not None:
        return gated
    code = "task_load_transient" if is_transient(error) else "task_load_failed"
    return TaskLoadError(code, f"Could not load the task: {type(error).__name__}: {error}")


def _gated_dataset(error: BaseException) -> TaskLoadError | None:
    """The access-approval reason, when ``error`` (or a cause of it) says a dataset is gated or needs sign-in."""
    seen: BaseException | None = error
    while seen is not None:
        name = type(seen).__name__
        text = str(seen)
        if name in ("GatedRepoError", "DatasetNotFoundError") and (
            "gated" in text.lower() or name == "GatedRepoError"
        ):
            url = next((word.rstrip(".,") for word in text.split() if word.startswith("https://")), None)
            return TaskLoadError(
                "dataset_access_required",
                f"The task's dataset needs an access approval this account does not have: {text.splitlines()[0]}",
                f"Request access at {url or 'the dataset page on its hub'}, then set HF_TOKEN and prepare again.",
            )
        seen = seen.__cause__ or seen.__context__
    return None


def listable_samples(task: Any) -> list[Any]:
    """The task's samples, each with an id. A sample without one gets its 1-based position, as Inspect numbers it.

    Raises ``dataset_not_listable`` when the task produces its samples while it runs, so they cannot be listed.
    """
    if getattr(task, "sample_source", None) is not None:
        raise TaskLoadError(
            "dataset_not_listable",
            "The task generates its samples during the run, so they cannot be listed up front.",
            "Gym runs one listed sample per episode; this task is not supported.",
        )
    samples = list(task.dataset)
    for position, sample in enumerate(samples, start=1):
        if sample.id is None:
            sample.id = position
    seen: set[str] = set()
    for sample in samples:
        key = sample_key(sample.id)
        if key in seen:
            raise TaskLoadError("duplicate_sample_id", f"Two samples share the id {sample.id!r}")
        seen.add(key)
    return samples


def sample_key(sample_id: int | str) -> str:
    """One string per sample id, so the int ``1`` and the string ``"1"`` stay different samples."""
    return json.dumps(sample_id)


def escape_sample_id(sample_id: int | str) -> int | str:
    """The id as a pattern that matches only itself: Inspect selects samples by ``fnmatch`` on string ids."""
    if isinstance(sample_id, str):
        return "".join(f"[{char}]" if char in "*?[" else char for char in sample_id)
    return sample_id


def matches_only_itself(sample_id: str, others: list[str]) -> bool:
    """Whether the escaped id selects ``sample_id`` and none of ``others``; the worker's check of the escape."""
    pattern = str(escape_sample_id(sample_id))
    return fnmatch.fnmatchcase(sample_id, pattern) and not any(
        fnmatch.fnmatchcase(other, pattern) for other in others if other != sample_id
    )


def path_roots(task: Any) -> list[tuple[str, str]]:
    """Machine-local folders a sample may point into, longest first, each with the label that replaces it."""
    roots: list[tuple[str, str]] = []

    def add(label: str, path: str | os.PathLike[str] | None) -> None:
        if path:
            resolved = str(Path(path).expanduser().resolve())
            if resolved != os.sep:
                roots.append((label, resolved))

    add("inspect-evals-cache", os.environ.get("INSPECT_EVALS_CACHE_DIR"))
    add("inspect-cache", os.environ.get("INSPECT_CACHE_DIR"))
    add("hf-home", os.environ.get("HF_HOME"))
    add("xdg-cache", os.environ.get("XDG_CACHE_HOME"))
    add("xdg-data", os.environ.get("XDG_DATA_HOME"))
    for entry in sys.path:
        if entry.endswith(("site-packages", "dist-packages")):
            add("packages", entry)
    run_dir = getattr(task, "task_run_dir", None) or getattr(task, "_task_run_dir", None)
    add("task-dir", run_dir)
    add("home", Path.home())
    add("cwd", os.getcwd())
    return sorted(set(roots), key=lambda root: len(root[1]), reverse=True)


def _relative(value: Any, roots: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        for label, root in roots:
            if value.startswith(root + os.sep):
                return f"{{{label}}}/{value[len(root) + 1 :].replace(os.sep, '/')}"
        return value
    if isinstance(value, list):
        return [_relative(item, roots) for item in value]
    if isinstance(value, dict):
        return {key: _relative(item, roots) for key, item in value.items()}
    return value


def sample_hash(sample: Any, roots: list[tuple[str, str]]) -> str:
    """SHA-256 of the sample's canonical JSON: every field, without message ids, with local paths made relative.

    Message ids are random per process and never sent to a model. Paths into a package or cache folder differ by
    machine, so they are hashed relative to that folder and a row prepared on one machine runs on another.
    """
    dumped = sample.model_dump(mode="json")
    if isinstance(dumped.get("input"), list):
        for message in dumped["input"]:
            if isinstance(message, dict):
                message.pop("id", None)
    canonical = json.dumps(
        _relative(dumped, roots), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def package_version(spec: dict[str, Any]) -> str | None:
    """The installed version of the task's package; ``None`` for a task file."""
    if spec["kind"] != "package":
        return None
    for name in (spec["package"], spec["package"].replace("_", "-")):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def task_facts(task: Any, samples: list[Any]) -> dict[str, Any]:
    """What the pre-run check needs to know about a loaded task, as plain JSON."""
    epochs = getattr(task, "epochs", None) or 1
    sandboxed = task.sandbox is not None or any(
        sample.sandbox is not None or sample.files or sample.setup for sample in samples
    )
    # A role holds one model or a list of them; a list keeps every name, so each one is checked.
    roles: dict[str, str | list[str]] = {}
    for role, model in (getattr(task, "model_roles", None) or {}).items():
        roles[role] = [str(item) for item in model] if isinstance(model, (list, tuple)) else str(model)
    return {
        "name": task.name,
        "version": getattr(task, "version", None),
        "sample_count": len(samples),
        "epochs": int(epochs),
        "sandbox": bool(sandboxed),
        "model_roles": roles,
    }
