# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Inspect worker: the one process that imports ``inspect_ai`` and an eval's code.

Gym starts it, to prepare a task, as ``python -m inspect_worker <command>`` and talks to
it in JSON lines: settings and commands on stdin, messages on stdout. Everything else the process prints goes to
stderr. Commands:

- ``check``: the part of the pre-run check that needs no ``inspect_ai``: where the worker runs and whether the
  task's package is trusted. Run before anything is installed for the task.
- ``prepare``: load the task, run the pre-run check, write one line per sample (id and hash) to a file.
"""

import json
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from . import precheck
from .precheck import Finding


class Protocol:
    """JSON lines to the process that started the worker, on the stdout it was given."""

    def __init__(self) -> None:
        self._out = os.fdopen(os.dup(1), "w", encoding="utf-8")
        # Inspect, the eval and their libraries print to stdout; none of that may reach the protocol stream.
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        self._lock = threading.Lock()

    def emit(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=False, allow_nan=True, default=str)
        with self._lock:
            self._out.write(line + "\n")
            self._out.flush()

    def stopped(self, findings: list[Finding]) -> None:
        self.emit({"type": "stopped", "findings": [finding.as_dict() for finding in findings]})

    def fatal(self, code: str, message: str, fix: str = "", **extra: Any) -> None:
        self.emit({"type": "fatal", "code": code, "message": message, "fix": fix, **extra})


def _read_json_line() -> dict[str, Any]:
    line = sys.stdin.readline()
    if not line:
        raise SystemExit("worker: no settings on stdin")
    return json.loads(line)


def _apply_client_settings(settings: dict[str, Any]) -> None:
    """Environment the Inspect model client reads when it is built; set before ``inspect_ai`` is imported."""
    os.environ["INSPECT_DISPLAY"] = "none"
    timeout = settings.get("model_call_timeout_s")
    if timeout:
        # Bounds one HTTP request of every model the eval builds, a judge it looks up by name included.
        os.environ["INSPECT_HTTP_REQUEST_TIMEOUT"] = str(int(timeout))


def _strict_tools(strict: bool) -> None:
    """Whether Inspect's OpenAI-compatible provider marks every tool as ``strict``.

    That provider turns it on unless a model is built with ``strict_tools=False``, and an endpoint that follows
    OpenAI's strict mode then refuses any tool with an optional parameter. Inspect's own OpenAI provider leaves it
    off. A judge the eval looks up by name takes no argument from Gym, so the provider's default is changed here,
    for the model under test, role models and such judges alike.
    """
    from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI

    function = OpenAICompatibleAPI.__init__
    names = function.__code__.co_varnames[: function.__code__.co_argcount]
    defaults = list(function.__defaults__ or ())
    if "strict_tools" not in names or len(names) - names.index("strict_tools") > len(defaults):
        raise RuntimeError("Inspect's OpenAI-compatible provider has no strict_tools default to set")
    defaults[names.index("strict_tools") - len(names)] = strict
    function.__defaults__ = tuple(defaults)


def _send_once() -> None:
    """Make every OpenAI SDK client the eval builds send each request once.

    Retries belong to Gym's Model Server. Inspect's own are off through ``eval_async`` arguments, but the SDK
    re-sends on its own, and a model the eval looks up by name takes no argument from Gym, so the SDK's default
    is changed here. ``self_test`` checks it with one failing call.
    """
    import openai

    defaults = openai.AsyncOpenAI.__init__.__kwdefaults__
    if not defaults or "max_retries" not in defaults:
        raise RuntimeError("The installed openai SDK has no max_retries default to turn off")
    defaults["max_retries"] = 0


_TESTED_INSPECT = f"Install the tested version: pip install 'inspect_ai=={precheck.TESTED_CEILING}'."


class _SetupFailed(Exception):
    """Inspect or the OpenAI SDK could not be set up for Gym; ``code`` names which part."""

    def __init__(self, code: str, message: str, fix: str) -> None:
        super().__init__(message)
        self.code = code
        self.fix = fix


def _set_up_clients(settings: dict[str, Any]) -> None:
    """Change the defaults every model client is built with, and check what Gym uses of Inspect's internals.

    Runs before the task is loaded: an eval may build a judge while it loads, a client keeps the defaults it was
    built with, and Inspect returns the same model object for the same name afterwards. Raises ``_SetupFailed``;
    each failure repeats for every worker, so the server stops the run on it.
    """
    try:
        _send_once()
    except Exception as error:
        raise _SetupFailed(
            "send_once_check_failed",
            f"The installed openai SDK cannot be set up to send each request once: {error}",
            "Install the openai SDK version that environment_servers/inspect/worker-requirements.txt names.",
        ) from error
    try:
        _strict_tools(bool(settings.get("strict_tools")))
    except Exception as error:
        raise _SetupFailed(
            "strict_tools_setup_failed",
            f"Inspect's OpenAI-compatible provider cannot be set up for the strict_tools setting "
            f"({type(error).__name__}: {error}). The installed inspect_ai differs from the tested version.",
            _TESTED_INSPECT,
        ) from error
    try:
        # What the metrics step calls to compute a task's metrics from the task's own metric objects.
        from inspect_ai._eval.task.results import eval_results  # noqa: F401
    except Exception as error:
        raise _SetupFailed(
            "metrics_setup_failed",
            f"Inspect's function that computes a task's metrics is not where Gym expects it "
            f"({type(error).__name__}: {error}). The installed inspect_ai differs from the tested version.",
            _TESTED_INSPECT,
        ) from error


def _task_file(spec: dict[str, Any]) -> Path | None:
    """The file that defines a loaded package task, from the task function Inspect registered."""
    if spec.get("kind") != "package":
        return None
    try:
        from inspect_ai._util.registry import registry_lookup

        function = registry_lookup("task", f"{spec['package']}/{spec['name']}")
        origin = getattr(sys.modules.get(getattr(function, "__module__", "")), "__file__", None)
    except Exception:
        return None
    return Path(origin) if origin else None


def _versions(spec: dict[str, Any]) -> dict[str, Any]:
    import inspect_ai

    from .task_loading import package_version

    return {
        "inspect_ai": inspect_ai.__version__,
        "package": spec.get("package"),
        "package_version": package_version(spec),
        "python": sys.version.split()[0],
    }


def _load_checked(
    protocol: Protocol, settings: dict[str, Any]
) -> tuple[Any, list[Any], dict[str, Any], list[Finding]] | None:
    """Run the pre-run check and load the task; ``None`` after reporting why the run stops."""
    spec = settings["task"]
    stops = precheck.check_settings(
        spec,
        worker_location=settings.get("worker_location", "sandbox"),
        trusted=bool(settings.get("trusted")),
        worker_packages=settings.get("worker_packages") or (),
    )
    if stops:
        # Nothing of the eval's package has been imported yet.
        protocol.stopped(stops)
        return None
    _apply_client_settings(settings)
    try:
        import inspect_ai
    except ImportError as error:
        protocol.fatal(
            "inspect_ai_missing",
            f"inspect_ai is not installed for {sys.executable}: {error}",
            "Leave worker_python unset so Gym builds a worker environment, or install "
            "environment_servers/inspect/worker-requirements.txt and the eval's package into this one.",
        )
        return None
    stops, notices = precheck.check_version(inspect_ai.__version__)
    if stops:
        protocol.stopped(stops)
        return None

    try:
        _set_up_clients(settings)
    except _SetupFailed as error:
        protocol.fatal(error.code, str(error), error.fix)
        return None

    from .task_loading import (
        DEFAULT_LOAD_SEED,
        TaskLoadError,
        import_task_package,
        listable_samples,
        load_failure,
        load_task,
        reseed_from_entropy,
        task_facts,
        task_load_lock,
    )

    try:
        seed = settings.get("load_seed")
        # Listing the samples is part of the load: a dataset may be read only when it is listed. The package's
        # code is imported before the lock is taken, so workers wait for each other only while the loader runs.
        load_seed = DEFAULT_LOAD_SEED if seed is None else int(seed)
        import_task_package(spec, seed=load_seed)
        # Gym is told when this worker waits for another one's load, which is not its own start-up time, and
        # when its own load starts and ends, so it knows which worker a load that never ends belongs to.
        with task_load_lock(spec, on_wait=lambda: protocol.emit({"type": "load_waiting"})):
            protocol.emit({"type": "load_started"})
            task = load_task(spec, seed=load_seed)
            samples = listable_samples(task)
        protocol.emit({"type": "load_finished"})
    except TaskLoadError as error:
        if error.code in precheck.STOP_CODES:
            protocol.stopped([Finding(error.code, str(error), error.fix)])
        else:
            protocol.fatal(error.code, str(error), error.fix)
        return None
    except Exception as error:
        # Listing the samples runs the eval's dataset code too.
        failure = load_failure(error)
        protocol.fatal(failure.code, str(failure), failure.fix)
        return None
    finally:
        # The load seed is for building the samples only; what runs afterwards draws as an `inspect eval` run does.
        reseed_from_entropy()
    facts = task_facts(task, samples)
    task_stops, task_notices = precheck.check_task(
        spec,
        facts,
        mapped_roles=list(settings.get("mapped_roles") or []),
        has_judge_model_server=bool(settings.get("has_judge_model_server")),
    )
    if task_stops:
        protocol.stopped(task_stops)
        return None
    from . import package_scan

    allowed = set(settings.get("allow_missing_modules") or [])
    found = package_scan.missing_modules(
        package_scan.eval_source_files(spec, _task_file(spec)), siblings_importable=spec.get("kind") == "file"
    )
    missing = [name for name in found if name not in allowed]
    if missing:
        # Read from the eval's source, imports inside functions included: a module only a metric or a scorer
        # imports is otherwise missed until every model call has been made.
        protocol.stopped(
            [
                Finding(
                    "eval_module_missing",
                    f"The eval's code imports {', '.join(missing)}, which the worker environment does not have.",
                    "Add the package that provides it to worker_packages (for example "
                    "\"+inspect.worker_packages=['inspect-evals','<package>']\", in double quotes), or install it "
                    "into worker_python. "
                    "If the run does not need it, name the module in allow_missing_modules.",
                )
            ]
        )
        return None
    return task, samples, facts, notices + task_notices


# -- check ---------------------------------------------------------------------------------------------------------


def check(protocol: Protocol) -> None:
    settings = _read_json_line()
    stops = precheck.check_settings(
        settings["task"],
        worker_location=settings.get("worker_location", "sandbox"),
        trusted=bool(settings.get("trusted")),
        worker_packages=settings.get("worker_packages") or (),
    )
    if stops:
        protocol.stopped(stops)
    else:
        protocol.emit({"type": "ok"})


# -- prepare -----------------------------------------------------------------------------------------------------


def prepare(protocol: Protocol) -> None:
    settings = _read_json_line()
    loaded = _load_checked(protocol, settings)
    if loaded is None:
        return
    task, samples, facts, notices = loaded

    from .task_loading import path_roots, sample_hash

    roots = path_roots(task)
    limit = settings.get("limit")
    selected = samples[: int(limit)] if limit else samples
    rows_path = Path(settings["rows_path"])
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open("w", encoding="utf-8") as rows:
        for sample in selected:
            row = {"sample_id": sample.id, "sample_hash": sample_hash(sample, roots)}
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")
    protocol.emit(
        {
            "type": "prepared",
            "count": len(selected),
            "facts": facts,
            "versions": _versions(settings["task"]),
            "notices": [notice.as_dict() for notice in notices],
        }
    )


# -- extra -------------------------------------------------------------------------------------------------------


def extra(protocol: Protocol) -> None:
    """Report what the task's eval needs beyond its distribution: the extra the distribution declares under the
    name of the task's eval folder, and whether the eval is marked as isolated, with a package of its own.

    Reads metadata and source text of the installed package; nothing of it is imported.
    """
    from . import package_scan

    spec = _read_json_line()["task"]
    found: dict[str, Any] = {"distribution": None, "extra": None, "isolated": None}
    if spec.get("kind") == "package":
        package, name = str(spec.get("package") or ""), str(spec.get("name") or "")
        # The package's files are read once for both answers.
        root = package_scan.package_dir(package)
        task_file = package_scan.find_task_file(root, name) if root is not None else None
        found = {
            **package_scan.declared_extra(package, name, task_file=task_file),
            "isolated": package_scan.isolated_package(package, name, task_file=task_file),
        }
    protocol.emit({"type": "extra", **found})


COMMANDS = {"check": check, "prepare": prepare, "extra": extra}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in COMMANDS:
        print(f"usage: python -m inspect_worker {{{'|'.join(COMMANDS)}}}", file=sys.stderr)
        return 2
    protocol = Protocol()
    try:
        COMMANDS[argv[1]](protocol)
    except Exception as error:
        traceback.print_exc()
        protocol.fatal("worker_crashed", f"{type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
