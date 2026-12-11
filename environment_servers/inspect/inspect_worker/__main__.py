# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Inspect worker: the one process that imports ``inspect_ai`` and an eval's code.

The environment server (and ``gym eval run``, to prepare) starts it as ``python -m inspect_worker <command>`` and talks to
it in JSON lines: settings and commands on stdin, messages on stdout. Everything else the process prints goes to
stderr. Commands:

- ``check``: the part of the pre-run check that needs no ``inspect_ai``: where the worker runs and whether the
  task's package is trusted. Run before anything is installed for the task.
- ``prepare``: load the task, run the pre-run check, write one line per sample (id and hash) to a file.
- ``serve``: load the task once, then run the samples named by ``run`` commands until ``stop``. With
  ``samples_per_worker`` 1 the samples run one after another, each in its own ``eval_async`` call; above 1 one
  call runs up to that many samples at once, fed from the command stream.
- ``metrics``: recompute the task's own metrics from finished samples.

The worker never decides what an episode's outcome means: it reports scores, errors and each model call, and the
environment server applies Gym's rules.
"""

import asyncio
import copy
import json
import os
import shutil
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from . import precheck
from .precheck import Finding


SELF_TEST_EPISODE = "gym-self-test"
MAX_SAMPLES_PER_WORKER = 64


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


# -- serve -------------------------------------------------------------------------------------------------------


class Server:
    """Runs the samples the environment server names, one ``eval_async`` call at a time in this process."""

    def __init__(self, protocol: Protocol, settings: dict[str, Any], task: Any, samples: list[Any]) -> None:
        from . import hooks as inspect_hooks
        from .task_loading import path_roots, sample_key

        self.protocol = protocol
        self.settings = settings
        self.task = task
        self.hooks = inspect_hooks
        self.index = {sample_key(sample.id): sample for sample in samples}
        self.roots = path_roots(task)
        self.epochs = int(getattr(task, "epochs", None) or 1)
        self.capacity = max(1, min(int(settings.get("samples_per_worker") or 1), MAX_SAMPLES_PER_WORKER))
        self.commands: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.header_sent = False
        self.episodes_started = 0
        self.open: dict[str, Any] = {}

    # -- settings shared by every eval call ----------------------------------------------------------------------

    def eval_arguments(self, *, concurrency: int) -> dict[str, Any]:
        from inspect_ai.model import get_model

        settings = self.settings
        roles = {role: get_model(model, max_retries=0) for role, model in (settings.get("model_roles") or {}).items()}
        arguments: dict[str, Any] = {
            "model": settings["model"],
            # The SDK client of the model under test sends once; Gym's Model Server owns retries.
            "model_args": {**(settings.get("model_args") or {}), "max_retries": 0},
            "max_samples": concurrency,
            "max_connections": concurrency,
            "max_tasks": 1,
            "max_retries": 0,
            "retry_on_error": 0,
            # One failing sample must not cancel the others in the same call.
            "fail_on_error": False,
            "log_samples": bool(settings.get("keep_inspect_log")),
            "log_buffer": 250,
            "log_realtime": False,
            "score_display": False,
            # Inspect writes a small header file per eval call even with its sample log off.
            "log_dir": settings.get("log_dir") or os.path.join(os.path.expanduser("~"), "inspect-logs"),
        }
        if roles:
            arguments["model_roles"] = roles
        return arguments

    # -- results -------------------------------------------------------------------------------------------------

    def _episode_ended(self, episode: Any) -> None:
        if episode.key == SELF_TEST_EPISODE:
            return
        if not self.header_sent and self.hooks.STATE.header is not None:
            self.protocol.emit({"type": "header", "header": self.hooks.STATE.header})
            self.header_sent = True
        # The episode stays open until one reply for it is sent. Inspect logs an exception a hook raises and goes
        # on, so a result that cannot be built or written is reported here, as a failure of the eval.
        try:
            self.protocol.emit(self._result(episode))
        except Exception as error:
            traceback.print_exc()
            self._failed(episode.key, episode.sample_id, "result_not_built", f"{type(error).__name__}: {error}")
            return
        self.open.pop(episode.key, None)

    def _unrouted(self, model_name: str, episode: str | None) -> None:
        finding = precheck.unrouted_call(model_name)
        self.protocol.fatal(finding.code, finding.message, finding.fix, episode=episode, model=model_name)

    def _result(self, episode: Any) -> dict[str, Any]:
        epochs = []
        for number in sorted(episode.ended):
            sample = episode.ended[number]
            epochs.append(
                {
                    "epoch": number,
                    "error": sample.error.message if sample.error else None,
                    "limit": sample.limit.type if sample.limit else None,
                    "model_calls": self.hooks.model_event_summary(sample),
                    # Events repeat every message and are large; the messages, output, scores and usage stay.
                    "sample": sample.model_dump(
                        mode="json", exclude={"events", "attachments", "events_data", "timelines", "store"}
                    ),
                }
            )
        return {
            "type": "result",
            "episode": episode.key,
            "sample_id": episode.sample_id,
            "epochs": epochs,
            "scores": self._reduced_scores(episode),
        }

    def _reduced_scores(self, episode: Any) -> dict[str, Any]:
        """Each scorer's value over the sample's epochs, reduced by the task's own rule and turned into numbers."""
        from inspect_ai.scorer import mean_score, value_to_float

        to_float = value_to_float()
        reducers = getattr(self.task, "epochs_reducer", None) or [mean_score()]
        reduce = reducers[0]
        by_scorer: dict[str, list[Any]] = {}
        for number in sorted(episode.ended):
            for name, score in (episode.ended[number].scores or {}).items():
                by_scorer.setdefault(name, []).append(score)
        if any(len(scores) != len(episode.ended) for scores in by_scorer.values()):
            return {}
        reduced: dict[str, Any] = {}
        for name, scores in by_scorer.items():
            # One epoch is reduced too, as Inspect does: a reducer may change a single score.
            value = reduce(scores).value
            try:
                if isinstance(value, dict):
                    reduced[name] = {key: to_float(item) for key, item in value.items()}
                elif isinstance(value, list):
                    reduced[name] = {str(position): to_float(item) for position, item in enumerate(value)}
                else:
                    reduced[name] = to_float(value)
            except (TypeError, ValueError):
                reduced[name] = None
        return reduced

    def _failed(self, key: str, sample_id: Any, code: str, message: str) -> None:
        self.open.pop(key, None)
        self.protocol.emit(
            {"type": "result", "episode": key, "sample_id": sample_id, "error": code, "message": message}
        )

    # -- one command ---------------------------------------------------------------------------------------------

    def _checked_sample(self, command: dict[str, Any]) -> Any | None:
        """The sample a ``run`` command names, when it is still the sample prepare saw."""
        from .task_loading import sample_hash, sample_key

        sample = self.index.get(sample_key(command["sample_id"]))
        found = sample_hash(sample, self.roots) if sample is not None else None
        if found != command["sample_hash"]:
            self.protocol.fatal(
                "sample_hash_mismatch",
                f"Sample {command['sample_id']!r} "
                + ("is not in the task's dataset any more." if sample is None else "differs from the prepared row.")
                + " The dataset changed since the rows were prepared, or the eval generates its samples from "
                "randomness the load seed does not reach (unseeded sample generation).",
                "Prepare the task again, then rerun. If it stops again, the eval builds different samples on "
                "every load and cannot be run one sample per episode.",
                episode=command["episode"],
                expected=command["sample_hash"],
                found=found,
            )
            return None
        return sample.model_copy(deep=True)

    def _begin(self, command: dict[str, Any]) -> tuple[Any, Any] | None:
        from .task_loading import reseed_from_entropy

        # Each sample, and each repeat of it, starts from a state no other sample or worker shares.
        reseed_from_entropy()
        sample = self._checked_sample(command)
        if sample is None:
            self._failed(command["episode"], command["sample_id"], "sample_hash_mismatch", "sample hash mismatch")
            return None
        episode = self.hooks.Episode(key=command["episode"], sample_id=sample.id, epochs=self.epochs)
        self.hooks.expect(episode)
        self.open[episode.key] = episode
        return sample, episode

    async def _run_single(self, command: dict[str, Any]) -> None:
        from inspect_ai import eval_async
        from inspect_ai.dataset import MemoryDataset

        from .task_loading import escape_sample_id

        begun = self._begin(command)
        if begun is None:
            return
        sample, episode = begun
        one = copy.copy(self.task)
        full = self.task.dataset
        one.dataset = MemoryDataset([sample], name=full.name, location=full.location)
        # A worker runs many samples one after another. Each gets a response cache of its own, removed with it, so
        # no model call of one sample is answered from what another sample cached.
        cache_root = os.environ.get("INSPECT_CACHE_DIR") or os.path.join(os.path.expanduser("~"), "inspect-cache")
        cache_dir = os.path.join(cache_root, f"episode-{self.episodes_started}")
        self.episodes_started += 1
        os.environ["INSPECT_CACHE_DIR"] = cache_dir
        logs: list[Any] = []
        try:
            logs = await eval_async(one, sample_id=[escape_sample_id(sample.id)], **self.eval_arguments(concurrency=1))
        except Exception as error:
            traceback.print_exc()
            self.hooks.forget(episode)
            if episode.key in self.open:
                self._failed(episode.key, sample.id, "eval_failed", f"{type(error).__name__}: {error}")
            return
        finally:
            os.environ["INSPECT_CACHE_DIR"] = cache_root
            shutil.rmtree(cache_dir, ignore_errors=True)
        if episode.key in self.open:
            self.hooks.forget(episode)
            # The eval ended before the sample started; its own log says why.
            log = logs[0] if logs else None
            detail = (
                getattr(getattr(log, "error", None), "message", None) or f"eval status {getattr(log, 'status', None)}"
            )
            self._failed(
                episode.key, sample.id, "sample_not_run", f"Inspect returned without running the sample: {detail}"
            )

    async def _run_batched(self) -> None:
        """One ``eval_async`` call fed from the command stream: up to ``capacity`` samples run at once.

        Inspect asks a ``SampleSource`` for more samples only when nothing is in flight, so a sample that arrives
        while others run is added with ``enqueue_sample``, which wakes Inspect's dispatcher at once. It must be
        called from inside the running task, so the commands are read by a task started from ``next_samples``.
        """
        from inspect_ai import SampleSource, enqueue_sample, eval_async, task_with

        server = self
        stopping = asyncio.Event()
        # Set whenever the source should return to Inspect: a sample was enqueued while it was idle, or it ends.
        nudge = asyncio.Event()
        pump: list[asyncio.Task[None]] = []

        async def read_commands() -> None:
            while True:
                command = await server.commands.get()
                if command is None or command.get("cmd") == "stop":
                    stopping.set()
                    nudge.set()
                    return
                try:
                    begun = server._begin(command)
                    if begun is not None:
                        enqueue_sample(begun[0])
                        nudge.set()
                except Exception as error:
                    # The sample could not be handed to Inspect. Its episode gets its one reply now, and the
                    # commands that follow are still read.
                    traceback.print_exc()
                    key = command.get("episode")
                    episode = server.open.get(key)
                    if episode is not None:
                        server.hooks.forget(episode)
                    server._failed(
                        key, command.get("sample_id"), "sample_not_started", f"{type(error).__name__}: {error}"
                    )

        class Feed(SampleSource):
            async def next_samples(self) -> list[Any] | None:
                if not pump:
                    pump.append(asyncio.create_task(read_commands()))
                # Called only when nothing is in flight or buffered: wait for the next sample or the end.
                await nudge.wait()
                nudge.clear()
                # An empty list sends Inspect back to its buffer, where the enqueued sample is waiting.
                return None if stopping.is_set() else []

        fed = task_with(copy.copy(self.task), dataset=Feed())
        try:
            await eval_async(fed, **self.eval_arguments(concurrency=self.capacity))
        except Exception as error:
            traceback.print_exc()
            for key, episode in list(self.open.items()):
                self.hooks.forget(episode)
                self._failed(key, episode.sample_id, "eval_failed", f"{type(error).__name__}: {error}")
        finally:
            for task in pump:
                task.cancel()

    # -- start-up checks -----------------------------------------------------------------------------------------

    async def self_test(self) -> str | None:
        """One failing model call through the hooks: it must reach the wire once, carrying its episode.

        Both the send-once setting and writing a header from a hook rest on behavior Inspect and the OpenAI SDK do
        not document, so every worker checks them before it runs a sample. Returns what failed, or ``None``.
        """
        from inspect_ai import Task, eval_async
        from inspect_ai.dataset import Sample
        from inspect_ai.model import get_model
        from inspect_ai.scorer import includes
        from inspect_ai.solver import solver

        seen: list[str | None] = []

        async def refuse(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("latin1")
                headers = {
                    name.strip().lower(): value.strip()
                    for name, _, value in (line.partition(":") for line in head.split("\r\n")[1:])
                }
                await reader.readexactly(int(headers.get("content-length", 0)))
                seen.append(headers.get(self.hooks.SESSION_HEADER))
                body = b'{"error": {"message": "worker self test", "type": "server_error"}}'
                writer.write(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nConnection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            finally:
                writer.close()

        listener = await asyncio.start_server(refuse, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        os.environ["GYMSELFTEST_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
        os.environ["GYMSELFTEST_API_KEY"] = "self-test"
        episode = self.hooks.Episode(key=SELF_TEST_EPISODE, sample_id="self-test", epochs=1)
        self.hooks.expect(episode)

        @solver(name="gym_self_test_lookup")
        def lookup() -> Any:
            async def solve(state: Any, generate: Any) -> Any:
                # Looked up by name, as an eval's judge is: no argument of Gym's reaches this model's client, so
                # only the SDK default decides whether a failed request is sent again.
                state.output = await get_model("openai-api/gymselftest/probe").generate(state.messages)
                return state

            return solve

        probe = Task(
            name="gym_self_test",
            dataset=[Sample(id="self-test", input="ping", target="pong")],
            solver=lookup(),
            scorer=includes(),
        )
        arguments = self.eval_arguments(concurrency=1)
        arguments.pop("model_roles", None)
        arguments.pop("model_args", None)
        arguments.update(model="mockllm/model", log_samples=False)
        try:
            await eval_async(probe, **arguments)
        finally:
            listener.close()
            await listener.wait_closed()
            self.hooks.forget(episode)
            self.hooks.STATE.header = None
        if len(seen) != 1:
            return f"a failing model request was sent {len(seen)} times, not once"
        if seen[0] != SELF_TEST_EPISODE:
            return f"the model request carried {self.hooks.SESSION_HEADER}={seen[0]!r}, not its episode"
        ended = episode.ended.get(1)
        if ended is None or not any(call["error"] for call in self.hooks.model_event_summary(ended)):
            return "the failed model call was not reported on the finished sample"
        return None

    # -- main loop -----------------------------------------------------------------------------------------------

    def _read_commands(self, loop: asyncio.AbstractEventLoop) -> None:
        for line in sys.stdin:
            if line.strip():
                loop.call_soon_threadsafe(self.commands.put_nowait, json.loads(line))
        # The environment server went away: finish what is in flight and exit.
        loop.call_soon_threadsafe(self.commands.put_nowait, None)

    async def run(self) -> None:
        self.hooks.install()
        self.hooks.STATE.on_episode_end = self._episode_ended
        self.hooks.STATE.on_unrouted_call = self._unrouted
        if self.settings.get("self_test", True):
            failed = await self.self_test()
            if failed is not None:
                self.protocol.fatal(
                    "send_once_check_failed",
                    f"The worker's start-up check failed: {failed}.",
                    "This inspect_ai or openai version does not behave as the tested range does.",
                )
                return
        self.protocol.emit(
            {
                "type": "ready",
                "versions": _versions(self.settings["task"]),
                "epochs": self.epochs,
                "samples_per_worker": self.capacity,
                "pid": os.getpid(),
            }
        )
        threading.Thread(target=self._read_commands, args=(asyncio.get_running_loop(),), daemon=True).start()
        if self.capacity > 1:
            await self._run_batched()
            return
        while True:
            command = await self.commands.get()
            if command is None or command.get("cmd") == "stop":
                return
            await self._run_single(command)


def serve(protocol: Protocol) -> None:
    settings = _read_json_line()
    loaded = _load_checked(protocol, settings)
    if loaded is None:
        return
    task, samples, _facts, notices = loaded
    for notice in notices:
        protocol.emit({"type": "notice", **notice.as_dict()})
    try:
        # A patch of the SDK's classes, so it also reaches clients the eval built while its task loaded.
        from .hooks import name_direct_calls

        name_direct_calls()
    except Exception as error:
        protocol.fatal("send_once_check_failed", f"The installed openai SDK cannot be set up for Gym: {error}")
        return
    asyncio.run(Server(protocol, settings, task, samples).run())


# -- metrics -----------------------------------------------------------------------------------------------------


def metrics(protocol: Protocol) -> None:
    """Compute the task's metrics with Inspect, once per run of the dataset, from the task's own metric objects.

    Inspect's ``recompute_metrics`` rebuilds metrics from the names a log header records. Two metrics registered
    under one name (two evals of a package that each define ``precision``, say) then resolve to whichever was
    registered last. The loaded task holds the metric objects themselves, as an `inspect eval` run uses them.
    """
    settings = _read_json_line()
    loaded = _load_checked(protocol, settings)
    if loaded is None:
        return
    task = loaded[0]
    from inspect_ai._eval.task.results import eval_results
    from inspect_ai.log import EvalLog
    from inspect_ai.scorer import SampleScore

    request = json.loads(Path(settings["request_path"]).read_text(encoding="utf-8"))
    runs: dict[str, Any] = {}
    task_name = None
    try:
        # Each run is one pass over the dataset, as one `inspect eval` run is: its metrics come from its own samples only.
        for name, samples in request["runs"].items():
            log = EvalLog.model_validate({**request["header"], "samples": samples})
            task_name = log.eval.task
            scores = [
                {
                    scorer: SampleScore(score=score, sample_id=sample.id, sample_metadata=sample.metadata)
                    for scorer, score in sample.scores.items()
                }
                for sample in log.samples or []
                if sample.scores
            ]
            results, _ = eval_results(
                samples=len(log.samples or []),
                scores=scores,
                reducers=getattr(task, "epochs_reducer", None),
                scorers=getattr(task, "scorer", None),
                metrics=getattr(task, "metrics", None),
                completed_samples=sum(1 for sample in log.samples or [] if sample.error is None),
                headline_metric=getattr(task, "headline_metric", None),
            )
            runs[name] = [
                {
                    "scorer": score.name,
                    "reducer": score.reducer,
                    "unscored_samples": score.unscored_samples or 0,
                    "metrics": {metric: value.value for metric, value in score.metrics.items()},
                }
                for score in results.scores
            ]
    except Exception as error:
        # The eval's own metric code failed. The server reports it with the run's metrics.
        protocol.emit(
            {
                "type": "metrics_failed",
                "error": type(error).__name__,
                "message": str(error)[:1000],
                "module": error.name if isinstance(error, ModuleNotFoundError) else None,
            }
        )
        return
    protocol.emit({"type": "metrics", "task": task_name, "runs": runs})


COMMANDS = {"check": check, "prepare": prepare, "extra": extra, "serve": serve, "metrics": metrics}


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
