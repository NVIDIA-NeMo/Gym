# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a candidate and its assertion tests' steps in a child process, and report values, never a verdict.

Kept to the standard library for execution inside a verification sandbox (``sandbox/sandbox_runner.py``). The server
splits each assertion test (``task_data.split_assertion_test``) and keeps its expected value: what reaches the sandbox
is the candidate's side of each ``assert`` as an expression, and the setup statements. Here the candidate's code runs,
then each step in order in the same ``__main__`` module under one time limit: a statement is executed, and an
expression is evaluated and its value reported as plain data. ``assertion_harness/grading.py`` judges the values on
the server.
"""

import json
import multiprocessing
import os
import signal
import sys
import threading
import time
import types
from multiprocessing.connection import wait

from sandbox_limits import address_space_bytes, limit_address_space


# A value past these limits is graded as a failed assertion; they bound the result the server downloads.
MAX_VALUE_BYTES = 32 * 1024**2
MAX_TOTAL_VALUE_BYTES = 128 * 1024**2
# Values travel as JSON text inside the report, which can double their size, plus room for statuses and errors.
_MAX_REPORT_BYTES = 2 * MAX_TOTAL_VALUE_BYTES + 16 * 1024**2
_MAX_ERROR_CHARS = 300

_STEP_KINDS = ("exec", "eval", "none")
_RUN_STATUSES = ("ok", "compile_error", "runtime_error", "timeout", "setup_error")
_STEP_STATUSES = ("ok", "unserializable", "output_limit", "runtime_error", "timeout")
# A step that ends the run.
_STOPPING_STATUSES = ("output_limit", "runtime_error", "timeout")


class _Timeout(BaseException):
    """A BaseException, so candidate code that catches Exception cannot swallow the time limit."""


def _on_alarm(signum, frame) -> None:
    raise _Timeout


def _compile_steps(steps: list[list[str]]) -> list:
    compiled = []
    for index, (kind, source) in enumerate(steps):
        if kind not in _STEP_KINDS:
            raise ValueError(f"Assertion step {index} has unknown kind {kind!r}")
        try:
            compiled.append((kind, None if kind == "none" else compile(source, f"<test {index}>", kind)))
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"Assertion step {index} does not compile: {error}") from error
    return compiled


# Containers and scalars whose values compare as their base type's: Counter and OrderedDict as dict, a namedtuple as
# tuple, IntEnum as int, a str enum as str.
_BASE_VALUES = (
    (int, int.__int__),
    (float, float.__float__),
    (complex, lambda value: complex(value.real, value.imag)),
    (str, str.__str__),
    ((bytes, bytearray), bytes),
    (list, list),
    (tuple, tuple),
    (set, set),
    (frozenset, frozenset),
    (dict, dict),
)


def _plain(value):
    """*value* as JSON with tags for the types JSON lacks, or ``TypeError`` for anything but plain data."""
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return value
    if kind is list:
        return [_plain(item) for item in value]
    if kind in (tuple, set, frozenset):
        return {kind.__name__: [_plain(item) for item in value]}
    if kind is dict:
        return {"dict": [[_plain(key), _plain(item)] for key, item in value.items()]}
    if kind is bytes:
        return {"bytes": value.decode("latin-1")}
    if kind is complex:
        return {"complex": [value.real, value.imag]}
    # Types from modules the candidate imported: a value of one cannot exist unless the module is loaded.
    numpy, decimal, fractions = (sys.modules.get(name) for name in ("numpy", "decimal", "fractions"))
    if numpy is not None and isinstance(value, numpy.generic):
        return _plain(value.item())
    if decimal is not None and kind is decimal.Decimal:
        return {"decimal": str(value)}
    if fractions is not None and kind is fractions.Fraction:
        return {"fraction": [value.numerator, value.denominator]}
    for base, convert in _BASE_VALUES:
        if isinstance(value, base):
            return _plain(convert(value))
    raise TypeError(f"{kind.__name__} is not plain data")


def _value_outcome(value, budget: int) -> dict:
    digits = sys.get_int_max_str_digits()
    # The candidate's integers are reported whatever their size; its own code keeps the limit it set.
    sys.set_int_max_str_digits(0)
    try:
        text = json.dumps(_plain(value))
    except (TypeError, ValueError, RecursionError):
        return {"status": "unserializable", "type": type(value).__name__[:_MAX_ERROR_CHARS]}
    finally:
        sys.set_int_max_str_digits(digits)
    if len(text) > min(MAX_VALUE_BYTES, budget):
        return {"status": "output_limit"}
    return {"status": "ok", "value": text}


def run_steps(generation: str, steps: list[list[str]], *, time_limit_s: float, memory_limit_mb: int | None) -> dict:
    """Run *generation*, then each of *steps*, in this process's ``__main__`` module, and report what happened.

    Each step is ``[kind, source]``: ``exec`` runs a statement, ``eval`` reports the expression's value as JSON text,
    ``none`` does nothing. *time_limit_s* covers the candidate and every step together. Returns the run's status,
    with one outcome per step reached when the candidate's own code ran.
    """
    try:
        # Step compilation belongs to verifier setup, outside the candidate's memory allowance.
        compiled = _compile_steps(steps)
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.close(devnull)
        # As when run as a script: the candidate and its tests share one __main__ module.
        module = types.ModuleType("__main__")
        sys.modules["__main__"] = module
        memory = limit_address_space(memory_limit_mb) if memory_limit_mb is not None else None
    except Exception as error:
        return {"status": "setup_error", "error": repr(error)[:_MAX_ERROR_CHARS], "outcomes": [], "memory": None}
    # Bound before the candidate runs. The candidate can still reach them, and so change only the values it reports.
    execute, evaluate, compile_source, value_outcome = exec, eval, compile, _value_outcome
    namespace = module.__dict__
    outcomes: list[dict] = []
    run: dict = {"status": "ok"}
    budget = MAX_TOTAL_VALUE_BYTES
    stage = "compile"
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, time_limit_s)
    try:
        candidate = compile_source(generation, "<candidate>", "exec")
        stage = "candidate"
        execute(candidate, namespace)
        stage = "tests"
        for kind, code in compiled:
            if kind == "eval":
                outcome = value_outcome(evaluate(code, namespace), budget)
                budget -= len(outcome.get("value", ""))
            else:
                if kind == "exec":
                    execute(code, namespace)
                outcome = {"status": "ok"}
            outcomes.append(outcome)
            if outcome["status"] in _STOPPING_STATUSES:
                break
    except _Timeout:
        failure = {"status": "timeout"}
    except BaseException as error:
        # Includes SystemExit: exiting early never passes.
        compile_error = stage == "compile" and isinstance(error, (SyntaxError, ValueError))
        failure = {"status": "compile_error" if compile_error else "runtime_error", "error": repr(error)}
    else:
        failure = None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    if failure is not None:
        if "error" in failure:
            failure["error"] = failure["error"][:_MAX_ERROR_CHARS]
        if stage == "tests":
            outcomes.append(failure)
        else:
            run = failure
    return {**run, "outcomes": outcomes, "memory": memory}


def _report_process(report, generation, steps, time_limit_s, memory_limit_mb) -> None:
    # Lead a process group, so the runner can stop whatever the candidate starts.
    os.setsid()
    outcome = run_steps(generation, steps, time_limit_s=time_limit_s, memory_limit_mb=memory_limit_mb)
    report.send_bytes(json.dumps(outcome).encode())


def _text(value):
    # Lone surrogates from candidate text would make the result invalid for the server.
    return value.encode("utf-8", errors="replace").decode("utf-8") if isinstance(value, str) else value


def _well_formed(report: object, steps: list[list[str]]) -> bool:
    if not (
        isinstance(report, dict)
        and set(report) <= {"status", "error", "outcomes", "memory"}
        and report.get("status") in _RUN_STATUSES
        and isinstance(report.get("error"), (str, type(None)))
        and isinstance(report.get("memory"), (dict, type(None)))
        and isinstance(report.get("outcomes"), list)
    ):
        return False
    outcomes = report["outcomes"]
    if report["status"] != "ok":
        return not outcomes
    if len(outcomes) > len(steps):
        return False
    for index, outcome in enumerate(outcomes):
        if not (
            isinstance(outcome, dict)
            and set(outcome) <= {"status", "value", "error", "type"}
            and outcome.get("status") in _STEP_STATUSES
            and all(isinstance(outcome.get(key), (str, type(None))) for key in ("value", "error", "type"))
            # A value exactly for each evaluated step that produced one.
            and ("value" in outcome) == (outcome["status"] == "ok" and steps[index][0] == "eval")
            # Only the last outcome may stop the run, and a run that stopped early must end with one.
            and (outcome["status"] in _STOPPING_STATUSES) <= (index == len(outcomes) - 1)
        ):
            return False
    return len(outcomes) == len(steps) or (bool(outcomes) and outcomes[-1]["status"] in _STOPPING_STATUSES)


def _checked(message: bytes | None, steps: list[list[str]]) -> dict:
    """Accept only a report the child can produce: the candidate shares the child's process, so anything else is the
    candidate's failure."""
    try:
        report = json.loads(message) if message is not None else None
    except ValueError:
        report = None
    if not _well_formed(report, steps):
        return {"status": "runtime_error", "error": "Malformed assertion report", "outcomes": [], "memory": None}
    report["error"] = _text(report.get("error"))
    for outcome in report["outcomes"]:
        for key in ("error", "type"):
            if key in outcome:
                outcome[key] = _text(outcome[key])
    return report


def _kill_group(process) -> None:
    # The process leads its own group once it starts running; before that, killpg finds no such group.
    for kill, target in ((os.killpg, process.pid), (os.kill, process.pid)):
        try:
            kill(target, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def check_assertions(
    generation: str,
    steps: list[list[str]],
    *,
    time_limit_s: float,
    memory_limit_mb: int | None,
    deadline_s: float,
) -> dict:
    """Run *generation*, then *steps* in order, in a child process; return what the child reported.

    The result has the run's ``status`` (``ok``, ``compile_error``, ``runtime_error``, ``timeout``, or, from this
    runner, ``exited`` and ``deadline``) and, when the candidate's own code ran, one outcome per step reached: ``ok``,
    with ``value`` for an evaluated step, ``unserializable`` or ``output_limit`` for a value that cannot be reported,
    or the ``runtime_error`` or ``timeout`` that stopped the run. *time_limit_s* covers the candidate and all its
    steps; *deadline_s* bounds the child process; *memory_limit_mb* adds an address-space cap above the child's
    baseline. A step that does not compile raises ``ValueError`` before the child starts.
    """
    # Validate in the runner, so a step that cannot compile masks the sample before any candidate runs.
    _compile_steps(steps)
    if memory_limit_mb is not None:
        # Fails here, in the runner, so a sandbox that cannot measure memory masks the sample.
        address_space_bytes()
    reader, writer = multiprocessing.Pipe(duplex=False)
    process = multiprocessing.Process(
        target=_report_process, args=(writer, generation, steps, time_limit_s, memory_limit_mb)
    )
    try:
        process.start()
    finally:
        writer.close()
    deadline = time.monotonic() + deadline_s
    # recv_bytes cannot time out, so a report that stalls midway ends when this kills its writer.
    watchdog = threading.Timer(deadline_s, _kill_group, (process,))
    watchdog.start()
    message = None
    try:
        if wait([reader, process.sentinel], timeout=deadline_s) and reader.poll():
            message = reader.recv_bytes(_MAX_REPORT_BYTES)
    except EOFError:
        pass
    except OSError:
        # recv_bytes refuses a message longer than its limit, which no child following this code sends.
        message = b""
    finally:
        watchdog.cancel()
        _kill_group(process)
        process.join(timeout=5)
        reader.close()
    if message is not None:
        report = _checked(message, steps)
        if report["status"] == "setup_error":
            raise RuntimeError(f"Assertion worker setup failed: {report['error']}")
        return report
    if time.monotonic() >= deadline:
        return {"status": "deadline", "outcomes": [], "memory": None}
    return {"status": "exited", "exit_code": process.exitcode, "outcomes": [], "memory": None}
