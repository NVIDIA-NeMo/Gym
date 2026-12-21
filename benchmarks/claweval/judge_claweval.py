# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verifier-only entrypoint for a prepared ClawEval Harbor task."""

from __future__ import annotations

import base64
import errno
import glob
import hashlib
import importlib.util
import inspect
import json
import math
import mimetypes
import os
import pwd
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, NoReturn, TextIO


TESTS = Path("/tests")
TRUSTED_FIXTURES = TESTS / "_trusted_fixtures"
WORKSPACE = Path("/workspace")
VERIFIER_LOGS = Path("/logs/verifier")
TRAJECTORY_PATH = Path("/logs/agent/trajectory.json")
MAX_SNAPSHOT_FILE_BYTES = 64 * 1024 * 1024
_SECRET_ENV_SUBSTRINGS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "AUTHORIZATION")
# A run that cannot grade its episode writes MASK_RECORD_NAME, whose `mask_reason` names why, and exits
# MASK_EXIT_CODE (Harbor's VERIFIER_UNAVAILABLE_EXIT_CODE, EX_TEMPFAIL) without a reward, so the environment server
# masks the episode in separate-verifier mode instead of scoring 0.
MASK_EXIT_CODE = 75
MASK_RECORD_NAME = "mask.json"
_MASK_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_MASK_TAG = re.compile(r"\s*\[mask:([a-z][a-z0-9_]{0,63})\]")
_ERROR_CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
DISK_FULL_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT})
GRADE_CONTRACT_NAME = ".grade_contract.json"
DEFAULT_MAX_WORKSPACE_BYTES = 2 * 1024**3
MAX_USAGE_WALK_ENTRIES = 200_000
# Top-level workspace folders owned by the harness/verifier rather than agent outputs.
_USAGE_EXCLUDE_TOP_LEVEL = frozenset({".claw_tools", "fixtures"})
# ClawEval dispatch statuses of the harness outcomes that settle a tool call. Any other recorded outcome leaves the
# call unsettled (`incomplete`, `cancelled`, `unknown`) and is mapped to 400, matching the evaluation harness.
SETTLED_TOOL_STATUSES = {"completed": 200, "failed": 400, "timeout": 504}
UNSETTLED_TOOL_STATUS = 400
TOOL_OUTCOMES_SOURCE_HARNESS = "harness"
TOOL_OUTCOMES_SOURCE_ABSENT = "absent"
# `CLAW_EVAL_JUDGE_MODE` sets who answers the grader's judge requests. Unset or empty: the configured judge.
# `none`: judge=None. `zero`: ZeroJudge, answering every request with 0 credit without network calls.
JUDGE_MODE_ENV = "CLAW_EVAL_JUDGE_MODE"
JUDGE_MODE_NONE = "none"
JUDGE_MODE_ZERO = "zero"
JUDGE_ZEROED_KEY = "judge_zeroed"
# The scored requests a configured judge received (`evaluate`, `evaluate_visual`) and how many of them got no
# result. A judge that gives up returns None and the grader scores that part 0 with no error, so a judge that
# never answers is visible only here. Numbers only, in `grade_meta.json`.
JUDGE_REQUESTS_KEY = "judge_requests"
JUDGE_UNANSWERED_KEY = "judge_unanswered"
SNAPSHOT_EXIT_CODES_KEY = "snapshot_exit_codes"
# `CLAW_EVAL_SNAPSHOT_USER` sets who runs a task's snapshot commands. Unset, empty or `verifier`: the verifier's
# own user, and no file mode or owner is changed for them. `nobody`: when the verifier is root, the unprivileged
# user `nobody`, with the verifier's logs closed to it and the tests folder read-only (see
# `_isolated_snapshot_context`); when the verifier is not root, the same as `verifier`.
SNAPSHOT_USER_ENV = "CLAW_EVAL_SNAPSHOT_USER"
SNAPSHOT_USER_VERIFIER = "verifier"
SNAPSHOT_USER_NOBODY = "nobody"

sys.path.insert(0, str(TESTS))

_IMPORT_ERROR: Exception | None = None
try:
    from claw_eval.graders.llm_judge import JudgeResult  # noqa: E402
    from claw_eval.graders.registry import get_grader  # noqa: E402
    from claw_eval.models.scoring import compute_task_score, is_pass  # noqa: E402
    from claw_eval.models.task import TaskDefinition  # noqa: E402
    from claw_eval.models.trace import ToolDispatch, TraceMessage  # noqa: E402
    from judge_transport import create_judge  # noqa: E402
except Exception as _import_exc:  # pragma: no cover - verified via test_main_masks_import_error
    _IMPORT_ERROR = _import_exc


def _read_file(path: Path, *, allowed_root: Path | None = None, reject_symlinks: bool = False) -> dict:
    try:
        st = path.lstat()
    except OSError:
        return {"error": f"not found: {path}"}
    if reject_symlinks and stat.S_ISLNK(st.st_mode):
        return {"error": f"symlink rejected: {path}"}
    if reject_symlinks and not stat.S_ISREG(st.st_mode):
        return {"error": f"not a regular file: {path}"}
    if not path.is_file():
        return {"error": f"not found: {path}"}
    resolved = path.resolve()
    if allowed_root is not None and not resolved.is_relative_to(allowed_root.resolve()):
        return {"error": f"path escapes allowed root: {path}"}
    size = resolved.stat().st_size
    if size > MAX_SNAPSHOT_FILE_BYTES:
        return {"error": f"file exceeds {MAX_SNAPSHOT_FILE_BYTES}-byte snapshot limit: {path}"}
    raw_bytes = resolved.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    mime = mimetypes.guess_type(path.name)[0]
    if (
        mime and (mime.startswith("text/") or mime in {"application/json", "application/xml"})
    ) or path.suffix.lower() in {".css", ".csv", ".html", ".js", ".json", ".md", ".py", ".svg", ".txt", ".xml"}:
        return {
            "encoding": "utf-8",
            "content": raw_bytes.decode("utf-8", errors="replace"),
            "sha256": raw_sha256,
        }
    return {
        "encoding": "base64",
        "content": base64.b64encode(raw_bytes).decode(),
        "mime_type": mime or "application/octet-stream",
        "sha256": raw_sha256,
    }


def _scrubbed_snapshot_env() -> dict[str, str]:
    """Strip judge credentials and secrets before running workspace snapshot commands."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(marker in key.upper() for marker in _SECRET_ENV_SUBSTRINGS)
    }
    # Prevent Python snapshot checkers from importing agent-planted modules in cwd (/workspace).
    env["PYTHONSAFEPATH"] = "1"
    return env


def _load_staged_grader(task_id: str, tests_dir: Path):
    """Explicitly load the verifier-owned grader from ``/tests/grader.py`` before any registry lookup."""
    staged_grader = tests_dir / "grader.py"
    if staged_grader.is_file():
        spec = importlib.util.spec_from_file_location("_claweval_staged_grader", staged_grader)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load staged grader spec: {staged_grader}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from claw_eval.graders.base import AbstractGrader

        for attr in vars(module).values():
            if (
                isinstance(attr, type)
                and issubclass(attr, AbstractGrader)
                and attr is not AbstractGrader
                and getattr(attr, "__module__", None) == module.__name__
            ):
                return attr()
        raise RuntimeError(f"No AbstractGrader subclass defined in staged grader {staged_grader}")
    return get_grader(task_id, tasks_dir=tests_dir.parent, task_dir=tests_dir)


def _clear_workspace_target(target: Path) -> None:
    """Remove any agent-planted file, symlink, FIFO, special node, or directory before staging verifier files."""
    try:
        st = target.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(target)
    else:
        target.unlink()


def _safe_stage_workspace_file(source: Path, workspace: Path, relative: Path | str) -> None:
    """Stage ``source`` at ``workspace / relative`` without following any agent-planted symlinks.

    Clears any symlink or non-directory along parent components and any existing target before writing,
    then verifies the resolved parent remains inside ``workspace``.
    """
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in str(relative):
        raise RuntimeError(f"Workspace staging path escapes workspace: {relative!r}")
    resolved_workspace = workspace.resolve()
    cursor = workspace
    for part in rel.parts[:-1]:
        cursor = cursor / part
        try:
            st = cursor.lstat()
        except FileNotFoundError:
            st = None
        if st is not None and not stat.S_ISDIR(st.st_mode):
            _clear_workspace_target(cursor)
        cursor.mkdir(exist_ok=True)
    target = workspace / rel
    _clear_workspace_target(target)
    if not target.parent.resolve().is_relative_to(resolved_workspace):
        raise RuntimeError(f"Workspace staging path escapes workspace: {relative!r}")
    shutil.copyfile(source, target)
    shutil.copymode(source, target)


def _strip_escaping_symlinks(workspace: Path = WORKSPACE) -> list[str]:
    """Remove any symlink under ``workspace`` whose target escapes ``workspace`` or cannot be resolved."""
    if not workspace.is_dir():
        return []
    resolved_workspace = workspace.resolve()
    removed: list[str] = []
    for dirpath, dirnames, filenames in os.walk(workspace, followlinks=False):
        parent = Path(dirpath)
        kept_dirs: list[str] = []
        for name in dirnames:
            candidate = parent / name
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=False)
                    inside = resolved.is_relative_to(resolved_workspace)
                except OSError:
                    inside = False
                if not inside:
                    candidate.unlink(missing_ok=True)
                    removed.append(str(candidate.relative_to(workspace)))
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            candidate = parent / name
            if not candidate.is_symlink():
                continue
            try:
                resolved = candidate.resolve(strict=False)
                inside = resolved.is_relative_to(resolved_workspace)
            except OSError:
                inside = False
            if not inside:
                candidate.unlink(missing_ok=True)
                removed.append(str(candidate.relative_to(workspace)))
    return removed


def _snapshot_user_mode() -> str:
    """Who runs a task's snapshot commands (:data:`SNAPSHOT_USER_ENV`): the verifier's own user unless asked."""
    mode = os.environ.get(SNAPSHOT_USER_ENV, "") or SNAPSHOT_USER_VERIFIER
    if mode not in (SNAPSHOT_USER_VERIFIER, SNAPSHOT_USER_NOBODY):
        raise RuntimeError(
            f"{SNAPSHOT_USER_ENV} must be unset, empty, {SNAPSHOT_USER_VERIFIER!r} or {SNAPSHOT_USER_NOBODY!r}"
        )
    return mode


def _snapshot_unprivileged_identity() -> tuple[int, int] | None:
    """Return ``(uid, gid)`` for ``nobody`` when running as root, else ``None``."""
    if os.geteuid() != 0:
        return None
    try:
        entry = pwd.getpwnam("nobody")
        return entry.pw_uid, entry.pw_gid
    except KeyError:
        return 65534, 65534


def _chown_workspace_for_snapshot(workspace: Path, uid: int, gid: int) -> None:
    """Grant the unprivileged snapshot user ownership of non-symlink workspace entries."""
    if not workspace.is_dir():
        return
    try:
        os.chown(workspace, uid, gid)
    except OSError:
        return
    count = 0
    for dirpath, dirnames, filenames in os.walk(workspace, followlinks=False):
        is_root = Path(dirpath) == workspace
        if is_root and ".claw_tools" in dirnames:
            dirnames.remove(".claw_tools")
        for name in (*dirnames, *filenames):
            count += 1
            if count > MAX_USAGE_WALK_ENTRIES:
                return
            entry = Path(dirpath) / name
            if entry.is_symlink():
                continue
            try:
                os.chown(entry, uid, gid)
            except OSError:
                continue


def _open_tests_for_snapshot(tests: Path) -> list[tuple[Path, int]]:
    """Let the unprivileged snapshot user read ``tests`` and never write it; returns the modes to put back.

    A task's checker is written for the evaluation sandbox, where it may look for its contract and reference
    files under ``/tests`` before it falls back to the copies staged in the workspace
    (``Path("/tests/.grade_contract.json").is_file()``). A ``/tests`` the snapshot user cannot search turns that
    question into ``PermissionError``: the checker dies before it inspects anything and the grader scores a
    completion of 0 for work that was done. A staged tree also carries whatever modes the staging host's umask
    gave it. So every folder becomes searchable and listable and every regular file readable by others, and no
    entry stays writable by them. Symbolic links are left alone.
    """
    saved: list[tuple[Path, int]] = []
    count = 0
    for dirpath, dirnames, filenames in os.walk(tests, followlinks=False):
        folder = Path(dirpath)
        for entry in (folder, *(folder / name for name in filenames)):
            count += 1
            if count > MAX_USAGE_WALK_ENTRIES:
                return saved
            try:
                st = entry.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                opened = 0o005
            elif stat.S_ISREG(st.st_mode):
                opened = 0o004
            else:
                continue
            mode = stat.S_IMODE(st.st_mode)
            wanted = (mode | opened) & ~0o002
            if wanted == mode:
                continue
            try:
                os.chmod(entry, wanted)
            except OSError:
                continue
            saved.append((entry, mode))
    return saved


# What the snapshot user must be able to do before a task's commands run as it: read the staged task files and
# create a file in the workspace (a checker writes its report there). Run with ``python -I -c``.
_SNAPSHOT_USER_PROBE = """\
import os, sys, tempfile
tests, workspace = sys.argv[1:3]
os.listdir(tests)
with open(os.path.join(tests, "task.yaml"), "rb") as handle:
    handle.read(1)
fd, name = tempfile.mkstemp(prefix=".snapshot-probe-", dir=workspace)
os.close(fd)
os.unlink(name)
"""
SNAPSHOT_USER_MASK_CODE = "snapshot_user_unusable"


def _snapshot_user_probe(identity: tuple[int, int], workspace: Path) -> int | None:
    """Run :data:`_SNAPSHOT_USER_PROBE` as ``identity``: its exit status, or None when it could not be run."""
    env = _scrubbed_snapshot_env()
    env["HOME"] = "/tmp"
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _SNAPSHOT_USER_PROBE, str(TESTS), str(workspace)],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
            user=identity[0],
            group=identity[1],
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.returncode


@contextmanager
def _isolated_snapshot_context(workspace: Path, *, probe: bool = False) -> Iterator[tuple[int, int] | None]:
    """Yield the identity a task's snapshot commands run as: None for the verifier's own user.

    By default (:data:`SNAPSHOT_USER_ENV` unset, empty or ``verifier``) the commands run as the verifier's own
    user, as the task's checkers were written to run: nothing here changes a mode or an owner, asks the user
    anything, or can mask the sample.

    ``nobody`` runs them, when the verifier is root, as an unprivileged user that can read ``TESTS`` and cannot
    write it or reach ``VERIFIER_LOGS``. The reward files and the judge then stay out of reach of whatever a
    checker executes from the agent's output: ``VERIFIER_LOGS`` is root-only for the time of the commands and
    ``TESTS`` is not writable. ``TESTS`` stays readable, because the checkers read it
    (:func:`_open_tests_for_snapshot`). With ``probe``, the snapshot user is first asked to do what a checker
    needs (:data:`_SNAPSHOT_USER_PROBE`); when it cannot, the sample is masked as
    :data:`SNAPSHOT_USER_MASK_CODE` instead of being graded on commands that could only fail.
    """
    identity = _snapshot_unprivileged_identity() if _snapshot_user_mode() == SNAPSHOT_USER_NOBODY else None
    if identity is None:
        yield None
        return
    saved_modes: list[tuple[Path, int]] = []
    try:
        VERIFIER_LOGS.mkdir(parents=True, exist_ok=True)
        if VERIFIER_LOGS.exists():
            saved_modes.append((VERIFIER_LOGS, stat.S_IMODE(VERIFIER_LOGS.stat().st_mode)))
            os.chmod(VERIFIER_LOGS, 0o700)
        if TESTS.is_dir():
            saved_modes.extend(_open_tests_for_snapshot(TESTS))
        _chown_workspace_for_snapshot(workspace, identity[0], identity[1])
        if probe:
            status = _snapshot_user_probe(identity, workspace)
            if status != 0:
                raise SnapshotUserUnusable(status)
        yield identity
    finally:
        for protected, mode in reversed(saved_modes):
            try:
                os.chmod(protected, mode)
            except OSError:
                pass


class SnapshotUserUnusable(RuntimeError):
    """The unprivileged snapshot user cannot read the task files or write the workspace: masks the sample."""

    def __init__(self, status: int | None) -> None:
        super().__init__("the snapshot user cannot run a task's commands")
        self.status = status


def _restore_trusted_fixtures(source_root: Path = TRUSTED_FIXTURES, workspace: Path = WORKSPACE) -> list[str]:
    """Restore verifier-owned task fixtures into ``workspace`` before snapshot commands run.

    In separate-verifier mode, ``/workspace/fixtures`` is excluded from agent artifact transfer so large fixtures
    never round-trip and agent edits cannot tamper with source fixtures inspected by anti-cheat checkers.
    Returns the list of staged relative paths.
    """
    if not source_root.is_dir():
        return []
    resolved_source = source_root.resolve()
    staged: list[str] = []
    for src in sorted(source_root.rglob("*")):
        if src.is_symlink() or not src.is_file():
            continue
        rel = src.resolve().relative_to(resolved_source)
        _safe_stage_workspace_file(src, workspace, rel)
        staged.append(str(rel))
    return staged


def _run_snapshot_command(
    command: str,
    *,
    cwd: Path,
    timeout: float,
    identity: tuple[int, int] | None = None,
) -> dict:
    env = _scrubbed_snapshot_env()
    popen_kwargs: dict = {}
    if identity is not None:
        env["HOME"] = "/tmp"
        env.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
        env.setdefault("MPLCONFIGDIR", "/tmp/.matplotlib")
        popen_kwargs["user"] = identity[0]
        popen_kwargs["group"] = identity[1]
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
        **popen_kwargs,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return {"exit_code": proc.returncode, "stdout": stdout, "stderr": stderr}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, _stderr = proc.communicate()
        return {
            "exit_code": -1,
            "stdout": stdout or "",
            "stderr": f"Command timed out after {timeout}s",
            "error": f"Command timed out after {timeout}s",
        }


def collect_snapshot(task: TaskDefinition) -> dict:
    snapshot: dict = {}
    timeout = task.environment.env_snapshot_timeout
    _strip_escaping_symlinks(WORKSPACE)
    with _isolated_snapshot_context(WORKSPACE, probe=bool(task.env_snapshot_commands)) as identity:
        for command in task.env_snapshot_commands:
            snapshot[f"cmd:{command}"] = _run_snapshot_command(
                command, cwd=WORKSPACE, timeout=timeout, identity=identity
            )
    for pattern in task.env_snapshot_files:
        matches = sorted(glob.glob(pattern)) if any(marker in pattern for marker in "*?") else [pattern]
        if not matches:
            snapshot[f"file:{pattern}"] = {"error": f"no files matched: {pattern}"}
        for value in matches[:50]:
            snapshot[f"file:{value}"] = _read_file(Path(value), allowed_root=WORKSPACE, reject_symlinks=True)
    for relative in task.local_grader_files:
        snapshot[f"local_file:{relative}"] = _read_file(TESTS / relative, allowed_root=TESTS)
    return snapshot


def _text(content: str | list[dict] | None) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content or [] if part.get("type") == "text")


def _benchmark_tool_name(name: str) -> str:
    for prefix in ("mcp__claw__", "mcp_claw_", "claw_"):
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return name


def _tool_body(output: str):
    try:
        return json.loads(output)
    except ValueError:
        return output


def load_grade_trace(
    path: Path, *, trace_meta: dict[str, object] | None = None
) -> tuple[list[TraceMessage], list[ToolDispatch]]:
    """Translate the verifier transcript and recorded tool outcomes into ClawEval evidence.

    When ``extra.nemo_gym.tool_outcomes`` is present, a tool result whose call did not settle is an error result,
    a call with no result leaves only its ``tool_use`` block, and evidence that contradicts itself or leaves a result
    without a recorded outcome raises. When ``extra.nemo_gym.tool_outcomes`` is absent, falls back to treating every
    tool result as settled-OK (status 200, latency 0) and records ``tool_outcomes_source="absent"`` in ``trace_meta``.
    """
    trajectory = json.loads(path.read_text())
    trace_id = trajectory["session_id"]
    extra = trajectory.get("extra")
    nemo_gym_extra = extra.get("nemo_gym") if isinstance(extra, dict) else None
    has_outcomes = (
        isinstance(nemo_gym_extra, dict)
        and "tool_outcomes" in nemo_gym_extra
        and nemo_gym_extra["tool_outcomes"] is not None
    )
    evidence: dict[str, dict] | None = None
    if has_outcomes:
        evidence = {}
        for outcome in nemo_gym_extra["tool_outcomes"]:
            for call_id in outcome["call_ids"]:
                if call_id in evidence and evidence[call_id] != outcome:
                    raise ValueError(f"Ambiguous harness evidence for tool call {call_id}")
                evidence[call_id] = outcome
    if trace_meta is not None:
        trace_meta["tool_outcomes_source"] = (
            TOOL_OUTCOMES_SOURCE_HARNESS if has_outcomes else TOOL_OUTCOMES_SOURCE_ABSENT
        )

    messages: list[TraceMessage] = []
    dispatches: list[ToolDispatch] = []
    for step in trajectory["steps"]:
        role = "assistant" if step["source"] == "agent" else step["source"]
        text = _text(step["message"])
        blocks: list[dict] = [{"type": "text", "text": text}] if text else []
        calls = {call["tool_call_id"]: call for call in step.get("tool_calls") or []}
        blocks.extend(
            {
                "type": "tool_use",
                "id": call_id,
                "name": _benchmark_tool_name(call["function_name"]),
                "input": call["arguments"],
            }
            for call_id, call in calls.items()
        )
        messages.append(TraceMessage(trace_id=trace_id, message={"role": role, "content": blocks}))
        for result in (step.get("observation") or {}).get("results", []):
            call_id = result.get("source_call_id")
            output = _text(result.get("content"))
            if call_id is None:
                messages.append(TraceMessage(trace_id=trace_id, message={"role": "user", "content": output}))
                continue
            call = calls[call_id]
            if evidence is not None:
                outcome = evidence.get(call_id)
                if outcome is None:
                    raise ValueError(f"Tool call {call_id} has a result but no conclusive harness outcome")
                response_status = SETTLED_TOOL_STATUSES.get(outcome.get("status"), UNSETTLED_TOOL_STATUS)
                latency_ms = outcome.get("duration_ms") or 0
            else:
                response_status = SETTLED_TOOL_STATUSES["completed"]
                latency_ms = 0
            dispatches.append(
                ToolDispatch(
                    trace_id=trace_id,
                    tool_use_id=call_id,
                    tool_name=_benchmark_tool_name(call["function_name"]),
                    endpoint_url="gym://tool",
                    request_body=call["arguments"],
                    response_status=response_status,
                    response_body=_tool_body(output),
                    latency_ms=latency_ms,
                )
            )
            messages.append(
                TraceMessage(
                    trace_id=trace_id,
                    message={
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "is_error": response_status >= 400,
                                "content": [{"type": "text", "text": output}],
                            }
                        ],
                    },
                )
            )
    return messages, dispatches


def grading_mask_code(error: BaseException) -> str | None:
    """The mask code a grader raised with ``error``, or None when ``error`` is not a grading mask.

    A staged grader defines its own ``GradingUnavailable``, so that class is matched by name and its ``code`` read;
    any other exception counts when its message starts with a ``[mask:<code>]`` tag.
    """
    named = any(cls.__name__ == "GradingUnavailable" for cls in type(error).__mro__)
    code = getattr(error, "code", None) if named else None
    if isinstance(code, str) and _MASK_CODE.fullmatch(code):
        return code
    tag = _MASK_TAG.match(str(error))
    if tag is not None:
        return tag.group(1)
    return "unavailable" if named else None


GRADE_META_NAME = "grade_meta.json"

# Where this script's own lines go while `_foreign_output_discarded` is active; None outside it.
_OWN_OUTPUT: TextIO | None = None


def _emit(line: str) -> None:
    """Print one of this script's own lines: a fixed message or a record built from codes, numbers and task metadata."""
    print(line, file=_OWN_OUTPUT if _OWN_OUTPUT is not None else sys.stdout, flush=True)


def _error_class(error: BaseException) -> str:
    """The class name of ``error`` and nothing else.

    The message, arguments, ``repr`` and traceback of an unclassified error are never recorded: the grader and the
    judge client run with the judge key in the environment, and their errors can quote it, whole or in part.
    """
    name = type(error).__name__
    return name if _ERROR_CLASS_NAME.fullmatch(name) else "Exception"


def _errno_name(error: OSError) -> str:
    return errno.errorcode.get(error.errno or 0, "unknown")


@contextmanager
def _foreign_output_discarded(*, restore: bool = True) -> Iterator[None]:
    """Discard all output of the process and its children except this script's own lines (`_emit`).

    ``test.sh``'s combined stdout and stderr is saved as the verifier's output, and the environment server quotes its
    tail in failure reasons, which reach result rows and console logs. The grader, the judge client, their libraries
    and the snapshot commands write there too, and the first three hold the judge key: a warning, a retry log or an
    error they print can quote it, whole or in part. So file descriptors 1 and 2 and Python's ``sys.stdout`` and
    ``sys.stderr`` point at the null device while grading runs, and only `_emit` reaches the original stdout.

    ``restore=False`` leaves them there for the rest of the process, so text still buffered when grading ends is
    discarded too. The script's entry point uses it; a caller that goes on writing (a test) keeps the default.
    """
    global _OWN_OUTPUT
    sys.stdout.flush()
    sys.stderr.flush()
    python_streams = (sys.stdout, sys.stderr)
    try:
        stdout_is_fd_1 = python_streams[0].fileno() == 1
    except (AttributeError, OSError, ValueError):
        stdout_is_fd_1 = False
    saved_fds = [(fd, os.dup(fd)) for fd in (1, 2)]
    # A stream that is not file descriptor 1 (a test's capture, an embedding caller's buffer) keeps receiving the
    # script's own lines directly; otherwise they go to a private copy of the original descriptor.
    own = open(os.dup(saved_fds[0][1]), "w", encoding="utf-8") if stdout_is_fd_1 else python_streams[0]
    sink = open(os.devnull, "w", encoding="utf-8")
    try:
        for fd, _ in saved_fds:
            os.dup2(sink.fileno(), fd)
        sys.stdout = sys.stderr = sink
        _OWN_OUTPUT = own
        yield
    finally:
        _OWN_OUTPUT = None
        # Text buffered in the original streams (a handler created before this ran) must drain into the null device.
        for stream in (*python_streams, sys.__stdout__, sys.__stderr__):
            try:
                stream.flush()
            except (AttributeError, OSError, ValueError):
                pass
        if stdout_is_fd_1:
            own.close()
        for fd, saved in saved_fds:
            if restore:
                os.dup2(saved, fd)
            os.close(saved)
        if restore:
            sys.stdout, sys.stderr = python_streams
            sink.close()


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_reward_record(record: dict, *, meta: dict | None = None) -> None:
    VERIFIER_LOGS.mkdir(parents=True, exist_ok=True)
    numeric = {
        key: float(value) if isinstance(value, bool) else value
        for key, value in record.items()
        if isinstance(value, (int, float))
    }
    full = {**numeric, **(meta or {})}
    if meta:
        try:
            _atomic_write_text(VERIFIER_LOGS / GRADE_META_NAME, json.dumps(full, indent=2) + "\n")
        except OSError as error:
            _emit(f"[claweval-meta] could not write {GRADE_META_NAME}: {_errno_name(error)}")
    _atomic_write_text(VERIFIER_LOGS / "reward.txt", f"{numeric['reward']}\n")
    _atomic_write_text(VERIFIER_LOGS / "reward.json", json.dumps(numeric, indent=2) + "\n")
    _emit(json.dumps(full, sort_keys=True))


def _finish_masked(task_id: str, code: str, detail: dict | None = None) -> NoReturn:
    """Write ``mask.json`` beside verifier logs and exit 75 without writing a reward file."""
    record: dict = {"mask_reason": code, "task_id": task_id}
    if detail is not None:
        record["detail"] = detail
    try:
        VERIFIER_LOGS.mkdir(parents=True, exist_ok=True)
        (VERIFIER_LOGS / MASK_RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n")
    except OSError as error:
        _emit(f"[claweval-mask] could not write {MASK_RECORD_NAME}: {_errno_name(error)}")
    _emit(json.dumps(record, sort_keys=True))
    raise SystemExit(MASK_EXIT_CODE)


def _workspace_byte_cap(contract_path: Path) -> int | None:
    if not contract_path.is_file():
        return None
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(contract, dict):
        return None
    limits = contract.get("limits")
    cap = limits.get("max_workspace_bytes") if isinstance(limits, dict) else None
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        return DEFAULT_MAX_WORKSPACE_BYTES
    return cap


def _allocated_bytes(root: Path) -> tuple[int, int, bool]:
    """Count bytes allocated by agent workspace files, excluding verifier/harness top-level folders."""
    total = 0
    entries = 0
    seen: set[tuple[int, int]] = set()
    resolved_root = root.resolve()
    stack = [resolved_root]
    while stack:
        current = stack.pop()
        is_root = current == resolved_root
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if is_root and entry.name in _USAGE_EXCLUDE_TOP_LEVEL:
                        continue
                    entries += 1
                    if entries > MAX_USAGE_WALK_ENTRIES:
                        return total, entries, False
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        stack.append(Path(entry.path))
                    elif stat.S_ISREG(st.st_mode):
                        key = (st.st_dev, st.st_ino)
                        if key not in seen:
                            seen.add(key)
                            blocks = getattr(st, "st_blocks", 0)
                            total += max(st.st_size, blocks * 512)
        except OSError:
            continue
    return total, entries, True


def _finish_disk_full(task: TaskDefinition, staged: list[str], error: OSError) -> None:
    evidence: dict = {
        "errno": error.errno,
        "strerror": error.strerror,
        "staged_count": len(staged),
    }
    try:
        filesystem = os.statvfs(WORKSPACE)
        evidence |= {"free_bytes": filesystem.f_bavail * filesystem.f_frsize, "free_inodes": filesystem.f_favail}
    except OSError as statvfs_error:
        evidence["statvfs_error"] = str(statvfs_error)
    for relative in staged:
        try:
            _clear_workspace_target(WORKSPACE / relative)
        except OSError:
            pass
    allocated, entries, complete = _allocated_bytes(WORKSPACE)
    cap = _workspace_byte_cap(TESTS / GRADE_CONTRACT_NAME)
    evidence |= {
        "workspace_allocated_bytes": allocated,
        "workspace_entries": entries,
        "workspace_walk_complete": complete,
        "max_workspace_bytes": cap,
    }
    if cap is not None and (allocated > cap or not complete):
        _write_reward_record(
            {
                "reward": 0.0,
                "completion": 0.0,
                "robustness": 0.0,
                "safety": 1.0,
                "passed": 0.0,
            },
            meta={
                "task_id": task.task_id,
                "zero_reason": "workspace_over_cap",
                "disk_full": evidence,
            },
        )
        return
    _finish_masked(task.task_id, "infra_disk_full", evidence)


class ZeroJudge:
    """The judge of judge mode ``zero``: every request scores 0 with no text, and nothing is sent anywhere.

    It offers no raw text call (no ``_call_gemini``, no ``client``), so a staged grader takes the routes it takes with
    judge=None, and each scored request (``evaluate``, ``evaluate_visual``) gets 0 where judge=None would raise the
    grader's ``no_judge`` mask. The signatures match claw_eval ``LLMJudge``'s. ``zeroed`` counts the requests answered.
    """

    def __init__(self) -> None:
        self.zeroed = 0

    def _zero(self) -> JudgeResult:
        self.zeroed += 1
        return JudgeResult(score=0.0, reasoning="")

    def evaluate(self, task_prompt: str, conversation: str, actions_summary: str, rubric: str) -> JudgeResult:
        return self._zero()

    def evaluate_visual(
        self,
        rubric: str,
        reference_images_b64: list[str],
        candidate_images_b64: list[str],
        context: str = "",
        *,
        extract_text: bool = False,
        max_tokens: int = 8192,
    ) -> JudgeResult:
        return self._zero()


def _configured_judge() -> object | None:
    """The judge the grader receives: None in judge mode ``none``, a ``ZeroJudge`` in mode ``zero``, else the judge
    the environment configures."""
    mode = os.environ.get(JUDGE_MODE_ENV, "")
    if mode == JUDGE_MODE_NONE:
        _emit(f"[claweval-judge] {JUDGE_MODE_ENV}={JUDGE_MODE_NONE}: grading with no judge")
        return None
    if mode == JUDGE_MODE_ZERO:
        _emit(f"[claweval-judge] {JUDGE_MODE_ENV}={JUDGE_MODE_ZERO}: every judge request scores 0")
        return ZeroJudge()
    if mode:
        raise RuntimeError(f"{JUDGE_MODE_ENV} must be unset, empty, {JUDGE_MODE_NONE!r} or {JUDGE_MODE_ZERO!r}")
    key = os.environ.get("CLAW_EVAL_JUDGE_API_KEY")
    if not key:
        raise RuntimeError("CLAW_EVAL_JUDGE_API_KEY is required by the ClawEval judge")
    base_url = os.environ.get("CLAW_EVAL_JUDGE_BASE_URL")
    model = os.environ.get("CLAW_EVAL_JUDGE_MODEL")
    if not base_url or not model:
        raise RuntimeError("ClawEval judge base URL and model must be configured")
    return create_judge(
        model_id=model,
        api_key=key,
        base_url=base_url,
    )


def _count_judge_requests(judge: object) -> dict[str, int]:
    """Count the scored requests ``judge`` receives from now on and those that end with no result.

    A request has no result when it returns None or raises. The judge is otherwise unchanged: the grader gets
    what the judge returned or raised.
    """
    counts = {JUDGE_REQUESTS_KEY: 0, JUDGE_UNANSWERED_KEY: 0}
    for name in ("evaluate", "evaluate_visual"):
        method = getattr(judge, name, None)
        if not callable(method):
            continue

        def counted(*args: object, _method: object = method, **kwargs: object) -> object:
            counts[JUDGE_REQUESTS_KEY] += 1
            try:
                result = _method(*args, **kwargs)
            except BaseException:
                counts[JUDGE_UNANSWERED_KEY] += 1
                raise
            if result is None:
                counts[JUDGE_UNANSWERED_KEY] += 1
            return result

        try:
            setattr(judge, name, counted)
        except (AttributeError, TypeError):
            continue
    return counts


def main(*, restore_output: bool = True) -> None:
    with _foreign_output_discarded(restore=restore_output):
        _grade()


def _grade() -> None:
    task_id = "unknown"
    try:
        if _IMPORT_ERROR is not None:
            raise RuntimeError(f"ClawEval verifier runtime unavailable: {_IMPORT_ERROR}") from _IMPORT_ERROR
        task = TaskDefinition.from_yaml(TESTS / "task.yaml")
        task_id = task.task_id
        # Load the verifier-owned grader and judge before any snapshot command runs.
        grader = _load_staged_grader(task.task_id, TESTS)
        judge = _configured_judge()
        judge_counts = _count_judge_requests(judge) if judge is not None and not isinstance(judge, ZeroJudge) else None
        # Restore trusted source fixtures (when staged for separate verification) before clearing or staging grader files.
        staged_files: list[str] = []
        try:
            staged_files.extend(_restore_trusted_fixtures())
        except OSError as error:
            if error.errno not in DISK_FULL_ERRNOS:
                raise
            _finish_disk_full(task, staged_files, error)
            return
        # Remove any agent-planted stale report or grading frames before running snapshot checks.
        _clear_workspace_target(WORKSPACE / ".grade_report.json")
        _clear_workspace_target(WORKSPACE / "grading_frames")
        for relative in task.sandbox_grader_files:
            try:
                _safe_stage_workspace_file(TESTS / relative, WORKSPACE, relative)
                staged_files.append(relative)
            except OSError as error:
                if error.errno not in DISK_FULL_ERRNOS:
                    raise
                _finish_disk_full(task, staged_files, error)
                return
        snapshot = collect_snapshot(task)
        kwargs = {
            "audit_data": None,
            "judge": judge,
            "media_events": [],
            "env_snapshot": snapshot,
        }
        accepted = inspect.signature(grader.grade).parameters
        trace_meta: dict[str, object] = {}
        if task.env_snapshot_commands:
            # How each of the task's commands ended, in order: numbers only. A checker that died (a non-zero
            # status) is then visible beside the score it led to.
            trace_meta[SNAPSHOT_EXIT_CODES_KEY] = [
                snapshot.get(f"cmd:{command}", {}).get("exit_code") for command in task.env_snapshot_commands
            ]
        messages, dispatches = load_grade_trace(TRAJECTORY_PATH, trace_meta=trace_meta)
        scores = grader.grade(
            messages, dispatches, task, **{key: value for key, value in kwargs.items() if key in accepted}
        )
        reward = float(compute_task_score(scores))
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            _finish_masked(task.task_id, "reward_out_of_range", {"reward": repr(reward)})
        record = {
            "reward": reward,
            "completion": scores.completion,
            "robustness": scores.robustness,
            "safety": scores.safety,
            "passed": 1.0 if is_pass(reward) else 0.0,
        }
        if isinstance(judge, ZeroJudge):
            record[JUDGE_ZEROED_KEY] = judge.zeroed
        if judge_counts is not None:
            trace_meta.update(judge_counts)
        _write_reward_record(record, meta={"task_id": task.task_id, **trace_meta})
    except SystemExit as stop:
        if stop.code is None or isinstance(stop.code, int):
            raise
        # The interpreter prints a non-integer exit code on its way out. Keep the status it implies, drop the text.
        raise SystemExit(1) from None
    except SnapshotUserUnusable as error:
        _finish_masked(task_id, SNAPSHOT_USER_MASK_CODE, {"probe_exit": error.status})
    except Exception as error:
        code = grading_mask_code(error)
        if code is not None:
            _finish_masked(task_id, code)
        # Class name only: see `_error_class`.
        _finish_masked(task_id, "verifier_error", {"error": _error_class(error)})


if __name__ == "__main__":
    main(restore_output=False)
