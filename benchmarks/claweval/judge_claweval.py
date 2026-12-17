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
from typing import Iterator, NoReturn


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


@contextmanager
def _isolated_snapshot_context(workspace: Path) -> Iterator[tuple[int, int] | None]:
    """Lock ``TESTS`` and ``VERIFIER_LOGS`` to root-only while running unprivileged snapshot commands."""
    identity = _snapshot_unprivileged_identity()
    if identity is None:
        yield None
        return
    saved_modes: list[tuple[Path, int]] = []
    try:
        VERIFIER_LOGS.mkdir(parents=True, exist_ok=True)
        for protected in (TESTS, VERIFIER_LOGS):
            if protected.exists():
                saved_modes.append((protected, stat.S_IMODE(protected.stat().st_mode)))
                os.chmod(protected, 0o700)
        _chown_workspace_for_snapshot(workspace, identity[0], identity[1])
        yield identity
    finally:
        for protected, mode in saved_modes:
            try:
                os.chmod(protected, mode)
            except OSError:
                pass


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
    with _isolated_snapshot_context(WORKSPACE) as identity:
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
            print(f"[claweval-meta] could not write {GRADE_META_NAME}: {error}", file=sys.stderr, flush=True)
    _atomic_write_text(VERIFIER_LOGS / "reward.txt", f"{numeric['reward']}\n")
    _atomic_write_text(VERIFIER_LOGS / "reward.json", json.dumps(numeric, indent=2) + "\n")
    print(json.dumps(full, sort_keys=True), flush=True)


def _finish_masked(task_id: str, code: str, detail: dict | None = None) -> NoReturn:
    """Write ``mask.json`` beside verifier logs and exit 75 without writing a reward file."""
    record: dict = {"mask_reason": code, "task_id": task_id}
    if detail is not None:
        record["detail"] = detail
    try:
        VERIFIER_LOGS.mkdir(parents=True, exist_ok=True)
        (VERIFIER_LOGS / MASK_RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n")
    except OSError as error:
        print(f"[claweval-mask] could not write {MASK_RECORD_NAME}: {error}", file=sys.stderr, flush=True)
    print(json.dumps(record, sort_keys=True), flush=True)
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
        print(f"[claweval-judge] {JUDGE_MODE_ENV}={JUDGE_MODE_NONE}: grading with no judge", flush=True)
        return None
    if mode == JUDGE_MODE_ZERO:
        print(f"[claweval-judge] {JUDGE_MODE_ENV}={JUDGE_MODE_ZERO}: every judge request scores 0", flush=True)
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


def main() -> None:
    task_id = "unknown"
    try:
        if _IMPORT_ERROR is not None:
            raise RuntimeError(f"ClawEval verifier runtime unavailable: {_IMPORT_ERROR}") from _IMPORT_ERROR
        task = TaskDefinition.from_yaml(TESTS / "task.yaml")
        task_id = task.task_id
        # Load the verifier-owned grader and judge before any snapshot command runs.
        grader = _load_staged_grader(task.task_id, TESTS)
        judge = _configured_judge()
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
        _write_reward_record(record, meta={"task_id": task.task_id, **trace_meta})
    except SystemExit:
        raise
    except Exception as error:
        code = grading_mask_code(error)
        if code is not None:
            _finish_masked(task_id, code)
        _finish_masked(task_id, "verifier_error", {"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
