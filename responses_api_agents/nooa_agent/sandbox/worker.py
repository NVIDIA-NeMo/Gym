#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One NOOA MLE episode inside the sandbox; model calls go to the Gym relay.

Runs under the NOOA image's interpreter (packaged ``nooa``, ``nooa_bench``, ``nooa_cli``),
never in the Gym process. It wraps ``nooa_bench.mlebench_adapter``:

- the LLM is ``RelayLLM``: each call is posted to the Gym agent's relay
  (``NOOA_RELAY_ADDRESS``), which makes the real Gym model call;
- the fail-closed ``leak_preflight.py`` runs here before the agent is built (exit 3 on failure);
- the relay token comes on stdin and goes on every call; with ``--harden`` the worker drops
  all capabilities and becomes non-dumpable first (``relay_secret.py``);
- ``self.gpu`` (GPU worker queue) is installed only when ``NOOA_SPLIT_QUEUE_DIR`` is set;
- task text, validator and instructions are found next to this file;
- with ``NOOA_OSB_SOCKET`` set, ``self.shell`` runs in this episode's own OpenSandbox sandbox
  through the node's broker (``osb/``); Python cells, the relay and ``self.gpu`` stay here.

Paths come from the environment: DATA_DIR, SUBMISSION_DIR, CODE_DIR, LOGS_DIR,
NOOA_WORKING_DIR (and NOOA_TASK_ROOT, NOOA_RUNS_ROOT for the GPU queue).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import http.client
import json
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nooa.runtime.actor as nooa_actor  # noqa: E402
import nooa.unifiedllm as unifiedllm_pkg  # noqa: E402
import nooa_bench.mlebench_adapter as adapter  # noqa: E402
from nooa import Context  # noqa: E402
from nooa.agentdoc import TruncatingStringIO, doc  # noqa: E402
from nooa.config.truncation_config import CaptureConfig, TruncationConfig  # noqa: E402
from nooa.errors.formatting import format_error_for_llm  # noqa: E402
from nooa.tools.shell_tools import ShellResult, ShellTools  # noqa: E402
from nooa.unifiedllm import LLMResponse, ToolCall, UnifiedLLM  # noqa: E402
from nooa_bench.bench_agent import BenchAgent as PackagedBenchAgent  # noqa: E402
from nooa_cli.tools.repo_tools import RepoTools  # noqa: E402
from relay_secret import TOKEN_HEADER, harden, read_token  # noqa: E402
from task_timing import get_task_timing  # noqa: E402
from validation_prompt import rewrite_validation_instructions  # noqa: E402
from workspace_prompt import rewrite_workspace_paths  # noqa: E402


logger = logging.getLogger("nooa_bench.gym_sandbox_worker")
_active_agent: "SandboxBenchAgent | None" = None
_shutdown_signal: int | None = None
PREFLIGHT_FAILED = 3
VALIDATION_SCRIPT = HERE / "validate_submission.sh"
GPU_ENABLED = bool(os.environ.get("NOOA_SPLIT_QUEUE_DIR"))
OSB_SOCKET = os.environ.get("NOOA_OSB_SOCKET")  # self.shell in OpenSandbox (broker socket)
if OSB_SOCKET:
    sys.path.insert(0, str(HERE / "osb"))
# Command caps (Gym change; None: no cap). A larger model-chosen timeout= is lowered to them.
# --max-shell-secs: one self.shell.run command. --max-gpu-secs: one self.gpu.run command's run
# time, counted from its start on the GPU; --max-gpu-queue-secs: how long it may wait for one.
# The Gym runner sets the cell timeout from these.
MAX_SHELL_SECS: float | None = None
# Alerts in the per-turn budget block (same as the eval harness, code-a10).
CONTEXT_WINDOW: int | None = None
CONTEXT_USED = {"tokens": 0}  # prompt + reply tokens of the latest model call
CONTEXT_WARN_FRACTION = 0.85
NO_OWN_FILE_ALERT_SECS = 1200
MAX_GPU_SECS: float | None = None
MAX_GPU_QUEUE_SECS: float = 0.0
# --early-finish-refusals: see install_finish_guard (0: off).
EARLY_FINISH_REFUSALS = 0


def capped(timeout: float, cap: float | None) -> float:
    return timeout if cap is None else min(timeout, cap)


def gpu_hint() -> str:
    if not (GPU_ENABLED and MAX_GPU_SECS is not None):
        return ""
    return (
        f" Heavy training belongs on self.gpu.run (up to {MAX_GPU_SECS:.0f}s of GPU time): PyTorch, "
        "XGBoost with device='cuda', CatBoost with task_type='GPU'."
    )


def shell_limit_note(limit: float) -> str:
    """Told to the model when the shell cap killed its command."""
    return (
        f"\n[Command killed after its {limit:.0f}s timeout; it did not finish. self.shell.run "
        f"commands run at most {MAX_SHELL_SECS:.0f}s (a larger timeout= is lowered to that). "
        "Make CPU runs lighter: fewer folds, rows, features or boosting rounds, early stopping, "
        f"results saved to files.{gpu_hint()}]"
    )


def gpu_limit_note() -> str:
    """Told to the model when a GPU command ran out of time."""
    return (
        f"\n[GPU command stopped; it did not finish. self.gpu.run commands run at most "
        f"{MAX_GPU_SECS:.0f}s on the GPU, counted from when the job starts (queue wait is not "
        f"counted, up to {MAX_GPU_QUEUE_SECS:.0f}s). Make it shorter: fewer epochs, a smaller "
        "model or input size, early stopping, checkpoints saved to files.]"
    )


# ---- tool-output cap -------------------------------------------------------------------
# A cell's printed output (what the model reads back) keeps at most TOOL_OUTPUT_CAP_CHARS: the
# first and last halves, joined by a one-line marker. NOOA's default (50,000 chars per cell)
# let single steps add 10-50k tokens to the context. Eval's split adapter does the same.
TOOL_OUTPUT_CAP_CHARS = 16_000


class ToolOutputCap(TruncatingStringIO):
    def _format_truncation_notice(self, head, tail, total, head_chars, tail_chars, dropped) -> str:
        return (
            f"{head}\n[... {dropped:,} of {total:,} chars omitted (output cap {self._limit:,} chars); "
            f"to read more, write the output to a file and use grep/head/tail on it ...]\n{tail}"
        )


nooa_actor._make_capture_buffer = lambda limit, tail_chars, file_backed: ToolOutputCap(limit, tail_chars)
TOOL_OUTPUT_TRUNCATION = TruncationConfig(capture=CaptureConfig(max_stdout=TOOL_OUTPUT_CAP_CHARS))


# ---- relay LLM -------------------------------------------------------------------------


class RelayError(RuntimeError):
    """The relay refused or failed a call. ``terminal``: the episode is over."""

    def __init__(self, message: str, *, terminal: bool = False) -> None:
        super().__init__(message)
        self.terminal = terminal


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _connection(address: str, timeout: float) -> http.client.HTTPConnection:
    """``tcp:HOST:PORT`` (through the sandbox bridge) or ``unix:PATH``."""
    kind, _, rest = address.partition(":")
    if kind == "unix":
        return _UnixHTTPConnection(rest, timeout)
    host, _, port = rest.rpartition(":")
    return http.client.HTTPConnection(host, int(port), timeout=timeout)


def _post(address: str, path: str, payload: dict, timeout: float, token: str) -> tuple[int, dict]:
    connection = _connection(address, timeout)
    try:
        connection.request(
            "POST",
            path,
            body=json.dumps(payload),
            headers={"Content-Type": "application/json", TOKEN_HEADER: token},
        )
        response = connection.getresponse()
        body = response.read()
        return response.status, json.loads(body or b"{}")
    finally:
        connection.close()


def _fingerprint(message: dict[str, Any]) -> str:
    """Identify an echoed assistant turn: its tool-call ids, else its text and reasoning."""
    calls = message.get("tool_calls") or []
    if calls:
        return "tc:" + ",".join(str(call.get("id")) for call in calls)
    text = json.dumps([message.get("content") or "", message.get("reasoning_content") or ""])
    return "tx:" + hashlib.sha256(text.encode()).hexdigest()


class RelayLLM(UnifiedLLM):
    """NOOA LLM client whose calls are made by the Gym agent server (token capture, windows).

    Each echoed assistant turn is tagged with the relay id of the reply it repeats, so the
    Gym side can replay the exact model output instead of NOOA's chat-format echo.
    """

    def __init__(self, model: str, *, address: str, timeout: float, token: str, **config: Any) -> None:
        super().__init__(model=model, **config)
        self._address = address
        self._timeout = timeout
        self._token = token
        self._reply_ids: dict[str, str] = {}

    def call(self, messages, tools=None, output_model=None, **kwargs) -> LLMResponse:
        raise RuntimeError("RelayLLM supports async NOOA entrypoints only")

    def _message(self, message: Any) -> dict[str, Any]:
        if not isinstance(message, dict):
            message = getattr(message, "assistant_message", None) or {"role": "assistant", "content": str(message)}
        if message.get("role") == "assistant":
            reply_id = self._reply_ids.get(_fingerprint(message))
            if reply_id is not None:
                message = {**message, "relay_reply_id": reply_id}
        return message

    async def acall(self, messages, tools=None, output_model=None, **kwargs) -> LLMResponse:
        payload = {
            "messages": [self._message(message) for message in messages],
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.get_parameter_schema(strict=True),
                }
                for tool in tools or []
            ],
            "output_schema": (
                {"name": output_model.__name__, "schema": output_model.model_json_schema()}
                if output_model is not None
                else None
            ),
            # extra_body (chat_template_kwargs) is set on the Gym model server, and the
            # prompt cache key is a client-side hint; neither is forwarded.
            "kwargs": {
                key: value
                for key, value in kwargs.items()
                if key not in {"extra_body", "prompt_cache_key"} and _jsonable(value)
            },
        }
        status, body = await asyncio.to_thread(
            _post, self._address, "/nooa/v1/call", payload, self._timeout, self._token
        )
        if status != 200:
            raise RelayError(f"relay {status}: {body.get('detail', body)}", terminal=status == 409)
        tool_calls = [ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"]) for c in body["tool_calls"]]
        content = body["content"] or ""
        if not tool_calls and tools and "<tool_call>" in content:
            # As NOOA's CompletionClient: a tool call the server's parser left in the text.
            tool_calls = unifiedllm_pkg.unifiedllm._extract_xml_tool_calls(content)
        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in tool_calls
            ]
        parsed: Any = content
        if output_model is not None and not tool_calls:
            parsed = unifiedllm_pkg.unifiedllm._instantiate_output_model(
                output_model, unifiedllm_pkg.extract_and_parse_json(content or body.get("reasoning") or "")
            )
        response = LLMResponse(
            raw_response=body,
            content="" if tool_calls else parsed,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else body["finish_reason"],
            assistant_message=assistant,
            reasoning=body.get("reasoning"),
            usage=body.get("usage"),
        )
        CONTEXT_USED["tokens"] = int((body.get("usage") or {}).get("total_tokens") or 0)
        # NOOA echoes the reply as content (None with tool calls), reasoning and tool calls.
        echo = {
            "content": "" if tool_calls else content,
            "reasoning_content": body.get("reasoning"),
            "tool_calls": assistant.get("tool_calls"),
        }
        self._reply_ids[_fingerprint(echo)] = body["id"]
        return response


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


# ---- preflight -------------------------------------------------------------------------


def run_preflight(args: list[str], logs_dir: Path) -> bool:
    """Fail-closed leak check inside this sandbox, before any model call."""
    started = time.time()
    # litellm (imported with nooa) sets this cache path; the name matches the secret pattern.
    known = (
        [f"--allow-env=TIKTOKEN_CACHE_DIR={os.environ['TIKTOKEN_CACHE_DIR']}"]
        if "TIKTOKEN_CACHE_DIR" in os.environ
        else []
    )
    result = subprocess.run(
        [sys.executable, "-I", str(HERE / "leak_preflight.py"), *args, *known],
        capture_output=True,
        text=True,
        check=False,
    )
    record = {
        "returncode": result.returncode,
        "seconds": round(time.time() - started, 1),
        "stdout": result.stdout[-20000:],
        "stderr": result.stderr[-5000:],
    }
    adapter.write_json(logs_dir / "preflight.json", record)
    return result.returncode == 0


# ---- the episode adapter ---------------------------------------


class VisibleFailureShellTools(ShellTools):
    """Expose command stderr even when CodeAct prints only ``result.stdout``."""

    async def run(self, command: str, *, stdin: str | None = None, timeout: float = 30.0) -> ShellResult:
        limit = capped(timeout, MAX_SHELL_SECS)
        started = time.monotonic()
        try:
            result = await super().run(command, stdin=stdin, timeout=limit)
        except asyncio.CancelledError:
            # The cell's deadline cancelled this call, but the command itself keeps running
            # and holds the episode's CPUs. Kill it; the next call starts a fresh shell.
            try:
                await self._stop_cancelled_command()
            except Exception:
                logger.exception("could not stop the shell after a cancelled command")
            raise
        stdout = result.stdout
        if result.returncode != 0 and result.stderr:
            stdout += f"\n[Shell command exited {result.returncode}; stderr follows]\n{result.stderr}"
        if MAX_SHELL_SECS is not None and result.returncode == 124 and time.monotonic() - started >= limit:
            stdout += shell_limit_note(limit)
        if stdout == result.stdout:
            return result
        return ShellResult(
            stdout=stdout,
            stderr=result.stderr,
            returncode=result.returncode,
            matches=result.matches,
        )

    async def _stop_cancelled_command(self) -> None:
        await self.session.close()  # kills the shell's process group


class CellLimitErrorFormatter:
    """NOOA's cell error text, plus a note on the limits when the cell deadline killed the cell."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def format(self, error: Exception, code: str | None = None, *, line_offset: int = 0) -> str:
        if self._inner is None:
            text = format_error_for_llm(error, code, line_offset=line_offset)
        else:
            text = self._inner.format(error, code, line_offset=line_offset)
        if isinstance(error, TimeoutError):
            limits = f"self.shell.run commands run at most {MAX_SHELL_SECS:.0f}s" if MAX_SHELL_SECS else ""
            text += (
                f"\n[The cell was stopped at its deadline; its work did not finish. {limits}. "
                f"Run one long command per cell and keep each run inside its limit.{gpu_hint()}]"
            )
        return text


def required_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} is required for a sandboxed NOOA episode")
    return Path(value).resolve()


data_dir = required_path("DATA_DIR")
submission_dir = required_path("SUBMISSION_DIR")
code_dir = required_path("CODE_DIR")
logs_dir = required_path("LOGS_DIR")
working_dir = required_path("NOOA_WORKING_DIR")
if GPU_ENABLED:
    required_path("NOOA_RUNS_ROOT")
    required_path("NOOA_TASK_ROOT")

shell_paths = {"DATA_DIR": data_dir, "SUBMISSION_DIR": submission_dir, "CODE_DIR": code_dir, "LOGS_DIR": logs_dir}
exports = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in shell_paths.items())
SHELL_INIT = os.environ.get(
    "NOOA_SHELL_INIT", 'eval "$(/opt/conda/bin/conda shell.bash hook)" && conda activate agent'
)
adapter.MLE_SHELL_INIT = f"{SHELL_INIT} && export {exports} && unset CUDA_VISIBLE_DEVICES"

original_build_task = adapter.build_task


def build_sandbox_task(*args: object, **kwargs: object) -> str:
    task = original_build_task(*args, **kwargs)
    task = rewrite_workspace_paths(task, working_dir, gpu=GPU_ENABLED)
    task = rewrite_validation_instructions(task, str(VALIDATION_SCRIPT))
    if GPU_ENABLED:
        from split_prompt import rewrite_split_execution_instructions

        task = rewrite_split_execution_instructions(task)
    if MAX_SHELL_SECS is not None or MAX_GPU_SECS is not None:
        task += "\nCOMMAND TIME LIMITS\n===================\n"
        if MAX_SHELL_SECS is not None:
            task += f"- self.shell.run (CPU): at most {MAX_SHELL_SECS:.0f}s per command; a larger timeout= is lowered to it.\n"
        if GPU_ENABLED and MAX_GPU_SECS is not None:
            task += (
                f"- self.gpu.run (GPU): at most {MAX_GPU_SECS:.0f}s of run time per command, counted from when "
                f"the job starts on the GPU; queue wait is not counted (at most {MAX_GPU_QUEUE_SECS:.0f}s).\n"
                "- Heavy training belongs on self.gpu.run: PyTorch, XGBoost with device='cuda', CatBoost "
                "with task_type='GPU' (LightGBM has no GPU build here). Keep self.shell.run for "
                "inspection, features, validation and light CPU models.\n"
            )
        task += "- Size every run to finish inside its limit.\n"
    if EARLY_FINISH_REFUSALS:
        task += FULL_BUDGET_PROMPT
    return task


adapter.build_task = build_sandbox_task
original_detect_compute_environment = adapter.detect_compute_environment


def detect_sandbox_compute() -> adapter.ComputeEnvironment:
    detected = original_detect_compute_environment()
    if OSB_BOX is not None:  # the shell's machine is the OpenSandbox sandbox
        settings = OSB_BOX.settings
        return adapter.ComputeEnvironment(
            cpu_count=settings.cpu, cpu_model="", memory_gib=float(settings.memory_gib), gpu_devices=()
        )
    return adapter.ComputeEnvironment(
        cpu_count=len(os.sched_getaffinity(0)),
        cpu_model=detected.cpu_model,
        memory_gib=None,
        gpu_devices=(),
    )


adapter.detect_compute_environment = detect_sandbox_compute


class SandboxBenchAgent(PackagedBenchAgent, truncation=TOOL_OUTPUT_TRUNCATION):
    """BenchAgent with CPU-local ``shell``, optional remote ``gpu``, per-turn snapshots."""

    def _seed_todos(self) -> None:
        restored = getattr(self, "_resume_todo_state", None)
        if restored is None:
            # A generic planning todo caused Nano CodeAct to spend entire
            # MLE attempts editing the todo list without writing a solution.
            return
        # BenchAgent clears todos at evaluation start. Restore the snapshot at
        # that exact hook so a continuation keeps its work plan.
        self.todo.from_dict(restored)
        self._resume_todo_state = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        global _active_agent
        from nooa.storage import SQLiteStorageManager

        configured_iterations = int(kwargs.get("max_iterations", 300))
        configured_time_limit = float(kwargs.get("time_limit_secs", 36_000))
        storage = SQLiteStorageManager(logs_dir / "nooa-agent-state.sqlite3")
        kwargs["storage"] = storage
        super().__init__(*args, **kwargs)
        contract = Context(
            "MLE CodeAct execution: This cell is Python, not Bash. Never put a "
            "shell command directly in the cell; never import subprocess or "
            "call asyncio.run(). ShellTools.run is async: use "
            "`r = await self.shell.run(\"python3 -c 'import sklearn; "
            "print(sklearn.__version__)'\")`; then `print(r.text)` and check "
            "`r.returncode`. Numpy, pandas, scipy, and scikit-learn are already "
            "installed in the shell's agent Python. They need not import in "
            "this CodeAct cell; do not install them. Immediately write a "
            "reproducible `code/solution.py` using "
            '`await self.shell.write_file("code/solution.py", script)`, '
            'then run it through `await self.shell.run("python3 '
            'code/solution.py", timeout=600)`. Print the result text and '
            "fix every nonzero return code. Complete the requested artifact "
            "work before revisiting todos.",
            prefix=True,
        )
        self.context_manager["mle_execution_contract"] = contract
        if MAX_SHELL_SECS is not None or MAX_GPU_SECS is not None:
            self._codeact_strategy.error_formatter = CellLimitErrorFormatter(self._codeact_strategy.error_formatter)
        self._configured_total_iterations = configured_iterations
        self._configured_active_time_limit = configured_time_limit
        self._durable_turns_completed = 0
        self._split_stop_reason: str | None = None
        self._split_restored = storage.restore_latest_snapshot(self)
        if self._split_restored:
            # NOOA restores static blocks as plain values, i.e. as suffix blocks. Put the
            # contract back into the system prompt so the resumed prompt keeps its prefix.
            self.context_manager["mle_execution_contract"] = contract
        # Launch settings are authoritative; an old snapshot must not replace
        # the total limits selected for this continuation.
        self._configured_total_iterations = configured_iterations
        self._configured_active_time_limit = configured_time_limit
        self._time_limit_secs = configured_time_limit
        self._timing = get_task_timing()
        self._resume_todo_state = self.todo.to_dict() if self._split_restored else None
        if self._split_restored:
            self.context["resume_notice"] = (
                "This MLE task resumed from its durable NOOA checkpoint. Prior "
                "event history and task files are available; continue the existing work. "
                "The restart cleared in-memory state: Python variables, loaded models and "
                "background processes are gone, so reload what you need from files."
            )
        remaining_iterations = max(0, configured_iterations - int(self._durable_turns_completed))
        config = self._codeact_strategy.config
        if hasattr(config, "model_copy"):
            config = config.model_copy(update={"max_iterations": max(1, remaining_iterations)})
        else:
            config.max_iterations = max(1, remaining_iterations)
        self._codeact_strategy.config = config
        self._max_iterations = remaining_iterations
        self.event_manager.on("AfterTurn", self._checkpoint_after_turn)
        self._last_snapshot_sha = self._read_last_snapshot_sha()
        if self._split_restored:
            self._record_resume()
        else:
            self._snapshot_submission()  # turn 0: the crash-recovery placeholder
        _active_agent = self

    def _read_last_snapshot_sha(self) -> str | None:
        history = logs_dir / "submission_history.jsonl"
        if not history.is_file():
            return None
        lines = history.read_text(encoding="utf-8").splitlines()
        return json.loads(lines[-1])["sha256"] if lines else None

    def _snapshot_submission(self, *, resume: bool = False) -> None:
        """Keep a copy of submission.csv each time it changes, keyed by turn.

        With resume=True, always write a record (marked "resume", sha256 None if there is
        no file): the grader masks the window open at the cut and re-grades this file.
        """
        path = submission_dir / "submission.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if digest is None and not resume:
            return
        if digest == self._last_snapshot_sha and not resume:
            return
        turn = self._durable_turns_completed
        if digest is not None:
            folder = logs_dir / "submission_history"
            folder.mkdir(exist_ok=True)
            shutil.copy2(path, folder / f"turn-{turn:03d}-{digest[:8]}.csv")
            if not resume:
                self._overwrite_warning = compare_with_previous(folder)
        record = {"turn": turn, "sha256": digest, "time": time.time()}
        if resume:
            record["resume"] = True
        if self._timing is not None:
            record["active_seconds"] = float(self._timing.snapshot()["active_seconds"])
        with (logs_dir / "submission_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        self._last_snapshot_sha = digest

    def _record_resume(self) -> None:
        try:
            (logs_dir / "turns_completed").write_text(str(self._durable_turns_completed))
            self._snapshot_submission(resume=True)
        except Exception:
            logger.exception("Failed to record resume in submission history")

    def _save_durable_checkpoint(self, reason: str) -> None:
        try:
            snapshot_id = self._storage.save_snapshot(self)
            logger.info(
                "Saved durable NOOA checkpoint %s after %s (%d/%d turns)",
                snapshot_id,
                reason,
                self._durable_turns_completed,
                self._configured_total_iterations,
            )
        except Exception:
            logger.exception("Failed to save durable NOOA checkpoint after %s", reason)

    def _checkpoint_after_turn(self, event: object) -> None:
        if getattr(event, "method_name", None) != "_solve_task":
            return
        self._durable_turns_completed += 1
        try:
            (logs_dir / "turns_completed").write_text(str(self._durable_turns_completed))
            self._snapshot_submission()
        except Exception:
            logger.exception("Failed to snapshot submission after turn")
        self._save_durable_checkpoint("turn")

    def request_checkpoint(self, signum: int) -> None:
        self._split_stop_reason = f"signal_{signum}"
        self._save_durable_checkpoint("termination signal")
        if self._timing is not None:
            self._timing.mark("checkpointed", termination_signal=signum)

    def _runtime_budget_block(self) -> str:
        if self._timing is None:
            return super()._runtime_budget_block()
        state = self._timing.snapshot()
        remaining = max(0.0, self._configured_active_time_limit - float(state["active_seconds"]))
        return (
            "LIVE EXECUTION BUDGET\n"
            f"- Active task time: {int(remaining)}s remaining of "
            f"{int(self._configured_active_time_limit)}s.\n"
            f"- GPU queue blockage excluded so far: "
            f"{float(state['gpu_queue_blocked_seconds']):.1f}s.\n"
            f"- CodeAct ceiling: {self._configured_total_iterations} total turns; "
            f"{self._durable_turns_completed} completed across allocations.\n"
            "Use the remaining active budget for validation-backed improvements "
            "and preserve enough time to finalize the incumbent."
        ) + self._alerts(float(state["active_seconds"]))

    def _alerts(self, active_seconds: float) -> str:
        alerts = []
        if active_seconds >= NO_OWN_FILE_ALERT_SECS and own_submission_versions() == 0:
            alerts.append(
                f"- You have no submission of your own after {int(active_seconds // 60)} minutes. "
                "Write a simple baseline to submission/submission.csv now and check it; improve after."
            )
        used = CONTEXT_USED["tokens"]
        if CONTEXT_WINDOW and used >= CONTEXT_WARN_FRACTION * CONTEXT_WINDOW:
            alerts.append(
                f"- Context is {100 * used // CONTEXT_WINDOW}% full; the task ends when it is full. "
                "Make sure code/solution.py and your best submission.csv are written and checked now. "
                "Keep code and outputs short."
            )
        warning = getattr(self, "_overwrite_warning", None)
        if warning:
            alerts.append(warning)
            self._overwrite_warning = None
        return ("\nALERTS\n" + "\n".join(alerts)) if alerts else ""

    async def _run_evaluation(self, task_input: dict) -> dict:
        if self._durable_turns_completed >= self._configured_total_iterations:
            self._split_stop_reason = "iteration_limit"
            return {"response": "", "success": False, "terminal": True, "stop_reason": self._split_stop_reason}
        if self._timing is not None and self._timing.remaining_active_seconds(self._configured_active_time_limit) <= 0:
            self._split_stop_reason = "active_time_limit"
            return {"response": "", "success": False, "terminal": True, "stop_reason": self._split_stop_reason}

        solve = asyncio.create_task(super()._run_evaluation(task_input))
        checkpoint_interval = max(1.0, float(os.environ.get("NOOA_TIMING_CHECKPOINT_SECS", "5")))
        last_checkpoint = time.monotonic()
        while not solve.done():
            await asyncio.sleep(0.5)
            if self._timing is None:
                continue
            state = self._timing.snapshot()
            if time.monotonic() - last_checkpoint >= checkpoint_interval:
                self._timing.persist(advance=False)
                last_checkpoint = time.monotonic()
            if float(state["active_seconds"]) >= self._configured_active_time_limit:
                self._split_stop_reason = "active_time_limit"
                self._save_durable_checkpoint("active time limit")
                self._timing.mark("exhausted", stop_reason=self._split_stop_reason)
                solve.cancel()
                await asyncio.gather(solve, return_exceptions=True)
                return {"response": "", "success": False, "terminal": True, "stop_reason": self._split_stop_reason}
        result = await solve
        error_text = str(result.get("error", "")) if isinstance(result, dict) else ""
        self._split_stop_reason = (
            "iteration_limit"
            if not result.get("success", False) and "iteration" in error_text.lower()
            else "agent_finished"
        )
        self._save_durable_checkpoint("agent finish")
        return result

    def _install_python_tools(self, cwd: str) -> None:
        if OSB_BOX is not None:
            self.shell = make_osb_shell(cwd, self._shell_init_command)
            self.repo = RepoTools(root=cwd, session=self.shell.session)
            sync_repo_reads(self.repo, self.shell)
        else:
            self.shell = VisibleFailureShellTools(cwd=cwd, init_command=self._shell_init_command)
            self.repo = RepoTools(root=cwd, session=self.shell.session)
        tools = [RepoTools, ShellTools]
        if GPU_ENABLED:
            from remote_gpu_shell import RemoteGpuShell

            # The job's run time counts from its start on the GPU: it may first wait up to
            # MAX_GPU_QUEUE_SECS (see queue_protocol.new_request).
            queue_wait = MAX_GPU_QUEUE_SECS if MAX_GPU_SECS else 0.0
            if OSB_BOX is not None:
                from sandbox_shell import SyncedGpuShell

                # Task files are copied sandbox -> node before the job and back after it.
                self.gpu = SyncedGpuShell(cwd, self.shell, max_queue_wait_secs=queue_wait)
            else:
                self.gpu = RemoteGpuShell(cwd, max_queue_wait_secs=queue_wait)
            if MAX_GPU_SECS is not None:
                gpu_run = self.gpu.run

                async def capped_gpu_run(command: str, *, stdin: str | None = None, timeout: float = 30.0):
                    # Lowered here, not left to the cell deadline: the GPU worker kills the job
                    # at its own deadline, and a cancelled client would leave it running.
                    result = await gpu_run(command, stdin=stdin, timeout=capped(timeout, MAX_GPU_SECS))
                    if getattr(result, "returncode", None) != 124:
                        return result
                    return ShellResult(
                        stdout=result.stdout + gpu_limit_note(),
                        stderr=result.stderr,
                        returncode=result.returncode,
                        matches=None,
                    )

                self.gpu.run = capped_gpu_run
            tools.append(RemoteGpuShell)
        self.context_manager["python_tools"] = Context(doc(*tools), prefix=True)
        if OSB_BOX is not None:
            settings = OSB_BOX.settings
            self.context_manager["osb_contract"] = Context(
                f"`self.shell` runs in this task's own isolated CPU sandbox ({settings.cpu} CPUs, "
                f"{settings.memory_gib} GiB RAM, no network). Read and write task files only through "
                "`self.shell`; Python cells run in the harness, not in the task workspace."
                + (
                    " Task files are copied to the GPU side before each `self.gpu.run(...)` and back after it."
                    if GPU_ENABLED
                    else ""
                ),
                prefix=True,
            )


# ---- OpenSandbox shell (NOOA_OSB_SOCKET) -----------------------------------------------

OSB_BOX: Any = None  # osb_client.BrokerSandbox, opened in run_with_shutdown before the agent


def make_osb_shell(cwd: str, init_command: str | None) -> ShellTools:
    from osb_client import BrokerSync
    from sandbox_shell import SandboxShellTools

    class OsbShellTools(VisibleFailureShellTools, SandboxShellTools):
        __doc__ = ShellTools.__doc__

        async def _stop_cancelled_command(self) -> None:
            await self._sandbox.kill_commands()  # the command runs in the sandbox, not here
            await self.session.close()

    return OsbShellTools(cwd=cwd, init_command=init_command, sandbox=OSB_BOX, sync=BrokerSync(OSB_BOX))


def sync_repo_reads(repo: RepoTools, shell: Any) -> None:
    """RepoTools reads node files: copy the sandbox's edits to the node first."""
    for name in ("symbols", "refs"):
        method = getattr(repo, name)

        async def synced(*args, _method=method, **kwargs):
            await shell.sync_to_host()
            return await _method(*args, **kwargs)

        setattr(repo, name, synced)


adapter.BenchAgent = SandboxBenchAgent
original_run_mlebench_task = adapter.run_mlebench_task


async def run_sandbox_mlebench_task(args: object) -> dict[str, object]:
    result = await original_run_mlebench_task(args)
    agent = _active_agent
    if agent is not None:
        agent_result = result.get("agent_result")
        if isinstance(agent_result, dict):
            result["interrupted"] = agent_result.get("interrupted", False)
            result["terminal"] = agent_result.get("terminal", False)
            result["stop_reason"] = agent_result.get("stop_reason", agent._split_stop_reason)
        if agent._timing is not None:
            result["task_timing"] = agent._timing.snapshot(persist=True)
    return result


adapter.run_mlebench_task = run_sandbox_mlebench_task


FULL_BUDGET_PROMPT = """
USE YOUR FULL BUDGET
====================
- Do not stop early. Keep working until most of your active time or turn budget is used.
- Aim for at least 3-4 improved submissions. After a first valid submission, try stronger
  approaches (better features, models, tuning, ensembles), compare them on a local
  validation split, and overwrite submission/submission.csv whenever one scores better.
  Check every new submission with the submission checker.
- A `return_result` call made while plenty of budget remains will be turned down.
- Always call a tool each turn; never reply with plain text only.
"""
FINISH_MIN_WORK_TURNS = 5  # a finish this soon after a counted refusal is refused again
FINISH_MAX_REFUSALS = 20  # all refusals, counted or not
FINISH_MIN_REMAINING_SECS = 1800
FINISH_MIN_REMAINING_TURNS = 30


def _read_table(path: Path, limit: int = 200_000) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        return header, [row for _, row in zip(range(limit), rows)]


def compare_with_previous(folder: Path) -> str | None:
    """A warning when the newest own version disagrees strongly with the previous own version."""
    try:
        versions = sorted(v for v in folder.glob("turn-*.csv") if not v.name.startswith("turn-000-"))
        if len(versions) < 2:
            return None
        old_header, old = _read_table(versions[-2])
        new_header, new = _read_table(versions[-1])
        if old_header != new_header or len(old) != len(new) or not new:
            return None
        if [r[0] for r in old[:1000]] != [r[0] for r in new[:1000]]:
            return None
        worst = None
        for j, name in enumerate(new_header[1:], start=1):
            a = [r[j] if j < len(r) else "" for r in old]
            b = [r[j] if j < len(r) else "" for r in new]
            try:
                x, y = list(map(float, a)), list(map(float, b))
                mx, my = sum(x) / len(x), sum(y) / len(y)
                sxy = sum((u - mx) * (v - my) for u, v in zip(x, y))
                sxx = sum((u - mx) ** 2 for u in x)
                syy = sum((v - my) ** 2 for v in y)
                if sxx == 0 or syy == 0:
                    continue
                score, kind = sxy / (sxx * syy) ** 0.5, "correlation"
            except ValueError:
                score, kind = sum(u == v for u, v in zip(a, b)) / len(a), "agreement"
            if worst is None or score < worst[0]:
                worst = (score, kind, name)
        if worst is None or worst[0] >= 0.8:
            return None
        return (
            f"- The new submission.csv ({versions[-1].name}) differs strongly from your previous "
            f"version {versions[-2].name} (column {worst[2]!r}: {worst[1]} {worst[0]:.2f}). If you did "
            "not expect that, check the script that wrote it on your validation split before keeping it."
        )
    except Exception:
        return None


def own_submission_versions() -> int:
    path = logs_dir / "submission_history.jsonl"
    if not path.is_file():
        return 0
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return len({r["sha256"] for r in records if r.get("sha256") and r.get("turn", 0) > 0})


def install_finish_guard(max_counted: int) -> None:
    """Refuse an early return_result of the main task (also plain-text endings, which NOOA
    routes through return_result validation). Each refusal is logged to nudges.jsonl."""
    from nooa.strategies.codeact import CodeActStrategy

    original = CodeActStrategy._handle_return_result
    state = {"counted": 0, "all": 0, "last_turn": None}

    def guarded(self, runtime, tool_call, args, return_type, session, call):
        agent = _active_agent
        if agent is not None and call.method_name == "_solve_task" and state["all"] < FINISH_MAX_REFUSALS:
            turn = agent._durable_turns_completed
            turns_left = agent._configured_total_iterations - turn
            secs_left = (
                agent._timing.remaining_active_seconds(agent._configured_active_time_limit)
                if agent._timing is not None
                else float(agent._configured_active_time_limit)
            )
            too_soon = state["last_turn"] is not None and turn - state["last_turn"] < FINISH_MIN_WORK_TURNS
            budget_left = turns_left > FINISH_MIN_REMAINING_TURNS and secs_left > FINISH_MIN_REMAINING_SECS
            if budget_left and (too_soon or state["counted"] < max_counted):
                state["all"] += 1
                if not too_soon:
                    state["counted"] += 1
                    state["last_turn"] = turn
                versions = own_submission_versions()
                with (logs_dir / "nudges.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "turn": turn,
                                "secs_left": secs_left,
                                "turns_left": turns_left,
                                "versions": versions,
                                "too_soon": too_soon,
                                "time": time.time(),
                            }
                        )
                        + "\n"
                    )
                budget = (
                    f"You still have about {int(secs_left // 60)} minutes of active time and {turns_left} "
                    f"turns left, and you have saved {versions} submission version(s) of your own."
                )
                if too_soon:
                    return None, (
                        f"return_result REJECTED AGAIN: you have not done new work since the last refusal. {budget} "
                        f"Do at least {FINISH_MIN_WORK_TURNS} turns of real improvement work with execute_python "
                        "first: train and validate a stronger model, and overwrite submission/submission.csv if it "
                        "is better."
                    )
                return None, (
                    f"return_result REJECTED: the task is not finished. {budget} Your next step must be an "
                    "execute_python call that works on a better solution: try a stronger approach (features, "
                    "model, tuning, ensemble), compare it on a local validation split, and overwrite "
                    "submission/submission.csv only if it is better. Check it with the submission checker. Call "
                    f"return_result again only after at least {FINISH_MIN_WORK_TURNS} turns of such work, or when "
                    "the budget is nearly used up."
                )
        return original(self, runtime, tool_call, args, return_type, session, call)

    CodeActStrategy._handle_return_result = guarded


def request_shutdown(signum: int, _frame: object) -> None:
    global _shutdown_signal
    _shutdown_signal = signum


async def run_with_shutdown(args: object) -> dict[str, object]:
    global OSB_BOX
    if OSB_SOCKET:
        from osb_client import BrokerSandbox

        # Before the first model call: a sandbox that cannot be created, hydrated or proven
        # S3-free ends the episode as infrastructure (the broker records why).
        OSB_BOX = BrokerSandbox(OSB_SOCKET, str(working_dir), str(data_dir))
        await OSB_BOX.ensure()
    timing = get_task_timing()
    active_limit = float(getattr(args, "time_limit_secs", 36_000))
    task = asyncio.create_task(adapter.run_mlebench_task(args))
    while not task.done():
        await asyncio.sleep(0.25)
        if _shutdown_signal is not None:
            if _active_agent is not None:
                _active_agent.request_checkpoint(_shutdown_signal)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return {
                "success": False,
                "model": getattr(args, "model", None),
                "agent": "nooa_bench.SandboxBenchAgent",
                "interrupted": True,
                "terminal": False,
                "stop_reason": f"signal_{_shutdown_signal}",
                "task_timing": timing.snapshot(persist=True) if timing is not None else None,
            }
        if timing is not None and timing.remaining_active_seconds(active_limit) <= 0:
            if _active_agent is not None:
                _active_agent._split_stop_reason = "active_time_limit"
                _active_agent._save_durable_checkpoint("active time limit")
            timing.mark("exhausted", stop_reason="active_time_limit")
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return {
                "success": False,
                "model": getattr(args, "model", None),
                "agent": "nooa_bench.SandboxBenchAgent",
                "interrupted": False,
                "terminal": True,
                "stop_reason": "active_time_limit",
                "task_timing": timing.snapshot(persist=True),
            }
    return await task


def main() -> None:
    global MAX_SHELL_SECS, MAX_GPU_SECS, MAX_GPU_QUEUE_SECS, EARLY_FINISH_REFUSALS, CONTEXT_WINDOW
    # Worker-only options come before "--"; the rest are nooa_bench.mlebench_adapter options.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    own, rest = argv[:split], argv[split + 1 :]
    preflight_args = json.loads(own[own.index("--preflight-args") + 1]) if "--preflight-args" in own else None
    relay_timeout = float(own[own.index("--relay-timeout") + 1]) if "--relay-timeout" in own else 7200.0
    context_window = int(own[own.index("--context-window") + 1]) if "--context-window" in own else None
    CONTEXT_WINDOW = context_window
    if "--early-finish-refusals" in own:
        EARLY_FINISH_REFUSALS = int(own[own.index("--early-finish-refusals") + 1])
        install_finish_guard(EARLY_FINISH_REFUSALS)
    if "--max-shell-secs" in own:
        MAX_SHELL_SECS = float(own[own.index("--max-shell-secs") + 1])
    if "--max-gpu-secs" in own:
        MAX_GPU_SECS = float(own[own.index("--max-gpu-secs") + 1])
        MAX_GPU_QUEUE_SECS = float(own[own.index("--max-gpu-queue-secs") + 1])
    # NOOA's cells and shell start here, so relative paths (code/solution.py) land in the workspace.
    os.chdir(working_dir)
    # Before any agent code exists: take the token off stdin, then protect this process.
    token = read_token()
    if "--harden" in own:
        try:
            harden()
        except OSError:
            logger.exception("could not harden the worker process")
            raise SystemExit(PREFLIGHT_FAILED)
        if preflight_args is not None:
            # Fail closed if a child (the preflight, like agent code) can read this process.
            preflight_args += ["--deny-path", f"/proc/{os.getpid()}/environ"]

    args = adapter.parse_args(
        [
            "--instructions-file",
            str(HERE / "instructions.txt"),
            *rest,
            "--working-dir",
            str(working_dir),
            "--data-dir",
            str(data_dir),
            "--submission-dir",
            str(submission_dir),
            "--code-dir",
            str(code_dir),
            "--logs-dir",
            str(logs_dir),
            "--validation-script",
            str(VALIDATION_SCRIPT),
        ]
    )
    adapter.configure_logging(args.logs_dir)
    if preflight_args is not None and not run_preflight(preflight_args, args.logs_dir):
        logger.error("leak preflight failed; see %s", args.logs_dir / "preflight.json")
        raise SystemExit(PREFLIGHT_FAILED)

    address = os.environ.get("NOOA_RELAY_ADDRESS", "tcp:127.0.0.1:8000")
    llm_config = {"context_window": context_window} if context_window else {}
    unifiedllm_pkg.get_llm_client = lambda model, **_: RelayLLM(
        model, address=address, timeout=relay_timeout, token=token, **llm_config
    )

    previous_handlers = {signum: signal.signal(signum, request_shutdown) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = asyncio.run(run_with_shutdown(args))
    except Exception as exc:
        logger.exception("Sandboxed NOOA episode failed")
        result = {
            "success": False,
            "model": args.model,
            "agent": "nooa_bench.SandboxBenchAgent",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        if _active_agent is not None:
            _active_agent._storage.close()
    adapter.write_json(args.logs_dir / "nooa-result.json", result)
    raise SystemExit(0 if result.get("success") else 1)


if __name__ == "__main__":
    main()
