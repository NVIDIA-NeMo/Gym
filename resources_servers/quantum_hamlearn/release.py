# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one fixed, released Quantum-Harbor task per Gym session."""

import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import threading
import tomllib
from pathlib import Path

from resources_servers.quantum_hamlearn.lab import LabError, public_sha256


REVISION = "1f03d78e959cf02469568250f61f9af88a53146f"
TASKS = (
    "adaptive_clustered_clbcs_h2o",
    "logical_cnot_decoder_calibration",
    "time_budgeted_hamlearn_10q",
    "time_budgeted_shadow_surrogate_60q",
    "tunable_coupler_cz_netzero",
)
FILE_SUBMISSION = {"time_budgeted_hamlearn_10q", "time_budgeted_shadow_surrogate_60q"}
WORKER = Path(__file__).resolve().parent / "reference" / "worker.py"
MAX_BYTES = 64 * 1024 * 1024
PAGE_SIZE = 8192


def checkout() -> Path:
    """Require the published simulator, task cards, instructions and verifier files."""
    root = Path(os.environ["QUANTUM_HARBOR_ROOT"]).resolve()
    git = ["git", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=10).strip()
    changes = subprocess.check_output([*git, "status", "--porcelain"], timeout=10)
    if revision != REVISION or changes:
        raise RuntimeError(f"Use a clean Quantum-Harbor checkout at {REVISION}")
    return root


def release_id(task: str) -> str:
    return "release-" + task.replace("_", "-")


def task_row(root: Path, task: str) -> dict:
    """Build a row solely from the release's public instructions and public filenames."""
    if task not in TASKS:
        raise LabError("Unknown released task")
    public = root / "configs" / "task_materials" / task / "public"
    files = [f"/task_materials/{p.name}" for p in sorted(public.glob("*")) if p.is_file()]
    instruction = (root / "harbor_tasks" / task / "instruction.md").read_text(encoding="utf-8")
    system = (
        f"Run the Quantum-Harbor task {task} using the qsim function. The original instructions follow. "
        "This Gym harness has no shell, network or Python. Use qsim instead of direct MCP, scripts or mounts. "
        'For example, call qsim with {"name":"list_tools","arguments":{}} to see the available actions, '
        'or {"name":"list_tools","arguments":{"name":"get_job_result"}} for one schema. '
        "Use the same wrapper for each named experiment. Poll asynchronous jobs with get_job_result. "
        'Use read_file with {"path":"/task_materials/...","offset":0} for public files and polled job artifacts. '
        f"Available material files: {files}. "
    )
    if task in FILE_SUBMISSION:
        system += (
            'For file submissions, call write_submission with {"filename":"answer.json","text":"...","offset":0}. '
            "Continue at the returned byte offset. Use the returned filename and SHA-256 in submit_final_answer. "
        )
    system += "When finished, use submit_final_answer, then reply briefly. Text alone is not graded."
    params = {
        "input": [{"role": "system", "content": system}, {"role": "user", "content": instruction}],
        "tools": [
            {
                "type": "function",
                "name": "qsim",
                "description": "Call a named Qsim action with its arguments. Use list_tools to inspect actions.",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Action name, e.g. get_device_spec"},
                        "arguments": {"type": "object", "additionalProperties": True},
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                },
            }
        ],
        "parallel_tool_calls": False,
    }
    return {
        "split": "eval",
        "instance_id": release_id(task),
        "public_sha256": public_sha256({"revision": REVISION, "task": task, "prompt": params}),
        "responses_create_params": params,
    }


def release_rows() -> list[dict]:
    root = checkout()
    discovered = {p.parent.name for p in (root / "harbor_tasks").glob("*/task.toml")}
    if discovered != set(TASKS):
        raise RuntimeError("The pinned release and supported task list differ")
    return [task_row(root, task) for task in TASKS]


class ReleaseLab:
    """Own a single trusted simulator process and its private evidence directory."""

    def __init__(self, instance_id: str, public_sha256: str):
        self.task = next((t for t in TASKS if release_id(t) == instance_id), None)
        if not self.task:
            raise LabError("Unknown released task")
        root = checkout()
        if task_row(root, self.task)["public_sha256"] != public_sha256:
            raise LabError("Released task fingerprint mismatch")
        self.public = root / "configs" / "task_materials" / self.task / "public"
        card = root / "harbor_tasks" / self.task / "task.toml"
        self.grade_timeout = tomllib.loads(card.read_text())["verifier"]["timeout_sec"]
        python = Path(os.environ["QUANTUM_HARBOR_PYTHON"]).absolute()
        self._tmp = tempfile.TemporaryDirectory(prefix="gym-qsim-")
        self.scratch = Path(self._tmp.name).resolve()
        # Never forward deployment keys, model credentials or arbitrary provider settings.
        env = {
            "PATH": os.defpath,
            "HOME": self._tmp.name,
            "PYTHONPATH": str(root / "src"),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        self._process = None
        try:
            self._process = subprocess.Popen(
                [str(python), "-I", str(WORKER), str(root), self.task, str(self.scratch)],
                cwd=self.scratch,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=True,
            )
            self.tools = {tool["name"]: tool for tool in self._request({"op": "list"})["tools"]}
            if "submit_final_answer" not in self.tools:
                raise RuntimeError("Qsim did not expose a submission tool")
        except BaseException:
            self.close()
            raise

    def _stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self) -> None:
        process = self._process
        if process is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._stop()
                process.wait(timeout=5)
            process.stdout.close()
            self._process = None
        self._tmp.cleanup()

    def _request(self, message: dict, timeout: int = 120) -> dict:
        process = self._process
        if process is None or process.poll() is not None:
            raise RuntimeError("Qsim worker unavailable")
        try:
            data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
        except (ValueError, RecursionError) as exc:
            raise LabError("Use finite JSON arguments") from exc
        if len(data) > 8 * 1024 * 1024:
            raise LabError("Request too large")
        timer = threading.Timer(timeout, self._stop)
        timer.start()
        try:
            process.stdin.write(data + b"\n")
            process.stdin.flush()
            raw = process.stdout.readline(MAX_BYTES + 1)
            if not raw.endswith(b"\n"):
                raise RuntimeError("Incomplete Qsim reply")
            response = json.loads(raw.decode(errors="replace"))
            if not isinstance(response, dict) or "error" in response:
                raise RuntimeError("Qsim operation failed")
            return response
        finally:
            timer.cancel()

    def _read(self, path: str, offset: int = 0) -> dict:
        roots = {
            "/task_materials/": self.public,
            "/qsim_logs/public_job_results/": self.scratch / "qsim_logs" / "public_job_results",
            "/replies/": self.scratch / "replies",
        }
        if not isinstance(path, str) or type(offset) is not int or not 0 <= offset <= 2**40:
            raise LabError("Expected a public file path and a nonnegative byte offset")
        for prefix, root in roots.items():
            if not path.startswith(prefix):
                continue
            relative = path.removeprefix(prefix)
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}(/[A-Za-z0-9][A-Za-z0-9_.-]{0,127})?", relative):
                break
            file = root / relative
            if file.resolve() != file or not file.is_file():
                break
            size = file.stat().st_size
            if offset > size:
                raise LabError("Offset exceeds file length")
            with file.open("rb") as stream:
                stream.seek(offset)
                page = stream.read(PAGE_SIZE)
            try:
                text = page.decode()
            except UnicodeDecodeError as exc:
                if exc.reason != "unexpected end of data":
                    raise LabError("Read from a valid UTF-8 boundary") from exc
                text = page[: exc.start].decode()
            end = offset + len(text.encode())
            return {"path": path, "text": text, "next_offset": end if end < size else None, "bytes": size}
        raise LabError("No such public file")

    def _write(self, filename: str, text: str, offset: int = 0) -> dict:
        if self.task not in FILE_SUBMISSION:
            raise LabError("This task accepts inline submissions only")
        if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", filename):
            raise LabError("Use a single plain filename")
        if not isinstance(text, str) or not text or type(offset) is not int or offset < 0:
            raise LabError("Expected nonempty text and a nonnegative byte offset")
        folder = self.scratch / "submission"
        file = folder / filename
        if file.resolve() != file:
            raise LabError("Invalid submission path")
        if offset and (not file.exists() or file.stat().st_size != offset):
            raise LabError("Continue at the returned byte offset or start again at zero")
        other_files = [p for p in folder.iterdir() if p != file]
        chunk = text.encode()
        if len(other_files) >= 8 or sum(p.stat().st_size for p in other_files) + offset + len(chunk) > MAX_BYTES:
            raise LabError("Submission storage exhausted")
        with file.open("ab" if offset else "wb") as stream:
            stream.write(chunk)
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"answer_file": filename, "answer_sha256": digest, "next_offset": offset + len(chunk)}

    def call(self, name: str, arguments: dict) -> dict:
        if name == "list_tools":
            if not arguments:
                return {"names": list(self.tools), "help": 'Use list_tools with {"name":"..."} for a schema.'}
            requested = arguments.get("name")
            if isinstance(requested, str) and requested in self.tools:
                return self.tools[requested]
            raise LabError("Unknown Qsim action")
        if name in {"read_file", "write_submission"}:
            try:
                return (self._read if name == "read_file" else self._write)(**arguments)
            except (TypeError, UnicodeEncodeError) as exc:
                raise LabError("Invalid file arguments") from exc
        if name not in self.tools:
            raise LabError("Use list_tools to discover the task's Qsim actions")
        result = self._request({"op": "call", "name": name, "arguments": arguments})["result"]
        # Preserve large public MCP results without overflowing the agent's context.
        raw = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
        if len(raw) > PAGE_SIZE:
            folder = self.scratch / "replies"
            folder.mkdir(exist_ok=True)
            file = folder / (hashlib.sha256(raw).hexdigest() + ".json")
            if not file.exists():
                file.write_bytes(raw)
            return self._read("/replies/" + file.name)
        return result if isinstance(result, dict) else {"result": result}

    def verify(self) -> dict:
        verdict = self._request({"op": "grade"}, timeout=self.grade_timeout + 30)
        reward = verdict["reward"]
        if type(reward) is not int or reward not in (0, 1):
            raise RuntimeError("Missing binary verdict")
        return {"reward": float(reward), "passed": bool(reward), "status": "passed" if reward else "rejected"}
