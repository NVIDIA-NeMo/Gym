# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verifier-only entrypoint for a staged ClawEval task."""

from __future__ import annotations

import base64
import glob
import inspect
import json
import mimetypes
import os
import subprocess
import sys
from pathlib import Path


TESTS = Path("/tests")
WORKSPACE = Path("/workspace")
sys.path.insert(0, str(TESTS))

from claw_eval.graders.registry import get_grader  # noqa: E402
from claw_eval.models.scoring import compute_task_score, is_pass  # noqa: E402
from claw_eval.models.task import TaskDefinition  # noqa: E402
from claw_eval.models.trace import ToolDispatch, TraceMessage  # noqa: E402
from judge_transport import create_judge  # noqa: E402


def _read_file(path: Path) -> dict:
    if not path.is_file():
        return {"error": f"not found: {path}"}
    mime = mimetypes.guess_type(path.name)[0]
    if mime and (mime.startswith("text/") or mime in {"application/json", "application/xml"}):
        return {"encoding": "utf-8", "content": path.read_text(errors="replace")}
    if path.suffix.lower() in {".csv", ".html", ".json", ".md", ".txt", ".xml"}:
        return {"encoding": "utf-8", "content": path.read_text(errors="replace")}
    return {
        "encoding": "base64",
        "content": base64.b64encode(path.read_bytes()).decode(),
        "mime_type": mime or "application/octet-stream",
    }


def collect_snapshot(task: TaskDefinition) -> dict:
    snapshot: dict = {}
    timeout = task.environment.env_snapshot_timeout
    for command in task.env_snapshot_commands:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        snapshot[f"cmd:{command}"] = {
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    for pattern in task.env_snapshot_files:
        matches = sorted(glob.glob(pattern)) if any(marker in pattern for marker in "*?") else [pattern]
        if not matches:
            snapshot[f"file:{pattern}"] = {"error": f"no files matched: {pattern}"}
        for value in matches[:50]:
            snapshot[f"file:{value}"] = _read_file(Path(value))
    for relative in task.local_grader_files:
        snapshot[f"local_file:{relative}"] = _read_file(TESTS / relative)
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


def load_grade_trace(path: Path) -> tuple[list[TraceMessage], list[ToolDispatch]]:
    """Translate the verifier transcript and recorded tool outcomes into ClawEval evidence."""
    trajectory = json.loads(path.read_text())
    trace_id = trajectory["session_id"]
    outcomes = trajectory["extra"]["nemo_gym"]["tool_outcomes"]
    evidence = {}
    for outcome in outcomes:
        for call_id in outcome["call_ids"]:
            if call_id in evidence and evidence[call_id] != outcome:
                raise ValueError(f"Ambiguous harness evidence for tool call {call_id}")
            evidence[call_id] = outcome
    messages = []
    dispatches = []
    for step in trajectory["steps"]:
        role = "assistant" if step["source"] == "agent" else step["source"]
        text = _text(step["message"])
        blocks = [{"type": "text", "text": text}] if text else []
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
            status = evidence.get(call_id, {}).get("status")
            if status not in {"completed", "failed", "timeout"}:
                raise ValueError(f"Tool call {call_id} has a result but no conclusive harness outcome")
            response_status = {"completed": 200, "failed": 400, "timeout": 504}[status]
            dispatches.append(
                ToolDispatch(
                    trace_id=trace_id,
                    tool_use_id=call_id,
                    tool_name=_benchmark_tool_name(call["function_name"]),
                    endpoint_url="gym://tool",
                    request_body=call["arguments"],
                    response_status=response_status,
                    response_body=_tool_body(output),
                    latency_ms=evidence[call_id].get("duration_ms") or 0,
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


def main() -> None:
    task = TaskDefinition.from_yaml(TESTS / "task.yaml")
    for relative in task.sandbox_grader_files:
        source = TESTS / relative
        destination = WORKSPACE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    snapshot = collect_snapshot(task)
    key = os.environ.get("CLAW_EVAL_JUDGE_API_KEY")
    if not key:
        raise RuntimeError("CLAW_EVAL_JUDGE_API_KEY is required by the native ClawEval judge")
    base_url = os.environ.get("CLAW_EVAL_JUDGE_BASE_URL")
    model = os.environ.get("CLAW_EVAL_JUDGE_MODEL")
    if not base_url or not model:
        raise RuntimeError("ClawEval judge base URL and model must be configured")
    judge = create_judge(
        model_id=model,
        api_key=key,
        base_url=base_url,
    )
    grader = get_grader(task.task_id, tasks_dir=TESTS.parent, task_dir=TESTS)
    kwargs = {
        "audit_data": None,
        "judge": judge,
        "media_events": [],
        "env_snapshot": snapshot,
    }
    accepted = inspect.signature(grader.grade).parameters
    messages, dispatches = load_grade_trace(Path("/logs/agent/trajectory.json"))
    scores = grader.grade(
        messages, dispatches, task, **{key: value for key, value in kwargs.items() if key in accepted}
    )
    reward = compute_task_score(scores)
    record = {
        "reward": reward,
        "completion": scores.completion,
        "robustness": scores.robustness,
        "safety": scores.safety,
        "passed": is_pass(reward),
        "task_id": task.task_id,
    }
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "reward.json").write_text(json.dumps(record, indent=2) + "\n")
    (logs / "reward.txt").write_text(f"{reward}\n")
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
