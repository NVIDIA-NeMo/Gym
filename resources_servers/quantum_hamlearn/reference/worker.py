# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One private Qsim process per Gym session. The launcher verifies the Quantum-Harbor checkout."""

import asyncio
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tomllib
import traceback
from pathlib import Path
from typing import TextIO


SHADOW = "time_budgeted_shadow_surrogate_60q"
HAMLEARN = "time_budgeted_hamlearn_10q"
TASKS = {
    SHADOW,
    HAMLEARN,
    "adaptive_clustered_clbcs_h2o",
    "logical_cnot_decoder_calibration",
    "tunable_coupler_cz_netzero",
}


def _configure(root: Path, task_id: str, scratch: Path) -> None:
    if task_id not in TASKS:
        raise ValueError("Unknown Quantum-Harbor task")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chdir(scratch)
    configs = root / "configs"
    materials = configs / "task_materials" / task_id
    for key in list(os.environ):
        if key.startswith(("QIQCBENCH_", "QSIM_")):
            del os.environ[key]
    sys.path.insert(0, str(root / "src"))
    os.environ.update(
        PYTHONPATH=str(root / "src"),
        PYTHONNOUSERSITE="1",
        MPLCONFIGDIR=str(scratch / "mpl"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        QSIM_BACKEND_MODE="simulator",
        QSIM_SNAPSHOT_HIDDEN_TRUTH="0",
        QIQCBENCH_TASK_ID=task_id,
        QIQCBENCH_CONFIGS=str(configs),
        QIQCBENCH_TASK_MATERIALS_DIR=str(configs / "task_materials"),
        QIQCBENCH_TASK_PUBLIC_DIR=str(materials / "public"),
        QIQCBENCH_PYTHON_BIN=sys.executable,
        QIQCBENCH_QSIM_LOGS_DIR=str(scratch / "qsim_logs"),
        QIQCBENCH_EVAL_TRIAL_ROOT=str(scratch),
        QIQCBENCH_VERIFIER_DIR=str(scratch / "verifier"),
        QIQCBENCH_VERIFIER_ARTIFACTS_DIR=str(scratch / "verifier" / "artifacts"),
    )
    if task_id in {HAMLEARN, SHADOW}:
        (scratch / "submission").mkdir(mode=0o700, exist_ok=True)
        os.environ["QSIM_SUBMISSIONS_DIR"] = str(scratch / "submission")
    if task_id == HAMLEARN:
        os.environ["QIQCBENCH_HIDDEN_SCORER_PATH"] = str(materials / "hidden" / "hidden_scorer.yaml")
    if task_id == SHADOW:
        # Shadow requires independently stored simulator inputs and frozen verifier sources.
        from qiqcbench.qsim.hidden_dynamics.time_budgeted_shadow_surrogate_60q.runtime import (
            HIDDEN_DEVICE_RELATIVE,
            PUBLIC_DEVICE_RELATIVE,
            PUBLIC_RELATIVE,
            RUNTIME_FILES,
        )

        runtime = scratch / "runtime"
        for relative in (*RUNTIME_FILES, Path("tasks") / f"{task_id}.yaml"):
            (runtime / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(configs / relative, runtime / relative)
        # Enable upstream's local bootstrap binding. Even an idle session must have a signed startup record.
        nonce = secrets.token_hex(32)
        os.environ.update(
            QIQCBENCH_CONFIGS=str(runtime),
            QIQCBENCH_HIDDEN_PATH=str(runtime / HIDDEN_DEVICE_RELATIVE),
            QIQCBENCH_EXECUTION_CONTEXT_ID=nonce,
            QIQCBENCH_SHADOW_EXPECTED_EXECUTION_CONTEXT_ID=nonce,
            QIQCBENCH_HIDDEN_COMMITMENT_SECRET=secrets.token_hex(32),
            QIQCBENCH_SHADOW_PUBLIC_DIR=str(runtime / PUBLIC_RELATIVE),
            QIQCBENCH_SHADOW_PUBLIC_DEVICE_FILE=str(runtime / PUBLIC_DEVICE_RELATIVE),
            QIQCBENCH_SHADOW_HIDDEN_DEVICE_FILE=str(runtime / HIDDEN_DEVICE_RELATIVE),
            QIQCBENCH_SHADOW_EXPECTED_CONFIGS=str(configs),
        )


def _grade(task: Path, scratch: Path) -> int:
    if not (scratch / "qsim_logs/experiment_log.jsonl").is_file():
        raise RuntimeError("Qsim evidence is missing")
    verifier = scratch / "verifier"
    verifier.mkdir(mode=0o700)
    timeout = tomllib.loads((task / "task.toml").read_text())["verifier"]["timeout_sec"]
    subprocess.run(
        ["/bin/bash", str(task / "tests/test.sh")],
        stdin=subprocess.DEVNULL,
        stdout=sys.stderr,
        timeout=timeout,
        check=True,
    )
    reward = (verifier / "reward.txt").read_text().strip()
    if reward not in {"0", "1"}:
        raise RuntimeError("The upstream verifier did not write a binary reward")
    return int(reward)


async def _serve(root: Path, task_id: str, scratch: Path, output: TextIO) -> None:
    _configure(root, task_id, scratch)
    from mcp.server.fastmcp.exceptions import ToolError
    from qiqcbench.qsim.mcp.server import _build_app
    from qiqcbench.qsim.server import _state_from_options

    state = _state_from_options(task_id=task_id, device_id=None, hidden_path=None, log_dir=str(scratch / "qsim_logs"))
    try:
        app = _build_app(state)
        tools = {
            tool.name: {
                "type": "function",
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
                "strict": False,
            }
            for tool in await app.list_tools()
        }
        while True:
            signal.alarm(3600)
            line = sys.stdin.readline()
            signal.alarm(0)
            if not line:
                break
            request = json.loads(line)
            op = request["op"]
            if op == "list":
                reply = {"tools": list(tools.values())}
            elif op == "call":
                name, arguments = request.get("name"), request.get("arguments")
                if not isinstance(name, str) or name not in tools or not isinstance(arguments, dict):
                    result = {"error": "Unknown tool or invalid arguments."}
                else:
                    try:
                        # Keep Qsim's JSON and FastMCP's argument validation, without the transport text wrapper.
                        result = await app._tool_manager.call_tool(name, arguments, convert_result=False)
                    except ToolError as exc:
                        if not isinstance(exc.__cause__, (ValueError, TypeError)):
                            raise
                        result = {"error": "Qsim rejected the request. Check parameters and remaining budgets."}
                    if isinstance(result, dict) and result.get("status") == "failed":
                        result["error"] = "Qsim experiment failed."
                reply = {"result": result}
            elif op == "grade":
                # Do not snapshot a partial evidence log while a job is finishing.
                state.jobs._executor.shutdown(wait=True)
                reply = {"reward": _grade(root / "harbor_tasks" / task_id, scratch)}
            else:
                raise ValueError("Invalid worker operation")
            print(json.dumps(reply, allow_nan=False, separators=(",", ":")), file=output, flush=True)
            if op == "grade":
                break
    finally:
        state.jobs._executor.shutdown(wait=True)


if __name__ == "__main__":
    # Only the dedicated pipe writes protocol records, including when dependencies print directly to fd 1.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        try:
            asyncio.run(_serve(Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve(), output))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            print('{"error":"Qsim or verifier unavailable"}', file=output, flush=True)
            sys.exit(1)
