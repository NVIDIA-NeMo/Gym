# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/actor.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/actor.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Drop-in native actor entry point: OpenCode delegates through one MCP tool."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
from pathlib import Path

from saas_bench.wrapper import HARNESS_VERSION
from saas_bench.wrapper.core import actor_environment, native_process_settings, outer_config, write_json
from saas_bench.wrapper.outcomes import gradeable_actor


async def run_task(
    task: dict,
    model_name: str,
    prompt: str,
    result_dir: str,
    max_steps: int = 400,
    slot_id: int | None = None,
    todo_md: str | None = None,
    run_idx: int | None = None,
    input_files: list[str] | None = None,
    allowed_local_origins: list[str] | None = None,
    training_runtime: dict | None = None,
) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", task["task_id"]):
        raise ValueError("Unsafe task ID")
    output = Path(result_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    suffix = f"_r{run_idx}" if run_idx is not None else ""
    episode_dir = output / "wrapper" / (task["task_id"] + suffix)
    episode_dir.mkdir(parents=True, exist_ok=False)
    workspace = episode_dir / "workspace"
    workspace.mkdir()
    root = Path(__file__).resolve().parents[2]
    timeout = float(os.environ.get("SAAS_WRAPPER_ACTOR_TIMEOUT", "12000"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("SAAS_WRAPPER_ACTOR_TIMEOUT must be positive")
    arguments = dict(
        task=task,
        model_name=model_name,
        prompt=prompt,
        result_dir=str(output),
        max_steps=max_steps,
        slot_id=slot_id,
        todo_md=todo_md,
        run_idx=run_idx,
        input_files=input_files,
        allowed_local_origins=allowed_local_origins,
        actor_timeout=timeout,
    )
    episode = episode_dir / "episode.json"
    write_json(
        episode,
        {
            "harness_version": HARNESS_VERSION,
            "native_arguments": arguments,
            "actor_timeout": timeout,
            **(
                {"training_runtime": training_runtime}
                if training_runtime
                else {"request_headers": {"x-saas-wrapper-role": "launcher"}}
            ),
            "native_runtime": native_process_settings(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        },
    )
    result = {
        "task_id": task["task_id"],
        "status": "error",
        "trajectory": [],
        "agent_output": "",
        "harness": "wrapper",
        "harness_version": HARNESS_VERSION,
        "mask_sample": True,
        "wrapper_artifacts": str(episode_dir),
    }
    process = None
    proxy = None
    try:
        command = os.environ.get("SAAS_WRAPPER_OPENCODE", "opencode")
        if not shutil.which(command):
            raise RuntimeError(f"OpenCode executable not found: {command}")
        env = actor_environment(workspace, root)
        version = await asyncio.create_subprocess_exec(command, "--version", env=env, stdout=asyncio.subprocess.PIPE)
        try:
            stdout, _ = await asyncio.wait_for(version.communicate(), 30)
        finally:
            if version.returncode is None:
                version.kill()
                await version.wait()
        if version.returncode or stdout.decode().strip() != "1.17.11":
            raise RuntimeError("OpenCode + browser-use MCP agent requires OpenCode 1.17.11")
        endpoint = os.environ.get("SAAS_WRAPPER_OUTER_BASE_URL") or env.get("LLM_BASE_URL")
        if not endpoint or not env.get("LLM_BASE_URL") or not env.get("LLM_API_KEY"):
            raise ValueError("LLM_BASE_URL and LLM_API_KEY are required for the native actor")
        if os.environ.get("SAAS_WRAPPER_FORCE_DELEGATION", "1").lower() not in {"0", "false", "off"}:
            from saas_bench.wrapper.launcher_proxy import LauncherProxy

            proxy_options = (
                {
                    "request_timeout_s": training_runtime["model_call_timeout_s"] + 60,
                    "request_headers": {"x-saas-wrapper-role": "launcher"},
                }
                if training_runtime
                else {"request_headers": {"x-saas-wrapper-role": "launcher"}}
            )
            proxy = LauncherProxy(
                endpoint,
                episode_dir / "outer_proxy.jsonl",
                **proxy_options,
            ).start()
            endpoint = proxy.base_url
        outer_model = os.environ.get("SAAS_WRAPPER_OUTER_MODEL", model_name)
        write_json(
            workspace / "opencode.json",
            outer_config(
                episode,
                sys.executable,
                endpoint,
                outer_model,
                timeout,
                context_tokens=int(os.environ.get("SAAS_WRAPPER_OUTER_CONTEXT_TOKENS", "65536")),
                output_tokens=int(os.environ.get("SAAS_WRAPPER_OUTER_OUTPUT_TOKENS", "1024")),
            ),
        )
        subprocess_version = {
            "opencode": "1.17.11",
            "inner_actor": "saas_bench.wrapper.native_agent.run_task",
            "memory_owner": "browser-use",
            "scoring_owner": "native harness",
            "source_sha256": {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    root / "saas_bench/wrapper/native_agent.py",
                    root / "saas_bench/wrapper/native_loader.py",
                    *sorted((root / "saas_bench/wrapper").glob("*.py")),
                ]
            },
        }
        write_json(episode_dir / "provenance.json", subprocess_version)
        with (
            (episode_dir / "opencode.events.jsonl").open("w") as stdout,
            (episode_dir / "opencode.stderr").open("w") as stderr,
        ):
            process = await asyncio.create_subprocess_exec(
                command,
                "run",
                "--format",
                "json",
                "--model",
                f"wrapper/{outer_model}",
                "Run the pre-bound Browser-Use episode once, then report its status.",
                cwd=workspace,
                env=env,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            await asyncio.wait_for(process.wait(), timeout + 120)
        receipt_path = episode_dir / "delegation.json"
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        if process.returncode or receipt.get("status") != "completed":
            raise RuntimeError("OpenCode delegation did not complete; no score is admitted")
        native = json.loads((episode_dir / "inner_result.json").read_text())
        if native.get("task_id") != task["task_id"] or not gradeable_actor(native):
            raise RuntimeError("Invalid native actor result")
        result.update(native)
        result.update(harness="wrapper", harness_version=HARNESS_VERSION, mask_sample=False)
    except asyncio.CancelledError:
        result["error"] = "Wrapper episode cancelled"
        raise
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if process:
            # Give MCP/Browser-Use time to flush and close before escalation.
            # They all inherit this group; no unrelated process is targeted.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                deadline = asyncio.get_running_loop().time() + 15
                while asyncio.get_running_loop().time() < deadline:
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.1)
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()
        if proxy:
            await asyncio.to_thread(proxy.close)
        write_json(episode_dir / "result.json", result)
        write_json(output / (task["task_id"] + suffix + ".json"), result)
    return result
