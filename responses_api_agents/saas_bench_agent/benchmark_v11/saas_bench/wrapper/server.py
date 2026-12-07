# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/server.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/server.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One fixed Browser-Use episode per MCP server, with durable no-retry binding."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from saas_bench.wrapper.core import write_json
from saas_bench.wrapper.outcomes import gradeable_actor


class Episode:
    def __init__(self, path: Path):
        self.path = path.resolve(strict=True)
        self.config = json.loads(self.path.read_text())
        self.lock = asyncio.Lock()

    async def run(self) -> dict:
        async with self.lock:
            receipt = self.path.parent / "delegation.json"
            if receipt.exists():
                return json.loads(receipt.read_text())
            # O_EXCL also prevents a second MCP process from starting another
            # attempt. A crashed/incomplete attempt must be inspected, not retried.
            try:
                with (self.path.parent / "started.json").open("x") as stream:
                    json.dump(
                        {"pid": os.getpid(), "task_id": self.config["native_arguments"]["task"]["task_id"]}, stream
                    )
            except FileExistsError:
                return {"status": "error", "error": "Episode already started; automatic retry refused"}
            process = None
            result = {"status": "error"}
            try:
                runtime = self.config.get("native_runtime", {})
                native_env = dict(os.environ)
                native_env.update(runtime.get("env", {}))
                with (self.path.parent / "browser_use.log").open("w") as log:
                    process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "saas_bench.wrapper.inner",
                        str(self.path),
                        stdout=log,
                        stderr=log,
                        cwd=runtime.get("cwd"),
                        env=native_env,
                    )
                    await asyncio.wait_for(process.wait(), self.config["actor_timeout"])
                native_path = self.path.parent / "inner_result.json"
                native = json.loads(native_path.read_text()) if native_path.exists() else {}
                if process.returncode != 0 or not gradeable_actor(native):
                    raise RuntimeError("Native Browser-Use episode failed; inspect browser_use.log")
                result = {
                    "status": "completed",
                    "trajectory_path": str(native_path),
                    "task_id": native["task_id"],
                    "actor_status": native["status"],
                }
            except asyncio.CancelledError:
                result["error"] = "MCP call cancelled"
                raise
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if process and process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), 10)
                    except asyncio.TimeoutError:
                        process.kill()
                        await process.wait()
                write_json(receipt, result)
            return result


def main() -> None:
    from mcp.server.fastmcp import FastMCP

    episode = Episode(Path(sys.argv[1]))
    server = FastMCP("SaaS OpenCode + browser-use MCP agent")

    @server.tool()
    async def run_browser_task() -> dict:
        """Run the single pre-bound Browser-Use episode; no task edits or retries."""
        return await episode.run()

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
