# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/inner.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/inner.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the versioned Browser-Use actor in an isolated child conversation."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import os
import signal
import sys
from pathlib import Path

from saas_bench.wrapper.core import write_json


async def execute(episode: Path) -> None:
    config = json.loads(episode.read_text())
    if config.get("training_runtime"):
        from saas_bench.wrapper.training_runtime import install

        install(config["training_runtime"], episode.parent)
    if importlib.metadata.version("browser-use") != "0.13.8":
        raise ValueError("Wrapper harness v2 requires browser-use==0.13.8")
    # Import only in the child, after native actor environment is established.
    import saas_bench.wrapper.native_agent as actor
    from saas_bench.wrapper.native_agent import run_task

    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    versions = {}
    for package in ("browser-use", "mcp", "playwright", "openai"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    write_json(
        episode.parent / "inner_runtime.json",
        {
            "packages": versions,
            "cwd": str(Path.cwd()),
            "native_environment": {
                k: os.environ.get(k)
                for k in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "actor_source": getattr(actor, "__file__", None),
            "actor_sha256": hashlib.sha256(Path(actor.__file__).read_bytes()).hexdigest()
            if getattr(actor, "__file__", None)
            else None,
        },
    )
    result = await run_task(**config["native_arguments"])
    write_json(episode.parent / "inner_result.json", result)


if __name__ == "__main__":
    asyncio.run(execute(Path(sys.argv[1])))
