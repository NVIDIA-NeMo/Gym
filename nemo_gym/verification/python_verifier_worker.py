# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standard-library runner for a trusted grading.py exporting grade(request) in a verifier sandbox."""

import json
import multiprocessing as mp
import resource
import runpy
import sys
from collections.abc import Callable
from importlib import import_module
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any


def cap_address_space(limit_mb: int | None) -> None:
    """Let this process map at most ``limit_mb`` more than it already has: past that, allocation raises MemoryError.

    A forked child starts with its parent's whole address space mapped, so the cap is relative to the current size.
    Linux only: other platforms do not enforce ``RLIMIT_AS``, and the timeout alone bounds the child there.
    """
    if limit_mb is None or not sys.platform.startswith("linux"):
        return
    with open("/proc/self/statm") as statm:
        mapped_bytes = int(statm.read().split()[0]) * resource.getpagesize()
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    soft = mapped_bytes + limit_mb * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


def _grade_in_child(
    grade: Callable[[dict[str, Any]], dict[str, Any]],
    request: dict[str, Any],
    output: Connection,
    memory_limit_mb: int | None,
) -> None:
    try:
        cap_address_space(memory_limit_mb)
        try:
            result = {"outcome": "checked", "value": grade(request)}
            data = json.dumps(result).encode()
        except Exception as error:
            data = json.dumps({"outcome": "error", "error": str(error)[:2000]}).encode()
        output.send_bytes(data)
    finally:
        output.close()


def run_bounded_grade(
    grade: Callable[[dict[str, Any]], dict[str, Any]],
    request: dict[str, Any],
    *,
    timeout_s: float,
    memory_limit_mb: int | None,
) -> dict[str, Any]:
    """Run one grade in a fresh child and report its outcome separately from its return value."""
    ctx = mp.get_context("fork")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_grade_in_child, args=(grade, request, writer, memory_limit_mb))
    child.start()
    writer.close()
    try:
        if reader.poll(timeout_s):
            return json.loads(reader.recv_bytes())
        return {"outcome": "timeout" if child.is_alive() else "crashed"}
    except EOFError:
        return {"outcome": "crashed"}
    finally:
        if child.is_alive():
            child.kill()
        child.join()
        reader.close()


def main(request_path: str, result_path: str) -> None:
    """Execute the grader staged beside this runner, using the shared JSON file contract."""
    job = json.loads(Path(request_path).read_text())
    for module in job["preload"]:
        import_module(module)
    grade = runpy.run_path(str(Path(__file__).with_name("grading.py")))["grade"]
    result = run_bounded_grade(
        grade, job["request"], timeout_s=job["timeout_s"], memory_limit_mb=job["memory_limit_mb"]
    )
    Path(result_path).write_text(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
