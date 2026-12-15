# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An agent's ``sandbox_logs_dir`` setting and the copy of a harness's own records of its run into that directory.

``sandbox_logs_dir`` names a directory of the sandbox that the sandbox owner collects, such as ``/logs/agent`` for
Harbor-format tasks. A sandbox session keeps the harness's own records of its run, such as Codex's session rollouts
and Claude Code's transcripts, in its session directory, which is removed when the session closes. An adapter that
keeps them calls ``copy_sandbox_directory`` after the harness has stopped, with a target below ``sandbox_logs_dir``.
An adapter whose copy is more than one directory into another runs a script of its own within the same limits with
``run_sandbox_copy_script``.
"""

import asyncio
import logging
from collections.abc import Sequence
from pathlib import PurePosixPath
from shlex import quote
from typing import Annotated

from pydantic import AfterValidator

from nemo_gym.sandbox.api import AsyncSandbox


LOG = logging.getLogger(__name__)
# The longest the copy may run in the sandbox.
_COPY_TIMEOUT_S = 120
# The time kept free after that limit for the copy's command to return, and once more after it for the capture to end.
_COPY_RESERVE_S = 1.0
# Copies the directory $1, if it exists, into the directory $2, which it creates within $3 seconds. A timeout(1)
# that signals only the process that it runs (BusyBox's, and uutils' with -s KILL) ends no child of the shell, so
# mkdir runs under a timeout of its own and the copy replaces the shell.
_COPY_SCRIPT = '[ ! -d "$1" ] || { timeout -s KILL "$3" mkdir -p "$2" && exec cp -R "$1"/. "$2"/; }'


def _absolute_directory(value: str) -> str:
    """Accept an absolute sandbox directory other than ``/`` without a ``..`` part, and return it without a
    trailing slash."""
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or path == PurePosixPath("/"):
        raise ValueError("sandbox_logs_dir must be an absolute sandbox directory other than /")
    return str(path)


# The type of an agent's ``sandbox_logs_dir`` setting.
SandboxLogsDir = Annotated[str, AfterValidator(_absolute_directory)]


async def copy_sandbox_directory(
    sandbox: AsyncSandbox, source: str, target: str, *, time_left_s: float | None, name: str
) -> None:
    """Copy the sandbox directory ``source``, if it exists, into the sandbox directory ``target``.

    An adapter calls this last in its artifact capture, after the harness has stopped. ``time_left_s`` is the time
    that the capture has left, or None when nothing limits it. The copy runs under ``timeout``, which the sandbox
    image must provide, and ends early enough for the capture to return in that time. Nothing is raised when the
    copy does not succeed: a copy that fails or gives no result logs one warning, and an exception of the provider is
    logged with its traceback. Each message begins with ``name``, which names the copied files, for example
    ``Codex session rollouts``.
    """
    await run_sandbox_copy_script(sandbox, _COPY_SCRIPT, (source, target), time_left_s=time_left_s, name=name)


async def run_sandbox_copy_script(
    sandbox: AsyncSandbox, script: str, arguments: Sequence[str], *, time_left_s: float | None, name: str
) -> None:
    """Run ``script``, a ``sh`` script that copies a harness's records inside the sandbox, within the copy's limits.

    For a copy that ``copy_sandbox_directory`` does not express, such as Codex's, which replaces a file and a
    directory. The script reads ``arguments`` as ``$1`` onwards and, after them, its limit in whole seconds. That
    limit ends the script's shell. A ``timeout`` that signals only the process that it runs ends no child of the
    shell, so the script runs each command that can take long under ``timeout -s KILL`` with what is left of that
    limit when the command starts, and replaces the shell with the last one (``exec``). ``time_left_s``, ``name``
    and what is logged are those of ``copy_sandbox_directory``.
    """
    # timeout(1) ends the copy inside the sandbox, where a provider's command timeout may end only its client.
    # The limit is in whole seconds, which every timeout(1) accepts, and 0 would set no limit.
    limit = _COPY_TIMEOUT_S
    if time_left_s is not None:
        limit = min(limit, int(time_left_s - 2 * _COPY_RESERVE_S))
    if limit < 1:
        LOG.warning("%s not copied: no capture time left", name)
        return
    positional = " ".join(quote(argument) for argument in arguments)
    command = f"timeout -s KILL {limit} sh -c {quote(script)} sh {positional} {limit}"
    wait = limit + _COPY_RESERVE_S
    copy = asyncio.create_task(sandbox.exec(command, cwd="/", timeout_s=wait))
    try:
        async with asyncio.timeout(wait):
            result = await asyncio.shield(copy)
        if result.return_code != 0 or result.error_type:
            # A copy that timeout(1) ended leaves no message, only the exit status 137, or 124 from uutils.
            status = result.error_type or f"exit status {result.return_code}"
            LOG.warning("%s not copied (%s): %s", name, status, result.stderr or result.stdout)
    except TimeoutError:
        LOG.warning("%s not copied: no result within %gs", name, wait)
    except Exception:
        LOG.exception("%s not copied", name)
    finally:
        # A provider can take seconds to end a cancelled command. The capture does not wait for it.
        copy.cancel()
