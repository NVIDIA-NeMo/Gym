# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process ownership for the standalone server CLI."""

import ctypes
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from time import monotonic

import psutil


def _prctl(option: int, arg: object) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    if libc.prctl(option, arg, 0, 0, 0) == -1:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def _reap_children(owner: psutil.Process) -> None:
    deadline = monotonic() + 2
    # Kill only direct children. As each generation exits, Linux reparents its orphans to us.
    while children := owner.children():
        if monotonic() >= deadline:
            raise TimeoutError("Timed out reaping children of gym env start")
        for child in children:
            with suppress(psutil.NoSuchProcess):
                child.kill()
        psutil.wait_procs(children, timeout=max(0, deadline - monotonic()))


@contextmanager
def reap_cli_children() -> Iterator[None]:
    """Own orphaned descendants until the dedicated CLI finishes its regular shutdown."""
    if sys.platform != "linux":
        yield
        return

    owner = psutil.Process()
    # PID 1 can adopt unrelated orphans. An embedding caller may already own other descendants.
    if owner.pid == 1 or owner.children():
        yield
        return
    previous = ctypes.c_int()
    _prctl(37, ctypes.byref(previous))  # PR_GET_CHILD_SUBREAPER
    _prctl(36, 1)  # PR_SET_CHILD_SUBREAPER
    original = None
    try:
        yield
    except BaseException as error:
        original = error
        raise
    finally:
        try:
            try:
                _reap_children(owner)
            finally:
                _prctl(36, previous.value)
        except Exception as error:
            if original is None:
                raise
            original.add_note(f"Child teardown also failed: {error}")
