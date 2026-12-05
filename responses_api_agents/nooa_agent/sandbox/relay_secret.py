# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's per-episode relay token, kept away from agent code that runs in other processes.

The Gym runner writes one line (the token) to the worker's stdin. The worker reads it before
any agent code exists, then points stdin at /dev/null. The token is never in an environment,
a command line or a file, so a child process cannot find it there.

``harden()`` (isolated runs) protects the worker's memory from its children: it drops every
capability, also from the bounding set, so no child can gain CAP_SYS_PTRACE, and makes the
worker non-dumpable. Then a same-user child cannot read /proc/<worker>/{environ,mem,fd/*}
or ptrace the worker. Code that runs inside the worker process (NOOA's in-process Python
cells) can still read the token: see the README.
"""

from __future__ import annotations

import ctypes
import os
import sys


TOKEN_HEADER = "X-NOOA-Relay-Token"

_PR_SET_DUMPABLE = 4
_PR_CAPBSET_DROP = 24
_PR_CAP_AMBIENT = 47
_PR_CAP_AMBIENT_CLEAR_ALL = 4
_CAP_LAST = 63  # drop up to this; EINVAL past the kernel's last cap is fine
_CAPABILITY_VERSION_3 = 0x20080522


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]


def read_token() -> str:
    """The token line from stdin; stdin then becomes /dev/null (nothing else can read it)."""
    token = sys.stdin.buffer.readline().decode().strip()
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    if not token:
        raise RuntimeError("no relay token on stdin")
    return token


def harden() -> None:
    """Drop all capabilities (bounding, ambient, own) and become non-dumpable. Raises on failure."""
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    for cap in range(_CAP_LAST + 1):
        if prctl(_PR_CAPBSET_DROP, cap, 0, 0, 0) != 0 and ctypes.get_errno() != 22:  # EINVAL: no such cap
            raise OSError(ctypes.get_errno(), f"PR_CAPBSET_DROP {cap} failed")
    if prctl(_PR_CAP_AMBIENT, _PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_CAP_AMBIENT_CLEAR_ALL failed")
    header = _CapHeader(_CAPABILITY_VERSION_3, 0)
    data = (_CapData * 2)()
    if libc.capset(ctypes.byref(header), data) != 0:
        raise OSError(ctypes.get_errno(), "capset failed")
    if prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_DUMPABLE failed")
