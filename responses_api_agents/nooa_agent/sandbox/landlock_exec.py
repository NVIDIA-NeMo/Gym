#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run COMMAND under a Landlock file allowlist. Fails closed (exit 125) without Landlock.

Only the listed paths are reachable: --ro paths can be read and executed, --rw paths also
written. Everything else (e.g. /mnt, /opt/opensandbox, other tasks' dirs) is denied. Landlock
also stops the command from ptracing, or (ABI >= 6) signalling, processes outside it, so
/proc/<pid>/root, environ and mem of outer processes are denied. Missing paths are skipped.

usage: landlock_exec.py [--ro PATH ...] [--rw PATH ...] -- COMMAND [ARG ...]
"""

from __future__ import annotations

import ctypes
import os
import struct
import sys


CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446  # same on x86_64 and aarch64
RULE_PATH_BENEATH, CREATE_RULESET_VERSION, PR_SET_NO_NEW_PRIVS = 1, 1, 38
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1, 2, 4, 8
REFER, TRUNCATE, IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
FILE_ONLY = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV
READ_ONLY = EXECUTE | READ_FILE | READ_DIR
SCOPE_ABSTRACT_UNIX_SOCKET, SCOPE_SIGNAL = 1, 2

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long


def syscall(*args) -> int:
    result = libc.syscall(*args)
    if result < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result


def abi_version() -> int:
    """Landlock ABI of the running kernel; 0 when Landlock is unavailable."""
    try:
        return syscall(CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_RULESET_VERSION))
    except OSError:
        return 0


def handled_rights(abi: int) -> int:
    rights = (1 << 13) - 1  # ABI 1: execute .. make_sym
    if abi >= 2:
        rights |= REFER
    if abi >= 3:
        rights |= TRUNCATE
    if abi >= 5:
        rights |= IOCTL_DEV
    return rights


def restrict(read_only: list[str], read_write: list[str]) -> int:
    """Apply the allowlist to this process (inherited by exec and children). Returns the ABI."""
    abi = abi_version()
    if abi < 1:
        raise OSError("Landlock is unavailable")
    handled = handled_rights(abi)
    scoped = SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL if abi >= 6 else 0
    attr = ctypes.create_string_buffer(struct.pack("QQQ", handled, 0, scoped))
    ruleset = syscall(CREATE_RULESET, attr, ctypes.c_size_t(len(attr.raw)), ctypes.c_uint32(0))
    try:
        for paths, rights in ((read_only, READ_ONLY), (read_write, handled)):
            for path in paths:
                try:
                    fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except FileNotFoundError:
                    continue
                try:
                    allowed = rights & handled
                    if not os.path.isdir(f"/proc/self/fd/{fd}"):
                        allowed &= FILE_ONLY
                    rule = ctypes.create_string_buffer(struct.pack("=Qi", allowed, fd))
                    syscall(ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(RULE_PATH_BENEATH), rule, ctypes.c_uint32(0))
                finally:
                    os.close(fd)
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
        syscall(RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    finally:
        os.close(ruleset)
    return abi


def main(argv: list[str]) -> int:
    if "--" not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    split = argv.index("--")
    options, command = argv[:split], argv[split + 1 :]
    paths: dict[str, list[str]] = {"--ro": [], "--rw": []}
    for flag, path in zip(options[::2], options[1::2]):
        if flag not in paths or len(options) % 2:
            print(__doc__, file=sys.stderr)
            return 2
        paths[flag].append(path)
    if not command:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        restrict(paths["--ro"], paths["--rw"])
    except OSError as exc:
        print(f"landlock_exec: refusing to run without Landlock: {exc}", file=sys.stderr)
        return 125
    os.execvp(command[0], command)
    return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
