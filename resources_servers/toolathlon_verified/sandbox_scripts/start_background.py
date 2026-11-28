# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start a long-running command in the task container and return at once.

    python3 start_background.py <log file> <command> [argument ...]

The command gets a session of its own, the log file as its output and none of the caller's file descriptors,
so the ``exec`` that launched it ends as soon as this script has printed the command's process ID. A shell's
``command &`` leaves that to the shell and to how the sandbox provider wires the exec's streams.
"""

import subprocess
import sys


def main() -> None:
    log_path, *command = sys.argv[1:]
    with open(log_path, "ab") as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print(process.pid)


if __name__ == "__main__":
    main()
