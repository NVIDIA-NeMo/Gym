# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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
