# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record timing metadata from disposable OpenCode conformance sessions."""
import json
import re
import sys
import time
from pathlib import Path

seen = {}
root = Path("/tmp/nemo-gym-opencode-sessions")
with Path(sys.argv[1]).open("w", buffering=1) as output:
    while True:
        for directory in root.glob("*"):
            if directory.name.endswith(".closed"):
                continue
            events = seen.setdefault(directory.name, {})
            for event, path in {
                "startup": directory / "data/opencode/log/opencode.log",
                "lock": directory / "config/opencode/package-lock.json",
                "ready": directory / "task-environment.ready",
                "flag": directory / "params.sh",
            }.items():
                if event in events:
                    continue
                try:
                    stat = path.stat()
                    if event == "startup":
                        match = re.search(r'timestamp=(\S+).*?message="creating instance" directory=(\S+)', path.read_text())
                        if not match:
                            continue
                        value = match.groups()
                    elif event == "flag":
                        match = re.search(r"npm_config_audit=(true|false)", path.read_text())
                        if not match:
                            continue
                        value = match.group(1)
                    else:
                        value = stat.st_mtime
                except (FileNotFoundError, UnicodeDecodeError):
                    continue
                events[event] = value
                print(json.dumps([directory.name, event, value]), file=output)
        time.sleep(0.1)
