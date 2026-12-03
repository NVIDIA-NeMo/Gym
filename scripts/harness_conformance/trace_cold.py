# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record only phase names and timing metadata from disposable runner sessions."""
import json
import sys
import time
from pathlib import Path

results = Path(sys.argv[1])
runtime = Path("/tmp/nemo-gym-opencode-runtime-1.19.6")
root = Path("/tmp/nemo-gym-opencode-sessions")
seen = set()
with (results / "phases.jsonl").open("w", buffering=1) as output:
    def record(session, label, path):
        if (session, label) in seen:
            return
        try:
            status = path.stat()
        except FileNotFoundError:
            return
        seen.add((session, label))
        print(json.dumps([session, label, time.time(), status.st_mtime]), file=output)

    while True:
        for name in ("opencode.tar.gz", "opencode"):
            record("shared", name, runtime / name)
        for directory in root.glob("*"):
            if directory.name.endswith(".closed"):
                continue
            for name in (".", "install_opencode_runtime.sh", "task_environment.mjs", "params.sh",
                         "data/opencode/log/opencode.log", "config/opencode/package.json",
                         "config/opencode/package-lock.json", "task-environment.ready"):
                record(directory.name, name, directory / name)
        time.sleep(0.05)
