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
"""Resources-owned repository state, persisted outside candidate sandboxes."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from shlex import quote
from uuid import uuid4

from environment_servers.swe_together.diff_protocol import _strip_junk, truncate_diff_for_user_sim
from nemo_gym.sandbox import AsyncSandbox, read_text, upload_text


@dataclass
class RepositorySnapshots:
    directory: Path
    python_executable: str = "python3"
    workdir: str | None = None
    namespace: str = field(default_factory=lambda: "refs/nemo-gym/" + uuid4().hex)
    baseline: dict[str, str] = field(default_factory=dict)
    previous: dict[str, str] = field(default_factory=dict)
    final_patch: str = ""

    async def capture(self, sandbox: AsyncSandbox, turn: int | None = None) -> str:
        self.directory.mkdir(parents=True, exist_ok=True)
        remote = f"/tmp/gym-swet-snapshot-{uuid4().hex}"
        await sandbox.upload(Path(__file__).with_name("snapshot_worker.py"), remote + ".py")
        await upload_text(
            sandbox,
            path=remote + ".json",
            text=json.dumps(
                {
                    "baseline": self.baseline,
                    "previous": self.previous,
                    "namespace": self.namespace,
                    "workdir": self.workdir,
                }
            ),
        )
        try:
            result = await sandbox.exec(
                f"{quote(self.python_executable)} -I {quote(remote + '.py')} {quote(remote + '.json')} {quote(remote + '.out')}",
                timeout_s=180,
            )
            if result.return_code != 0 or result.error_type is not None:
                failure = {
                    "turn": turn,
                    "return_code": result.return_code,
                    "error_type": result.error_type,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
                (self.directory / "snapshot-error.json").write_text(json.dumps(failure, indent=2))
                # Some providers merge command stderr into stdout and retain
                # only the exit-status message in their stderr field.
                detail = "\n".join(value for value in [result.stdout, result.stderr, result.error_type] if value)
                raise RuntimeError(f"Repository snapshot failed: {detail[-8000:]}")
            raw = await read_text(sandbox, path=remote + ".out")
        finally:
            cleaned = await sandbox.exec(
                "rm -f -- " + " ".join(quote(remote + suffix) for suffix in [".py", ".json", ".out"]), timeout_s=15
            )
            if cleaned.return_code != 0 or cleaned.error_type:
                (self.directory / f"helper-cleanup-error-{turn}.json").write_text(
                    json.dumps(
                        {key: getattr(cleaned, key) for key in ("return_code", "error_type", "stdout", "stderr")}
                    )
                )
        record = json.loads(raw)
        (self.directory / ("baseline.json" if turn is None else f"turn-{turn}.json")).write_text(raw)
        if not self.baseline:
            self.baseline = record["trees"]
        self.previous = record["trees"]
        projections = {
            kind: "\n".join(
                f"=== {repo} ({kind} vs {'harbor-base' if kind == 'cumulative' or not turn else f'harbor-turn-{turn - 1}'}) ===\n"
                + data[kind]
                for repo, data in record["repositories"].items()
            )
            for kind in ["cumulative", "incremental"]
        }
        self.final_patch = _strip_junk(projections["cumulative"])
        # Banners alone are not submissions or meaningful progress observations.
        if "diff --git " not in self.final_patch:
            self.final_patch = ""
        incremental = _strip_junk(projections["incremental"])
        if turn is not None:
            (self.directory / f"turn-{turn}.patch").write_text(self.final_patch + "\n")
            (self.directory / f"turn-{turn}.incremental.patch").write_text(incremental + "\n")
            (self.directory / "final.patch").write_text(self.final_patch + "\n")
        return truncate_diff_for_user_sim(incremental)
