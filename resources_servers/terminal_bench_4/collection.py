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

"""TB4 main hooks/artifacts, main stop, then sidecar hooks/artifacts."""

import json
import shlex
from functools import partial
from pathlib import Path

from resources_servers.terminal_bench_4.transfers import download_dir, download_file


async def collect(environment, directory, diagnostics):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    task = environment.task.config
    shared_logs = getattr(environment, "shared_logs", None)
    collected_artifacts = task.collected_artifacts
    entries, claims = [], []

    async def hooks(main):
        for hook in task.verifier.collect:
            if (hook.service == "main") != main:
                continue
            record = {"operation": "collect_hook", "service": hook.service, "command": hook.command}
            try:
                result = await environment.exec(
                    hook.command,
                    service=hook.service,
                    timeout_sec=int(hook.timeout_sec),
                    user=hook.user,
                )
                record.update(return_code=result.return_code, stdout=result.stdout, stderr=result.stderr)
            except Exception as exc:
                record["error"] = str(exc)
            diagnostics.append(record)

    async def artifacts(main):
        for artifact in collected_artifacts:
            if (artifact.service in (None, "main")) != main:
                continue
            target = directory / artifact.host_path
            record = {
                "source": artifact.source,
                "destination": "artifacts/" + artifact.host_path.as_posix(),
                "service": artifact.service,
                "exclude": list(artifact.exclude),
                "type": "file" if Path(artifact.source).suffix else "directory",
                "status": "skipped",
            }
            # Preserve the reference's same-source re-collection exception.
            collision = any(
                source != artifact.source
                and (claimed == target or claimed in target.parents or target in claimed.parents)
                for claimed, source in claims
            )
            if not collision:
                claims.append((target, artifact.source))
                try:
                    kind = await environment.exec(
                        f"test -d {shlex.quote(artifact.source)}",
                        service=artifact.service,
                    )
                    if kind.return_code:
                        kind = await environment.exec(
                            f"test -d {shlex.quote(artifact.source)}",
                            service=artifact.service,
                            user="root",
                        )
                    record["type"] = "directory" if kind.return_code == 0 else "file"
                except Exception:
                    pass
                try:
                    sandbox = environment.sandbox(artifact.service)
                    if record["type"] == "directory":
                        shared_archive = (
                            shared_logs.collection_archive(artifact, collected_artifacts) if shared_logs else None
                        )
                        refused = []
                        digest = await download_dir(
                            sandbox,
                            artifact.source,
                            target,
                            exclude=artifact.exclude,
                            exec_command=partial(environment.exec, service=artifact.service),
                            shared_archive=shared_archive,
                            refused=refused,
                        )
                        if refused:
                            record["refused"] = refused
                        if shared_archive:
                            shared_logs.retain_archive(digest, target)
                    else:
                        record["exclude"] = []
                        await download_file(sandbox, artifact.source, target)
                    record["status"] = "ok"
                except Exception as exc:
                    record["status"] = "failed"
                    diagnostics.append({"operation": "collect_artifact", "source": artifact.source, "error": str(exc)})
            entries.append(record)
            (directory / "manifest.json").write_text(json.dumps(entries, indent=2))

    await hooks(True)
    await artifacts(True)
    sidecars = {a.service for a in task.artifacts if a.service not in (None, "main")}
    sidecars |= {hook.service for hook in task.verifier.collect if hook.service != "main"}
    if sidecars:
        try:
            await environment.stop_main()
        except Exception as exc:
            diagnostics.append({"operation": "stop_main", "error": str(exc)})
        await hooks(False)
        await artifacts(False)
    return entries
