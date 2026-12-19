# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run mini-SWE with atomic trajectory checkpoints and timed bash commands.

The harness runs this file inside the sandbox in place of ``python -m minisweagent.run.mini``. Running it as a
script puts its directory on the agent process's ``sys.path`` only, so mini-SWE can load the agent and environment
classes below by name while the commands it runs keep their environment unchanged.
"""

import json
import os
import time
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import Submitted


class CheckpointedAgent(DefaultAgent):
    """Keep completed model responses and tool observations when a later action kills the agent."""

    def query(self) -> dict:
        message = super().query()
        self.save(self.config.output_path)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        observations = []
        for action in message.get("extra", {}).get("actions", []):
            # Let mini-SWE format and append each actual observation before the next action can kill it.
            single_action = message | {"extra": message["extra"] | {"actions": [action]}}
            observations.extend(super().execute_actions(single_action))
            self.save(self.config.output_path)
        return observations

    def save(self, path: Path | None, *extra_dicts: dict) -> dict:
        data = super().save(None, *extra_dicts)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            # One agent owns this path. An interrupted write leaves its previous complete checkpoint readable.
            temporary = path.with_name(f".{path.name}.tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        return data


class TimedLocalEnvironment(LocalEnvironment):
    """mini-SWE's local environment, adding when each command it ran started and ended.

    mini-SWE copies ``output["extra"]`` into the saved tool observation. A submission raises ``Submitted`` after
    its command exited 0 and saves no observation, so its timing and tool call id go on the exit message that
    mini-SWE saves instead. Any other exception propagates unchanged and leaves the timing unknown.
    """

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        started_at = time.time()
        started = time.monotonic()
        try:
            output = super().execute(action, cwd, timeout=timeout)
        except Submitted as submitted:
            extra = submitted.messages[0].setdefault("extra", {})
            extra.update(_timing(started_at, started), tool_call_id=action.get("tool_call_id"))
            raise
        output["extra"] = {**output.get("extra", {}), **_timing(started_at, started)}
        return output


def _timing(started_at: float, started: float) -> dict:
    return {"started_at": started_at, "completed_at": time.time(), "duration_ms": (time.monotonic() - started) * 1000}


if __name__ == "__main__":
    from minisweagent.run.mini import app

    app()
