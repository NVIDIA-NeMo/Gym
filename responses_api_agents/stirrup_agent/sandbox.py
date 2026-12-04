# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-server side of Stirrup execution in a borrowed task sandbox."""

import asyncio
import importlib.metadata
import json
from dataclasses import dataclass, field
from pathlib import Path
from shlex import quote
from typing import Any

from nemo_gym.agents import AgentSessionState, SandboxCommand, SandboxPythonRuntime, SandboxSession
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import read_text, upload_text
from nemo_gym.server_runtime import DirectHTTPToolAccess


# The sandbox runs the Stirrup version installed with this server, with its dependencies at this server's versions.
# Those versions resolve only with the overrides this server's environment is installed with.
STIRRUP_REQUIREMENT = f"stirrup=={importlib.metadata.version('stirrup')}"
RUNTIME = SandboxPythonRuntime(
    harness="stirrup",
    requirements=(STIRRUP_REQUIREMENT,),
    import_check="import stirrup",
    overrides=(f"pillow=={importlib.metadata.version('Pillow')}",),
)
# Outside the working directory, so the model's files stay its own.
RUNTIME_DIR = RUNTIME.directory
SANDBOX_PYTHON = RUNTIME.python
_PACKAGE_DIR = f"{RUNTIME_DIR}/harness/responses_api_agents/stirrup_agent"
# The runner and the modules it imports; the rest of this package needs Gym, which the sandbox lacks.
HARNESS_FILES = ("nemo_agent.py", "nemo_client.py", "stirrup_utils.py", "web_tools.py", "sandbox_runner.py")
# GDPVal's completion-record writer and the schemas it imports, for gdpval_completion_record.
GDPVAL_COMPLETION_FILES = ("tool_api.py", "completion_record.py")
# The request tools the runner answers by writing the completion record.
COMPLETION_TOOL_NAMES = ("finish", "abandon_task_finish")


def _stopped_without_output(resources_cookies: dict[str, str]) -> dict[str, Any]:
    """The runner's report for a run that a rollout stop ended before the runner saved anything: no turn.

    A stop before launch keeps the runner from starting, and a stop during its start ends it before it handles SIGTERM.
    The run ends as at the time limit, so the agent server reports the stop (``report_rollout_stop``). The keys and the
    invocation ID are those of the report ``sandbox_runner.run`` writes, which the agent server does not import: that
    import changes its ``sys.path``.
    """
    return {
        "input_items": [],
        "output_items": [],
        "elapsed_seconds": 0.0,
        "resources_cookies": dict(resources_cookies),
        "stop_reason": "wall_time",
        "model_error": None,
        "model_error_status": None,
        "invalid_output": None,
        "finish_accepted": False,
        "observations": {
            "invocation_id": "root",
            "status": "incomplete",
            "model_response_ids": [],
            "tool_calls": [],
            "compactions": [],
        },
        "usages": [],
    }


@dataclass
class StirrupSessionState(AgentSessionState):
    session: SandboxSession[dict[str, Any]]
    tool_access: DirectHTTPToolAccess | None
    resources_cookies: dict[str, str]
    # Where finish and abandon_task_finish record the completion in the sandbox; None calls them over HTTP.
    completion_record_path: str | None = None
    activation_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    task: asyncio.Task[NeMoGymResponse] | None = field(default=None)

    async def install_runtime(self, *, timeout: float) -> None:
        """Reuse or install the Stirrup runtime and stage the harness files."""
        sandbox = self.session.sandbox
        prepared = await sandbox.exec(
            f"mkdir -p {quote(_PACKAGE_DIR)} {quote(self.session.session_dir)}", cwd="/", timeout_s=30
        )
        if prepared.return_code != 0:
            raise RuntimeError(prepared.stderr or prepared.stdout or "Failed to prepare Stirrup sandbox paths")
        if not await RUNTIME.is_installed(sandbox):
            await RUNTIME.install(sandbox, timeout_s=timeout)
        for name in HARNESS_FILES:
            await sandbox.upload(Path(__file__).with_name(name), f"{_PACKAGE_DIR}/{name}")
        for package in (_PACKAGE_DIR, str(Path(_PACKAGE_DIR).parent)):
            await upload_text(sandbox, path=f"{package}/__init__.py", text="")
        if self.completion_record_path is not None:
            import resources_servers.gdpval.tool_api as gdpval_api

            package = str(Path(_PACKAGE_DIR).parents[1] / "resources_servers/gdpval")
            prepared = await sandbox.exec(f"mkdir -p {quote(package)}", cwd="/", timeout_s=30)
            if prepared.error_type is not None or prepared.return_code != 0:
                raise RuntimeError(prepared.stderr or "Failed to stage GDPVal completion tools")
            for name in GDPVAL_COMPLETION_FILES:
                await sandbox.upload(Path(gdpval_api.__file__).with_name(name), f"{package}/{name}")
            for directory in (package, str(Path(package).parent)):
                await upload_text(sandbox, path=f"{directory}/__init__.py", text="")

    async def execute(self, payload: dict[str, Any], *, timeout: float, close_timeout: float) -> dict[str, Any]:
        """Run the harness once and return its output, raising the runner's error."""
        input_path = f"{self.session.session_dir}/input.json"
        output_path = f"{self.session.session_dir}/output.json"

        async def stage() -> SandboxCommand:
            await upload_text(self.session.sandbox, path=input_path, text=json.dumps(payload))
            # Ignore task Python settings without changing the environment inherited by tool subprocesses.
            return SandboxCommand(
                argv=[SANDBOX_PYTHON, "-E", "-s", f"{_PACKAGE_DIR}/sandbox_runner.py", input_path, output_path],
            )

        async def collect() -> dict[str, Any]:
            if self.session.expired_before_launch:
                # A rollout stop arrived before launch, so the runner never ran and wrote no output.
                return _stopped_without_output(self.resources_cookies)
            try:
                return json.loads(await read_text(self.session.sandbox, path=output_path))
            except Exception as error:
                # Only a stop the supervisor acted on (``expired``): a crash, or a deadline that ended the runner
                # before it wrote its report, stays a failure.
                if self.session.expired and await self._output_absent(output_path):
                    return _stopped_without_output(self.resources_cookies)
                logs = await self.session.read_output_log()
                raise RuntimeError(f"Stirrup sandbox runner exited without output: {logs}") from error

        output = await self.session.execute(
            stage_activation=stage, collect=collect, timeout=timeout, close_timeout=close_timeout
        )
        if output.get("error") is not None:
            raise RuntimeError(f"Stirrup sandbox runner failed: {output['error']}\n{output.get('traceback', '')}")
        self.resources_cookies = output["resources_cookies"]
        return output

    async def _output_absent(self, path: str) -> bool:
        """Whether the runner left no output file, as opposed to a read that failed."""
        try:
            probe = await self.session.sandbox.exec(f"[ -e {quote(path)} ] || echo absent", cwd="/", timeout_s=10)
        except Exception:
            return False
        return probe.return_code == 0 and probe.error_type is None and (probe.stdout or "").strip() == "absent"

    async def close(self, timeout: float) -> None:
        """Stop the harness and release the sandbox before cancelling the HTTP activation."""
        await self.session.close(timeout=timeout)
        if self.task is not None and not self.task.done():
            self.task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=timeout)
            except (asyncio.CancelledError, Exception):
                if not self.task.done():
                    raise
