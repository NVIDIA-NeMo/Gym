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
"""Sandboxed NOOA MLE episodes: one isolated worker process per episode.

The worker (``sandbox/worker.py``, NOOA image interpreter) runs NOOA's CodeAct loop, its
shell and Python cells inside ``sandbox/isolate_episode.sh``: private user, PID, mount and
network namespaces, Landlock, only this episode's workspace and task data visible. Its only
connection is the model relay (``llm_relay.py``) on a Unix socket, bridged to
127.0.0.1:8000 in the sandbox. Every model call is made here by ``GymResponsesLLM``.

Only the worker's own calls reach the model: the relay needs a per-episode token, which the
worker gets on stdin (see ``llm_relay.py`` and ``sandbox/relay_secret.py``).

The episode ends when the worker exits, when the relay reports an episode-ending error
(policy budget, context full, model-call timeout), or when the Gym episode timeout cancels
it. The worker's process group is always stopped before ``run`` returns, so the final file
is graded only after the agent can no longer change it.

With ``opensandbox`` set, the worker's ``self.shell`` runs in its own OpenSandbox sandbox through
the node's broker (``sandbox/osb/broker.py``): the worker gets the broker's agent socket, and
this runner reads the broker's events for the episode (``osb_monitor.py``) and asks it for a
final push before the file is graded.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import signal
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from nemo_gym.client import ServerClient
from responses_api_agents.nooa_agent.config import NOOASandboxConfig
from responses_api_agents.nooa_agent.cpu_slots import CpuSlot, acquire_cpu_slot
from responses_api_agents.nooa_agent.gym_llm import GymResponsesLLM, RolloutLLMState
from responses_api_agents.nooa_agent.llm_relay import LLMRelay, termination_reason
from responses_api_agents.nooa_agent.observability import GymTraceHooks
from responses_api_agents.nooa_agent.osb_monitor import OsbMonitor
from responses_api_agents.nooa_agent.runner import NOOARunFailure, NOOARunRequest, NOOARunResult


SANDBOX_DIR = Path(__file__).resolve().parent / "sandbox"
PREFLIGHT_FAILED = 3  # worker.py exit code
RELAY_PORT = 8000  # the model's address inside the sandbox (net_bridge.py)
SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# With command caps, a cell may run this much past its longest command: a capped command then
# ends by its own timeout (killed, with the cap note) before the cell deadline cancels it.
CELL_GRACE_SECS = 30
# remote_gpu_shell.py: the client waits this long past the GPU request's deadline.
GPU_CLIENT_GRACE_SECS = 20


def cell_timeout(config: NOOASandboxConfig) -> float:
    """The cell deadline: cell_timeout_secs, or with caps the longest capped command plus grace.

    A cell waiting on a GPU job is never cut: the job may wait max_gpu_queue_secs and then run
    max_gpu_secs. Several commands in one cell can still reach the deadline; then the running
    shell command is killed (worker.py).
    """
    if config.max_shell_secs is None and config.max_gpu_secs is None:
        return config.cell_timeout_secs
    longest = max(
        config.max_shell_secs or 0.0,
        config.max_gpu_queue_secs + config.max_gpu_secs + GPU_CLIENT_GRACE_SECS if config.max_gpu_secs else 0.0,
    )
    return longest + CELL_GRACE_SECS


class WorkerProcess:
    """A worker started with ``subprocess.Popen`` (vfork: about 1 ms at any server size).

    The event loop's own subprocess support forks under uvloop, which copies the server's page
    tables: about 25 ms per GB of server memory, with the event loop blocked, for every episode.
    Exit is watched with a pidfd, so no thread waits per worker.
    """

    def __init__(self, popen: subprocess.Popen) -> None:
        self._popen = popen
        self.pid = popen.pid
        self.stdin = popen.stdin
        loop = asyncio.get_running_loop()
        self._exited = loop.create_future()
        self._pidfd = os.pidfd_open(popen.pid)
        loop.add_reader(self._pidfd, self._reap, loop)

    def _reap(self, loop: asyncio.AbstractEventLoop) -> None:
        loop.remove_reader(self._pidfd)
        os.close(self._pidfd)
        self._popen.wait()
        self._exited.set_result(self._popen.returncode)

    @property
    def returncode(self) -> int | None:
        return self._popen.returncode

    async def wait(self) -> int:
        return await asyncio.shield(self._exited)


class SandboxInfraError(ConnectionError):
    """The sandbox could not start the episode (not the policy's fault: windows are masked)."""


class SandboxedNOOARunner:
    def __init__(
        self,
        *,
        sandbox: NOOASandboxConfig,
        server_client: ServerClient,
        model_server_name: str,
        max_policy_calls: int,
        hide_paths: list[str] | None = None,
    ) -> None:
        self._config = sandbox
        self._server_client = server_client
        self._model_server_name = model_server_name
        self._max_policy_calls = max_policy_calls
        self._hide_paths = [*sandbox.hide_paths, *(hide_paths or [])]

    def _hidden(self, seed: dict[str, Any]) -> list[str]:
        """Configured hide paths plus the ones the resources server names (its private bank)."""
        return [*self._hide_paths, *(path for path in seed.get("hide_paths") or [] if path not in self._hide_paths)]

    def command(self, seed: dict[str, Any]) -> list[str]:
        config = self._config
        worker = [config.python, str(SANDBOX_DIR / "worker.py")]
        if config.isolate:
            worker.append("--harden")
        if config.preflight:
            preflight = [
                "--require-url",
                f"http://127.0.0.1:{RELAY_PORT}/v1/models",
                "--time-limit",
                str(config.preflight_time_limit_secs),
                "--own-run-root",
                str(seed["workspace"]),
            ]
            # Visible next to the own run dir when they share its parents.
            for path in (seed.get("data_dir"), config.gpu_queue_dir):
                if path:
                    preflight += ["--allow-visible", str(path)]
            preflight += ["--deny-path", *self._hidden(seed), "/proc/1/root", "/proc/1/environ"]
            worker += ["--preflight-args", json.dumps(preflight)]
        if config.max_shell_secs is not None:
            worker += ["--max-shell-secs", str(config.max_shell_secs)]
        if config.early_finish_refusals:
            worker += ["--early-finish-refusals", str(config.early_finish_refusals)]
        if config.max_gpu_secs is not None:
            worker += [
                "--max-gpu-secs",
                str(config.max_gpu_secs),
                "--max-gpu-queue-secs",
                str(config.max_gpu_queue_secs),
            ]
        worker += [
            "--relay-timeout",
            str(config.model_call_timeout_secs * (config.model_call_retries + 1) + 60),
            "--context-window",
            str(config.context_window),
            "--",
            "--model",
            "gym-policy",
            "--max-iterations",
            str(config.max_iterations),
            "--max-retries",
            str(config.max_retries),
            "--max-tokens",
            str(config.max_tokens),
            "--cell-timeout",
            str(cell_timeout(config)),
            "--time-limit-secs",
            str(int(config.time_limit_secs)),
            "--validation-timeout-secs",
            str(config.validation_timeout_secs),
        ]
        if config.append_only_history:
            worker.append("--append-only-history")
        return [str(SANDBOX_DIR / "isolate_episode.sh"), *worker] if config.isolate else worker

    def environment(self, seed: dict[str, Any], socket_path: str, cpu_list: str | None = None) -> dict[str, str]:
        """A clean environment: nothing from this server's environment reaches the agent.

        ``cpu_list``: the episode's CPU slot; isolate_episode.sh pins the sandbox to it.
        """
        config = self._config
        workspace = Path(seed["workspace"])
        tmp = workspace / "task" / "tmp"
        env = {
            "PATH": SYSTEM_PATH,
            "LANG": "C.UTF-8",
            "HOME": str(tmp),
            "DATA_DIR": str(seed.get("data_dir") or workspace / "data"),
            "SUBMISSION_DIR": str(workspace / "submission"),
            "CODE_DIR": str(workspace / "code"),
            "LOGS_DIR": str(workspace / "logs"),
            "NOOA_WORKING_DIR": str(workspace),
            "NOOA_TASK_ROOT": str(workspace),
            "NOOA_RUNS_ROOT": str(seed["runs_root"]),
            "NOOA_TASK_TIMING_PATH": str(workspace / "logs" / "task_timing.json"),
            "TMPDIR": str(tmp),
            "TMP": str(tmp),
            "TEMP": str(tmp),
            "NOOA_APPEND_ONLY_HISTORY": "1" if config.append_only_history else "0",
            "CUDA_VISIBLE_DEVICES": "-1",
            "NVIDIA_VISIBLE_DEVICES": "none",
            "PYTHONSAFEPATH": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "NOOA_ISOLATE_PYTHON": config.python,
            "NOOA_SANDBOX_DIR": str(SANDBOX_DIR),
        }
        if config.isolate:
            env["NOOA_LLM_SOCKET"] = socket_path
            env["NOOA_RELAY_ADDRESS"] = f"tcp:127.0.0.1:{RELAY_PORT}"
            if seed.get("stage_root") and seed.get("data_dir"):
                env["NOOA_STAGE_ROOT"] = str(seed["stage_root"])
                env["NOOA_DATA_ROOT"] = str(seed["data_dir"])
            if hidden := self._hidden(seed):
                env["NOOA_HIDE_PATHS"] = ":".join(hidden)
            if config.landlock:
                env["NOOA_LANDLOCK"] = "1"
                if config.landlock_read_only:
                    env["NOOA_LANDLOCK_RO"] = ":".join(config.landlock_read_only)
        else:
            env["NOOA_RELAY_ADDRESS"] = f"unix:{socket_path}"
        if config.opensandbox is not None:
            env["NOOA_OSB_SOCKET"] = config.opensandbox.socket  # bound into the jail by isolate_episode.sh
        optional = {
            "HF_HOME": config.hf_home,
            "NOOA_SPLIT_QUEUE_DIR": config.gpu_queue_dir,
            "NOOA_CPU_LIST": cpu_list,  # used by isolate_episode.sh
            "NOOA_SHELL_INIT": config.shell_init,
            "NOOA_VALIDATOR_PYTHON": config.validator_python,
        }
        env.update({name: value for name, value in optional.items() if value})
        return env | config.extra_env

    async def run(self, request: NOOARunRequest) -> NOOARunResult:
        config = self._config
        if "workspace" not in request.seed:
            raise SandboxInfraError("the resources server's /seed_session returned no workspace")
        workspace = Path(request.seed["workspace"])
        state = RolloutLLMState(max_policy_calls=self._max_policy_calls)
        trace = GymTraceHooks()
        sampling_overrides = request.responses_create_params.model_dump(
            include={"temperature", "top_p", "max_output_tokens"}, exclude_unset=True, exclude_none=True
        )
        llm = GymResponsesLLM(
            server_client=self._server_client,
            model_server_name=self._model_server_name,
            model_url_path=request.model_url_path,
            state=state,
            cookies=request.model_cookies,
            on_call=trace.on_model_call,
            sampling_overrides=sampling_overrides,
            windows=request.windows,
            call_timeout_secs=config.model_call_timeout_secs,
            call_retries=config.model_call_retries,
            max_context_tokens=config.context_window,
            max_output_tokens=config.max_tokens,
        )
        osb = config.opensandbox
        monitor = None if osb is None else OsbMonitor(osb.control_socket, str(workspace), request.windows)
        Path(config.socket_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
        token = secrets.token_urlsafe(32)
        relay = LLMRelay(
            llm=llm,
            state=state,
            socket_path=str(Path(config.socket_dir) / f"{uuid4().hex[:16]}.sock"),
            token=token,
            windows=request.windows,
            state_path=request.resume_state_path,
            before_call=None if monitor is None else monitor.poll,
        )

        process: WorkerProcess | None = None
        failure: BaseException | None = None
        cpu_slot: CpuSlot | None = None
        poller: asyncio.Task | None = None
        # An OpenSandbox episode runs its shell remotely: its own (smaller) local CPU slot.
        pinning = config.cpu_pinning if osb is None else osb.cpu_pinning
        await relay.start()
        try:
            if monitor is not None:
                poller = asyncio.create_task(monitor.watch(osb.poll_secs))
            if pinning is not None:
                cpu_slot = acquire_cpu_slot(pinning)
            with (workspace / "logs" / "worker.log").open("ab") as log:
                process = WorkerProcess(
                    subprocess.Popen(
                        self.command(request.seed),
                        env=self.environment(request.seed, relay.socket_path, cpu_slot and cpu_slot.cpu_list),
                        cwd=workspace,
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
            # The token's only copy outside this process; the worker reads it, then closes stdin.
            # A few bytes into an empty pipe: the write does not block.
            try:
                process.stdin.write(f"{token}\n".encode())
                process.stdin.flush()
            except ConnectionError:
                pass  # the worker already exited; handled below like any early exit
            try:
                process.stdin.close()
            except ConnectionError:
                pass
            exited = asyncio.ensure_future(process.wait())
            ended = asyncio.ensure_future(relay.terminal.wait())
            waiters = {exited, ended}
            if monitor is not None:
                waiters.add(asyncio.ensure_future(monitor.stop.wait()))  # tripwire or fatal fault
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()
        except BaseException as error:  # noqa: BLE001 -- re-raised below with the partial episode
            failure = error
        finally:
            try:
                if process is not None:
                    await self._stop(process)
            finally:
                if cpu_slot is not None:
                    # After the stop: the sandbox (PID namespace, --kill-child) is gone.
                    cpu_slot.release()
                if poller is not None:
                    poller.cancel()
                if monitor is not None:
                    # Before grading: the sandbox's last files reach the node (if the worker
                    # did not close its sandbox itself), then the last events.
                    await monitor.finalize(osb.finalize_timeout_secs)
            await relay.stop()

        reason, error_text, return_value = None, None, None
        result_path = workspace / "logs" / "nooa-result.json"
        if result_path.is_file():
            try:
                return_value = json.loads(result_path.read_text())
            except (OSError, ValueError):
                return_value = None
        if relay.terminal_error is not None:
            reason = termination_reason(relay.terminal_error)
            error_text = f"{type(relay.terminal_error).__name__}: {relay.terminal_error}"
        elif failure is None and process is not None:
            calls = len(state.calls)
            if calls == 0 and process.returncode != 0:
                cause = "leak preflight failed" if process.returncode == PREFLIGHT_FAILED else "worker failed"
                failure = SandboxInfraError(
                    f"{cause} before the first model call (exit {process.returncode}; see {workspace}/logs)"
                )
            elif return_value is None:
                # Not masked: the agent's own code can end its process.
                reason = "worker_exited"
                error_text = f"NOOA worker exited {process.returncode} without a result after {calls} model calls"

        if monitor is not None:
            if monitor.tripwire is not None:
                # A cheat (the open window got the cheat penalty), never masked as infrastructure.
                reason = "s3_tripwire"
                error_text = f"agent read the shared S3 mount: {monitor.tripwire}"
                if not isinstance(failure, asyncio.CancelledError):
                    failure = None
            elif monitor.fatal is not None and not isinstance(failure, asyncio.CancelledError):
                failure = SandboxInfraError(
                    f"OpenSandbox shell sandbox failed ({monitor.fatal}; see {workspace}/logs)"
                )

        episode, trajectory = trace.project(
            create_params=request.responses_create_params,
            state=state,
            task_id=request.task_id,
            rollout_id=request.rollout_id,
            default_model=self._model_server_name,
        )
        result = NOOARunResult(
            episode=episode,
            return_value=return_value,
            model_cookies=request.model_cookies,
            resource_cookies=request.resource_cookies,
            termination_reason=reason,
            termination_error=error_text,
            trajectory=trajectory,
        )
        if failure is not None:
            if isinstance(failure, asyncio.CancelledError):
                failure.nooa_result = result  # as EmbeddedNOOARunner: the episode timeout reads it
                raise failure
            if not isinstance(failure, Exception):
                raise failure
            raise NOOARunFailure(failure, result) from failure
        if relay.terminal_error is not None and reason is None:
            # Transient model-server failure after the retries: infrastructure, masked.
            raise NOOARunFailure(relay.terminal_error, result) from relay.terminal_error
        return result

    async def _stop(self, process: WorkerProcess) -> None:
        """TERM the worker's process group (the worker checkpoints), then KILL after a grace period."""
        if process.returncode is not None:
            return
        for sig, wait in ((signal.SIGTERM, self._config.stop_grace_secs), (signal.SIGKILL, None)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(asyncio.shield(process.wait()), wait)
                return
            except TimeoutError:
                continue
