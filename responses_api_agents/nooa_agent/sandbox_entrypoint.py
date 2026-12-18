# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON boundary for running the existing NOOA harness in a task sandbox.

A missing or malformed result plus a nonzero exit is an infrastructure failure,
including invalid input, transport setup, finalization, or publication failures.
The controller must not grade a recovered checkpoint or infer success from it;
process status and stderr distinguish these failures from an abrupt worker kill.
The one exception is a worker its supervisor stopped at the deadline: its last
checkpoint is then the work to grade, as an incomplete, time-limited result.

The worker has no independent wall-clock deadline. Its caller must supervise it:
SandboxNOOARunner (introduced in PR #3851) supplies the shared supervisor's
execution timeout, which also bounds model requests and their connection retries.
Standalone callers must enforce the same process deadline.

A checkpoint is written off the event loop and can be older than the worker's last
model responses when the worker is killed. ``usage.json`` is written at each model
response, before the worker acts on it, so the controller can still state the usage
of every response the worker received.

Artifacts are private (0600). The supervisor launches the worker without changing
its UID, and the provider's artifact reader must use that UID or privileged file
access. Cross-UID, unprivileged artifact collection is not supported.
"""

import asyncio
import logging
import os
import signal
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from aiohttp import ClientResponse
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field

from nemo_gym.client import (
    GlobalAIOHTTPAsyncClientConfig,
    request,
    set_global_aiohttp_client,
)
from nemo_gym.core import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseUsage,
    rollout_context,
)
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentInvocation,
    AgentObservationBundle,
    ObservationGap,
    TrajectoryRecord,
)
from responses_api_agents.nooa_agent.invocation import NOOAInvocationConfig
from responses_api_agents.nooa_agent.policy_settings import PolicySettings
from responses_api_agents.nooa_agent.result import finalize_run_result, is_transient_infrastructure_error
from responses_api_agents.nooa_agent.runner import InProcessNOOARunner, NOOARunFailure, NOOARunRequest, NOOARunResult
from responses_api_agents.nooa_agent.task_tools import TaskToolSetupError
from responses_api_agents.nooa_agent.termination import NOOATerminationReason


logger = logging.getLogger(__name__)


class SandboxInput(BaseModel):
    """The complete allowlist of state sent into the agent process."""

    model_config = ConfigDict(extra="forbid")
    invocation: NOOAInvocationConfig
    request: NOOARunRequest
    model_base_url: AnyHttpUrl
    model_server_name: str
    max_policy_calls: int | None = Field(default=None, gt=0)
    policy: PolicySettings | None = None
    trace_dir: str | None = Field(
        default=None, description="Sandbox directory for NOOA's OTLP JSONL trace files; None disables tracing."
    )


class RunnerError(BaseModel):
    # ``setup`` is a task declaration this sandbox can never serve; running the task again would fail the same way.
    kind: Literal["transient", "fatal", "cancelled", "setup"]
    message: str


class SandboxResult(BaseModel):
    """Agent-reported evaluation evidence, never an authoritative reward."""

    model_config = ConfigDict(extra="forbid")
    response: NeMoGymResponse | None = None
    observations: AgentObservationBundle
    trajectory: TrajectoryRecord | None = None
    model_cookies: dict[str, str]
    resource_cookies: dict[str, str]
    termination_reason: NOOATerminationReason | None = None
    termination_error: str | None = None
    model_status_code: int | None = Field(default=None, ge=400, le=599, strict=True)
    error: RunnerError | None = None

    def run_result(self) -> NOOARunResult:
        """Restore the existing result contract without serializing Python return values."""
        if self.response is None:
            raise RuntimeError("NOOA sandbox returned no response")
        return NOOARunResult(
            episode=AgentEpisode(response=self.response, observations=self.observations),
            return_value=None,
            model_cookies=self.model_cookies,
            resource_cookies=self.resource_cookies,
            termination_reason=self.termination_reason,
            termination_error=self.termination_error,
            model_status_code=self.model_status_code,
            trajectory=self.trajectory,
        )


class SandboxCheckpoint(SandboxResult):
    """Partial evidence only; its presence never establishes a terminal outcome."""

    partial: Literal[True]


class SandboxUsage(BaseModel):
    """The usage total of the model responses the worker has received so far."""

    usage: NeMoGymResponseUsage | None = Field(
        description="The sum over those responses; None when one of them reported no usage."
    )
    answered_calls: int = Field(ge=0, description="How many model responses the total covers.")


def answered_calls(observations: AgentObservationBundle) -> int:
    """How many model responses an observation bundle holds: its invocations reference each one once."""
    return sum(len(record.model_calls) for record in observations.records if isinstance(record, AgentInvocation))


def _write_json(path: Path, value: BaseModel) -> None:
    # Serialize before opening the temporary file. A failed or interrupted write
    # leaves the previous complete snapshot intact; unique paths avoid temp races.
    serialized = value.model_dump_json()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _checkpoint_snapshot(result: NOOARunResult) -> SandboxCheckpoint:
    gap = ObservationGap(
        code="partial_checkpoint", detail="Partial NOOA checkpoint: evidence only, not a terminal or gradable result."
    )
    return SandboxCheckpoint(
        partial=True,
        response=result.episode.response.model_copy(update={"status": "incomplete", "error": None}),
        observations=result.episode.observations.model_copy(update={"gaps": [*result.episode.observations.gaps, gap]}),
        trajectory=(
            result.trajectory.model_copy(update={"gaps": [*result.trajectory.gaps, gap]})
            if result.trajectory is not None
            else None
        ),
        model_cookies=result.model_cookies,
        resource_cookies=result.resource_cookies,
        model_status_code=result.model_status_code,
    ).model_copy(deep=True)


def write_checkpoint(path: Path, result: NOOARunResult) -> None:
    """Atomically persist serializable evidence without arbitrary return values."""
    _write_json(path, _checkpoint_snapshot(result))


async def _join_write(task: asyncio.Task[None]) -> None:
    # Cancelling to_thread's awaiter does not stop its thread. Wait through even
    # repeated cancellation before allowing callers to remove artifact files.
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            cancelled = error
    task.result()
    if cancelled is not None:
        raise cancelled


class _CheckpointWriter:
    """Serialize detached snapshots in order, keeping only the latest pending one."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._usage_path = path.with_name("usage.json")
        self._answered_calls = 0
        self._pending: SandboxCheckpoint | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def submit(self, result: NOOARunResult) -> None:
        if self._closed:
            raise RuntimeError("NOOA checkpoint writer is closed")
        # Called synchronously on the rollout event loop: projection can share
        # nested model objects with the live trace, so detach before yielding.
        self._pending = _checkpoint_snapshot(result)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._write_pending())
        self._write_usage(self._pending)

    def _write_usage(self, snapshot: SandboxCheckpoint) -> None:
        # The snapshot reaches the disk only after the event loop runs again and a thread has serialized the whole
        # transcript. A worker that is killed first, or whose loop the model's next tool call blocks, leaves a
        # checkpoint without its last model responses. Their usage total is small, so it is written here, on the
        # loop, before the caller acts on the response. Best effort, like the checkpoint itself.
        answered = answered_calls(snapshot.observations)
        if snapshot.response is None or answered <= self._answered_calls:
            return
        try:
            _write_json(self._usage_path, SandboxUsage(usage=snapshot.response.usage, answered_calls=answered))
        except Exception:
            logger.exception("Failed to persist NOOA usage total")
        else:
            self._answered_calls = answered

    async def _write_pending(self) -> None:
        while self._pending is not None:
            snapshot, self._pending = self._pending, None
            try:
                await asyncio.to_thread(_write_json, self._path, snapshot)
            except Exception:
                logger.exception("Failed to persist NOOA partial checkpoint")

    async def close(self) -> None:
        self._closed = True
        if self._task is not None:
            await _join_write(self._task)


class _ModelClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def post(
        self,
        *,
        server_name: str,
        url_path: str,
        json: NeMoGymResponseCreateParamsNonStreaming,
        cookies: dict[str, str],
        headers: dict[str, str] | None = None,
    ) -> ClientResponse:
        # The supplied path already includes rollout and token-capture routing.
        # The caller's process deadline bounds the shared client's connection retries.
        return await request(
            "POST",
            self.base_url + url_path,
            _internal=True,
            json=json.model_dump(exclude_unset=True),
            cookies=cookies,
            headers=headers,
        )


async def execute(
    payload: SandboxInput, *, on_progress: Callable[[NOOARunResult], None] | None = None
) -> SandboxResult:
    """Run once, retaining evidence on both exceptions and graceful cancellation."""
    result = None
    error = None
    try:
        if payload.trace_dir is not None:
            try:
                enable_trace_export(payload.trace_dir)
            except Exception:
                logger.warning("NOOA trace export could not be enabled in %s", payload.trace_dir, exc_info=True)
        runner = InProcessNOOARunner(
            invocation=payload.invocation,
            server_client=_ModelClient(str(payload.model_base_url)),
            model_server_name=payload.model_server_name,
            max_policy_calls=payload.max_policy_calls,
            on_progress=on_progress,
            policy=payload.policy,
        )
        with rollout_context(payload.request.rollout_id):
            result = await runner.run(payload.request)
    except (Exception, asyncio.CancelledError) as exc:
        result = exc.result if isinstance(exc, NOOARunFailure) else getattr(exc, "nooa_result", None)
        kind = (
            "cancelled"
            if isinstance(exc, asyncio.CancelledError)
            else "setup"
            if isinstance(exc, TaskToolSetupError)
            else ("transient" if is_transient_infrastructure_error(exc) else "fatal")
        )
        error = RunnerError(kind=kind, message=f"{type(exc).__name__}: {exc}"[:2000])
        if result is not None:
            result.termination_reason = (
                NOOATerminationReason.CANCELLED if kind == "cancelled" else NOOATerminationReason.INFRASTRUCTURE_ERROR
            )
            result.termination_error = error.message
    response, observations = finalize_run_result(result) if result else (None, AgentObservationBundle(source="nooa"))
    return SandboxResult(
        response=response,
        observations=observations,
        trajectory=result.trajectory if result else None,
        model_cookies=payload.request.model_cookies,
        resource_cookies=payload.request.resource_cookies,
        termination_reason=result.termination_reason if result else None,
        termination_error=result.termination_error if result else None,
        model_status_code=result.model_status_code if result else None,
        error=error,
    )


def enable_trace_export(trace_dir: str) -> None:
    """Route NOOA's OpenTelemetry spans to OTLP JSONL files, one per NOOA session, under ``trace_dir``."""
    from nooa.tracing import enable_tracing, exporters

    Path(trace_dir).mkdir(parents=True, exist_ok=True)
    enable_tracing(exporters=[exporters.jsonl(trace_dir)])


def collect_trace_export(trace_dir: str, output: Path) -> int:
    """Flush the exporters and join the per-session JSONL files into ``output``; return the line count.

    Each line is a complete OTLP ``TracesData`` object that carries its ``session.id`` attribute, so joining the
    files loses nothing and the controller reads one known file. Best effort: a missing directory yields 0 lines.
    """
    try:
        from nooa.tracing import flush_traces

        flush_traces()
    except Exception:  # noqa: BLE001 - tracing is diagnostics; never fail the result for it
        logger.warning("NOOA trace flush failed", exc_info=True)
    files = sorted(Path(trace_dir).glob("*.jsonl")) if Path(trace_dir).is_dir() else []
    lines = 0
    with output.open("w", encoding="utf-8") as joined:
        for file in files:
            for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    joined.write(line + "\n")
                    lines += 1
    return lines


async def _main(input_path: Path, output_path: Path) -> None:
    payload = SandboxInput.model_validate_json(input_path.read_text())
    client = set_global_aiohttp_client(GlobalAIOHTTPAsyncClientConfig())
    writer = _CheckpointWriter(output_path.with_name("checkpoint.json"))
    task = asyncio.create_task(execute(payload, on_progress=writer.submit))
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        try:
            result = await task
        finally:
            await writer.close()
            if payload.trace_dir is not None:
                # Written before the result so a collector that sees result.json also sees the trace.
                try:
                    await asyncio.to_thread(
                        collect_trace_export, payload.trace_dir, output_path.with_name("traces.jsonl")
                    )
                except Exception:  # noqa: BLE001 - diagnostics must not displace the result
                    logger.warning("NOOA trace collection failed", exc_info=True)
        # Final evidence takes precedence only after it has been fully published.
        await _join_write(asyncio.create_task(asyncio.to_thread(_write_json, output_path, result)))
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
        await client.close()


if __name__ == "__main__":
    asyncio.run(_main(Path(sys.argv[1]), Path(sys.argv[2])))
