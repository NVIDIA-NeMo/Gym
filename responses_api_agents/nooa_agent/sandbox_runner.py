# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Borrow a task sandbox and supervise one whole NOOA activation."""

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path
from shlex import quote
from uuid import uuid4

from pydantic import ValidationError

from nemo_gym.agents import SandboxCommand, SandboxSession, resolve_agent_timeout
from nemo_gym.core import AGENT_TIMEOUT, NgFailureEvent
from nemo_gym.sandbox import AsyncSandbox, read_text, upload_text
from nemo_gym.trajectory import AgentObservationBundle, ObservationGap
from responses_api_agents.nooa_agent.config import NOOAInvocationConfig
from responses_api_agents.nooa_agent.policy_settings import PolicySettings
from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error, set_response_lifecycle
from responses_api_agents.nooa_agent.runner import NOOARunFailure, NOOARunRequest, NOOARunResult
from responses_api_agents.nooa_agent.sandbox_entrypoint import SandboxCheckpoint, SandboxInput, SandboxResult
from responses_api_agents.nooa_agent.termination import NOOATerminationReason
from responses_api_agents.nooa_agent.window_gate import WindowFiles, cut_path, go_path


LOGGER = logging.getLogger(__name__)
# How often an activation of a window session looks for the worker's next cut.
WINDOW_POLL_SECONDS = 2.0


class NOOAWorkerDeadlineExceeded(RuntimeError):
    """The sandbox worker ran past its execution budget.

    The rollout ends where its last checkpoint stands and is graded as a timeout; it is not an outage to retry.
    """


class SandboxNOOARunner:
    """Translate NOOA artifacts while the shared session owns process lifecycle."""

    def __init__(
        self,
        *,
        sandbox: AsyncSandbox,
        workdir: str,
        python: str,
        invocation: NOOAInvocationConfig,
        model_base_url: str,
        model_server_name: str,
        max_policy_calls: int | None,
        policy: PolicySettings | None = None,
        timeout: float = 21600,
        close_timeout: float = 30,
        artifacts_dir: Path | None = None,
        owns_sandbox: bool = False,
        window_file: str | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.python = python
        self.invocation = invocation
        self.model_base_url = model_base_url
        self.model_server_name = model_server_name
        self.max_policy_calls = max_policy_calls
        self.policy = policy
        self.timeout = timeout
        self.close_timeout = close_timeout
        self.artifacts_dir = artifacts_dir
        self.rollout_id: str | None = None
        self.trace_file: Path | None = None
        # Construct before prepare so failed setup can release the borrowed client.
        self.session = SandboxSession[None](
            sandbox=sandbox,
            session_dir=f"/tmp/nemo-gym-nooa/{uuid4().hex}",
            workdir=workdir,
            harness="NOOA",
            owns_sandbox=owns_sandbox,
        )
        self.artifact: SandboxResult | None = None
        self.checkpoint: SandboxCheckpoint | None = None
        self.observations: AgentObservationBundle | None = None
        self.diagnostics = ""
        # A window session's gate files: the worker cuts an activation when this file, relative to the workdir, changed.
        self.window = (
            WindowFiles(directory=f"{self.directory}/windows", watched_file=f"{workdir.rstrip('/')}/{window_file}")
            if window_file is not None
            else None
        )

    @property
    def directory(self) -> str:
        """Location of activation files outside the graded repository."""
        return self.session.session_dir

    async def prepare(self) -> None:
        """Create session files outside the graded repository."""
        directory = self.window.directory if self.window is not None else self.directory
        result = await self.sandbox.exec(f"mkdir -p {quote(directory)}", cwd="/", timeout_s=30)
        if result.return_code != 0 or result.error_type:
            raise RuntimeError("Could not prepare NOOA session directory")

    async def _stage_activation(self, request: NOOARunRequest) -> SandboxCommand:
        self.rollout_id = request.rollout_id
        payload = SandboxInput(
            invocation=self.invocation,
            request=request,
            model_base_url=self.model_base_url,
            model_server_name=self.model_server_name,
            max_policy_calls=self.max_policy_calls,
            policy=self.policy,
            trace_dir=f"{self.directory}/traces",
            window=self.window,
        )
        await upload_text(self.sandbox, path=f"{self.directory}/input.json", text=payload.model_dump_json())
        return SandboxCommand(
            argv=[
                self.python,
                "-I",
                "-m",
                "responses_api_agents.nooa_agent.sandbox_entrypoint",
                f"{self.directory}/input.json",
                f"{self.directory}/result.json",
            ],
        )

    async def run(self, request: NOOARunRequest) -> NOOARunResult:
        """Execute once, preserving evidence without allowing it to override failure."""
        try:
            capture_failure: Exception | None = None
            try:
                await self.session.execute(
                    stage_activation=lambda: self._stage_activation(request),
                    collect=self._collect_artifacts,
                    timeout=resolve_agent_timeout(request.responses_create_params.metadata, ceiling=self.timeout),
                    close_timeout=self.close_timeout,
                )
            except Exception as error:
                # Some providers report absent artifacts as generic transfer errors.
                # Inspect the confirmed worker outcome before propagating capture errors;
                # independent execution/transport failures still retain precedence.
                capture_error = self.session.capture_error
                if capture_error is None or (error is not capture_error and error.__cause__ is not capture_error):
                    raise
                capture_failure = error
            if self.session.closing:
                raise asyncio.CancelledError("NOOA sandbox session closed during execution")
            cleanup = self.session.cleanup
            if cleanup is None:
                raise RuntimeError("NOOA worker termination is unconfirmed")
            if (
                cleanup["timed_out"]
                or cleanup["error"]
                or cleanup["return_code"] != 0
                or self.artifact is None
                or capture_failure is not None
            ):
                await self._collect_diagnostics()
            if cleanup["timed_out"]:
                # Exhausting the worker budget ends the rollout; it is not a retryable dependency outage.
                raise NOOAWorkerDeadlineExceeded("NOOA sandbox worker exceeded its execution deadline")
            if cleanup["error"]:
                raise RuntimeError(f"NOOA sandbox supervisor failed: {cleanup['error']}")
            if cleanup["return_code"] != 0:
                raise RuntimeError(f"NOOA sandbox worker did not exit successfully (exit {cleanup['return_code']})")
            if capture_failure is not None:
                raise capture_failure
            if self.artifact is None:
                raise RuntimeError(f"NOOA sandbox result is missing or malformed: {self.diagnostics}")
            request.model_cookies.update(self.artifact.model_cookies)
            request.resource_cookies.update(self.artifact.resource_cookies)
            if self.artifact.error is not None:
                detail = self.artifact.error.message
                error = ConnectionError(detail) if self.artifact.error.kind == "transient" else RuntimeError(detail)
                raise error
            return self.artifact.run_result()
        except (Exception, asyncio.CancelledError) as error:
            self._record_capture_error(error)
            evidence = self.artifact or self.checkpoint
            if evidence is not None:
                request.model_cookies.update(evidence.model_cookies)
                request.resource_cookies.update(evidence.resource_cookies)
                if evidence.response is not None:
                    result = evidence.run_result()
                    if isinstance(error, NOOAWorkerDeadlineExceeded):
                        reason = NOOATerminationReason.TIMEOUT_EXCEEDED
                    elif isinstance(error, asyncio.CancelledError):
                        reason = NOOATerminationReason.CANCELLED
                    else:
                        reason = NOOATerminationReason.INFRASTRUCTURE_ERROR
                    detail = str(error) or "NOOA execution was cancelled"
                    result.termination_reason = reason
                    result.termination_error = detail
                    result.episode = replace(
                        result.episode,
                        response=set_response_lifecycle(result.episode.response, reason, detail),
                        observations=self.observations or result.episode.observations,
                    )
                    self.observations = result.episode.observations
                    if reason is NOOATerminationReason.TIMEOUT_EXCEEDED:
                        # The budget ran out with evidence in hand: the rollout is complete as a timeout and
                        # is returned for grading, the way Gym's other sandboxed harnesses end a timed-out turn.
                        return result
                    if isinstance(error, asyncio.CancelledError):
                        error.nooa_result = result
                    else:
                        raise NOOARunFailure(error, result) from error
            if isinstance(error, NOOAWorkerDeadlineExceeded):
                # No checkpoint to grade: record a terminal timeout, which Gym keeps without retrying.
                raise NgFailureEvent(
                    boundary="agent",
                    failure_kind=AGENT_TIMEOUT,
                    failure_reason=str(error),
                    operation="sandbox_runner.run",
                    stage="agent",
                ) from error
            raise

    async def next_window(self, index: int, execution: asyncio.Task[object]) -> list[str] | None:
        """Wait for the worker to cut activation ``index``: the response ids of its policy calls since the last cut.

        None when the run ended first; the caller then reads the run's own result.
        """
        assert self.window is not None
        while True:
            try:
                cut = json.loads(await read_text(self.sandbox, path=cut_path(self.window.directory, index)))
            except FileNotFoundError:
                if execution.done():
                    return None
                await asyncio.wait({execution}, timeout=WINDOW_POLL_SECONDS)
                continue
            return [str(call_id) for call_id in cut["call_ids"]]

    async def release_window(self, index: int) -> None:
        """Let the worker's held policy call run as activation ``index``."""
        assert self.window is not None
        await upload_text(self.sandbox, path=go_path(self.window.directory, index), text="")

    async def _collect_diagnostics(self) -> None:
        """Retain a bounded log tail only after the important evidence is captured."""
        try:
            async with asyncio.timeout(min(1.0, self.close_timeout)):
                tail = (await self.session.read_output_log())[-2000:]
        except TimeoutError:
            return
        self.diagnostics = "".join(char for char in tail if char.isprintable() or char in "\n\t")
        if self.diagnostics:
            observations = (self.observations or AgentObservationBundle(source="nooa")).model_copy(deep=True)
            observations.gaps.append(ObservationGap(code="sandbox_worker_diagnostics", detail=self.diagnostics))
            self.observations = observations

    async def _read_artifact(self, name: str) -> str:
        # The shared session bounds the entire capture, including this one retry.
        try:
            return await read_text(self.sandbox, path=f"{self.directory}/{name}")
        except Exception as error:
            if not is_transient_infrastructure_error(error):
                raise
            LOGGER.warning("Retrying NOOA %s capture after %s", name, type(error).__name__)
        return await read_text(self.sandbox, path=f"{self.directory}/{name}")

    async def _collect_trace(self) -> ObservationGap | None:
        """Copy the worker's trace (spans plus the message journal) to the host.

        The trace is how a model call is reconstructed after the run, so every rollout keeps one. It never fails the
        rollout: a missing or unreadable trace is returned as the gap the rollout's observations will carry.
        """
        if self.artifacts_dir is None or self.rollout_id is None:
            return None
        try:
            text = await self._read_artifact("traces.jsonl")
        except FileNotFoundError:
            LOGGER.info("NOOA rollout %s left no trace file", self.rollout_id)
            return ObservationGap(code="trace_unavailable", detail="NOOA worker left no traces.jsonl")
        except Exception as error:  # noqa: BLE001 - a trace is never allowed to fail the rollout
            LOGGER.warning("NOOA rollout %s trace capture failed", self.rollout_id, exc_info=True)
            return ObservationGap(code="trace_unavailable", detail=f"trace capture failed ({type(error).__name__})")
        target = self.artifacts_dir / self.rollout_id / "traces.jsonl"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        except OSError as error:
            LOGGER.warning("NOOA rollout %s trace persistence failed", self.rollout_id, exc_info=True)
            return ObservationGap(
                code="trace_unavailable", detail=f"trace persistence failed ({type(error).__name__})"
            )
        self.trace_file = target
        return None

    async def _collect_artifacts(self) -> None:
        """Collect the trace and the result; a trace that could not be kept is a gap on the result's observations."""
        trace_gap = await self._collect_trace()
        await self._collect_result()
        if trace_gap is not None and self.observations is not None:
            self.observations = self.observations.model_copy(update={"gaps": [*self.observations.gaps, trace_gap]})

    async def _collect_result(self) -> None:
        """Prefer terminal evidence; recovered checkpoints can never establish completion."""
        capture_error: Exception | None = None
        try:
            artifact = SandboxResult.model_validate_json(await self._read_artifact("result.json"))
        except (FileNotFoundError, ValidationError) as error:
            unavailable = f"missing or malformed ({type(error).__name__})"
        except Exception as error:
            capture_error = error
            unavailable = f"unavailable ({type(error).__name__})"
        else:
            if artifact.response is not None or artifact.error is not None:
                self.artifact = artifact
                self.checkpoint = None
                self.observations = artifact.observations
                return
            unavailable = "missing or malformed (neither a response nor an error)"

        gap = ObservationGap(
            code="sandbox_result_unavailable",
            detail=f"NOOA terminal result is {unavailable}; recovered evidence cannot establish completion.",
        )
        try:
            checkpoint = SandboxCheckpoint.model_validate_json(await self._read_artifact("checkpoint.json"))
        except (FileNotFoundError, ValidationError):
            checkpoint = self.checkpoint
        except Exception as error:
            capture_error = capture_error or error
            checkpoint = self.checkpoint
        if checkpoint is None:
            self.observations = AgentObservationBundle(source="nooa", gaps=[gap])
        else:
            detail = (
                "NOOA worker exited without a valid final result; checkpoint evidence is partial and not gradable."
            )
            observations = checkpoint.observations.model_copy(deep=True)
            observations.gaps = list(
                {
                    item.model_dump_json(): item
                    for item in [*observations.gaps, gap, ObservationGap(code="partial_checkpoint", detail=detail)]
                }.values()
            )
            self.checkpoint = checkpoint.model_copy(
                update={
                    "response": set_response_lifecycle(
                        checkpoint.response, NOOATerminationReason.INFRASTRUCTURE_ERROR, detail
                    )
                    if checkpoint.response is not None
                    else None,
                    "observations": observations,
                    "termination_reason": NOOATerminationReason.INFRASTRUCTURE_ERROR,
                    "termination_error": detail,
                }
            )
            self.observations = observations
        if capture_error is not None:
            raise capture_error

    def _record_capture_error(self, failure: BaseException | None = None) -> None:
        error: BaseException | None = self.session.capture_error or self.session.termination_error
        if error is None and self.session.launch_started and self.session.cleanup is None:
            # Unknown cleanup blocks capture but remains retryable in the shared session.
            error = failure
        if error is None:
            return
        observations = (self.observations or AgentObservationBundle(source="nooa")).model_copy(deep=True)
        gap = ObservationGap(code="sandbox_capture_failed", detail=f"NOOA artifact capture unavailable: {error}")
        observations.gaps = list({item.model_dump_json(): item for item in [*observations.gaps, gap]}.values())
        self.observations = observations

    async def close(self) -> None:
        """Join shared finalization and retain captured evidence after releasing the client."""
        try:
            await self.session.close(timeout=self.close_timeout)
        except (Exception, asyncio.CancelledError) as error:
            self._record_capture_error(error)
            raise
        else:
            self._record_capture_error()
