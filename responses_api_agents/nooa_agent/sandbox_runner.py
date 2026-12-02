# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Borrow a task sandbox and supervise one whole NOOA activation."""

import asyncio
import logging
from dataclasses import replace
from shlex import quote
from time import time
from uuid import uuid4

from pydantic import ValidationError

from nemo_gym.agents import SandboxCommand, SandboxSession, resolve_agent_timeout
from nemo_gym.core import AGENT_LIMIT, AGENT_RUN_ERROR, FailureBoundary, NeMoGymResponse, NgFailureEvent
from nemo_gym.sandbox import AsyncSandbox, read_text, upload_text
from nemo_gym.trajectory import AgentEpisode, AgentObservationBundle, ObservationGap
from responses_api_agents.nooa_agent.config import NOOAInvocationConfig
from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error, set_response_lifecycle
from responses_api_agents.nooa_agent.runner import NOOARunFailure, NOOARunRequest, NOOARunResult
from responses_api_agents.nooa_agent.sandbox_entrypoint import SandboxCheckpoint, SandboxInput, SandboxResult
from responses_api_agents.nooa_agent.task_tools import TaskToolSetupError
from responses_api_agents.nooa_agent.termination import NOOATerminationReason


LOGGER = logging.getLogger(__name__)


class NOOAWorkerFailure(RuntimeError):
    """A sandbox worker that ran and ended without a result the run can return as it is.

    ``failure_kind`` is the cause the agent server reports with the failed response, so the environment's outcome
    policy decides whether the task is graded, run again or failed. ``ran`` says the worker certainly worked on
    its task: it was stopped at its deadline or ended by a signal. Such a worker is reported even when it saved
    no work; any other worker without saved work may never have started its task, and stays an error. ``result``
    is the result the failed response is built from when the failure has one of its own. ``event`` is the failure
    event of this failure, created here where the failure is detected; the agent server forwards that same event
    with every reply that carries the failed response.
    """

    def __init__(self, message: str, *, failure_kind: str, ran: bool = False) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind
        self.ran = ran
        self.result: NOOARunResult | None = None
        self.event = NgFailureEvent(
            boundary=FailureBoundary.HARNESS,
            failure_kind=failure_kind,
            failure_reason=message[:2000],
            operation="harness.run",
            stage="agent",
        )


def worker_failure(error: BaseException | None) -> NOOAWorkerFailure | None:
    """The worker failure a failed sandbox run reports to the environment's outcome policy, or ``None``."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, NOOAWorkerFailure):
            return error
        error = error.__cause__
    return None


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
        context_window: int | None = None,
        timeout: float = 21600,
        close_timeout: float = 30,
    ) -> None:
        self.sandbox = sandbox
        self.python = python
        self.invocation = invocation
        self.model_base_url = model_base_url
        self.model_server_name = model_server_name
        self.max_policy_calls = max_policy_calls
        self.context_window = context_window
        self.timeout = timeout
        self.close_timeout = close_timeout
        # Construct before prepare so failed setup can release the borrowed client.
        self.session = SandboxSession[None](
            sandbox=sandbox,
            session_dir=f"/tmp/nemo-gym-nooa/{uuid4().hex}",
            workdir=workdir,
            harness="NOOA",
            owns_sandbox=False,
        )
        self.artifact: SandboxResult | None = None
        self.checkpoint: SandboxCheckpoint | None = None
        self.observations: AgentObservationBundle | None = None
        self.diagnostics = ""

    @property
    def directory(self) -> str:
        """Location of activation files outside the graded repository."""
        return self.session.session_dir

    async def prepare(self) -> None:
        """Create session files outside the graded repository."""
        result = await self.sandbox.exec(f"mkdir -p {quote(self.directory)}", cwd="/", timeout_s=30)
        if result.return_code != 0 or result.error_type:
            raise RuntimeError("Could not prepare NOOA session directory")

    async def _stage_activation(self, request: NOOARunRequest) -> SandboxCommand:
        payload = SandboxInput(
            invocation=self.invocation,
            request=request,
            model_base_url=self.model_base_url,
            model_server_name=self.model_server_name,
            max_policy_calls=self.max_policy_calls,
            context_window=self.context_window,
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
        """Execute once, preserving evidence without allowing it to override failure.

        A worker the supervisor stopped at its deadline fails with the harness's limit as its cause, and the work it
        saved is the response of that failure. A run that had already ended and published its result keeps it."""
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
                deadline = "NOOA sandbox worker exceeded its execution deadline"
                if capture_failure is not None:
                    # Evidence that could not be read in full says nothing about the work the worker saved, so the
                    # deadline stays an error without a cause for the outcome policy: nothing is graded.
                    raise RuntimeError(deadline)
                published = self.artifact
                if (
                    published is not None
                    and published.error is None
                    and published.response is not None
                    and cleanup["error"] is None
                ):
                    # The worker publishes its result before it closes its clients. A result it published without
                    # an error of its run is how that run ended: a finished answer, one of its own limits or a
                    # model rejection. It is the run's outcome, whether or not closing then reached the deadline.
                    # A worker the supervisor stopped publishes its work with a cancellation instead.
                    request.model_cookies.update(published.model_cookies)
                    request.resource_cookies.update(published.resource_cookies)
                    return published.run_result()
                if published is not None and published.error is not None and published.error.kind == "transient":
                    # Likewise a dependency outage the worker published stays that outage.
                    raise ConnectionError(published.error.message)
                if published is not None and published.error is not None and published.error.kind == "setup":
                    # And a task MCP server the worker refused before any model call stays that refusal.
                    raise TaskToolSetupError(published.error.message)
                evidence = published or self.checkpoint
                # A worker stopped by the supervisor's SIGTERM publishes its work as a cancelled result. A fatal
                # error in that result is the run's own failure.
                stopped = evidence is not None and (evidence.error is None or evidence.error.kind == "cancelled")
                own_error = evidence is not None and evidence.error is not None and evidence.error.kind == "fatal"
                # The supervisor stopped the worker at its deadline: a time limit, not a retryable dependency
                # outage. The run fails with the harness's own limit as its cause, or with its own error when the
                # worker published one, and the environment's outcome policy decides whether it is graded.
                failure = NOOAWorkerFailure(
                    deadline, failure_kind=AGENT_RUN_ERROR if own_error else AGENT_LIMIT, ran=True
                )
                if cleanup["error"] is None and stopped and evidence.response is not None:
                    # The work the worker saved is the response of the failed run.
                    failure.result = self._deadline_result(request, evidence)
                raise failure
            if cleanup["error"]:
                raise RuntimeError(f"NOOA sandbox supervisor failed: {cleanup['error']}")
            if cleanup["return_code"] != 0:
                raise NOOAWorkerFailure(
                    f"NOOA sandbox worker did not exit successfully (exit {cleanup['return_code']})",
                    failure_kind=AGENT_RUN_ERROR,
                    # An exit code above 128 is a signal: the worker was killed, not a start that failed.
                    ran=isinstance(cleanup["return_code"], int) and cleanup["return_code"] > 128,
                )
            if capture_failure is not None:
                raise capture_failure
            if self.artifact is None:
                raise RuntimeError(f"NOOA sandbox result is missing or malformed: {self.diagnostics}")
            request.model_cookies.update(self.artifact.model_cookies)
            request.resource_cookies.update(self.artifact.resource_cookies)
            if self.artifact.error is not None:
                detail = self.artifact.error.message
                if self.artifact.error.kind == "transient":
                    raise ConnectionError(detail)
                if self.artifact.error.kind == "setup":
                    # A task MCP server the worker can never give the agent: the run is refused, not repeated.
                    raise TaskToolSetupError(detail)
                if self.artifact.error.kind == "fatal":
                    # The worker's own report that its run ended in an error that is not a dependency outage.
                    raise NOOAWorkerFailure(detail, failure_kind=AGENT_RUN_ERROR)
                raise RuntimeError(detail)
            return self.artifact.run_result()
        except (Exception, asyncio.CancelledError) as error:
            self._record_capture_error(error)
            if isinstance(error, NOOAWorkerFailure) and error.result is not None:
                raise NOOARunFailure(error, error.result) from error
            evidence = self.artifact or self.checkpoint
            if evidence is not None:
                request.model_cookies.update(evidence.model_cookies)
                request.resource_cookies.update(evidence.resource_cookies)
                if evidence.response is not None:
                    result = evidence.run_result()
                    reason = (
                        NOOATerminationReason.CANCELLED
                        if isinstance(error, asyncio.CancelledError)
                        else NOOATerminationReason.INFRASTRUCTURE_ERROR
                    )
                    detail = str(error) or "NOOA execution was cancelled"
                    result.termination_reason = reason
                    result.termination_error = detail
                    result.episode = replace(
                        result.episode,
                        response=set_response_lifecycle(result.episode.response, reason, detail),
                        observations=self.observations or result.episode.observations,
                    )
                    self.observations = result.episode.observations
                    if isinstance(error, asyncio.CancelledError):
                        error.nooa_result = result
                    else:
                        raise NOOARunFailure(error, result) from error
            if isinstance(error, NOOAWorkerFailure) and error.ran:
                # Stopped at its deadline or killed, the worker returns a failed response, with no output, even
                # when it saved no work.
                raise NOOARunFailure(error, self._unsaved_result(request, str(error))) from error
            raise

    def _unsaved_result(self, request: NOOARunRequest, detail: str) -> NOOARunResult:
        """The failed result of a worker that ran and saved no work: a response with no output."""
        params = request.responses_create_params
        response = NeMoGymResponse(
            id=f"nooa-{request.rollout_id}",
            created_at=time(),
            model=params.model or self.model_server_name,
            object="response",
            output=[],
            tools=params.tools,
            tool_choice=params.tool_choice,
            parallel_tool_calls=params.parallel_tool_calls,
        )
        reason = NOOATerminationReason.INFRASTRUCTURE_ERROR
        self.observations = self.observations or AgentObservationBundle(source="nooa")
        return NOOARunResult(
            episode=AgentEpisode(
                response=set_response_lifecycle(response, reason, detail), observations=self.observations
            ),
            return_value=None,
            model_cookies=dict(request.model_cookies),
            resource_cookies=dict(request.resource_cookies),
            termination_reason=reason,
            termination_error=detail,
        )

    def _deadline_result(self, request: NOOARunRequest, evidence: SandboxResult) -> NOOARunResult:
        """Return the work a worker saved before its deadline as the result of a run its time limit ended."""
        detail = "NOOA sandbox worker exceeded its execution deadline; this is the work it saved."
        request.model_cookies.update(evidence.model_cookies)
        request.resource_cookies.update(evidence.resource_cookies)
        result = evidence.run_result()
        observations = (self.observations or result.episode.observations).model_copy(deep=True)
        # The worker recorded its stop as a cancellation; the deadline is the reason reported instead.
        observations.gaps = [gap for gap in observations.gaps if gap.code != NOOATerminationReason.CANCELLED]
        if isinstance(evidence, SandboxCheckpoint):
            # A checkpoint recovered after an unexplained exit is marked not gradable. At the deadline it is the
            # worker's saved work, so say what it is instead.
            note = ObservationGap(
                code="partial_checkpoint",
                detail="NOOA worker stopped at its deadline; this is its last saved checkpoint.",
            )
            observations.gaps = [*(gap for gap in observations.gaps if gap.code != note.code), note]
            if result.trajectory is not None:
                result.trajectory = result.trajectory.model_copy(
                    update={"gaps": [*(gap for gap in result.trajectory.gaps if gap.code != note.code), note]}
                )
        result.termination_reason = NOOATerminationReason.TIMEOUT_EXCEEDED
        result.termination_error = detail
        result.episode = replace(
            result.episode,
            response=set_response_lifecycle(result.episode.response, NOOATerminationReason.TIMEOUT_EXCEEDED, detail),
            observations=observations,
        )
        self.observations = observations
        return result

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

    async def _collect_artifacts(self) -> None:
        """Prefer terminal evidence; recovered checkpoints can never establish completion."""
        capture_error: Exception | None = None
        result_not_found = False
        try:
            artifact = SandboxResult.model_validate_json(await self._read_artifact("result.json"))
        except (FileNotFoundError, ValidationError) as error:
            unavailable = f"missing or malformed ({type(error).__name__})"
        except Exception as error:
            capture_error = error
            result_not_found = getattr(error, "http_status", None) == 404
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
        else:
            if result_not_found:
                # A provider that answers "not found" for the result and then serves the checkpoint from the same
                # directory has no result file: a worker killed before it could publish one. That is a missing
                # result, not a failed capture, so the checkpoint is read as it is for a provider that raises
                # FileNotFoundError.
                capture_error = None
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
