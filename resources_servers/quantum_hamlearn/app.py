# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gym tools and evidence-based grading for a private, budgeted experiment."""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Annotated, ClassVar

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, PrivateAttr
from starlette.middleware.base import RequestResponseEndpoint

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedRejectedError,
    ResourcesSessionConflictError,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
    observe_programmatic_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.quantum_hamlearn.lab import Lab, LabError, deployment_key, public_sha256
from resources_servers.quantum_hamlearn.task_data import TaskData
from resources_servers.quantum_hamlearn.verifier_fixture import VERIFIER_FIXTURE as VERIFIER_FIXTURE


if TYPE_CHECKING:
    from resources_servers.quantum_hamlearn.reference.full import FullLab
    from resources_servers.quantum_hamlearn.release import ReleaseLab


logger = logging.getLogger(__name__)


class QuantumConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    max_release_workers: int = Field(default=5, ge=1)
    session_idle_seconds: int = Field(default=3600, ge=1)


class Seed(TaskData, BaseSeedSessionRequest):
    pass


class Verify(TaskData, BaseVerifyRequest):
    # Only declared fields may reach the result. Ignore Gym routing fields and unsolicited scores.
    model_config = ConfigDict(extra="ignore")


class Result(TaskData, BaseVerifyResponse):
    status: str
    passed: bool = False
    relative_l2: float | None = None
    linf: float | None = None
    shots_used: int | None = None
    probes: int | None = None
    time_used_us: float | None = None


Term = Annotated[str, Field(min_length=1, max_length=10)]
Observation = dict[str, JsonValue]


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    terms: list[Term] = Field(min_length=1, max_length=19)
    time_us: FiniteFloat = Field(ge=0.05, le=6)
    shots: int = Field(ge=16, le=4096)


class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    estimates: dict[Term, FiniteFloat] = Field(min_length=1, max_length=111)


class Design(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    time_us: FiniteFloat


class Qsim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, JsonValue]


async def _worker_thread[T](fn: Callable[..., T], *args: object) -> T:
    # Cancellation cannot interrupt a blocking pipe read. Keep the session lock until the
    # bounded operation returns, so cleanup cannot race another command or orphan a new worker.
    running = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        await running
        raise


@dataclass
class _Session:
    task: Seed
    lab: "Lab | FullLab | ReleaseLab | None" = None
    touched: float = field(default_factory=monotonic)
    # A transport retry must neither spend a second budget nor return a fresh measurement.
    calls: dict[str, tuple[Probe | Submit | Design | Qsim, Observation]] = field(default_factory=dict)
    failed: bool = False

    @property
    def is_release(self) -> bool:
        return self.task.instance_id.startswith("release-")

    @property
    def holds_worker(self) -> bool:
        # Include a pending start. A failed and closed worker frees its slot before verification.
        return self.is_release and (self.lab is not None or not self.failed)

    def open_worker(self) -> None:
        from resources_servers.quantum_hamlearn.release import ReleaseLab

        self.lab = ReleaseLab(self.task.instance_id, self.task.public_sha256)

    async def close_worker(self) -> None:
        if self.is_release and self.lab is not None:
            try:
                await _worker_thread(self.lab.close)
            except asyncio.CancelledError:
                self.failed = True
                raise
            except Exception as error:
                # Retain the handle for a cleanup retry, but never allow more tools on it.
                self.failed = True
                logger.exception("Unable to stop release worker")
                raise HTTPException(503, "Release worker cleanup failed") from error
            self.lab = None


class QuantumResourcesServer(SimpleResourcesServer):
    config: QuantumConfig
    seed_request_model = Seed
    _key: bytes | None = PrivateAttr(default=None)
    _sessions: dict[str, _Session] = PrivateAttr(default_factory=dict)
    _simulator_slots: asyncio.Semaphore = PrivateAttr(default_factory=lambda: asyncio.Semaphore(2))

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.middleware("http")
        async def restrict_tools(request: Request, call_next: RequestResponseEndpoint) -> Response:
            # Simple Agent forwards model-chosen function names over direct HTTP. A call named
            # "verify" or "seed_session" must never grade or replace its own laboratory.
            if TOOL_CALL_ID_HEADER in request.headers and request.url.path.rsplit("/", 1)[-1] not in {
                "probe",
                "submit",
                "run_design",
                "qsim",
            }:
                return JSONResponse({"error": "Unknown tool"}, status_code=404)
            return await call_next(request)

        app.post("/probe")(self.probe)
        app.post("/submit")(self.submit)
        app.post("/run_design")(self.run_design)
        app.post("/qsim")(self.qsim)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def initialize_session_state(self, session_id: str, body: Seed) -> None:
        if body.instance_id.startswith("release-"):
            if body.split != "eval":
                raise ResourcesSeedRejectedError("Released tasks are evaluation-only")
            await self._expire_workers()
            # Reserve the slot before starting a thread. The lifecycle hook releases failed starts.
            if sum(state.holds_worker for state in self._sessions.values()) >= self.config.max_release_workers:
                raise HTTPException(503, "All release workers are in use")
            state = _Session(body)
            self._sessions[session_id] = state
            try:
                await _worker_thread(state.open_worker)
            except LabError as error:
                raise ResourcesSeedRejectedError(str(error)) from error
            except Exception as error:
                logger.exception("Unable to start release worker")
                raise HTTPException(503, "Release worker unavailable") from error
            state.touched = monotonic()
            return
        if self._key is None:
            try:
                self._key = deployment_key()
            except RuntimeError as error:
                raise HTTPException(503, "Generated laboratories require QUANTUM_HAMLEARN_KEY") from error
        if body.instance_id.startswith(("full-", "design-full-")):
            from resources_servers.quantum_hamlearn.reference.full import FullLab

            lab = FullLab(split=body.split, instance_id=body.instance_id.removeprefix("design-"), key=self._key)
        else:
            lab = Lab(split=body.split, instance_id=body.instance_id, key=self._key)
        if public_sha256(lab.public()) != body.public_sha256:
            raise ResourcesSeedRejectedError(
                "Public lab mismatch. Check the dataset revision and QUANTUM_HAMLEARN_KEY."
            )
        self._sessions[session_id] = _Session(body, lab)

    async def _expire_workers(self) -> None:
        cutoff = monotonic() - self.config.session_idle_seconds
        for sid, state in list(self._sessions.items()):
            if state.is_release and state.touched < cutoff:
                async with self.session_lock(sid):
                    if self._sessions.get(sid) is state and state.touched < cutoff:
                        await self.release_session_state(sid)

    async def release_session_state(self, session_id: str) -> None:
        state = self._sessions.get(session_id)
        if state is not None:
            await state.close_worker()
            del self._sessions[session_id]

    async def probe(self, request: Request, body: Probe) -> JSONResponse:
        """Measure the specified Hamiltonian terms from this session's remaining budget."""
        return await self._run_tool(request, body)

    async def submit(self, request: Request, body: Submit) -> JSONResponse:
        """Commit coefficient estimates without exposing the verifier."""
        return await self._run_tool(request, body)

    async def run_design(self, request: Request, body: Design) -> JSONResponse:
        """Choose acquisition time with a fixed numerical estimator in design-only sessions."""
        return await self._run_tool(request, body)

    async def qsim(self, request: Request, body: Qsim) -> JSONResponse:
        """Send one named action to the restricted Qsim worker for this released task."""
        return await self._run_tool(request, body)

    async def _run_tool(self, request: Request, body: Probe | Submit | Design | Qsim) -> JSONResponse:
        session_id = request.session[SESSION_ID_KEY]
        call_id = request.headers.get(TOOL_CALL_ID_HEADER)
        async with self.session_lock(session_id):
            state = self._sessions.get(session_id)
            if state is None:
                raise ResourcesSessionLostError("No active laboratory")
            if state.failed:
                raise ResourcesSessionLostError("Laboratory unavailable")
            try:
                if isinstance(body, Qsim) != state.is_release:
                    raise LabError("Tool unavailable in this experiment.")
                if isinstance(body, Design) != state.task.instance_id.startswith("design-full-"):
                    raise LabError("Tool unavailable in this experiment.")
                if call_id and call_id in state.calls:
                    prior, output = state.calls[call_id]
                    if prior != body:
                        raise LabError("Tool call ID was reused with different arguments")
                else:
                    if isinstance(body, Qsim):
                        output = await _worker_thread(state.lab.call, body.name, body.arguments)
                    elif isinstance(body, Design):
                        async with self._simulator_slots:
                            output = await asyncio.to_thread(state.lab.run_design, time_us=body.time_us)
                    elif isinstance(body, Probe) and state.task.instance_id.startswith("full-"):
                        # The full simulator diagonalizes a 1024 x 1024 matrix on the first probe.
                        async with self._simulator_slots:
                            output = await asyncio.to_thread(state.lab.probe, **body.model_dump())
                    elif isinstance(body, Probe):
                        output = state.lab.probe(terms=body.terms, time_us=body.time_us, shots=body.shots)
                    else:
                        output = state.lab.submit(estimates=body.estimates)
                    if call_id:
                        state.calls[call_id] = (body, output)
                headers = {END_ACTIVATION_HEADER: "true"} if isinstance(body, (Submit, Design)) else {}
                return JSONResponse(output, headers=headers)
            except LabError as error:
                return JSONResponse({"error": str(error)}, headers={TOOL_ERROR_HEADER: "true"})
            except asyncio.CancelledError:
                # A cancelled worker may still finish an experiment after the HTTP request ends.
                state.failed = True
                await state.close_worker()
                raise
            except Exception:
                # A failed tool request can still result in a /verify. Discard that measurement.
                state.failed = True
                logger.exception("Laboratory tool failed")
                await state.close_worker()
                return JSONResponse(
                    {"error": "Laboratory unavailable"}, status_code=500, headers={END_ACTIVATION_HEADER: "true"}
                )

            finally:
                state.touched = monotonic()

    async def verify(self, request: Request, body: Verify) -> Result:
        """Grade only the session's recorded submission. Retain a compact receipt for retries."""
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                return Result(**body.model_dump(), status="lost", **lost_session_verification("Laboratory lost"))
            if verification.is_live:
                state = self._sessions[session_id]
                task = state.task
                if state.is_release:
                    score = await _worker_thread(self._grade, state, body)
                else:
                    score = self._grade(state, body)
                verification.retain((task, score))
            else:
                task, score = verification.retained
            if task != Seed(**body.model_dump(include=set(TaskData.model_fields))):
                raise ResourcesSessionConflictError("Verification task differs from seeded laboratory")
            return Result(**body.model_dump(), **score)

    @staticmethod
    def _grade(state: _Session, body: Verify) -> dict[str, JsonValue]:
        if not state.failed:
            try:
                if state.is_release:
                    # The external verifier owns this grade. It is not an in-process calculation.
                    return Result(**body.model_dump(), **state.lab.verify()).model_dump(
                        exclude=set(Verify.model_fields)
                    )
                # Bind the reward to the actual response, then retain just the measurements for a retry.
                result = observe_programmatic_grading(lambda: Result(**body.model_dump(), **state.lab.verify()))
                return result.model_dump(exclude=set(Verify.model_fields))
            except Exception:
                logger.exception("Laboratory verification failed")
        return {
            "reward": 0.0,
            "mask_sample": True,
            "status": "infra_error",
            "failure_kind": VERIFIER_ERROR,
            "failure_reason": "The simulator or verifier failed",
        }


if __name__ == "__main__":
    QuantumResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = QuantumResourcesServer.run_webserver()
