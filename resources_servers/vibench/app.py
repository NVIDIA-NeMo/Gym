# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""ViBench resources server (P0).

The Environment Server allocates a build workspace per attempt. The Resources Server declares the PRD
at seed, stages its public assets during preparation, and harvests the finished app for grading.
The private test plans stay on the grading host. Each plan runs ViBench's upstream seeding and
browser evaluation scripts in fresh Compose projects. Closing a resources session removes its
local scratch copy. The Environment Server stops the build workspace.

The legacy relay lends its build workspace to vibench_agent, which supplies the resulting tarball
through the shared artifact directory for the same grading pipeline.

Sessions are process-local, so the server runs with one worker. The Environment Server runs
the official Compose-based seeding and browser evaluation and owns their teardown.

The verifier is itself an LLM agent driving a browser, so reward is stochastic -- profile
its variance before using this for training. ``REVERIFY_MODE`` is ``UNSUPPORTED`` because
grading depends on live app and database state.
"""

import asyncio
import shutil
import sys
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from traceback import format_exc
from typing import Any, ClassVar, Dict, List, Optional
from uuid import UUID, uuid4

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import ConfigDict, Field, ValidationError

from nemo_gym.client import SESSION_ID_KEY, get_response_json, raise_for_status
from nemo_gym.config import EnvironmentServerRef
from nemo_gym.core import PROVIDER_REQUEST_FAILED, VERIFIER_ERROR, EpisodeId, NgFailureEvent, TaskId
from nemo_gym.sandbox import SandboxAccess
from nemo_gym.server_runtime import (
    BaseMultiRewardVerifyResponse,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    ResourcesCloseSessionRequest,
    ResourcesCloseSessionResponse,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ResourcesSessionFences,
    ResourcesSessionLocks,
    ReverifyMode,
    SandboxGroupSpec,
    SimpleResourcesServer,
    borrow,
    lost_session_verification,
)
from resources_servers.vibench.grading import (
    GradeInput,
    GradeTicket,
    GradingResult,
    PlanResult,
    VibenchTaskRequest,
    _label,
)


# The builder reads its brief from this path inside the sandbox; the seeding and evaluation
# agents are handed the same PRD text separately at grade time.
PRD_FILENAME = "prd.txt"

# Dependency and VCS trees never travel with the app. Patterns are deliberately NOT
# ``./``-anchored: GNU tar applies an anchored pattern only at the top level, so
# ``--exclude=./node_modules`` misses ``sub/node_modules`` -- and a nested ``.venv/bin/python``
# symlinks outside the app dir, which makes the unpacker reject the entire artifact.
_EXCLUDED_NAMES = (
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".next",
    "dist-cache",
)
HARVEST_EXCLUDES = " ".join(f"--exclude={name}" for name in _EXCLUDED_NAMES)
# Where the harvest tarball is written inside the sandbox before it is downloaded.
REMOTE_ARCHIVE = "/tmp/vibench-app.tar"
# The harvest command's exit code when the app directory is gone. GNU tar exits 1 when a file changed while it
# was read (the archive is complete) and 2 on a fatal error, so this must differ from both.
_NO_APP_DIR_EXIT = 3


class _HarvestUnavailable(RuntimeError):
    """The sandbox provider failed to archive or transfer the app: the environment failed, not the model."""

    def __init__(self, failure_kind: str, reason: str) -> None:
        super().__init__(reason)
        self.failure_kind = failure_kind


def _harvest_unavailable(operation: str, error: BaseException) -> _HarvestUnavailable:
    failure_kind = error.failure_kind if isinstance(error, NgFailureEvent) else PROVIDER_REQUEST_FAILED
    return _HarvestUnavailable(
        failure_kind, f"The build sandbox failed to {operation}: {type(error).__name__}: {error}"
    )


class VibenchResourcesServerConfig(BaseResourcesServerConfig):
    # Absolute path to a ViBench checkout on this host. Grading shells into it.
    vibench_repo_root: str

    # Where the builder works and the PRD is staged; the image's WORKDIR.
    app_workdir: str = "/app"
    # Ceiling on taring the finished app inside the sandbox.
    harvest_timeout_s: int = 900

    # The Environment Server that runs the upstream seed and browser verifier.
    grading_environment_server: EnvironmentServerRef

    # Legacy relay path only: the directory vibench_agent drops built-app tarballs into, shared
    # with this server. A verify that names a tarball outside it is a build failure.
    artifact_dir: Optional[str] = None
    # Delete the agent's tarball once it has been graded.
    remove_artifact_after_grading: bool = True

    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class VibenchSeedSessionRequest(VibenchTaskRequest, BaseSeedSessionRequest):
    """The legacy relay path's seed: the task row itself, from vibench_agent's /run."""


class VibenchSeedSessionResponse(BaseSeedSessionResponse):
    """The legacy relay path's brief. The environment lends the build workspace."""

    prd_text: str
    asset_paths: List[str]


class VibenchVerifyRequest(VibenchTaskRequest, BaseVerifyRequest):
    # Legacy relay path only: the tarball vibench_agent wrote into artifact_dir, or None when it
    # harvested nothing. Sessions harvest the lent sandbox instead and never send it.
    artifact_path: Optional[str] = None
    ng_sandbox_access: SandboxAccess | None = Field(default=None, exclude=True)


class VibenchVerifyResponse(BaseMultiRewardVerifyResponse):
    # The **body.model_dump() splat carries task fields (prd_files, test_plans,
    # test_assets_dir, artifact_path) that this response does not redeclare; without this
    # they are silently dropped and reverify cannot reconstruct the task.
    model_config = ConfigDict(extra="allow")

    app: str
    artifact: str

    # Top-level scalars so aggregate_metrics can see them (it does not descend into
    # reward_components).
    build_failed: bool
    seeding_failure_rate: float
    test_plans_graded: int
    test_plans_total: int

    results: List[PlanResult]
    artifact_extraction_time_s: float
    grading_time_s: float


@dataclass
class _PendingGrade:
    task: VibenchTaskRequest
    archive: Path | None
    claimed: bool = False


@dataclass
class _BuildSession:
    episode_id: EpisodeId
    task_id: TaskId
    task: VibenchTaskRequest
    group: SandboxGroupSpec
    asset_dirs: list[Path]
    # Holds the harvested tarball; removed at close.
    scratch_dir: Path
    access: SandboxAccess | None = None
    # Only fully staged sessions can be lent or verified. Failed setup remains owned for cleanup.
    ready: bool = False
    # Set once a verify has harvested: the tarball, or None when the model left nothing to archive. A provider
    # failure leaves it unset and the sandbox running, so a resent verify can harvest again.
    harvested: bool = False
    archive: Optional[Path] = None


class VibenchResourcesServer(SimpleResourcesServer):
    config: VibenchResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        if self.config.num_workers not in (None, 1):
            raise ValueError("ViBench sessions are process-local and require num_workers=1")
        self._pending_grades: dict[UUID, _PendingGrade] = {}
        self._sessions: Dict[str, _BuildSession] = {}
        self._locks = ResourcesSessionLocks()
        self._fences: ResourcesSessionFences[EpisodeId] = ResourcesSessionFences(
            self.config.session_close_retry_window_seconds
        )
        super().model_post_init(context)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/vibench_grade_input")(self.grade_input)
        app.post("/vibench_grade_archive")(self.grade_archive)
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                async with parent_lifespan(app) as maybe_state:
                    yield maybe_state
            finally:
                await self.shutdown()

        app.router.lifespan_context = lifespan
        return app

    @property
    def _repo_root(self) -> Path:
        return Path(self.config.vibench_repo_root).expanduser().resolve()

    def _resolve(self, rel_path: str) -> Path:
        """Resolve a dataset path against the ViBench checkout, refusing escapes."""
        candidate = (self._repo_root / rel_path).resolve()
        if not candidate.is_relative_to(self._repo_root):
            raise ValueError(f"Path {rel_path!r} escapes vibench_repo_root")
        return candidate

    def _resolve_artifact(self, artifact_path: str) -> Path:
        """Resolve an agent-supplied tarball path, refusing anything outside artifact_dir."""
        if not self.config.artifact_dir:
            raise ValueError("artifact_path needs artifact_dir, which only the legacy relay path sets")
        candidate = Path(artifact_path).expanduser().resolve()
        if not candidate.is_relative_to(Path(self.config.artifact_dir).expanduser().resolve()):
            raise ValueError(f"Artifact {artifact_path!r} escapes artifact_dir")
        return candidate

    # ---------------------------------------------------------------- routes

    async def seed_session(
        self, request: Request, body: ResourcesSeedSessionRequest | VibenchSeedSessionRequest
    ) -> ResourcesSeedSessionResponse | VibenchSeedSessionResponse:
        """Declare the task's brief and workspace for the Environment Server.

        A legacy relay seed (vibench_agent's /run) gets the brief only, since that agent starts its own sandbox.
        Feature artifacts concatenate their base PRDs in order, matching how ViBench's
        build-feature path presents prior context to the coding agent.
        """
        if not isinstance(body, ResourcesSeedSessionRequest):
            prd_text = "\n\n".join(self._resolve(prd).read_text() for prd in body.prd_files)
            asset_paths = [str(self._resolve(d)) for d in body.asset_dirs if self._resolve(d).is_dir()]
            return VibenchSeedSessionResponse(prd_text=prd_text, asset_paths=asset_paths)

        session_id = body.resources_session_id
        # The cookie is set only on success: a refusal's reply passes through the session middleware too, and must
        # not hand the caller a cookie for a session that another episode holds.
        async with self._locks.locked(session_id):
            self._fences.raise_if_fenced(session_id)
            session = self._sessions.get(session_id)
            if session is not None:
                if (session.episode_id, session.task_id) != (body.episode_id, body.task_id):
                    raise ResourcesSessionConflictError(
                        "resources_session_id is already bound to another episode or task"
                    )
                if session.harvested or session.task != VibenchTaskRequest.model_validate(body.task_data):
                    raise ResourcesSessionConflictError(
                        "The build sandbox is not available for seeding (setup incomplete or already harvested)"
                    )
                request.session[SESSION_ID_KEY] = session_id
                return self._seed_response(session_id, session)
            try:
                task = VibenchTaskRequest.model_validate(body.task_data)
                prd_text = "\n\n".join(self._resolve(prd).read_text() for prd in task.prd_files)
                # Only static fixtures the PRD refers to. test_assets/ belongs to the grader and is
                # deliberately never offered to the builder.
                asset_dirs = [self._resolve(d) for d in task.asset_dirs]
            except (ValidationError, ValueError, OSError) as error:
                # A row that names no task, or files outside or missing from the checkout: no retry fixes it.
                raise ResourcesSeedRejectedError(
                    f"task_data is not a ViBench task in this checkout: {error}"
                ) from error

            group = SandboxGroupSpec(
                workdir=self.config.app_workdir,
                files={f"{self.config.app_workdir}/{PRD_FILENAME}": prd_text},
                prepare=True,
            )
            session = _BuildSession(
                episode_id=body.episode_id,
                task_id=body.task_id,
                task=task,
                group=group,
                asset_dirs=[d for d in asset_dirs if d.is_dir()],
                scratch_dir=Path(tempfile.mkdtemp(prefix=f"vibench-build-{_label(task.app)}-")),
            )
            self._sessions[session_id] = session
            request.session[SESSION_ID_KEY] = session_id
            return self._seed_response(session_id, session)

    @staticmethod
    def _seed_response(session_id: str, session: _BuildSession) -> ResourcesSeedSessionResponse:
        return ResourcesSeedSessionResponse(
            resources_session_id=session_id, sandbox_group=session.group, verifier_mode="shared"
        )

    async def prepare_sandbox(self, body: ResourcesPrepareSandboxRequest) -> None:
        """Stage only the builder's assets in the environment's workspace before the agent receives it."""
        session_id = body.resources_session_id
        async with self._locks.locked(session_id):
            self._fences.raise_if_fenced(session_id)
            session = self._sessions.get(session_id)
            if session is None or (session.episode_id, session.task_id) != (body.episode_id, body.task_id):
                raise ResourcesSessionConflictError("No matching ViBench build session")
            if session.harvested or body.sandbox_access.workdir != session.group.workdir:
                raise ResourcesSessionConflictError("ViBench build workspace does not match the seed")
            if session.access is not None and session.access != body.sandbox_access:
                raise ResourcesSessionConflictError("ViBench session is already bound to a different workspace")
            if session.ready:
                return
            session.access = body.sandbox_access
            sandbox = await borrow(body.sandbox_access)
            try:
                for asset_dir in session.asset_dirs:
                    for item in sorted(asset_dir.rglob("*")):
                        if item.is_file():
                            await sandbox.upload(
                                item, f"{session.group.workdir}/assets/{item.relative_to(asset_dir).as_posix()}"
                            )
                session.ready = True
            finally:
                await sandbox.disconnect()

    async def close_resources_session(
        self, request: Request, body: ResourcesCloseSessionRequest
    ) -> ResourcesCloseSessionResponse:
        session_id = body.resources_session_id
        async with self._locks.locked(session_id):
            fenced_episode = self._fences.get(session_id)
            if fenced_episode is None:
                session = self._sessions.get(session_id)
                if session is not None:
                    if session.episode_id != body.episode_id:
                        raise ResourcesSessionConflictError("episode_id does not match the seeded resources session")
                    # A failed stop raises and keeps the session, so the caller can retry the close.
                    await self._release(session)
                    del self._sessions[session_id]
                self._fences.fence(session_id, body.episode_id)
            elif fenced_episode != body.episode_id:
                raise ResourcesSessionConflictError("episode_id does not match the closed resources session")
        request.session.pop(SESSION_ID_KEY, None)
        return ResourcesCloseSessionResponse(resources_session_id=session_id)

    async def retire_session_state(self, session_id: str) -> None:
        """Release resources when checkpoint retirement ends an attempt."""
        async with self._locks.locked(session_id):
            session = self._sessions.get(session_id)
            if session is not None:
                await self._release(session)
                del self._sessions[session_id]
                self._fences.fence(session_id, session.episode_id)

    async def _release(self, session: _BuildSession) -> None:
        """Remove the local archive. The Environment Server releases the workspace."""
        with anyio.CancelScope(shield=True):
            await asyncio.to_thread(shutil.rmtree, session.scratch_dir, ignore_errors=True)

    async def shutdown(self) -> None:
        for session_id, session in list(self._sessions.items()):
            try:
                await self._release(session)
            except Exception:
                print(
                    f"Failed to stop the build sandbox of ViBench session {session_id}", format_exc(), file=sys.stderr
                )
            else:
                del self._sessions[session_id]
        self._fences.clear()

    async def _harvest_app(self, session: _BuildSession) -> Optional[Path]:
        """Tar the built app out of the lent workspace.

        Dependency trees are excluded because they are huge and machine-specific, and
        setup-environment.sh reinstalls them anyway. That is not only a size concern: a
        virtualenv's bin/python symlinks to the system interpreter *outside* the app, so
        harvesting one makes the unpacker refuse the whole tarball as an escaping link and
        score a working app as a build failure. prd.txt is dropped because the grader
        supplies its own copy.

        The first successful harvest caches the archive for later grading. Returns None when the
        model left nothing to archive (no app directory, or one tar cannot read), which verify scores as a build
        failure. Raises ``_HarvestUnavailable`` when the provider fails to run the command or transfer the archive;
        the Environment Server retains the workspace so verification can retry the harvest.
        """
        if session.harvested:
            return session.archive
        if session.access is None:
            raise ResourcesSessionConflictError("The Environment Server has not prepared this build workspace")
        sandbox = await borrow(session.access)
        try:
            workdir = quote(self.config.app_workdir)
            try:
                result = await sandbox.exec(
                    f"[ -d {workdir} ] || exit {_NO_APP_DIR_EXIT}; cd {workdir} && tar "
                    f"{HARVEST_EXCLUDES} --exclude={PRD_FILENAME} -cf {quote(REMOTE_ARCHIVE)} .",
                    cwd="/",
                    timeout_s=self.config.harvest_timeout_s,
                )
            except Exception as error:
                raise _harvest_unavailable("archive the app", error) from error
            output = (result.stderr or result.stdout or "").strip()
            if result.error_type is not None:
                raise _HarvestUnavailable(
                    PROVIDER_REQUEST_FAILED, f"The build sandbox did not run the harvest command: {result.error_type}"
                )
            if result.return_code in (0, 1):
                if result.return_code == 1:
                    # A process the model left running (often the app server) wrote to a file while tar read it.
                    # The archive is complete, and the grader starts the app afresh from it.
                    print(f"tar reported files that changed while it read them: {output}", file=sys.stderr)
                local = session.scratch_dir / "app.tar"
                try:
                    await sandbox.download(REMOTE_ARCHIVE, local)
                except Exception as error:
                    raise _harvest_unavailable("transfer the app archive", error) from error
                session.archive = local
            elif result.return_code in (_NO_APP_DIR_EXIT, 2):
                print(
                    f"The model left no app tar could archive (exit {result.return_code}): {output}", file=sys.stderr
                )
            else:
                # Not tar's own outcome: the image lacks tar, or the shell itself failed.
                raise _HarvestUnavailable(
                    VERIFIER_ERROR, f"The harvest command exited {result.return_code}: {output[:2000]}"
                )
            session.harvested = True
        finally:
            await sandbox.disconnect()
        return session.archive

    @staticmethod
    def _ungraded(body: VibenchVerifyRequest, masked: Dict[str, Any]) -> VibenchVerifyResponse:
        """A masked result: the environment, not the model, kept the app from being graded."""
        return VibenchVerifyResponse(
            **(body.model_dump() | masked),
            reward_components={},
            build_failed=False,
            seeding_failure_rate=0.0,
            test_plans_graded=0,
            test_plans_total=len(body.test_plans),
            results=[],
            artifact_extraction_time_s=0.0,
            grading_time_s=0.0,
        )

    @classmethod
    def _lost(cls, body: VibenchVerifyRequest) -> VibenchVerifyResponse:
        return cls._ungraded(
            body, lost_session_verification("No live ViBench session: there is no built app to grade")
        )

    async def verify(self, request: Request, body: VibenchVerifyRequest) -> VibenchVerifyResponse:
        if "artifact_path" in body.model_fields_set:
            return await self._verify_artifact(body)
        session_id = request.session.get(SESSION_ID_KEY)
        if session_id not in self._sessions:
            # A session that is gone (a restart, a checkpoint restore) took its sandbox with it; a 0 would read
            # as an app that failed to build.
            return self._lost(body)

        started = time.time()
        work_dir = Path(tempfile.mkdtemp(prefix=f"vibench-{_label(body.app, body.artifact)}-"))
        try:
            # Only the harvest holds the session's lock. Without it a second verify would tar into the same remote
            # file and download over the same copy, and a close would remove that copy while it is unpacked, which
            # grades as a build failure. Grading runs outside the lock, on this verify's own copy in work_dir.
            async with self._locks.locked(session_id):
                session = self._sessions.get(session_id)
                if session is None or not session.ready:
                    # Closed while this verify waited for the lock.
                    return self._lost(body)
                try:
                    harvested = await self._harvest_app(session)
                except _HarvestUnavailable as error:
                    print(f"Masking the verify of {body.app}/{body.artifact}: {error}", file=sys.stderr)
                    return self._ungraded(
                        body,
                        {
                            "reward": 0.0,
                            "mask_sample": True,
                            "failure_kind": error.failure_kind,
                            "failure_reason": str(error),
                        },
                    )
                archive: Optional[Path] = None
                if harvested is not None:
                    archive = work_dir / "app.tar"
                    await asyncio.to_thread(shutil.copyfile, harvested, archive)
            return await self._grade(body, archive, started)
        finally:
            with anyio.CancelScope(shield=True):
                # Blocking filesystem work off the event loop: this server handles concurrent
                # rollouts and a large app tree takes real time to remove.
                await asyncio.to_thread(shutil.rmtree, work_dir, ignore_errors=True)

    async def _verify_artifact(self, body: VibenchVerifyRequest) -> VibenchVerifyResponse:
        """Grade the tarball vibench_agent wrote into artifact_dir (the legacy relay path).

        No tarball, or one outside artifact_dir, is a build failure, as before sessions.
        """
        started = time.time()
        archive: Optional[Path] = None
        if body.artifact_path:
            # Resolve first and never touch the raw path: deleting an unvalidated,
            # agent-supplied path would remove arbitrary files even when the path was
            # rejected for reading.
            try:
                candidate = self._resolve_artifact(body.artifact_path)
                archive = candidate if candidate.is_file() else None
            except ValueError:
                print(f"Refusing the artifact of {body.app}/{body.artifact}", format_exc(), file=sys.stderr)

        try:
            return await self._grade(body, archive, started)
        finally:
            if archive is not None and self.config.remove_artifact_after_grading:
                with suppress(OSError):
                    archive.unlink(missing_ok=True)

    def _lookup_grade(self, ticket: GradeTicket) -> _PendingGrade:
        try:
            return self._pending_grades[ticket.token]
        except KeyError:
            raise HTTPException(404, "ViBench verification has expired") from None

    async def grade_input(self, ticket: GradeTicket) -> GradeInput:
        grade = self._lookup_grade(ticket)
        if grade.claimed:
            raise ResourcesSessionConflictError("An Environment Server already claimed this verification")
        grade.claimed = True
        return GradeInput(task=grade.task, archive_present=grade.archive is not None)

    async def grade_archive(self, ticket: GradeTicket) -> FileResponse:
        grade = self._lookup_grade(ticket)
        archive = grade.archive
        if not grade.claimed or archive is None:
            raise HTTPException(404, "No app was harvested")
        return FileResponse(archive, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    async def _grade(self, body: VibenchVerifyRequest, archive: Path | None, started: float) -> VibenchVerifyResponse:
        harvest_time = time.time() - started
        ticket = GradeTicket(token=uuid4())
        # Expose only this server's copy for the duration of the verify. A grade cannot name a host path.
        task = VibenchTaskRequest.model_validate(body.model_dump())
        self._pending_grades[ticket.token] = _PendingGrade(task, archive)
        try:
            response = await self.server_client.post(
                server_name=self.config.grading_environment_server.name,
                url_path="/vibench_grade",
                json=ticket.model_dump(mode="json"),
                _resend_after_disconnect=False,
            )
            await raise_for_status(response)
            result = GradingResult.model_validate(await get_response_json(response))
        finally:
            self._pending_grades.pop(ticket.token, None)
        result.artifact_extraction_time_s += harvest_time
        return VibenchVerifyResponse.model_validate(body.model_dump() | result.model_dump())

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Report where rollouts fail, not just what they scored.

        A mean reward alone cannot distinguish "the model wrote a weak app" from "the app
        never built" or "grading could not seed it", and those need completely different
        responses. Every zero in this environment has one of those causes.

        ``tasks`` arrives grouped by task -- tasks[i] is the list of rollouts for task i --
        per AggregateMetricsMixin, so it is flattened before counting.
        """
        rollouts = [r for task in tasks for r in task]
        if not rollouts:
            return {}
        n = len(rollouts)
        rewards = [float(r.get("reward", 0) or 0) for r in rollouts]
        plans = sum(int(r.get("test_plans_total", 0) or 0) for r in rollouts)
        graded = sum(int(r.get("test_plans_graded", 0) or 0) for r in rollouts)
        return {
            "mean_reward": sum(rewards) / n,
            "perfect_rate": sum(1 for x in rewards if x >= 1.0) / n,
            "zero_rate": sum(1 for x in rewards if x <= 0.0) / n,
            "build_failure_rate": sum(1 for r in rollouts if r.get("build_failed")) / n,
            "mean_seeding_failure_rate": sum(float(r.get("seeding_failure_rate", 0) or 0) for r in rollouts) / n,
            # The share of plans that produced a scorecard at all: the health check that
            # separates a working verifier from a broken one.
            "plans_graded_rate": (graded / plans) if plans else 0.0,
        }

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Headline metrics: the score, plus whether grading actually happened."""
        headline = ["mean_reward", "plans_graded_rate", "build_failure_rate"]
        selected = {k: agent_metrics[k] for k in headline if k in agent_metrics}
        # Keep the framework default (mean/*) so nothing standard disappears.
        selected.update({k: v for k, v in agent_metrics.items() if k.startswith("mean/")})
        return selected


if __name__ == "__main__":
    VibenchResourcesServer.run_webserver()
