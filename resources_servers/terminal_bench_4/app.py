# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TB4 sandbox provisioning, verification, and resource cleanup."""

import asyncio
import hashlib
import json
import logging
import re
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import ClassVar, Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field, ValidationError

from nemo_gym.agents import lifecycle_observation
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import (
    SESSION_EXPIRED,
    SESSION_LOST,
    VERIFIER_ERROR,
    EpisodeId,
    FailureReportRow,
    NeMoGymResponse,
    OutcomeAction,
    failure_kinds,
    rollout_context,
)
from nemo_gym.rollouts import NG_TERMINAL_KEY
from nemo_gym.sandbox import (
    DirectSandboxConnection,
    SandboxAccess,
    sandbox_credentials_rejected,
    sandbox_request_rejected,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    ResourcesCloseSessionRequest,
    ResourcesCloseSessionResponse,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
    observe_verifier_sandbox,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.terminal_bench_4 import lifecycle
from resources_servers.terminal_bench_4.environment import (
    EnvironmentConfig,
    ExecLimitConfigurationError,
    ProviderCapabilityError,
    resolve_environment_provider,
)
from resources_servers.terminal_bench_4.lifecycle import NATIVE_VERSION, Session
from resources_servers.terminal_bench_4.models import (
    AgentTermination,
    ResourcesSessionVerifyRequest,
    SandboxedVerifyRequest,
    SandboxedVerifyResponse,
    SandboxLimits,
    SeedSessionResponse,
    TaskIdentity,
    TaskRowSettings,
    TerminalBench4RunRequest,
    VerifierTestCounts,
)
from resources_servers.terminal_bench_4.task import PackageLoader, Task


logger = logging.getLogger(__name__)


REPOSITORY = Path(__file__).resolve().parents[2]
BENCHMARK = REPOSITORY / "benchmarks" / "terminal_bench_4"


class TerminalBench4Config(BaseResourcesServerConfig):
    num_workers: Literal[1] = 1
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    manifest_path: Path = BENCHMARK / "manifest.json"
    artifacts_dir: Path = Path("results/terminal_bench_4/resources")
    environment: EnvironmentConfig
    max_concurrent_sessions: int = Field(default=8, gt=0)
    shutdown_timeout_sec: float = Field(default=30, ge=0)
    seeded_session_timeout_sec: float = Field(default=10 * 60 * 60, gt=0)
    task_download_dir: Path | None = None
    # Top-level sandbox provider block equivalent to environment.sandbox_provider. Agents that
    # borrow the task sandbox through SandboxAccess (episode sessions) reconnect with it.
    sandbox_provider_ref: str | None = None
    retry_lost_sandbox: bool = Field(
        default=False,
        description=(
            "Run a rollout again when its sandbox stopped answering while the agent was working, instead of grading "
            "what the agent left. The agent's own code can cause that, so a retry can favor it."
        ),
    )
    session_close_retry_window_seconds: float = Field(
        default=300,
        gt=0,
        allow_inf_nan=False,
        description="How long a completed close fences its session, in seconds; cover the caller's retry horizon.",
    )
    # Grade by tests instead of by the official reward (prefix pass@K): a row passes when every test it names in
    # `target_tests` and `no_break_tests` passes in the verifier's CTRF report (or, for a `task_level_reward` row,
    # when the official reward is 1). A rollout can complete the step its row is about without finishing the task,
    # so the official reward is the wrong bar. Only a verdict the verifier reached is regraded: an attempt it could
    # not grade, or a zero decided without it (a sandbox resource limit, a killed agent), is scored as by default.
    per_test_reward: bool = False
    # Under `per_test_reward`: a verifier that wrote an official reward but no readable CTRF report scores 0
    # (`terminal_bench_4:no_test_report`) instead of being masked. On a screened point the gold step always gets a
    # report, so a missing one is the rollout's doing, such as a gate that rejected its state before any test ran.
    missing_report_is_failure: bool = False


# Users a SandboxAccess borrower runs as: the access carries no user, so harnesses execute as
# the sandbox's default user, which is root for every image this server provisions.
_DEFAULT_AGENT_USERS = (None, "root", 0, "0")
_RESOURCES_SESSION_KEY = "tb4_resources_session_id"
NO_TEST_REPORT = "terminal_bench_4:no_test_report"
# Setup errors that no retry can fix: the attempt ends as a final infrastructure failure.
_DETERMINISTIC_SETUP = frozenset({ExecLimitConfigurationError.__name__, ProviderCapabilityError.__name__})
# A failure record bounds its failure_reason at this length.
_MAX_FAILURE_REASON = 2000


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


# Where each episode with a Gym identity is indexed by it: <artifacts_dir>/<dir>/<run id>/<task>-<rollout>-<attempt>
# holds the episode's identity, so a resumed run finds its graded attempts without reading the whole shared directory.
_GYM_ROLLOUTS_DIR = "gym-rollouts"
_GYM_RUN_ID = re.compile(r"[0-9a-f]{32}")


def gym_identity(request) -> dict | None:
    """The Gym rollout this request is an attempt of: the run id and indices Gym sends with every row, or None."""
    extra = getattr(request, "model_extra", None) or {}
    run_id = extra.get("_ng_run_id")
    task, rollout, attempt = (extra.get(key) for key in ("_ng_task_index", "_ng_rollout_index", "_ng_attempt_index"))
    attempt = 0 if attempt is None else attempt
    if not (isinstance(run_id, str) and _GYM_RUN_ID.fullmatch(run_id)):
        return None
    if not all(type(value) is int and value >= 0 for value in (task, rollout, attempt)):
        return None
    return {"run_id": run_id, "task_index": task, "rollout_index": rollout, "attempt_index": attempt}


def _timestamp(timings: dict, phase: str, key: str) -> datetime | None:
    try:
        value = datetime.fromisoformat(timings[phase][key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if value.tzinfo is not None else None


def graded_record(state, body, gym: dict) -> SandboxedVerifyResponse | None:
    """The verified response of a recorded episode that a resumed Gym rollout may take as its graded attempt, or None.

    Only an episode of the same Gym run, task and rollout whose agent finished normally and whose verifier ran after
    that: a completed termination, the verifier started after the agent's execution finished, no exception and no
    interrupted mark (a killed agent, a resources shutdown), and a completed, unmasked evaluation.
    """
    if not isinstance(state, dict) or state.get("record_version") != 3 or state.get("phase") != "closed":
        return None
    recorded = state.get("gym_identity") or {}
    if any(recorded.get(key) != gym[key] for key in ("run_id", "task_index", "rollout_index")):
        return None
    request = state.get("request") or {}
    if any(request.get(key) != getattr(body, key) for key in ("task_name", "task_ref", "dataset_ref")):
        return None
    if (state.get("termination") or {}).get("reason") != "completed":
        return None
    result = state.get("result") or {}
    if "interrupted" in result or "exception_info" in result:
        return None
    agent_finished = _timestamp(result, "agent_execution", "finished_at")
    verifier_started = _timestamp(result, "verifier", "started_at")
    if agent_finished is None or verifier_started is None or verifier_started < agent_finished:
        return None
    try:
        response = SandboxedVerifyResponse.model_validate(state["verified_response"])
    except (KeyError, ValidationError):
        return None
    fields = response.model_dump()
    if not response.evaluation_completed or fields.get("mask_sample") or fields.get("_ng_failure_class"):
        return None
    return response


# Verifier outcomes that Terminal-Bench never retries and counts as a 0: Harbor excludes them from retries and counts a
# trial without a reward as 0. They are scored zeros here too, so the task stays in the pass-rate denominator.
_ZERO_SCORED_VERIFIER_FAILURES = frozenset(
    {"VerifierTimeoutError", "RewardFileNotFoundError", "RewardFileEmptyError", "VerifierOutputParseError"}
)


def _scored_verifier_failure(diagnostics) -> str | None:
    """The outcome a verifier that ran ended in, when Terminal-Bench scores it as 0. Read from the verifier's own
    diagnostic: an agent that exited on a timeout or a nonzero code is recorded first, as the trial's exception."""
    for diagnostic in reversed(diagnostics or []):
        if (
            isinstance(diagnostic, dict)
            and diagnostic.get("subphase") == "verifier_execution"
            and diagnostic.get("exception_type") in _ZERO_SCORED_VERIFIER_FAILURES
        ):
            return diagnostic["exception_type"]
    return None


def ctrf_test_statuses(path: Path) -> dict[str, str] | None:
    """Each test's status in a CTRF report, or None without a readable report. A name reported more than once
    keeps its first status other than passed."""
    try:
        tests = json.loads(path.read_text())["results"]["tests"]
        statuses: dict[str, str] = {}
        for test in tests:
            if statuses.get(test["name"], "passed") == "passed":
                statuses[test["name"]] = test["status"]
        return statuses
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _row_settings(data: dict) -> TaskRowSettings:
    try:
        return TaskRowSettings.model_validate(data)
    except ValidationError as error:
        raise HTTPException(422, f"Invalid task row settings: {error}") from error


def _set_limits(settings, limits: SandboxLimits | None) -> None:
    if limits is not None:
        settings.cpus = limits.cpu
        settings.memory_mb = limits.memory_mib
        settings.storage_mb = limits.disk_gib * 1024


class _RowSettingsLoader:
    """The package loader, with a row's sandbox settings applied to each task it loads."""

    def __init__(self, loader: PackageLoader, row: TaskRowSettings):
        self._loader, self._row = loader, row

    async def load(self, name: str, ref: str) -> Task:
        task = await self._loader.load(name, ref)
        row, verifier = self._row, task.config.verifier.environment
        if row.docker_image:
            task.config.environment.docker_image = row.docker_image
        _set_limits(task.config.environment, row.sandbox_resources)
        if verifier is None and (row.verifier_docker_image or row.verifier_sandbox_resources):
            raise ValueError(f"{name} declares no separate verifier environment for the row's verifier settings")
        if verifier is not None:
            if row.verifier_docker_image:
                verifier.docker_image = row.verifier_docker_image
            _set_limits(verifier, row.verifier_sandbox_resources)
        return task


class TerminalBench4ResourcesServer(SimpleResourcesServer):
    config: TerminalBench4Config

    def model_post_init(self, context):
        super().model_post_init(context)
        manifest_path = self.config.manifest_path
        if not manifest_path.is_absolute():
            # Servers run from their own directory; relative manifests name repository files.
            manifest_path = REPOSITORY / manifest_path
        self._manifest = json.loads(manifest_path.read_text())
        # Task packages are published under the dataset's org, e.g. terminal-bench-science/<task>.
        org = self._manifest["dataset"].split("/")[0]
        self._tasks = {f"{org}/{task['name']}": task for task in self._manifest["tasks"]}
        # A per-task setting keyed by a misspelled task name would silently apply to nothing.
        names = {task["name"] for task in self._manifest["tasks"]}
        environment = self.config.environment
        for setting, keys in (
            ("verifier_timeout_overrides", environment.verifier_timeout_overrides),
            ("task_images.by_task", environment.task_images.by_task),
            ("compose_service_overrides", environment.compose_service_overrides),
        ):
            if unknown := sorted(set(keys) - names):
                raise ValueError(f"environment.{setting} names tasks that {manifest_path.name} lacks: {unknown}")
        # Overrides are known before any task loads; package budgets are checked when each task loads.
        for name, timeout_sec in environment.verifier_timeout_overrides.items():
            environment.require_exec_limit_covers(name, timeout_sec)
        if isinstance(environment.sandbox_provider, str):
            # A reference to a missing sandbox block fails at startup, not once per task.
            resolve_environment_provider(environment.sandbox_provider)
        self._sessions: dict[str, Session] = {}
        self._by_identity: dict[str, str] = {}
        # Episode sessions: resources_session_id -> Terminal-Bench 4 session ID, the fences of closed IDs
        # (which refuse late seeds) with their episode, per-ID locks for seed/close ordering, and when each
        # completed close's fence expires. Fences of closes whose cleanup failed or is pending never expire.
        self._resources_sessions: dict[str, str] = {}
        self._fenced_resources: dict[str, EpisodeId] = {}
        self._resources_locks: dict[str, asyncio.Lock] = {}
        self._fence_expiry: OrderedDict[str, float] = OrderedDict()
        self._slots = asyncio.Semaphore(self.config.max_concurrent_sessions)
        self._loader = PackageLoader(self.config.task_download_dir)
        self._closing = False
        self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def setup_webserver(self):
        app = super().setup_webserver()
        app.post("/seed_session")(self.seed_session)
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app):
            try:
                async with parent_lifespan(app) as state:
                    yield state
            finally:
                self._closing = True
                await lifecycle.shutdown(list(self._sessions.values()), self.config.shutdown_timeout_sec)

        app.router.lifespan_context = lifespan
        return app

    def _owner(self, request):
        return hashlib.sha256(
            request.session.get("tb4_client_session_id", request.session[SESSION_ID_KEY]).encode()
        ).hexdigest()

    def _state_path(self, identity):
        return self.config.artifacts_dir / f"{identity}.json"

    def _gym_index(self, gym: dict) -> Path:
        return self.config.artifacts_dir / _GYM_ROLLOUTS_DIR / gym["run_id"]

    def _graded_replay(self, body: TerminalBench4RunRequest) -> SeedSessionResponse | None:
        """A graded attempt this server recorded for the same Gym rollout, answered instead of running it again.

        A resumed run sends a rollout whose earlier attempt was graded here but never reached the run's saved rows
        (the segment ended between the verdict and the save). Each request has a new client session, so the episode
        identity differs; the Gym identity in the request finds the recorded attempt. The earliest attempt that
        qualifies (see ``graded_record``) is answered, marked with where it came from; a record that is partial,
        unreadable, of another run or task, or not graded normally is ignored, and the rollout runs as usual.
        """
        gym = gym_identity(body)
        if gym is None:
            return None
        prefix = f"{gym['task_index']}-{gym['rollout_index']}-"
        try:
            names = [path.name for path in self._gym_index(gym).iterdir() if path.name.startswith(prefix)]
        except OSError:
            return None
        attempts = sorted(int(name[len(prefix) :]) for name in names if name[len(prefix) :].isdecimal())
        for attempt in attempts:
            try:
                identity = (self._gym_index(gym) / f"{prefix}{attempt}").read_text().strip()
                if not re.fullmatch(r"[a-f0-9]{64}", identity):
                    continue
                state = json.loads(self._state_path(identity).read_text())
            except (OSError, ValueError):
                continue
            response = graded_record(state, body, gym)
            if response is None:
                continue
            logger.info(
                "Answering Gym run %s task %s rollout %s with attempt %s, graded in episode %s",
                gym["run_id"],
                gym["task_index"],
                gym["rollout_index"],
                attempt,
                state["session_id"],
            )
            replayed = response.model_dump(mode="json") | {
                "replayed_from": {"session_id": state["session_id"], "attempt_index": attempt}
            }
            return SeedSessionResponse(
                session_id=state["session_id"], verified_response=SandboxedVerifyResponse.model_validate(replayed)
            )
        return None

    def _persist(self, session):
        resources = []
        for env in (session.environment, session.verifier_environment, session.shared_logs):
            if env is not None:
                resources.append(
                    {
                        "session_id": env.session_id,
                        "closed": env.closed,
                        "resources": env.resources or env.resource_identities(),
                        "cleanup_errors": env.cleanup_errors,
                    }
                )
        atomic_json(
            self._state_path(session.identity),
            {
                "record_version": 3,
                "runtime": "gym-tb4-native",
                "runtime_version": NATIVE_VERSION,
                "session_id": session.session_id,
                "owner": session.owner,
                "request": session.request.model_dump() | {"_ng_rollout_id": session.request.capture_rollout_id},
                "phase": session.phase,
                "subphase": session.subphase,
                "result": session.result,
                "identity": session.identity,
                "deadlines": session.deadlines,
                "termination": session.termination.model_dump() if session.termination else None,
                "verify_body": session.verify_body.model_dump(mode="json") if session.verify_body else None,
                "verified_response": session.verified_response.model_dump(mode="json")
                if session.verified_response
                else None,
                "resources": resources or session.recorded_resources,
                "diagnostics": session.diagnostics,
                "resources_session_id": session.resources_request.resources_session_id
                if session.resources_request is not None
                else None,
                "gym_identity": gym_identity(session.request),
            },
        )
        lookup = self.config.artifacts_dir / f"{session.session_id}.state"
        temporary = lookup.with_suffix(".tmp")
        temporary.write_text(session.identity)
        temporary.replace(lookup)
        gym = gym_identity(session.request)
        if gym is not None:
            index = self._gym_index(gym) / f"{gym['task_index']}-{gym['rollout_index']}-{gym['attempt_index']}"
            if not index.exists():
                index.parent.mkdir(parents=True, exist_ok=True)
                temporary = index.with_name(index.name + ".tmp")
                temporary.write_text(session.identity)
                temporary.replace(index)
        if session.directory.exists():
            atomic_json(session.directory / "result.json", session.result)

    def _new_session(self, identity, owner, body, session_id, **kwargs):
        kwargs.setdefault("result", {"runtime": "gym-tb4-native", "runtime_version": NATIVE_VERSION})
        session = Session(identity, owner, body, session_id, self.config.artifacts_dir / session_id, **kwargs)
        session.slots = self._slots
        session.config = self.config
        session.row = TaskRowSettings.model_validate(body.model_dump())
        session.persist = lambda: self._persist(session)
        return session

    def _check_task_identity(self, body: TaskIdentity) -> None:
        task = self._tasks.get(body.task_name)
        if task is None or body.task_ref != task["ref"] or body.dataset_ref != self._manifest["ref"]:
            raise HTTPException(422, "Task identity does not match the configured dataset pin")

    async def seed_session(
        self, request: Request, body: ResourcesSeedSessionRequest | TerminalBench4RunRequest
    ) -> ResourcesSeedSessionResponse | SeedSessionResponse:
        if self._closing:
            raise HTTPException(503, "Resources server is shutting down")
        if isinstance(body, ResourcesSeedSessionRequest):
            return await self._seed_resources_session(request, body)
        self._check_task_identity(body)
        _row_settings(body.model_dump())
        if body.client_session_id:
            request.session["tb4_client_session_id"] = body.client_session_id
        owner = self._owner(request)
        identity = hashlib.sha256(f"{owner}:{body.rollout_id}".encode()).hexdigest()
        session_id = self._by_identity.get(identity)
        if session_id is None:
            if self._state_path(identity).exists():
                state = json.loads(self._state_path(identity).read_text())
                session = self._session(request, state["session_id"])
            elif (replay := self._graded_replay(body)) is not None:
                return replay
            else:
                session_id = "tb4-" + uuid4().hex
                session = self._new_session(identity, owner, body.model_copy(deep=True), session_id)
                self._sessions[session_id] = session
                self._by_identity[identity] = session_id
                session.persist()
                session.execution = asyncio.create_task(self._prepare_session(session))
        else:
            session = self._sessions[session_id]
        if session.request != body:
            raise ResourcesSessionConflictError("Rollout identity is already bound to another request")
        if session.execution is not None:
            # Retried seed requests share provisioning, including before the first cookie response.
            await asyncio.shield(session.execution)
        self._check_expiry(session)
        if session.verified_response is not None:
            return SeedSessionResponse(session_id=session.session_id, verified_response=session.verified_response)
        if session.seed_response is None:
            raise ResourcesSessionConflictError("Episode has no recorded seed response")
        return session.seed_response

    async def _prepare_session(self, session: Session) -> None:
        session.started.set()
        with rollout_context(session.request.capture_rollout_id):
            try:
                loader = self._loader
                if session.row is not None and session.row.changes_sandboxes():
                    loader = _RowSettingsLoader(self._loader, session.row)
                    session.config = self._session_config(session.row)
                await lifecycle.prepare_session(session, loader)
                session.seed_response = SeedSessionResponse(
                    session_id=session.session_id,
                    task_id=session.request.task_name,
                    sandbox_descriptor=await session.environment.main.serialize(),
                    sandbox_provider=session.environment.provider_config,
                    instruction=session.task.instruction,
                    user=session.task.config.agent.user,
                    agent_timeout_sec=session.task.config.agent.timeout_sec,
                    mcp_servers=[s.model_dump() for s in session.task.config.environment.mcp_servers],
                    skills_dir=session.task.config.environment.skills_dir,
                )
                session.phase = "ready"
                session.agent_deadline = asyncio.get_running_loop().time() + self.config.seeded_session_timeout_sec
                session.deadlines["agent_expires_at"] = (
                    datetime.now(timezone.utc) + timedelta(seconds=self.config.seeded_session_timeout_sec)
                ).isoformat()
                session.persist()
                session.expiry_task = asyncio.create_task(self._watch_agent_deadline(session))
            except (Exception, asyncio.CancelledError) as exc:
                # A provider that refused the credentials, or the sandbox request itself, refuses every attempt: the
                # kind says so.
                rejected = (
                    sandbox_credentials_rejected(exc, operation="sandbox.setup", stage="seed")
                    or sandbox_request_rejected(exc)
                    if isinstance(exc, Exception)
                    else None
                )
                session.termination = AgentTermination(
                    reason="cancelled" if isinstance(exc, asyncio.CancelledError) else "infrastructure_error",
                    detail=f"{type(exc).__name__}: {exc}",
                    failure_kind=rejected.failure_kind if rejected is not None else None,
                )
                lifecycle.exception(session, exc)
                if isinstance(exc, asyncio.CancelledError):
                    lifecycle.interrupted(session, "resources_shutdown")
                await lifecycle.cleanup(session)
                session.seed_response = SeedSessionResponse(
                    session_id=session.session_id, termination=session.termination
                )

    def _session_config(self, row: TaskRowSettings) -> TerminalBench4Config:
        """The config for one session: the server's, with the row's egress policy."""
        if row.network_policy is None:
            return self.config
        environment = self.config.environment.model_copy(deep=True)
        environment.sandbox_provider_options = environment.sandbox_provider_options | {
            "network_policy": row.network_policy
        }
        return self.config.model_copy(update={"environment": environment})

    async def _seed_resources_session(
        self, request: Request, body: ResourcesSeedSessionRequest
    ) -> ResourcesSeedSessionResponse:
        """Provision an episode session and lend its task sandbox through SandboxAccess.

        The episode reuses TB4's own seed and verify lifecycle: Resources owns the task and verifier sandboxes, the
        borrowing agent runs in the task sandbox, ``/verify`` grades in the separate offline verifier,
        and ``/close_session`` releases whatever remains. Seeds are idempotent per
        ``resources_session_id``; a changed request, or any seed after close, is rejected.
        """
        if self.config.sandbox_provider_ref is None:
            raise HTTPException(422, "Set sandbox_provider_ref to lend task sandboxes through SandboxAccess")
        if self.config.environment.sandbox_split_endpoints:
            raise HTTPException(422, "Split sandbox endpoints cannot be lent through one provider reference")
        try:
            identity = TaskIdentity.model_validate(body.task_data)
        except ValidationError as error:
            raise HTTPException(422, f"Task data does not name a pinned package: {error}") from error
        self._check_task_identity(identity)
        row = _row_settings(body.task_data)
        key = body.resources_session_id
        self._expire_fences()
        async with self._resources_lock(key):
            if key in self._fenced_resources:
                raise ResourcesSessionConflictError("Resources session is already closed")
            session_id = self._resources_sessions.get(key)
            if session_id is None:
                rollout_id = body.episode_id.capture_key
                run_request = TerminalBench4RunRequest(
                    # Bookkeeping only: the agent receives its prompt from the Environment Server.
                    responses_create_params={"input": []},
                    rollout_id=rollout_id,
                    _ng_rollout_id=rollout_id,
                    **identity.model_dump(),
                    **row.model_dump(exclude_defaults=True),
                )
                owner = hashlib.sha256(key.encode()).hexdigest()
                episode = hashlib.sha256(f"resources-session:{key}".encode()).hexdigest()
                session_id = "tb4-" + uuid4().hex
                session = self._new_session(
                    episode, owner, run_request, session_id, resources_request=body.model_copy(deep=True)
                )
                self._sessions[session_id] = session
                self._by_identity[episode] = session_id
                self._resources_sessions[key] = session_id
                session.persist()
                session.execution = asyncio.create_task(self._prepare_resources_session(session))
            else:
                session = self._sessions[session_id]
                if session.resources_request != body:
                    raise ResourcesSessionConflictError("resources_session_id is already bound to a different request")
        # Retried seeds share provisioning; close fences it, then waits for it before releasing.
        await asyncio.shield(session.execution)
        if session.resources_error is not None:
            status, detail = session.resources_error
            if status == 409:
                raise ResourcesSessionConflictError(detail)
            raise HTTPException(status, detail)
        if key in self._fenced_resources:
            raise ResourcesSessionConflictError("Resources session is already closed")
        self._check_expiry(session)
        if session.verify_body is not None:
            raise ResourcesSessionConflictError("Resources session is no longer available for seeding")
        request.session[_RESOURCES_SESSION_KEY] = key
        return session.resources_response

    async def _prepare_resources_session(self, session: Session) -> None:
        key = session.resources_request.resources_session_id
        await self._prepare_session(session)
        if session.seed_response.termination is not None:
            # Invalid execution limits and tasks the provider cannot host are deterministic; preserve other setup
            # retry behavior.
            deterministic = (session.result.get("exception_info") or {}).get("exception_type") in _DETERMINISTIC_SETUP
            session.resources_error = (
                422 if deterministic else 503,
                f"Task sandbox setup failed: {session.termination.detail}",
            )
            self._start_fence_expiry(key, session)
            return
        with rollout_context(session.request.capture_rollout_id):
            try:
                # A close that arrived during setup fenced it: release instead of lending.
                self._raise_if_closed_during_setup(session)
                user = session.task.config.agent.user
                if user not in _DEFAULT_AGENT_USERS:
                    session.resources_error = (
                        422,
                        f"{session.request.task_name} runs its agent as {user!r}; SandboxAccess borrowers "
                        "run as the sandbox's default user",
                    )
                    raise ValueError(session.resources_error[1])
                workdir = await session.environment.agent_workdir()
                if not PurePosixPath(workdir).is_absolute():
                    raise RuntimeError(f"Task working directory is not absolute: {workdir!r}")
                self._raise_if_closed_during_setup(session)
                session.resources_response = ResourcesSeedSessionResponse(
                    resources_session_id=session.resources_request.resources_session_id,
                    sandbox_access=SandboxAccess(
                        connection=DirectSandboxConnection(
                            provider_config_ref=self.config.sandbox_provider_ref,
                            descriptor=session.seed_response.sandbox_descriptor,
                        ),
                        workdir=workdir,
                    ),
                )
                session.persist()
            except (Exception, asyncio.CancelledError) as exc:
                closed = isinstance(exc, asyncio.CancelledError) or key in self._fenced_resources
                session.termination = AgentTermination(
                    reason="cancelled" if closed else "infrastructure_error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
                session.resources_error = session.resources_error or (503, f"Task sandbox setup failed: {exc}")
                lifecycle.exception(session, exc)
                await lifecycle.cleanup(session)
                session.seed_response = SeedSessionResponse(
                    session_id=session.session_id, termination=session.termination
                )
                # A late seed that performs a fenced close's teardown starts its fence's close retry window.
                self._start_fence_expiry(key, session)

    def _raise_if_closed_during_setup(self, session: Session) -> None:
        if session.resources_request.resources_session_id in self._fenced_resources:
            session.resources_error = (409, "Resources session closed during setup")
            raise RuntimeError(session.resources_error[1])

    @asynccontextmanager
    async def _resources_lock(self, key: str):
        """Serialize seed and close for one resources session."""
        while True:
            lock = self._resources_locks.setdefault(key, asyncio.Lock())
            async with lock:
                # Expiry can retire a lock while a caller is waiting on it; join the replacement.
                if self._resources_locks.get(key) is not lock:
                    continue
                yield
                return

    def _start_fence_expiry(self, key: str, session: Session | None) -> None:
        """Start a completed close's close retry window once; close retries do not extend it.

        Only fenced sessions whose sandboxes all stopped expire: failed or pending cleanup keeps
        its fence, so a late seed can never lend a sandbox for a closed episode.
        """
        if key not in self._fenced_resources or key in self._fence_expiry:
            return
        if session is not None and not lifecycle.released(session):
            return
        self._fence_expiry[key] = monotonic() + self.config.session_close_retry_window_seconds

    def _expire_fences(self) -> None:
        """Expire fences past the close retry window, so they do not grow without bound."""
        now = monotonic()
        while self._fence_expiry:
            key, expires_at = next(iter(self._fence_expiry.items()))
            if expires_at > now:
                break
            del self._fence_expiry[key]
            self._fenced_resources.pop(key, None)
            self._resources_locks.pop(key, None)
            session = self._sessions.pop(self._resources_sessions.pop(key, ""), None)
            if session is not None:
                self._by_identity.pop(session.identity, None)

    def _expire_seed(self, session: Session) -> None:
        # No await between claiming expiry and installing the cleanup task: /verify
        # either owns finalization already or must reject this expired session.
        if session.phase != "ready" or session.finalization is not None:
            return
        session.phase = "expiring"
        session.deadlines["agent_expired_at"] = lifecycle.now()
        session.termination = AgentTermination(reason="timeout", detail="Seeded session deadline expired")
        lifecycle.exception(session, session.termination.detail, "SeededSessionExpired")
        session.persist()
        session.finalization = asyncio.create_task(lifecycle.finalize_session(session, grade=False))

    def _expired(self, session: Session) -> bool:
        if session.agent_deadline is not None and asyncio.get_running_loop().time() >= session.agent_deadline:
            self._expire_seed(session)
        return "agent_expired_at" in session.deadlines

    def _check_expiry(self, session: Session) -> None:
        if self._expired(session):
            raise HTTPException(410, "Seeded session deadline expired")

    async def _watch_agent_deadline(self, session: Session) -> None:
        await asyncio.sleep(max(0, session.agent_deadline - asyncio.get_running_loop().time()))
        self._expire_seed(session)

    async def _finalize_session(self, session: Session) -> None:
        body = session.verify_body
        with rollout_context(session.request.capture_rollout_id):
            session.termination = session.termination or body.termination
            session.result.update(body.agent_timings)
            if body.termination.reason == "infrastructure_error":
                lifecycle.exception(session, body.termination.detail, "AgentInfrastructureError")
            elif not body.agent_started and body.termination.reason == "timeout":
                lifecycle.exception(session, body.termination.detail, "AgentSetupTimeoutError")
            try:
                session.directory.mkdir(parents=True, exist_ok=True)
                (session.directory / "gym-agent.json").write_text(body.model_dump_json(indent=2))
            except OSError as exc:
                lifecycle.exception(session, exc, "AgentRecordError")
            session.phase = "verifying" if body.agent_started else "cleaning"
            await lifecycle.finalize_session(
                session, grade=body.agent_started and session.seed_response.termination is None
            )
            # The resource owner retains the actual handles after cleanup. Bind these
            # facts to the verify invocation, independently of the agent's bundle.
            for environment, role in ((session.environment, "agent"), (session.verifier_environment, "verifier")):
                if environment is None:
                    continue
                try:
                    sandboxes = (
                        tuple(environment.compose.services.values())
                        if environment.uses_compose
                        else (environment.main,)
                    )
                except Exception:
                    logger.warning("Sandbox owner handles unavailable for verification observation")
                    continue
                for sandbox in sandboxes:
                    try:
                        observation = lifecycle_observation(sandbox, role=role)
                        if observation is not None:
                            observe_verifier_sandbox(observation)
                    except Exception:
                        # Observability must not replace a calculated grade or its original failure.
                        logger.warning("Sandbox lifecycle observation unavailable")
            session.verified_response = self._verified_response(session, body.harness_metadata)
            if session.row is not None and self.config.per_test_reward:
                session.verified_response = SandboxedVerifyResponse.model_validate(
                    session.verified_response.model_dump() | self._per_test_grade(session)
                )
            session.persist()
        if session.resources_request is not None:
            self._start_fence_expiry(session.resources_request.resources_session_id, session)

    def _verified_response(self, session, extra):
        result = session.result or {}
        verifier_result = result.get("verifier_result") or {}
        rewards = verifier_result.get("rewards") or {}
        # The harness selects infrastructure failures before a caller may overwrite its reason at the deadline.
        agent_infrastructure_failed = (
            session.termination.reason == "infrastructure_error" or _selected_failure_kind(extra) is not None
        )
        verifier_timed_out = (
            "reward" not in rewards
            and not agent_infrastructure_failed
            and _scored_verifier_failure(session.diagnostics) == "VerifierTimeoutError"
        )
        # Exhausting the verifier's own allowance is a definitive benchmark zero, even without a reward file.
        completed = "reward" in rewards or verifier_timed_out
        counts = VerifierTestCounts.model_validate(verifier_result)
        # Like the reward, 0 when the evaluation did not complete, so the two means share a denominator.
        partial_credit = 0.0
        if "reward" in rewards:
            # Never below the official grade: a passing run with skipped tests keeps full
            # credit, and without usable test counts the official reward is the finest signal.
            fraction = 0.0
            if counts.num_tests_total and counts.num_tests_passed is not None:
                fraction = counts.num_tests_passed / counts.num_tests_total
            partial_credit = max(float(rewards["reward"]), fraction)
        # The sandbox stopped answering while the agent was working. The official grade of what it left stands, like the
        # grade of an agent that used up its time, unless the run asks for a retry.
        lost_mid_run = extra.get("sandbox_lost_mid_run") is True
        retry = lost_mid_run and self.config.retry_lost_sandbox
        graded_as_left = lost_mid_run and "reward" in rewards and not retry
        failure = None
        failure_type = None
        verifier_failure = None
        if not completed:
            # An agent infrastructure failure stays retryable whatever its verifier did next: Harbor decides a retry
            # from the trial's first exception, which is the agent's.
            if not agent_infrastructure_failed:
                verifier_failure = _scored_verifier_failure(session.diagnostics)
            if verifier_failure is None:
                failure = (result.get("exception_info") or {}).get("exception_type", "MissingOfficialReward")
                failure_type = failure
        elif agent_infrastructure_failed and not result.get("sandbox_resource_limit") and not graded_as_left:
            failure = session.termination.detail or "Agent infrastructure failure"
        if result.get("sandbox_resource_limit") or verifier_timed_out or graded_as_left:
            # These are graded results. Failure events remain as observations, with none selected
            # as the row's failure; the native verifier deadline and sandbox limit evidence remain in diagnostics.
            extra = {key: value for key, value in extra.items() if key != FailureReportRow.FAILURE_ID}
        if verifier_timed_out:
            extra = extra | {"failure_outcome_action": OutcomeAction.COUNT_AS_ZERO}
        failure_reason = failure or verifier_failure
        if failure and agent_infrastructure_failed and session.termination.detail:
            # The exception type classifies the failure; the reason says what happened, and is all an in-process
            # caller sees of it.
            failure_reason = session.termination.detail[:_MAX_FAILURE_REASON]
        legacy = getattr(session, "resources_request", None) is None
        cut_off = bool(failure) and retry
        response = session.verify_body.response
        if cut_off:
            # Kept as evidence, not as the answer, so recovery runs the rollout again.
            response = response.model_copy(update={"status": "failed"})
            failure_reason = f"The sandbox failed while the agent was working: {failure_reason}"[:_MAX_FAILURE_REASON]
        ungraded_verifier = bool(failure) and not completed and not agent_infrastructure_failed
        legacy_failure = {}
        if legacy and failure and not ungraded_verifier:
            legacy_failure["_ng_failure_class"] = "infrastructure_error"
            if failure_type:
                legacy_failure["_ng_failure_type"] = failure_type
            if failure_type in _DETERMINISTIC_SETUP:
                legacy_failure[NG_TERMINAL_KEY] = True
            if cut_off:
                legacy_failure["_ng_failure_stage"] = "agent"
        return SandboxedVerifyResponse(
            **(
                session.verify_body.model_dump(
                    exclude={"termination", "agent_started", "agent_timings", "harness_metadata"}
                )
                | extra
                | {"task_id": session.request.task_name, "response": response}
                | counts.model_dump()
                | {"sandbox_resource_limit": result.get("sandbox_resource_limit")}
            ),
            reward=float(rewards.get("reward", 0)),
            partial_credit=partial_credit,
            evaluation_completed=completed and not cut_off,
            termination=session.termination,
            infrastructure_error=failure,
            failure_reason=failure_reason,
            failure_kind=(
                VERIFIER_ERROR
                if verifier_failure or ungraded_verifier
                else _agent_failure_kind(session.termination, extra)
                if failure
                else None
            ),
            mask_sample=bool(failure) and (not legacy or ungraded_verifier),
            artifacts={"trial": str(session.directory)},
            timings={
                key: result.get(key) for key in ("environment_setup", "agent_setup", "agent_execution", "verifier")
            },
            verifier_diagnostics=list(session.diagnostics),
            **legacy_failure,
        )

    def _per_test_grade(self, session: Session) -> dict:
        """`per_test_reward`: the row's grade from the verifier's verdict, with each test's status (`tests`) and
        the official reward it replaces (`task_reward`). Without a verdict from the verifier the default grade
        stands."""
        verifier_result = session.result.get("verifier_result") or {}
        rewards = verifier_result.get("rewards") or {}
        if "reward" not in rewards or "source" in verifier_result:
            return {"tests": None, "task_reward": None}
        row = session.row
        task_reward = float(rewards["reward"])
        if row.task_level_reward:
            return {"tests": None, "task_reward": task_reward, "reward": 1.0 if task_reward >= 1 else 0.0}
        tests = ctrf_test_statuses(session.directory / "verifier" / "ctrf.json")
        if tests is None:
            reason = "The verifier wrote an official reward but no readable CTRF report"
            if self.config.missing_report_is_failure:
                return {
                    "tests": None,
                    "task_reward": task_reward,
                    "reward": 0.0,
                    "failure_kind": NO_TEST_REPORT,
                    "failure_reason": reason,
                }
            return {
                "tests": None,
                "task_reward": task_reward,
                "reward": 0.0,
                "evaluation_completed": False,
                "mask_sample": True,
                "failure_kind": VERIFIER_ERROR,
                "failure_reason": reason,
            }
        required = [*(row.target_tests or []), *(row.no_break_tests or [])]
        passed = bool(required) and all(tests.get(name) == "passed" for name in required)
        return {"tests": tests, "task_reward": task_reward, "reward": 1.0 if passed else 0.0}

    def _session(self, request, session_id):
        session = self._sessions.get(session_id)
        if session is None:
            if not re.fullmatch(r"tb4-[a-f0-9]{32}", session_id):
                raise HTTPException(404, "Unknown session")
            lookup = self.config.artifacts_dir / f"{session_id}.state"
            if lookup.exists():
                identity = lookup.read_text()
                if not re.fullmatch(r"[a-f0-9]{64}", identity):
                    raise ResourcesSessionConflictError("Invalid recorded episode identity")
                state = json.loads(self._state_path(identity).read_text())
                if state["owner"] != self._owner(request):
                    raise HTTPException(404, "Unknown session")
                if state["phase"] != "closed":
                    raise ResourcesSessionConflictError(
                        "Resources process restarted; episode cannot resume; provider TTL applies"
                    )
                if state.get("record_version", 0) != 3:
                    raise ResourcesSessionConflictError("Unsupported recorded episode version")
                session = self._new_session(
                    state["identity"],
                    state["owner"],
                    TerminalBench4RunRequest.model_validate(state["request"]),
                    session_id,
                    phase="closed",
                    result=state.get("result") or {},
                    deadlines=state.get("deadlines") or {},
                    diagnostics=state.get("diagnostics") or [],
                    recorded_resources=state.get("resources") or [],
                )
                if state.get("termination"):
                    session.termination = AgentTermination.model_validate(state["termination"])
                if state.get("verify_body"):
                    session.verify_body = SandboxedVerifyRequest.model_validate(state["verify_body"])
                if state.get("verified_response"):
                    session.verified_response = SandboxedVerifyResponse.model_validate(state["verified_response"])
                self._sessions[session_id] = session
        if session is None or session.owner != self._owner(request):
            raise HTTPException(404, "Unknown session")
        return session

    async def verify(
        self, request: Request, body: SandboxedVerifyRequest | ResourcesSessionVerifyRequest
    ) -> SandboxedVerifyResponse:
        if isinstance(body, ResourcesSessionVerifyRequest):
            return await self._verify_resources_session(request, body)
        session = self._session(request, body.session_id)
        if session.execution is not None:
            await asyncio.shield(session.execution)
        self._check_expiry(session)
        if session.verify_body is not None and session.verify_body != body:
            raise ResourcesSessionConflictError("Session is already bound to another verification request")
        if session.verified_response is not None:
            return session.verified_response
        if session.seed_response is None:
            raise ResourcesSessionConflictError("Episode has no recorded seed response")
        if session.finalization is None:
            if session.expiry_task is not None:
                session.expiry_task.cancel()
            session.agent_deadline = None
            session.deadlines["verification_started_at"] = lifecycle.now()
            session.verify_body = body.model_copy(deep=True)
            session.finalization = asyncio.create_task(self._finalize_session(session))
        await asyncio.shield(session.finalization)
        return session.verified_response

    async def _verify_resources_session(
        self, request: Request, body: ResourcesSessionVerifyRequest
    ) -> SandboxedVerifyResponse | JSONResponse:
        """Grade an episode session once; identical retries replay the verdict.

        The Environment Server closes the agent first, so the task sandbox is quiet. Grading uses
        the same finalizer as TB4's own verify path: collect artifacts, stop the task sandbox, then run
        the official tests in the separate offline verifier. A closed, unknown or expired session has
        nothing left to grade and answers with a masked sample.
        """
        key = request.session.get(_RESOURCES_SESSION_KEY)
        session = self._sessions.get(self._resources_sessions.get(key, ""))
        if key in self._fenced_resources:
            expired = session is not None and "agent_expired_at" in session.deadlines
            return _lost_session(
                body, "Resources session is already closed", SESSION_EXPIRED if expired else SESSION_LOST
            )
        if session is None:
            return _lost_session(body, "No resources session is bound to this cookie", SESSION_LOST)
        if session.execution is not None:
            await asyncio.shield(session.execution)
        if self._expired(session):
            return _lost_session(body, "Seeded session deadline expired", SESSION_EXPIRED)
        if session.resources_verify_body is not None and session.resources_verify_body != body:
            raise ResourcesSessionConflictError("Session is already bound to another verification request")
        if session.verified_response is not None:
            return session.verified_response
        if session.resources_response is None:
            raise ResourcesSessionConflictError("Resources session has no task sandbox to verify")
        if session.finalization is None:
            seeded = TaskIdentity.model_validate(session.request.model_dump())
            if TaskIdentity.model_validate(body.model_dump()) != seeded:
                raise ResourcesSessionConflictError("Verification task does not match the seeded task")
            if session.expiry_task is not None:
                session.expiry_task.cancel()
            session.agent_deadline = None
            session.deadlines["verification_started_at"] = lifecycle.now()
            session.resources_verify_body = body.model_copy(deep=True)
            session.verify_body = SandboxedVerifyRequest(
                session_id=session.session_id,
                responses_create_params=body.responses_create_params,
                response=body.response,
                termination=_termination_from_response(body.response),
                agent_started=True,
                # As observed by Resources: from the ready sandbox (agent setup included) to grading.
                agent_timings={
                    "agent_execution": {
                        "started_at": session.result["environment_setup"]["finished_at"],
                        "finished_at": session.deadlines["verification_started_at"],
                    }
                },
            )
            session.finalization = asyncio.create_task(self._finalize_session(session))
        await asyncio.shield(session.finalization)
        return session.verified_response

    async def close_resources_session(self, body: ResourcesCloseSessionRequest) -> ResourcesCloseSessionResponse:
        """Release an episode session, verified or not; repeated closes succeed.

        Close fences the session first, so a seed still provisioning releases its sandboxes instead
        of lending them, even if this close's caller stops waiting. It then waits for in-flight
        provisioning or grading and stops any sandbox still running without grading it. A close
        before (or instead of) the seed fences a late seed. If a sandbox cannot be stopped, close
        raises and keeps the fence; a repeated close retries, and the provider TTL bounds the orphan.
        A completed close fences the session for ``session_close_retry_window_seconds``.
        """
        key = body.resources_session_id
        self._expire_fences()
        session = self._sessions.get(self._resources_sessions.get(key, ""))
        expected = self._fenced_resources.get(key) or (
            session.resources_request.episode_id if session is not None else None
        )
        if expected is not None and expected != body.episode_id:
            raise ResourcesSessionConflictError("episode_id does not match the resources session")
        # Fence before waiting: a timed-out close must not leave a late allocation running.
        self._fenced_resources[key] = body.episode_id
        async with self._resources_lock(key):
            session = self._sessions.get(self._resources_sessions.get(key, ""))
            if session is not None:
                for task in (session.execution, session.finalization):
                    if task is not None:
                        await asyncio.shield(task)
                if session.phase != "closed" or not lifecycle.released(session):
                    # The session owns its teardown: a caller that stops waiting cannot abandon a sandbox,
                    # the admission slot, or the fence's expiry.
                    session.finalization = asyncio.create_task(self._release_closed_session(key, session))
                    await asyncio.shield(session.finalization)
                if not lifecycle.released(session):
                    raise HTTPException(503, "Task sandboxes could not be stopped; the provider TTL applies")
            self._start_fence_expiry(key, session)
            return ResourcesCloseSessionResponse(resources_session_id=key)

    async def _release_closed_session(self, key: str, session: Session) -> None:
        with rollout_context(session.request.capture_rollout_id):
            if session.termination is None:
                session.termination = AgentTermination(
                    reason="cancelled", detail="Resources session closed before verification"
                )
            await lifecycle.cleanup(session)
        self._start_fence_expiry(key, session)


def _lost_session(body: ResourcesSessionVerifyRequest, reason: str, failure_kind: str) -> JSONResponse:
    # The task row and the agent's response, as a graded result carries them, without TB4's grading fields.
    return JSONResponse(body.model_dump(mode="json") | lost_session_verification(reason, failure_kind=failure_kind))


def _termination_from_response(response: NeMoGymResponse) -> AgentTermination:
    """Map a closed agent's final response onto TB4's termination record (grading still runs)."""
    if response.status in (None, "completed"):
        return AgentTermination(reason="completed")
    if response.status == "incomplete":
        reason = response.incomplete_details.reason if response.incomplete_details else None
        if reason == "max_output_tokens":
            return AgentTermination(reason="nonzero_exit", detail="The final model call hit max_output_tokens")
        return AgentTermination(reason="timeout", detail="The agent stopped at its time limit")
    return AgentTermination(reason="nonzero_exit", detail=f"Agent response status: {response.status}")


def _agent_failure_kind(termination: AgentTermination, harness_metadata: dict) -> str | None:
    """The kind of an agent infrastructure failure: the one the server typed, else the harness's, else
    ``infrastructure_error``. A masked result and a row routed to the failures sidecar both need a kind: recovery
    stops a run on a failure without one instead of retrying it."""
    return termination.failure_kind or _selected_failure_kind(harness_metadata) or failure_kinds.INFRASTRUCTURE_ERROR


def _selected_failure_kind(harness_metadata: dict) -> str | None:
    """The kind of the failure the agent's harness selected for its result, if it reported one."""
    report = FailureReportRow.report(harness_metadata)
    selected = report.events.get(report.failure_id) if report.failure_id is not None else None
    return selected.failure_kind if selected is not None else None


if __name__ == "__main__":
    TerminalBench4ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = TerminalBench4ResourcesServer.run_webserver()
