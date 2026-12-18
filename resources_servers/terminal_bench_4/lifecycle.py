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

"""Resource-owned preparation, deadlines, one finalizer, and cleanup."""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from resources_servers.terminal_bench_4.collection import collect
from resources_servers.terminal_bench_4.environment import Environment
from resources_servers.terminal_bench_4.models import AgentTermination
from resources_servers.terminal_bench_4.resource_limits import sandbox_resource_limit
from resources_servers.terminal_bench_4.shared_logs import SharedLogs
from resources_servers.terminal_bench_4.transfers import download_dir
from resources_servers.terminal_bench_4.verifier import restore, run_verifier


NATIVE_VERSION = "1"


def now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Session:
    identity: str
    owner: str
    request: Any
    session_id: str
    directory: Path
    phase: str = "preparing"
    subphase: str | None = None
    started: asyncio.Event = field(default_factory=asyncio.Event)
    execution: asyncio.Task | None = None
    finalization: asyncio.Task | None = None
    expiry_task: asyncio.Task | None = None
    agent_deadline: float | None = None
    task: Any = None
    environment: Any = None
    verifier_environment: Any = None
    shared_logs: Any = None
    termination: AgentTermination | None = None
    verify_body: Any = None
    verified_response: Any = None
    seed_response: Any = None
    result: dict = field(default_factory=dict)
    deadlines: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    recorded_resources: list = field(default_factory=list)
    owns_slot: bool = False
    slots: Any = None
    config: Any = None
    persist: Callable = field(default=lambda: None, repr=False)
    # Episode sessions: the seed request, the SandboxAccess response or the HTTP
    # error the seed replays, and the first verify body (retries must repeat it exactly).
    resources_request: Any = None
    resources_response: Any = None
    resources_error: tuple[int, str] | None = None
    resources_verify_body: Any = None


def exception(session, error, error_type=None):
    record = {"exception_type": error_type or type(error).__name__, "exception_message": str(error)}
    session.result.setdefault("exception_info", record)
    session.diagnostics.append({"phase": session.phase, "subphase": session.subphase, **record})


def interrupted(session, reason):
    """Mark the attempt's result as cut short, in result.json and the state record, so that no later reader (an
    audit, a resumed run) takes what it recorded for a graded outcome. The first reason stands."""
    session.result.setdefault(
        "interrupted", {"reason": reason, "phase": session.phase, "subphase": session.subphase, "at": now()}
    )


def released(session):
    """Whether every sandbox this session allocated (task, verifier, EFS helper) has stopped."""
    return all(
        resource is None or resource.closed
        for resource in (session.environment, session.verifier_environment, session.shared_logs)
    )


async def cleanup(session):
    if session.expiry_task is not None:
        session.expiry_task.cancel()
    session.subphase = "cleanup"
    session.persist()
    for env in (session.environment, session.verifier_environment):
        if env is None or env.closed:
            continue
        try:
            await env.stop()
        except Exception as exc:
            exception(session, exc)
    if session.shared_logs is not None:
        try:
            # A failed sandbox deletion must not race removal of its live mount.
            await session.shared_logs.stop(
                remove_data=all(
                    env is None or env.closed for env in (session.environment, session.verifier_environment)
                )
            )
        except Exception as exc:
            exception(session, exc)
    if session.owns_slot:
        session.slots.release()
        session.owns_slot = False
    for key in ("environment_setup", "agent_setup", "agent_execution", "verifier"):
        if key in session.result:
            session.result[key].setdefault("finished_at", now())
    session.result["diagnostics"] = session.diagnostics
    session.result["finished_at"] = now()
    session.phase = "closed"
    session.subphase = None
    session.persist()


async def prepare_session(session, loader):
    # The reference creates these even for providers without host mounts. In
    # particular, the convention directory must remain a directory if a remote
    # type probe fails and the optional file download is attempted instead.
    for relative in ("agent", "verifier", "artifacts/logs/artifacts"):
        (session.directory / relative).mkdir(parents=True, exist_ok=True)
    session.result = {"runtime": "gym-tb4-native", "runtime_version": NATIVE_VERSION, "started_at": now()}
    await session.slots.acquire()
    session.owns_slot = True
    session.task = await loader.load(session.request.task_name, session.request.task_ref)
    # Before any sandbox starts or the agent runs: this task's settings could not produce a valid verification.
    session.config.environment.require_exec_limit_covers(
        session.task.name, session.config.environment.verifier_timeout_sec(session.task)
    )
    session.environment = Environment(session.task, session.config.environment, session.session_id, session.directory)
    # Construct and validate the verifier configuration before allocating
    # either environment, but allocate its resources only after collection.
    session.verifier_environment = Environment(
        session.task,
        session.config.environment,
        session.session_id + "__verifier__trial",
        session.directory,
        verifier=True,
        placement_group=session.environment.placement_group,
    )
    if session.config.environment.efs_logs_host_path:
        session.shared_logs = SharedLogs(session.environment)
        session.environment.shared_logs = session.shared_logs
        session.verifier_environment.shared_logs = session.shared_logs
        # Reject mount conflicts before allocating the helper or workloads.
        session.environment.build_spec()
        session.verifier_environment.build_spec()

    async def provision():
        if session.shared_logs:
            try:
                await session.shared_logs.start()
            except Exception as exc:
                if "VOLUME::HOST_PATH_NOT_ALLOWED" not in str(
                    exc
                ) or session.config.environment.efs_logs_host_path not in str(exc):
                    raise
                await session.shared_logs.stop()
                session.environment.shared_logs = None
                session.verifier_environment.shared_logs = None
                session.diagnostics.append({"operation": "efs_logs_fallback", "role": "helper", "error": str(exc)})
            session.persist()
        await session.environment.start()
        if getattr(session.environment, "efs_logs_fallback", None):
            session.verifier_environment.shared_logs = None
            session.diagnostics.append(
                {"operation": "efs_logs_fallback", "role": "agent", "error": session.environment.efs_logs_fallback}
            )

    session.result["environment_setup"] = {"started_at": now()}
    try:
        await asyncio.wait_for(provision(), session.task.config.environment.build_timeout_sec)
    except TimeoutError as exc:
        exception(session, exc, "EnvironmentStartTimeoutError")
        raise
    finally:
        session.result["environment_setup"]["finished_at"] = now()
    await session.environment.healthcheck()


def _grade_resource_limit(session: Session, detail: str | None) -> bool:
    limit = sandbox_resource_limit(detail)
    if limit is None:
        return False
    session.result["sandbox_resource_limit"] = limit.model_dump()
    session.result["verifier_result"] = {"rewards": {"reward": 0.0}, "source": "sandbox_resource_limit"}
    session.diagnostics.append({"operation": "sandbox_resource_limit", **limit.model_dump()})
    return True


async def finalize_session(session, *, grade):
    try:
        if not grade:
            if session.environment and session.environment.main and not session.environment.closed:
                await session.environment.quiesce_agent(session.session_id)
            return
        if session.termination.reason == "infrastructure_error" and _grade_resource_limit(
            session, session.termination.detail
        ):
            return
        if session.termination.reason == "killed":
            # A self-kill and a per-process OOM kill look the same afterwards, and either ends the attempt.
            exception(session, session.termination.detail or "Agent was killed", "NonZeroAgentExitCodeError")
            session.result["verifier_result"] = {"rewards": {"reward": 0.0}, "source": "agent_killed"}
            # The zero stands for this attempt, but the agent did not finish: it is never a result to reuse.
            interrupted(session, "agent_killed")
            return
        session.subphase = "quiesce"
        session.persist()
        await session.environment.quiesce_agent(session.session_id)
        if session.termination.reason != "completed":
            error_type = (
                "AgentTimeoutError" if session.termination.reason == "timeout" else "NonZeroAgentExitCodeError"
            )
            exception(session, session.termination.detail or session.termination.reason, error_type)
        session.subphase = "collect"
        session.persist()
        try:
            await download_dir(session.environment.main, "/logs/agent", session.directory / "agent")
        except Exception as exc:
            session.diagnostics.append({"operation": "agent_logs", "error": str(exc)})
            if _grade_resource_limit(session, str(exc)):
                return
        collection_start = len(session.diagnostics)
        await collect(session.environment, session.directory / "artifacts", session.diagnostics)
        # Collection retains provider failures as diagnostics rather than raising.
        for diagnostic in session.diagnostics[collection_start:]:
            if _grade_resource_limit(session, diagnostic.get("error")):
                return
        try:
            await session.environment.stop()
        except Exception as exc:
            exception(session, exc)
            if _grade_resource_limit(session, str(exc)):
                return
        if session.shared_logs and session.environment.closed:
            try:
                await session.shared_logs.prepare_verifier()
                session.diagnostics.append(
                    {
                        "operation": "efs_artifact_restore",
                        "snapshot_ready": bool(session.shared_logs.restored_archive),
                    }
                )
            except Exception as exc:
                session.diagnostics.append({"operation": "efs_artifact_restore", "error": str(exc)})
        session.subphase = "verifier_setup"
        session.result["verifier"] = {"started_at": now()}
        session.persist()
        try:
            # Compatibility: both startups use the task's environment build
            # budget; verifier healthchecks are not run by the reference.
            await asyncio.wait_for(
                session.verifier_environment.start(),
                session.task.config.environment.build_timeout_sec,
            )
            if getattr(session.verifier_environment, "efs_logs_fallback", None):
                session.diagnostics.append(
                    {
                        "operation": "efs_logs_fallback",
                        "role": "verifier",
                        "error": session.verifier_environment.efs_logs_fallback,
                    }
                )
            await restore(session.verifier_environment, session.directory / "artifacts")
            session.subphase = "verifier_execution"
            session.persist()
            timeout_sec = session.config.environment.verifier_timeout_sec(session.task)
            if timeout_sec != session.task.config.verifier.timeout_sec:
                session.diagnostics.append(
                    {
                        "operation": "verifier_timeout_override",
                        "package_timeout_sec": session.task.config.verifier.timeout_sec,
                        "timeout_sec": timeout_sec,
                    }
                )
            session.result["verifier_result"] = await run_verifier(
                session.verifier_environment,
                session.directory,
                session.diagnostics,
                timeout_sec=timeout_sec,
            )
        finally:
            session.result["verifier"]["finished_at"] = now()
    except asyncio.CancelledError:
        exception(session, "Resources shutdown interrupted evaluation", "CancelledError")
        interrupted(session, "resources_shutdown")
    except Exception as exc:
        exception(session, exc)
        if grade and session.subphase in ("quiesce", "collect"):
            _grade_resource_limit(session, str(exc))
    finally:
        await cleanup(session)


async def shutdown(sessions: list[Session], timeout: float) -> None:
    preparations = []
    finalizers = []
    expiries = []
    for session in sessions:
        if session.expiry_task is not None:
            session.expiry_task.cancel()
            expiries.append(session.expiry_task)
        if session.execution and not session.execution.done():
            await session.started.wait()
            session.execution.cancel()
            preparations.append(session.execution)
        if session.finalization and not session.finalization.done():
            finalizers.append(session.finalization)
    if expiries:
        await asyncio.gather(*expiries, return_exceptions=True)
    if preparations:
        await asyncio.gather(*preparations, return_exceptions=True)
    if finalizers:
        _, pending = await asyncio.wait(finalizers, timeout=timeout)
        for session in sessions:
            if session.finalization in pending and session.subphase != "cleanup":
                session.finalization.cancel()
        await asyncio.gather(*finalizers, return_exceptions=True)
    # Includes provisioned sessions whose agent disconnected or died before verification. Their attempt was in flight.
    for session in sessions:
        if session.phase != "closed":
            interrupted(session, "resources_shutdown")
            await cleanup(session)
