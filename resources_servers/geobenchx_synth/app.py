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

"""NemoGym resources server for synthetic GeoBenchX-style tasks with outcome rewards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.verification import VerifierFixture
from resources_servers.geobenchx.catalog import TOOL_DEFINITIONS
from resources_servers.geobenchx.upstream_backend import UpstreamToolPool
from resources_servers.geobenchx_synth.catalog import UNUSED_TOOLS, offered_states
from resources_servers.geobenchx_synth.scoring import score
from resources_servers.geobenchx_synth.sql_tool import SQL_TOOL_NAME, SqlSandbox, StateDatabases
from resources_servers.geobenchx_synth.task_data import TaskData


WORKER_SCRIPT = Path(__file__).with_name("synth_worker.py")
UNSCORED = {"answer": None, "rejected": False, "tool_calls": 0}


def lost_in_trajectory(output: list[Any]) -> bool:
    """True when a tool output carries the 404 body raised by ResourcesSessionLostError."""
    for item in output:
        payload = item if isinstance(item, dict) else item.model_dump()
        if payload.get("type") != "function_call_output":
            continue
        raw = payload.get("output")
        if not isinstance(raw, str):
            continue
        try:
            body = json.loads(raw)
        except ValueError:
            continue
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, dict) and detail.get("failure_kind") == "session_lost":
            return True
    return False


class GeoBenchXSynthResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    upstream_python: str
    upstream_src: str
    geo_data_path: str
    scratch_path: str
    num_tool_workers: int = 16
    tool_timeout_s: float = 300.0
    max_sessions_per_worker: int = 64
    tool_startup_timeout_s: float = 60.0
    session_idle_ttl_s: float = 3600.0
    # run_sql: the output of prepare/build_sql.py. Unset, run_sql reports that no database is available.
    sql_data_path: str | None = None
    # Per-state DuckDB files are built here on first use (default: <scratch_path>/sql).
    sql_db_path: str | None = None
    # DuckDB extension directory holding the spatial extension (default: DuckDB's own).
    sql_extension_dir: str | None = None
    sql_timeout_s: float = 60.0
    sql_max_rows: int = 50


class GeoBenchXSynthVerifyRequest(TaskData, BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class GeoBenchXSynthVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    answer: float | None
    rejected: bool
    tool_calls: int


class ToolBody(BaseModel):
    model_config = ConfigDict(extra="allow")


class GeoBenchXSynthVerifier:
    """Stateless verifier used by VERIFIER_FIXTURE without starting the tool pool."""

    async def verify(self, body: GeoBenchXSynthVerifyRequest) -> GeoBenchXSynthVerifyResponse:
        scored = score(body.model_dump(), body.response.output)
        return GeoBenchXSynthVerifyResponse(**body.model_dump(), **scored)


class GeoBenchXSynthResourcesServer(SimpleResourcesServer):
    ray_enabled = False
    config: GeoBenchXSynthResourcesServerConfig
    _pool: UpstreamToolPool | None = PrivateAttr(default=None)
    _sql: SqlSandbox | None = PrivateAttr(default=None)
    _entries: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _live_sessions: set[str] = PrivateAttr(default_factory=set)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        c = self.config
        catalog = Path(c.geo_data_path) / "catalog.json"
        if not catalog.is_file():
            raise FileNotFoundError(
                f"no catalog.json in geo_data_path {c.geo_data_path}; run prepare/build_catalog.py"
            )
        self._pool = UpstreamToolPool(
            python=c.upstream_python,
            upstream_src=c.upstream_src,
            stat_data_path=c.geo_data_path,
            geo_data_path=c.geo_data_path,
            scratch_path=c.scratch_path,
            num_workers=c.num_tool_workers,
            tool_timeout_s=c.tool_timeout_s,
            max_sessions_per_worker=c.max_sessions_per_worker,
            startup_timeout_s=c.tool_startup_timeout_s,
            session_idle_ttl_s=c.session_idle_ttl_s,
            worker_script=WORKER_SCRIPT,
        )
        self._entries = json.loads(catalog.read_text())
        if c.sql_data_path:
            databases = StateDatabases(
                c.sql_data_path, c.sql_db_path or str(Path(c.scratch_path) / "sql"), c.sql_extension_dir
            )
            databases.connect().close()
            self._sql = SqlSandbox(databases, timeout_s=c.sql_timeout_s, max_rows=c.sql_max_rows)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        for name in TOOL_DEFINITIONS:
            if name not in UNUSED_TOOLS:
                app.post(f"/{name}")(self._handler(name))
        app.post(f"/{SQL_TOOL_NAME}")(self.run_sql)
        app.router.add_event_handler("startup", self._pool.start)
        app.router.add_event_handler("shutdown", self._pool.close)
        if self._sql:
            app.router.add_event_handler("shutdown", self._sql.close)
        return app

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._live_sessions

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        reset = await self._pool.reset(session_id)
        if not reset.get("ok"):
            raise RuntimeError(f"GeoBenchX tool worker refused the session: {reset.get('result')}")
        task = body.model_extra or {}
        tools = (task.get("responses_create_params") or {}).get("tools") or []
        if any(tool.get("name") == SQL_TOOL_NAME for tool in tools):
            states = offered_states(task.get("state", ""), task.get("split", ""), self._entries)
            built = self._sql.databases.by_state if self._sql else {}
            if not states or any(state not in built for state in states):
                raise ValueError(
                    f"task {task.get('task_id')} offers {SQL_TOOL_NAME} for {states}, but sql_data_path has "
                    f"tables for {sorted(built)}; run prepare/build_sql.py and set sql_data_path"
                )
            await asyncio.to_thread(self._sql.reset, session_id, states)
        self._live_sessions.add(session_id)

    async def release_session_state(self, session_id: str) -> None:
        released = await self._pool.release(session_id)
        if not released.get("ok"):
            raise RuntimeError(f"GeoBenchX tool worker did not release the session: {released.get('result')}")
        if self._sql:
            await asyncio.to_thread(self._sql.release, session_id)
        self._live_sessions.discard(session_id)

    async def run_sql(self, request: Request, body: ToolBody) -> dict[str, Any]:
        if self._sql is None:
            return {"result": "Error: no spatial database is available for this task"}
        session_id = request.session.get(SESSION_ID_KEY, "")
        query = (body.model_extra or {}).get("query", "")
        return {"result": await asyncio.to_thread(self._sql.run, session_id, str(query))}

    def _handler(self, tool_name: str):
        async def handler(request: Request, body: ToolBody) -> dict[str, Any]:
            session_id = request.session.get(SESSION_ID_KEY, "")
            out = await self._pool.call(session_id, tool_name, body.model_dump(exclude_none=True))
            result = str(out.get("result", ""))
            if out.get("lost_state"):
                # After a rollout's own timeout or crash, re-seed it so the rollout stays scored.
                if "timed out" in result or "crashed" in result:
                    if session_id:
                        await self._pool.reset(session_id)
                    return {"result": result}
                # State lost through another rollout or eviction: answer 404 so verify() masks the sample.
                raise ResourcesSessionLostError(result)
            if "failed to start" in result:
                raise ResourcesSessionLostError(result)
            return {"result": result}

        handler.__name__ = f"handle_{tool_name}"
        return handler

    async def verify(self, request: Request, body: GeoBenchXSynthVerifyRequest) -> GeoBenchXSynthVerifyResponse:
        # Scoring reads only the trajectory, so a verify with no seed (a reverify) still scores.
        async with self.verifying(request.session.get(SESSION_ID_KEY, ""), allow_missing=True) as verification:
            if verification.is_lost:
                fields = body.model_dump() | UNSCORED | lost_session_verification("geobenchx_synth session is closed")
                return GeoBenchXSynthVerifyResponse(**fields)
            if lost_in_trajectory(body.response.output):
                fields = (
                    body.model_dump() | UNSCORED | lost_session_verification("geobenchx_synth session lost tool state")
                )
                return GeoBenchXSynthVerifyResponse(**fields)
            verification.retain(None)
            return GeoBenchXSynthVerifyResponse(**body.model_dump(), **score(body.model_dump(), body.response.output))


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=GeoBenchXSynthVerifier,
    request_model=GeoBenchXSynthVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    GeoBenchXSynthResourcesServer.run_webserver()
