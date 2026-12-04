# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility environment server for agent servers that still own their episode through `/run`.

`single_agent_turn_legacy` translates a legacy row for a migrated pairing. This one translates nothing:
it relays `/run` to an agent that has not been migrated, so the agent's own contract still applies.
"""

import asyncio
import json
import warnings
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any, ClassVar
from uuid import uuid4

import anyio
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ConfigDict, PositiveFloat, PositiveInt, model_validator
from typing_extensions import Self

from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import AgentServerRef, AggregateMetrics, AggregateMetricsRequest, ResourcesServerRef
from nemo_gym.core import (
    BaseEpisodeRequest,
    BaseEpisodeResponse,
    FailureReportRow,
    NgFailureEvent,
    reply_failure_report,
)
from nemo_gym.sandbox import SandboxAccess
from nemo_gym.server_runtime import (
    ATTEMPT_SANDBOX_BLOCKS,
    NG_SANDBOX_ACCESS_KEY,
    AttemptSandboxEnvironmentServerConfig,
    BaseEnvironmentServer,
    CleanupContext,
    ResourcesCloseSessionRequest,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


_UNUSED_LIMITS = frozenset(
    {
        "max_concurrent_episodes",
        "queue_timeout_seconds",
        "cleanup_timeout_seconds",
    }
)

# Headers that describe a connection or a body, not the payload. Each hop frames its own, and
# `cookie` is carried separately so aiohttp does not send it twice.
_SKIPPED_HEADERS = frozenset(
    {
        "connection",
        "content-encoding",
        "content-length",
        "cookie",
        "host",
        "keep-alive",
        "transfer-encoding",
        "upgrade",
    }
)


def _relayed_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(name, value) for name, value in headers if name.lower() not in _SKIPPED_HEADERS]


class LegacyAgentEnvironmentServerConfig(AttemptSandboxEnvironmentServerConfig):
    """Bind one agent server."""

    model_config = ConfigDict(extra="forbid")

    sandbox_row_option_keys: tuple[str, ...] = ()
    agent_server: AgentServerRef | None = None
    resources_server: ResourcesServerRef | None = None

    # The episode deadline bounds the relayed `/run` call, six hours by default like the other Environment Servers.
    # `null` removes it, leaving the agent's own limits as the only ones. A relay enforces none of the other limits.
    # They carry defaults only because the base declares them, so configs need not repeat values that do nothing.
    max_concurrent_episodes: PositiveInt | None = None
    queue_timeout_seconds: PositiveFloat | None = None
    default_episode_timeout_seconds: PositiveFloat | None = 21600
    cleanup_timeout_seconds: PositiveFloat = 180

    @model_validator(mode="after")
    def warn_on_unused_limits(self) -> Self:
        if self.agent_server is None and (self.resources_server is None or self.sandbox_config is None):
            raise ValueError("A reference-solution deployment requires resources_server and sandbox_config")
        if self.checkpoint_workspace or self.verifier_sandbox is not None:
            raise ValueError("A legacy relay supports one restart-only agent workspace")
        set_limits = sorted(_UNUSED_LIMITS & self.model_fields_set)
        if set_limits:
            warnings.warn(
                f"{self.name} sets {', '.join(set_limits)}, which a relay does not enforce. "
                "This parameter has no effect.",
                stacklevel=2,
            )
        return self


class LegacyAgentEnvironmentServer(BaseEnvironmentServer):
    """Relay `/run` to one agent server without reading either side's contract."""

    config: LegacyAgentEnvironmentServerConfig
    lends_sandboxes: ClassVar[bool] = True
    owned_sandbox_blocks: ClassVar[Mapping[str, str]] = ATTEMPT_SANDBOX_BLOCKS

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        app.post("/run")(self.run_legacy)
        if self.config.agent_server is None:
            app.post("/reverify")(self.run_legacy)
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        return app

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Forward to the agent server, which aggregates its own rollouts today."""
        target = self.config.agent_server or self.config.resources_server
        assert target is not None
        response = await self.server_client.post(
            server_name=target.name,
            url_path="/aggregate_metrics",
            json=body,
        )
        await raise_for_status(response)
        return AggregateMetrics.model_validate(await get_response_json(response))

    async def run(self, request: BaseEpisodeRequest[Any], cleanup: CleanupContext) -> BaseEpisodeResponse[Any]:
        raise RuntimeError(
            "legacy_agent relays /run to its agent server and has no typed episode protocol. "
            "Reaching this means /run was bound to the base lifecycle instead of run_legacy."
        )

    @asynccontextmanager
    async def _run_payload(
        self, data: bytes, cookies: Mapping[str, str]
    ) -> AsyncIterator[tuple[bytes, Mapping[str, str]]]:
        """Lend one workspace to a configured relay for the lifetime of the downstream run."""
        if self.config.sandbox_config is None:
            yield data, cookies
            return
        try:
            row = json.loads(data)
        except (ValueError, UnicodeDecodeError) as error:
            raise HTTPException(422, "Expected a JSON task row") from error
        if not isinstance(row, dict) or NG_SANDBOX_ACCESS_KEY in row:
            raise HTTPException(422, "Expected a task row without a caller-supplied workspace grant")
        row_options = row.pop("sandbox_provider_options", {})
        if not isinstance(row_options, dict):
            raise HTTPException(422, "sandbox_provider_options must be an object")
        if disallowed := sorted(set(row_options) - set(self.config.sandbox_row_option_keys)):
            raise HTTPException(
                422, f"sandbox_provider_options {disallowed} are not listed in sandbox_row_option_keys"
            )
        if "network_policy" in row_options and self.config.sandbox_config.network != "inherit":
            raise HTTPException(
                422, "sandbox_provider_options.network_policy cannot override restricted network access"
            )
        key = f"legacy-{uuid4().hex}"
        episode = BaseEpisodeRequest[Any].model_validate(
            {
                "episode_id": {"rollout_id": key},
                "task": {
                    "task_id": {"taskset": self.config.name, "task_id": str(row.get("task_id", key))},
                    "task_input": row,
                },
            }
        )
        resource = self.config.resources_server
        seed_request = ResourcesSeedSessionRequest(
            resources_session_id=key,
            episode_id=episode.episode_id,
            task_id=episode.task.task_id,
            task_data=row,
            responses_create_params=row.get("responses_create_params"),
        )
        seed = ResourcesSeedSessionResponse(resources_session_id=key)
        downstream_cookies = dict(cookies)

        async def prepare(access: SandboxAccess) -> None:
            assert resource is not None
            response = await self.server_client.post(
                server_name=resource.name,
                url_path="/prepare_sandbox",
                cookies=downstream_cookies,
                json=ResourcesPrepareSandboxRequest(
                    **seed_request.model_dump(exclude={"responses_create_params"}), sandbox_access=access
                ).model_dump(mode="json"),
            )
            await raise_for_status(response)

        try:
            if resource is not None:
                reply = await self.server_client.post(
                    server_name=resource.name,
                    url_path="/seed_session",
                    cookies=downstream_cookies,
                    json=seed_request.model_dump(mode="json"),
                )
                await raise_for_status(reply)
                seed = ResourcesSeedSessionResponse.model_validate(await get_response_json(reply))
                if seed.resources_session_id != key or seed.verifier_mode == "separate":
                    raise HTTPException(
                        422, "The relay requires the matching task session with shared or host grading"
                    )
                private = seed.sandbox_group is not None and seed.sandbox_group.verifier_only
                if private != (self.config.agent_server is None):
                    raise HTTPException(
                        422, "A reference solution requires a private workspace and a grader-only environment"
                    )
                downstream_cookies.update({k: getattr(v, "value", v) for k, v in reply.cookies.items()})
            if row_options and (seed.sandbox_group is not None or seed.sandbox_access is not None):
                raise HTTPException(422, "sandbox_provider_options cannot apply to a seed-supplied sandbox")
            _, grant = await self.seed_attempt_sandbox(
                episode,
                key=key,
                lent=seed.sandbox_access,
                group=seed.sandbox_group,
                verifier_mode=seed.verifier_mode,
                prepare=prepare if resource else None,
                provider_options=row_options,
            )
            if grant is not None:
                row[NG_SANDBOX_ACCESS_KEY] = grant.model_dump(mode="json")
            yield json.dumps(row).encode(), downstream_cookies
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    if resource is not None:
                        close = await self.server_client.post(
                            server_name=resource.name,
                            url_path="/close_session",
                            cookies=downstream_cookies,
                            json=ResourcesCloseSessionRequest(
                                resources_session_id=key, episode_id=episode.episode_id
                            ).model_dump(mode="json"),
                        )
                        await raise_for_status(close)
                finally:
                    await self.stop_attempt_sandbox(key)

    async def run_legacy(self, request: Request) -> Response:
        """Relay one rollout-collection `/run` call to the agent server, and its answer back.

        This is an opaque relay that connects unmigrated agent servers to the
        new environment server infrastructure. An episode that outlives ``default_episode_timeout_seconds``
        ends as the same retryable failure ``single_agent_turn_legacy`` returns when its deadline fires.
        """
        data = await request.body()
        deadline = asyncio.timeout(self.config.default_episode_timeout_seconds)
        try:
            async with deadline, self._run_payload(data, request.cookies) as (payload, cookies):
                target = self.config.agent_server or self.config.resources_server
                assert target is not None
                upstream = await self.server_client.post(
                    server_name=target.name,
                    url_path="/run" if self.config.agent_server is not None else "/verify",
                    data=payload,
                    headers=dict(_relayed_headers(request.headers.items())),
                    cookies=cookies,
                )
                body = await upstream.read()
        except TimeoutError as error:
            if not deadline.expired():
                raise
            failure = NgFailureEvent(
                boundary="environment",
                failure_kind="environment_server_failed",
                failure_reason="Episode timed out",
                operation="episode.deadline",
            )
            failure.__cause__ = error
            report = reply_failure_report(failure)
            return JSONResponse(
                {
                    **FailureReportRow.fields(report),
                    "_ng_failure_class": "environment_server_failed",
                    "_ng_failure_terminal": False,
                    "_ng_failure_message": "Episode timed out",
                    "_ng_failure_stage": None,
                    **({"agent_ref": {"name": self.config.agent_server.name}} if self.config.agent_server else {}),
                }
            )
        response = Response(content=body, status_code=upstream.status)
        # raw_headers rather than `headers=`, so repeated fields such as Set-Cookie survive.
        response.raw_headers = [
            (name.lower().encode("latin-1"), value.encode("latin-1"))
            for name, value in _relayed_headers(upstream.headers.items())
        ]
        response.raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))
        return response


if __name__ == "__main__":
    LegacyAgentEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = LegacyAgentEnvironmentServer.run_webserver()  # noqa: F401
