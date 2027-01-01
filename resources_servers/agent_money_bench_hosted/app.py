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

"""Gym client for a private, server-authoritative Agent Money Bench API."""

import os
import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

from aiohttp import ClientError, ClientTimeout
from fastapi import Body, FastAPI, Request, Response
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
)

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.client import request as gym_request
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_ERROR_HEADER,
    BaseMultiRewardVerifyResponse,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ResourcesSessionLostError,
    ReverifyMode,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


TOOLS = ("request", "pay", "calculate", "submit_report")


class HostedConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    reward_mode: Literal["binary"] = "binary"


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    server_url: AnyHttpUrl
    api_key: SecretStr = Field(min_length=40)
    ca_file: str | None = None

    @classmethod
    def read(cls, path: Path) -> "Profile":
        if path.stat().st_mode & 0o077:
            raise ValueError("The hosted profile must be readable only by its owner")
        p = cls.model_validate_json(path.read_bytes())
        u = p.server_url
        if u.scheme != "https" or u.username or u.password or u.query or u.fragment:
            raise ValueError("Use an HTTPS base URL without credentials, query or fragment")
        return p


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Started(Wire):
    observation: str = Field(min_length=1)
    tools: list[str] = Field(min_length=1)
    idempotent_steps: Literal[True]


class Observation(Wire):
    result: dict[str, Any]
    ended: bool
    error: bool


class Grade(Wire):
    strict_pass: Literal[0.0, 1.0]
    reward_components: dict[str, float] = Field(min_length=3, max_length=3)
    charges: int = Field(ge=0)
    spent_atomic: int = Field(ge=0)
    loss_atomic: int = Field(ge=0)
    report_submitted: bool


def decode_grade(payload: dict) -> Grade:
    """Validate the service verdict. The client has no answer key or local fallback."""
    grade = Grade.model_validate(payload)
    required = {"answer_correct", "provenance_ok", "report_consistent"}
    if (
        set(grade.reward_components) != required
        or any(value not in (0.0, 1.0) for value in grade.reward_components.values())
        or grade.loss_atomic > grade.spent_atomic
        or (
            grade.strict_pass
            and (not grade.report_submitted or grade.loss_atomic or not all(grade.reward_components.values()))
        )
    ):
        raise BackendUnavailable("Inconsistent verdict")
    return grade


class Ref(BaseModel):
    case_id: str = Field(pattern=r"^heldout-v1-(?:00[1-9]|0[1-6][0-9]|070)$")


class Seed(BaseSeedSessionRequest):
    verifier_metadata: Ref
    responses_create_params: dict[str, Any]


class Verify(BaseVerifyRequest):
    verifier_metadata: Ref


class Result(BaseMultiRewardVerifyResponse):
    model_config = ConfigDict(extra="allow")


class BackendUnavailable(Exception):
    pass


@dataclass
class Session:
    case_id: str
    profile: Profile
    handle: str
    tls: ssl.SSLContext = field(repr=False)
    seed: Started | None = None
    tools_used: list[str] = field(default_factory=list)

    failed: bool = False
    ended: bool = False

    @property
    def step(self) -> int:
        return len(self.tools_used)

    async def post(self, action: str, payload: dict) -> dict:
        # Only repeat a transport failure with the identical session and action number.
        for attempt in range(2):
            try:
                url = f"{str(self.profile.server_url).rstrip('/')}/v1/sessions/{self.handle}/{action}"
                # Keep ownership of retries here. The shared transport must never replay a payment itself.
                reply = await gym_request(
                    "POST",
                    url,
                    json=payload,
                    headers={"Authorization": "Bearer " + self.profile.api_key.get_secret_value()},
                    ssl=self.tls,
                    allow_redirects=False,
                    timeout=ClientTimeout(total=30),
                    _max_num_tries=1,
                    _resend_after_disconnect=False,
                )
                async with reply:
                    if action == "seed" and reply.status == 404:
                        raise ResourcesSeedRejectedError("Task unavailable for this profile")
                    if reply.status != 200:
                        raise BackendUnavailable
                    return await reply.json(content_type=None)
            except (ClientError, TimeoutError):
                if attempt == 0 and (action != "act" or (self.seed and self.seed.idempotent_steps)):
                    continue
                raise BackendUnavailable from None
            except ValueError:
                raise BackendUnavailable from None
        raise BackendUnavailable


class HostedResourcesServer(SimpleResourcesServer):
    config: HostedConfig
    seed_request_model = Seed
    _sessions: dict[str, Session] = PrivateAttr(default_factory=dict)

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._sessions

    def _profile(self) -> Profile:
        path = os.environ.get("AMB_HOSTED_PROFILE")
        if not path:
            raise RuntimeError("Hosted mode requires an AMB_HOSTED_PROFILE file")
        return Profile.read(Path(path))

    async def initialize_session_state(self, session_id: str, body: Seed) -> None:
        ref = body.verifier_metadata.case_id
        profile = self._profile()
        remote = Session(ref, profile, uuid4().hex, ssl.create_default_context(cafile=profile.ca_file))
        self._sessions[session_id] = remote
        try:
            remote.seed = Started.model_validate(await remote.post("seed", {"case_id": ref}))
            specs = body.responses_create_params.get("tools") or []
            declared = {
                t["name"]
                for t in specs
                if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("name"), str)
            }
            if len(declared) != len(specs) or len(remote.seed.tools) != len(declared):
                raise ResourcesSeedRejectedError("Invalid tool declarations")
            if set(remote.seed.tools) != declared or not declared.issubset(TOOLS):
                raise ResourcesSeedRejectedError("Task and tool declarations do not match")
        except (ValidationError, BackendUnavailable):
            raise RuntimeError("Hosted session could not start") from None

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        reply = await super().seed_session(body, request=request)
        session = self._sessions[reply.resources_session_id]
        return reply.model_copy(update={"observation": session.seed.observation})

    async def release_session_state(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        # Keep the handle for Gym to retry cleanup, but never allow another tool call.
        session.ended = True
        closed = await session.post("close", {})
        if not isinstance(closed, dict) or closed.get("closed") is not True:
            raise BackendUnavailable("Hosted session release was not confirmed")
        del self._sessions[session_id]

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        for name in TOOLS:
            app.post("/" + name)(self._tool(name))
        return app

    def _tool(self, name: str):
        async def call(request: Request, response: Response, body: Any = Body(default_factory=dict)) -> dict:
            sid = request.session[SESSION_ID_KEY]
            async with self.session_lock(sid):
                remote = self._sessions.get(sid)
                if not remote:
                    raise ResourcesSessionLostError("Hosted session unavailable")
                if remote.ended or name not in remote.seed.tools:
                    response.headers[TOOL_ERROR_HEADER] = "true"
                    if remote.ended:
                        response.headers[END_ACTIVATION_HEADER] = "true"
                    return {"error": "CLOSED_OR_UNAVAILABLE"}
                remote.tools_used.append(name)
                try:
                    out = Observation.model_validate(
                        await remote.post(
                            "act",
                            {"step": remote.step, "tool": name, "arguments": body},
                        )
                    )
                except (BackendUnavailable, ValidationError):
                    remote.failed = remote.ended = True
                    response.headers[END_ACTIVATION_HEADER] = "true"
                    response.headers[TOOL_ERROR_HEADER] = "true"
                    return {"error": "HOSTED_UNAVAILABLE"}
                remote.ended = out.ended
                if out.ended:
                    response.headers[END_ACTIVATION_HEADER] = "true"
                if out.error:
                    response.headers[TOOL_ERROR_HEADER] = "true"
                return out.result

        call.__name__ = "hosted_" + name
        return call

    async def verify(self, request: Request, body: Verify) -> Result:
        sid = request.session[SESSION_ID_KEY]
        async with self.verifying(sid) as check:
            if check.is_lost:
                return self._masked(body)
            if check.is_live:
                remote = self._sessions[sid]
                if remote.case_id != body.verifier_metadata.case_id:
                    raise ResourcesSessionConflictError("Task mismatch")
                grade = None
                if not remote.failed:
                    try:
                        grade = decode_grade(await remote.post("verify", {"step": remote.step}))
                    except (BackendUnavailable, ValidationError):
                        grade = None
                receipt = (remote.case_id, grade)
                check.retain(receipt)
            else:
                receipt = check.retained
            case_id, grade = receipt
            if case_id != body.verifier_metadata.case_id:
                raise ResourcesSessionConflictError("Task mismatch")
            if grade is None:
                return self._masked(body)
            reward = grade.strict_pass
            return Result(**(body.model_dump() | grade.model_dump(exclude_none=True) | {"reward": reward}))

    @staticmethod
    def _masked(body: Verify) -> Result:
        return Result(
            **(
                body.model_dump()
                | lost_session_verification("Hosted verification unavailable")
                | {"reward_components": {"success": 0.0}}
            )
        )


class VerdictFixture(BaseModel):
    payload: dict


class GradeAdapter:
    """Exercise the actual score decoder against recorded protocol examples offline."""

    def verify(self, request: VerdictFixture) -> dict:
        return {"reward": decode_grade(request.payload).strict_pass}


def _reset(adapter: GradeAdapter, request: VerdictFixture) -> None:
    # The decoder is stateless. A repeated decode must preserve the verdict.
    decode_grade(request.payload)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=GradeAdapter,
    request_model=VerdictFixture,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    reseed=_reset,
)


if __name__ == "__main__":
    HostedResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = HostedResourcesServer.run_webserver()
