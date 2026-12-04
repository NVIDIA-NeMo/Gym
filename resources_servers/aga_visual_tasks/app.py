# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lend the original AGA task its image workspace and grade the final answer with the original graders."""

import asyncio
import hashlib
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar

from fastapi import Request
from pydantic import ConfigDict, Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY, get_response_json, raise_for_status
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ReverifyMode,
    SandboxGroupSpec,
    SimpleResourcesServer,
    WorkspaceInputs,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.aga_visual_tasks.final_answer import final_answer


class Config(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    image_root: str
    resources_server_by_agent: dict[str, str]


class Seed(BaseSeedSessionRequest):
    source_images: dict[str, str] = Field(default_factory=dict, description="Original /images path to SHA256")


class Verify(BaseVerifyRequest):
    # This bridge delegates to different original typed graders. Preserve their
    # private inputs and optional selectors without inventing shared defaults.
    model_config = ConfigDict(extra="allow")

    image_tools_base_agent_ref: dict[str, str]


class Result(BaseVerifyResponse):
    pass


def scoring_body_for(body: Verify) -> dict[str, Any]:
    """The request the original grader scores: the saved native response is kept, only its scored text is extracted."""
    scoring_body = body.model_dump(mode="json")
    # Exactly the original scoring-only extraction; never replace the saved native response.
    scoring_body["response"]["output"] = [
        {
            "type": "message",
            "id": "final",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "annotations": [],
                    "text": final_answer(scoring_body["response"]["output"], strip_reasoning=True),
                }
            ],
        }
    ]
    return scoring_body


class ResourcesServer(SimpleResourcesServer):
    config: Config
    seed_request_model = Seed
    _inputs: dict[str, WorkspaceInputs] = PrivateAttr(default_factory=dict)

    def has_session_state(self, session_id: str) -> bool:
        return session_id in self._inputs

    def _read_images(self, body: Seed) -> dict[str, bytes]:
        root = Path(self.config.image_root).resolve()
        files = {}
        for destination, digest in body.source_images.items():
            relative = PurePosixPath(destination).relative_to("/images")
            if not relative.parts or ".." in relative.parts:
                raise ValueError("Image path escapes the original image root")
            source = (root / str(relative)).resolve()
            if not source.is_relative_to(root):
                raise ValueError("Image path escapes the original image root")
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Original AGA image identity mismatch")
            files[destination] = data
        return files

    async def initialize_session_state(self, session_id: str, body: Seed) -> None:
        self._inputs[session_id] = WorkspaceInputs(await asyncio.to_thread(self._read_images, body))

    async def release_session_state(self, session_id: str) -> None:
        self._inputs.pop(session_id, None)

    def sandbox_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec:
        return SandboxGroupSpec(rebind_on_restore=True)

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        return await super().seed_session(body, request=request)

    async def prepare_sandbox(self, body: ResourcesPrepareSandboxRequest) -> None:
        session_id = body.resources_session_id
        async with self.session_lock(session_id):
            if session_id not in self._inputs or self.session_identity(session_id) != (body.episode_id, body.task_id):
                raise ResourcesSessionConflictError("No matching AGA image session")
            await self._inputs[session_id].prepare(body.sandbox_access, restored=body.restored)

    async def verify(self, request: Request, body: Verify) -> Result:
        async with self.verifying(request.session[SESSION_ID_KEY], allow_missing=True) as verification:
            if verification.is_lost:
                return Result(**(body.model_dump() | lost_session_verification("AGA session closed")))
            # All scoring inputs are retained in this request; no mutable policy files are graded.
            verification.retain(None)
            try:
                resource = self.config.resources_server_by_agent[body.image_tools_base_agent_ref["name"]]
                scoring_body = scoring_body_for(body)
                reply = await self.server_client.post(server_name=resource, url_path="/verify", json=scoring_body)
                await raise_for_status(reply)
                scored = await get_response_json(reply)
                if scored.get("mask_sample"):
                    return Result(
                        **(
                            body.model_dump()
                            | {
                                "reward": 0.0,
                                "mask_sample": True,
                                "failure_kind": "verifier_error",
                                "failure_reason": "Original base verifier was inconclusive",
                            }
                        )
                    )
                return Result(**(body.model_dump() | {"reward": float(scored["reward"])}))
            except Exception as error:
                return Result(
                    **(
                        body.model_dump()
                        | {
                            "reward": 0.0,
                            "mask_sample": True,
                            "failure_kind": "verifier_error",
                            "failure_reason": "AGA verification failed: " + type(error).__name__,
                        }
                    )
                )


def __getattr__(name: str) -> Any:
    # The offline verifier fixture imports the three original graders, so it loads only when the catalog asks for it
    # and a serving process does not pay for it.
    if name == "VERIFIER_FIXTURE":
        from resources_servers.aga_visual_tasks.verifier_fixture import VERIFIER_FIXTURE

        return VERIFIER_FIXTURE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ResourcesServer.run_webserver()
