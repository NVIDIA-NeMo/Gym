# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bridge Gym model calls to the original VS-Bench reasoning agent.

The author's MIT-licensed code is invoked from a separate pinned checkout,
https://github.com/zelaix/VS-Bench at 2c3531cdf91d1b620b4a9015126a242eb305a4d0.
The resources server grades evidence from the reasoning and perception harnesses.
"""

import asyncio
from typing import Any

from aiohttp import ClientError
from fastapi import Body, Request
from pydantic import PrivateAttr

from benchmarks.vs_bench.author_transport import model_request
from benchmarks.vs_bench.prepare import AUTHOR_REVISION, DATASET_REVISION, GAMES
from benchmarks.vs_bench.sandbox_transport import sandbox_author_process
from benchmarks.vs_bench.session import ReferenceContext, VSBenchSessionAgent, with_evidence
from nemo_gym.agents import BaseResponsesAPIAgentConfig
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming, accumulate_response_usage
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class VSBenchAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    resources_server: ResourcesServerRef | None = None
    author_root: str
    author_python: str
    author_source_variant: str = "upstream"
    reasoning_model: bool = True
    temperature: float = 1.0
    max_response_tokens: int
    max_reasoning_tokens: int
    max_errors: int = 20
    max_author_processes: int = 32
    child_message_timeout_seconds: float = 600


class VSBenchReferenceAgent(VSBenchSessionAgent):
    config: VSBenchAgentConfig
    agent_context_model = ReferenceContext
    _author_processes: asyncio.Semaphore = PrivateAttr()
    _author_source_variant: str = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._author_source_variant = self.config.author_source_variant
        if (
            min(
                self.config.max_author_processes,
                self.config.max_errors,
                self.config.max_response_tokens,
                self.config.max_reasoning_tokens,
            )
            < 1
        ):
            raise ValueError("Process concurrency, token limits and author attempt limit must be positive")
        self._author_processes = asyncio.Semaphore(self.config.max_author_processes)

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        meta = self.session_context(request).model_dump(exclude_none=True)
        if (
            (meta.get("author_revision"), meta.get("dataset_revision"))
            != (
                AUTHOR_REVISION,
                DATASET_REVISION,
            )
            or meta.get("game") not in GAMES
            or meta.get("track") not in ("reasoning", "perception")
        ):
            raise ValueError("Wrong benchmark track or pinned source")
        source_prompt = dict(meta["source_prompt_text"])
        payload = body.model_dump(mode="json", exclude_none=True)
        images = []
        for message in payload["input"]:
            for part in message["content"]:
                if part["type"] == "input_image":
                    url = part["image_url"]
                    prefix = "data:image/png;base64,"
                    if not isinstance(url, str) or not url.startswith(prefix):
                        raise ValueError("Expected pinned dataset's embedded image")
                    images.append(url[len(prefix) :])
        if not images:
            raise ValueError("Source image missing")
        source_prompt["image_path"] = images
        task = {
            "game": meta["game"],
            "track": meta["track"],
            "reasoning_model": self.config.reasoning_model,
            "temperature": self.config.temperature,
            "max_response_tokens": self.config.max_response_tokens,
            "max_reasoning_tokens": self.config.max_reasoning_tokens,
            "max_errors": self.config.max_errors,
            "dataset_row": {"prompt": source_prompt},
        }
        if meta["track"] == "reasoning":
            task["dataset_row"]["next_legal_actions"] = meta["next_legal_actions"]
        async with (
            self._author_processes,
            await self.borrow_task_sandbox(request) as sandbox,
            sandbox_author_process(
                sandbox,
                timeout=21600,
                python=self.config.author_python,
                root=self.config.author_root,
                worker="reference_reasoning_agent.py",
            ) as process,
        ):
            last_response = None
            total_usage = None
            usage_complete = True
            cookies = request.cookies
            await process.send(task)
            while True:
                frame = await asyncio.wait_for(process.receive(), self.config.child_message_timeout_seconds)
                if frame["type"] == "complete":
                    break
                if frame["type"] != "model_request":
                    raise RuntimeError(f"Author process failed: {frame.get('error_type', 'invalid frame')}")
                author_call = frame["request"]
                model_call = model_request(payload, author_call)
                try:
                    reply = await self.server_client.post(
                        server_name=self.config.model_server.name,
                        url_path=self.url_path_for_request("/v1/responses", request),
                        json=NeMoGymResponseCreateParamsNonStreaming.model_validate(model_call),
                        cookies=cookies,
                    )
                    await raise_for_status(reply)
                    last_response = NeMoGymResponse.model_validate(await get_response_json(reply))
                    cookies = reply.cookies
                except (ClientError, asyncio.TimeoutError):
                    usage_complete = False
                    await process.send({"type": "model_error"})
                    continue
                if last_response.status == "incomplete":
                    details = last_response.incomplete_details
                    if details is None or details.reason != "max_output_tokens":
                        raise RuntimeError("Unknown incomplete model response")
                    finish_reason = "length"
                elif last_response.status in (None, "completed"):
                    finish_reason = "stop"
                else:
                    raise RuntimeError("Model response did not complete")
                usage = last_response.usage
                usage_complete &= usage is not None
                total_usage = accumulate_response_usage(total_usage, usage)
                await process.send(
                    {
                        "type": "model_response",
                        "finish_reason": finish_reason,
                        "content": last_response.output_text,
                        "prompt_tokens": usage.input_tokens if usage else None,
                        "completion_tokens": usage.output_tokens if usage else None,
                    },
                )
            if (
                await process.wait() != 0
                or last_response is None
                or (frame["exhausted"] and frame["transport_errors"])
            ):
                raise RuntimeError("Author agent did not complete a model call")
            return with_evidence(
                last_response.model_copy(update={"usage": total_usage if usage_complete else None}),
                action=frame.get("action"),
                author_answer=frame.get("answer"),
                author_model_calls=frame["model_calls"],
                author_worker_sandbox_id=sandbox.sandbox_id,
                author_exception_types=frame["exception_types"],
                author_source_variant=self._author_source_variant,
            )


if __name__ == "__main__":
    VSBenchReferenceAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = VSBenchReferenceAgent.run_webserver()
