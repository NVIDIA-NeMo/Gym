# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gym model transport for the author's original VS-Bench gameplay runner.

External source: https://github.com/zelaix/VS-Bench, MIT, revision
2c3531cdf91d1b620b4a9015126a242eb305a4d0. The runner and game code are
executed from a separately verified source export. The adapter reports raw
returns and approximate normalized scores using rounded paper anchors.
"""

import asyncio
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiohttp import ClientError
from fastapi import Body, Request
from pydantic import PrivateAttr

from benchmarks.vs_bench.author_transport import model_request
from benchmarks.vs_bench.paper_gameplay_schedule import paper_competitive_episodes
from benchmarks.vs_bench.prepare import AUTHOR_REVISION, GAMES
from benchmarks.vs_bench.sandbox_transport import sandbox_author_process
from benchmarks.vs_bench.session import GameplayContext, VSBenchSessionAgent, with_evidence
from nemo_gym.agents import BaseResponsesAPIAgentConfig
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming, accumulate_response_usage
from nemo_gym.sandbox import download_dir
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class GameplayConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    resources_server: ResourcesServerRef
    author_root: str
    author_python: str
    episode_root: str
    reasoning_model: bool = True
    temperature: float = 1.0
    max_response_tokens: int
    max_reasoning_tokens: int
    max_author_processes: int = 4
    frame_timeout_seconds: float = 3600


class VSBenchGameplayAgent(VSBenchSessionAgent):
    config: GameplayConfig
    agent_context_model = GameplayContext
    _author_processes: asyncio.Semaphore = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        root = Path(self.config.episode_root)
        if not root.is_absolute() or not root.is_dir():
            raise ValueError("Provide an existing, explicitly placed gameplay artifact directory")
        if (
            min(self.config.max_response_tokens, self.config.max_reasoning_tokens, self.config.max_author_processes)
            < 1
        ):
            raise ValueError("Token and process limits must be positive")
        self._author_processes = asyncio.Semaphore(self.config.max_author_processes)

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        meta = self.session_context(request).model_dump(exclude_none=True)
        game = meta.get("game")
        if meta.get("track") != "gameplay" or meta.get("author_revision") != AUTHOR_REVISION or game not in GAMES:
            raise ValueError("Invalid author gameplay identity")
        episode = meta.get("paper_episode")
        if episode is not None:
            if meta.get("protocol") != "paper_competitive_v1" or game not in ("kuhn_poker", "breakthrough"):
                raise ValueError("Invalid paper episode protocol")
            allowed = {tuple(asdict(item).values()) for item in paper_competitive_episodes(game)}
            keys = ("game", "block", "index", "environment_seed", "model_seat")
            if set(episode) != set(keys) or tuple(episode[k] for k in keys) not in allowed:
                raise ValueError("Invalid paper episode identity")
        elif meta.get("protocol") == "paper_competitive_v1" and game in ("kuhn_poker", "breakthrough"):
            raise ValueError("Missing paper episode identity")
        episode_name = f"{game}-{uuid4().hex}"
        episode_dir = f"/tmp/{episode_name}"
        task = {
            "mode": "episode" if episode is not None else "suite",
            "paper_episode": episode,
            "game": game,
            "episode_id": 0,
            "episode_dir": episode_dir,
            "reasoning_model": self.config.reasoning_model,
            "temperature": self.config.temperature,
            "max_response_tokens": self.config.max_response_tokens,
            "max_reasoning_tokens": self.config.max_reasoning_tokens,
        }
        payload = body.model_dump(mode="json", exclude_none=True)
        async with (
            self._author_processes,
            await self.borrow_task_sandbox(request) as sandbox,
            sandbox_author_process(
                sandbox,
                timeout=21600,
                python=self.config.author_python,
                root=self.config.author_root,
                worker="reference_gameplay_agent.py",
            ) as process,
        ):
            writer_lock = asyncio.Lock()
            completed_calls = 0
            total_usage = None
            usage_complete = True

            async def route(frame):
                nonlocal completed_calls, total_usage, usage_complete
                author_call = frame["request"]
                params = model_request(payload, author_call)
                try:
                    reply = await self.server_client.post(
                        server_name=self.config.model_server.name,
                        url_path=self.url_path_for_request("/v1/responses", request),
                        json=NeMoGymResponseCreateParamsNonStreaming.model_validate(params),
                        cookies=request.cookies,
                    )
                    await raise_for_status(reply)
                    response = NeMoGymResponse.model_validate(await get_response_json(reply))
                    if (
                        response.status == "incomplete"
                        and response.incomplete_details
                        and response.incomplete_details.reason == "max_output_tokens"
                    ):
                        finish = "length"
                    elif response.status in (None, "completed"):
                        finish = "stop"
                    else:
                        raise ValueError("Unexpected policy response status")
                    completed_calls += 1
                    usage = response.usage
                    usage_complete = usage_complete and usage is not None
                    total_usage = accumulate_response_usage(total_usage, usage)
                    result = {
                        "type": "model_response",
                        "request_id": frame["request_id"],
                        "finish_reason": finish,
                        "content": response.output_text,
                        "prompt_tokens": usage.input_tokens if usage else None,
                        "completion_tokens": usage.output_tokens if usage else None,
                    }
                except (ClientError, asyncio.TimeoutError, ValueError):
                    result = {"type": "model_error", "request_id": frame["request_id"]}
                async with writer_lock:
                    await process.send(result)

            await process.send(task)
            async with asyncio.TaskGroup() as calls:
                while True:
                    frame = await asyncio.wait_for(process.receive(), self.config.frame_timeout_seconds)
                    if frame["type"] == "complete":
                        break
                    if frame["type"] != "model_request":
                        raise RuntimeError(
                            f"Original gameplay runner failed: {frame.get('error_type')}: {frame.get('message')}"
                        )
                    calls.create_task(route(frame))
            if await process.wait() != 0 or completed_calls == 0 or frame.get("transport_fallbacks", 0):
                raise RuntimeError("Gameplay run encountered a policy transport failure")
            returns, seats, steps = frame["returns"], frame["model_seats"], frame["steps"]
            if episode is not None:
                returns, steps = [returns], [steps]
            if not returns or not seats or len(returns) != len(steps):
                raise ValueError("Original runner did not return complete episode results")
            artifact = Path(self.config.episode_root) / episode_name
            source_path = Path(frame["source_results_path"]).relative_to(episode_dir)
            if ".." in source_path.parts:
                raise ValueError("Invalid author result path")
            await download_dir(sandbox, episode_dir, artifact)
            return with_evidence(
                NeMoGymResponse.model_validate(
                    {
                        "id": f"vsbench-{uuid4().hex}",
                        "object": "response",
                        "created_at": time.time(),
                        "model": self.config.model_server.name,
                        "status": "completed",
                        "output": [
                            {
                                "id": "suite-summary",
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "annotations": [],
                                        "text": f"Completed {len(returns)} {game} episode(s); results are in terminal_returns.",
                                    }
                                ],
                            }
                        ],
                        "parallel_tool_calls": False,
                        "tool_choice": "auto",
                        "tools": [],
                        "usage": total_usage.model_dump() if usage_complete and total_usage is not None else None,
                    }
                ),
                terminal_returns=returns,
                model_seats=seats,
                episode_steps=steps,
                author_model_calls=frame["model_calls"],
                author_worker_sandbox_id=sandbox.sandbox_id,
                source_results_path=str(artifact / source_path),
            )


if __name__ == "__main__":
    VSBenchGameplayAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = VSBenchGameplayAgent.run_webserver()
