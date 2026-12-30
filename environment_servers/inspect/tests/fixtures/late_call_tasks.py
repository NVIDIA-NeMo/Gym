# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An Inspect task whose samples each choose when they make a model request that names no episode.

It runs in an Inspect worker, never in the test process.
"""

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import solver


@solver
def ask_over_plain_http_after():
    """Waits as long as the sample says, calls the model endpoint with another HTTP client, which no hook or SDK
    setting of the worker reaches, then lets the model under test answer. A sample that names no wait only answers.
    """

    async def solve(state, generate):
        import asyncio
        import json
        import os
        import urllib.request

        wait = state.metadata.get("plain_http_after")
        if wait is not None:
            await asyncio.sleep(wait)
            request = urllib.request.Request(
                os.environ["OPENAI_BASE_URL"] + "/chat/completions",
                data=json.dumps(
                    {"model": "plain-http-model", "messages": [{"role": "user", "content": state.input_text}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=60).read())
        return await generate(state)

    return solve


@task
def toy_plain_http_after(waits: list[float | None]) -> Task:
    """Sample ``s<n>`` makes its request without an episode ``waits[n]`` seconds after it starts, or never."""
    return Task(
        dataset=[
            Sample(
                id=f"s{position}",
                input=f"Say the word output. (s{position})",
                target="output",
                metadata={"plain_http_after": wait},
            )
            for position, wait in enumerate(waits)
        ],
        solver=ask_over_plain_http_after(),
        scorer=includes(),
    )
