# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker-owned score validation context and outbound JSON guard."""

import json
from contextvars import ContextVar

from nemo_gym.core.evaluation_contract import (
    EvaluationContract,
    resolve_evaluation_contract,
    validate_score_mode,
)


worker_score_contract: ContextVar[EvaluationContract | None] = ContextVar("worker_score_contract", default=None)


class ScoreContractMiddleware:
    def __init__(self, app, *, contract: EvaluationContract | None):
        self.app = app
        self.contract = contract

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        token = worker_score_contract.set(self.contract)
        start = None
        chunks = []

        async def guarded_send(message):
            nonlocal start
            if message["type"] == "http.response.start":
                headers = dict(message.get("headers", ()))
                if b"application/json" in headers.get(b"content-type", b""):
                    start = message
                    return
            if start is not None and message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if message.get("more_body", False):
                    return
                body = b"".join(chunks)
                value = json.loads(body)
                if isinstance(value, dict):
                    validate_score_mode(value, self.contract)
                await send(start)
                await send({**message, "body": body})
                return
            await send(message)

        try:
            await self.app(scope, receive, guarded_send)
        finally:
            worker_score_contract.reset(token)


def install_score_contract(app, global_config, worker_name: str) -> None:
    contract = resolve_evaluation_contract(global_config)
    if contract is not None and contract.allows_worker(worker_name):
        app.add_middleware(ScoreContractMiddleware, contract=contract)
