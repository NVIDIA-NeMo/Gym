# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any, ClassVar

from fastapi import Body, FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import ConfigDict, Field

from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.tool_access import TOOL_ERROR_HEADER
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


# Support both package import (tests) and flat script execution: the Gym entrypoint runs app.py
# directly, so relative imports would fail there.
try:
    from .evaluator.runner import evaluate_task
    from .tools import calculator_tools, yfinance_tools
except ImportError:  # pragma: no cover - exercised only under flat entrypoint execution
    from evaluator.runner import evaluate_task
    from tools import calculator_tools, yfinance_tools


TOOL_HANDLERS = {
    "get_historical_stock_prices": yfinance_tools.get_historical_stock_prices,
    "get_stock_info": yfinance_tools.get_stock_info,
    "get_yahoo_finance_news": yfinance_tools.get_yahoo_finance_news,
    "get_stock_actions": yfinance_tools.get_stock_actions,
    "get_financial_statement": yfinance_tools.get_financial_statement,
    "get_holder_info": yfinance_tools.get_holder_info,
    "get_option_expiration_dates": yfinance_tools.get_option_expiration_dates,
    "get_option_chain": yfinance_tools.get_option_chain,
    "get_recommendations": yfinance_tools.get_recommendations,
    "calculate": calculator_tools.calculate,
}


class McpUniverseResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class McpUniverseVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, Any] = Field(default_factory=dict)


class McpUniverseVerifier:
    async def verify(self, body: McpUniverseVerifyRequest) -> BaseVerifyResponse:
        evaluators = body.verifier_metadata.get("evaluators") or []
        passed, _ = await evaluate_task(evaluators, body.response.output_text or "")
        return BaseVerifyResponse(**body.model_dump(), reward=float(passed))


class McpUniverseResourcesServer(McpUniverseVerifier, SimpleResourcesServer):
    config: McpUniverseResourcesServerConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        for name in TOOL_HANDLERS:
            app.post(f"/{name}")(self._tool_route(name))
        return app

    def _tool_route(self, name: str):
        async def route(body: dict = Body(default={})) -> PlainTextResponse:
            try:
                result = await TOOL_HANDLERS[name](**body)
            except Exception as error:  # noqa: BLE001 - the model sees the tool error, as upstream's server returns
                return PlainTextResponse(f"Error: {error}", headers={TOOL_ERROR_HEADER: "true"})
            return PlainTextResponse(str(result))

        return route


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=McpUniverseVerifier,
    request_model=McpUniverseVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    McpUniverseResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = McpUniverseResourcesServer.run_webserver()  # noqa: F401
