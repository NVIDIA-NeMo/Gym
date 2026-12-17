# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .. import app as server_app
from ..tool_schemas import tools_for_servers
from ..tools import calculator_tools, yfinance_tools


def test_every_offered_tool_has_a_route_and_the_reverse():
    offered = {tool["name"] for tool in tools_for_servers([{"name": "yfinance"}, {"name": "calculator"}])}
    assert offered == set(server_app.TOOL_HANDLERS)


@pytest.mark.asyncio
async def test_calculate_evaluates_arithmetic_and_math_names():
    assert await calculator_tools.calculate("2 + 3 * 4") == "14"
    assert await calculator_tools.calculate("sqrt(16)") == "4.0"
    with pytest.raises(ValueError):
        await calculator_tools.calculate("min(1, 2)")


@pytest.mark.asyncio
async def test_get_stock_info_returns_the_yfinance_info_as_json(monkeypatch):
    class FakeTicker:
        isin = "US5949181045"
        info = {"symbol": "MSFT", "shortName": "Microsoft"}

    monkeypatch.setattr(yfinance_tools.yf, "Ticker", lambda ticker: FakeTicker())

    assert json.loads(await yfinance_tools.get_stock_info("MSFT")) == FakeTicker.info
