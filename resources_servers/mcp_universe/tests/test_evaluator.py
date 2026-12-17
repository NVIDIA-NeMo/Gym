# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ported MCP-Universe evaluator path: json decode, op args, and a yfinance check."""

import json

import pytest

from ..evaluator import yfinance_functions
from ..evaluator.runner import evaluate_one, evaluate_task


PORTFOLIO_EVALUATOR = {
    "func": "json",
    "op": "yfinance.check_portfolio_task_output",
    "op_args": {
        "tickers": ["MSFT"],
        "start_date": "2023-01-09",
        "end_date": "2025-01-08",
        "initial_investment": 25000.0,
        "split": [1.0],
    },
    "desc": "Whether the final value and the total percentage return are correct.",
}


@pytest.fixture
def expected_portfolio(monkeypatch):
    """Replace the live yfinance lookup with its expected result."""
    monkeypatch.setattr(
        yfinance_functions, "yfinance__calculate_portfolio_return", lambda *args, **kwargs: (30000.0, 20.0)
    )


@pytest.mark.asyncio
async def test_yfinance_evaluator_accepts_matching_answer(expected_portfolio):
    answer = json.dumps({"total value": 30000.0, "total percentage return": 20.0})
    passed, reason = await evaluate_one(PORTFOLIO_EVALUATOR, answer)
    assert passed, reason


@pytest.mark.asyncio
async def test_yfinance_evaluator_rejects_wrong_value(expected_portfolio):
    answer = json.dumps({"total value": 30000.0, "total percentage return": 21.0})
    passed, reason = await evaluate_one(PORTFOLIO_EVALUATOR, answer)
    assert not passed
    assert "Value error for 'total percentage return'" in reason


@pytest.mark.asyncio
async def test_malformed_json_is_a_failed_evaluation_not_an_exception():
    passed, reason = await evaluate_one(PORTFOLIO_EVALUATOR, "not json")
    assert not passed
    assert reason == "JSON decoding error"


@pytest.mark.asyncio
async def test_task_passes_only_when_every_evaluator_passes(expected_portfolio):
    second = {
        "func": "json -> get(total value)",
        "op": ">",
        "value": 25000,
        "op_args": None,
    }
    answer = json.dumps({"total value": 30000.0, "total percentage return": 20.0})
    passed, reasons = await evaluate_task([PORTFOLIO_EVALUATOR, second], answer)
    assert passed and reasons == []

    failing = {
        "func": "json -> get(total value)",
        "op": ">",
        "value": 35000,
        "op_args": None,
    }
    passed, reasons = await evaluate_task([PORTFOLIO_EVALUATOR, failing], answer)
    assert not passed
    assert len(reasons) == 1
