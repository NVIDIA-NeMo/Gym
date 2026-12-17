# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from benchmarks.mcp_universe.prepare import OUTPUT_FORMAT_PROMPT, build_rows


def test_prompt_appends_the_upstream_output_format_contract():
    task = {
        "question": "What is the total value?",
        "output_format": {"total value": "[NUMBER]"},
        "category": "general",
        "mcp_servers": [{"name": "yfinance"}, {"name": "calculator"}],
        "evaluators": [{"func": "json", "op": "yfinance.check_portfolio_task_output", "op_args": {}}],
    }

    [row] = build_rows([("yfinance_task_0001.json", task)])

    expected_format = OUTPUT_FORMAT_PROMPT.format(output_format=json.dumps(task["output_format"], indent=2))
    assert row["question"] == "What is the total value?\n\n" + expected_format
    assert "valid JSON only" in row["question"]

    metadata = row["verifier_metadata"]
    assert metadata["task_id"] == "financial_analysis/yfinance_task_0001.json"
    assert metadata["domain"] == "financial_analysis"
    assert metadata["mcp_servers"] == task["mcp_servers"]
    assert metadata["evaluators"] == task["evaluators"]
    # The reference answer, when upstream has one, is never in the prompt.
    assert "expected_answer" not in json.dumps(row["question"])


def test_task_without_output_format_keeps_its_question():
    task = {"question": "Only a question.", "mcp_servers": [], "evaluators": []}
    [row] = build_rows([("t.json", task)])
    assert row["question"] == "Only a question."
