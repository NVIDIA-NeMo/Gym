# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Judge calls record their token usage and cost, per judge and per evaluation."""

import json
import random
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from resources_servers.gdpval import comparison
from resources_servers.gdpval.app import _judge_usage_metrics
from resources_servers.gdpval.judge_usage import empty_usage, estimated_cost_usd, record_usage


def _completion(text: str, **usage_extra) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "judge",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 80,
            "total_tokens": 1280,
            "prompt_tokens_details": {"cached_tokens": 200},
            "completion_tokens_details": {"reasoning_tokens": 30},
            **usage_extra,
        },
    }


def _sdk_client(body: dict, headers: dict | None = None) -> OpenAI:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=headers or {}, content=json.dumps(body))

    return OpenAI(
        base_url="http://judge/v1",
        api_key="sk-test",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )


def _send(client) -> dict:
    usage = empty_usage()
    text = comparison.send_judge_request(client, "judge", [{"role": "user", "content": "x"}], usage=usage)
    assert text == "BOXED[B]"
    return usage


def test_a_response_adds_its_tokens_and_no_cost_when_none_is_reported() -> None:
    usage = _send(_sdk_client(_completion("BOXED[B]")))
    assert usage == {
        "calls": 1,
        "input_tokens": 1200,
        "cached_input_tokens": 200,
        "output_tokens": 80,
        "reasoning_tokens": 30,
        "reported_cost_calls": 0,
        "reported_cost_usd": 0.0,
    }


def test_the_cost_a_proxy_reports_in_its_header_is_recorded() -> None:
    usage = _send(_sdk_client(_completion("BOXED[B]"), {"x-litellm-response-cost": "0.0125"}))
    assert usage["reported_cost_usd"] == pytest.approx(0.0125)
    assert usage["reported_cost_calls"] == 1


def test_the_cost_an_endpoint_reports_in_the_body_is_recorded() -> None:
    usage = _send(_sdk_client(_completion("BOXED[B]", cost=0.02)))
    assert usage["reported_cost_usd"] == pytest.approx(0.02)
    assert usage["reported_cost_calls"] == 1


def test_a_response_without_usage_counts_the_call_only() -> None:
    usage = empty_usage()
    record_usage(usage, SimpleNamespace(usage=None))
    assert usage["calls"] == 1
    assert usage["input_tokens"] == usage["output_tokens"] == usage["reported_cost_calls"] == 0


def test_invalid_responses_are_billed_to_the_judge_that_returned_them() -> None:
    # The first trial's reply has no verdict and is retried once; the API bills all three.
    replies = iter(["no verdict", "BOXED[B]", "BOXED[A]"])

    def create(**_kwargs) -> SimpleNamespace:
        body = _completion(next(replies))
        message = SimpleNamespace(content=body["choices"][0]["message"]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=body["usage"])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    judge = comparison.Judge(name="only", client=client, model="judge")
    result = comparison.run_trials(
        judges=[judge],
        task_prompt="task",
        refs=[],
        submission_a=[],
        submission_b=[],
        num_trials=2,
        rng=random.Random(0),
        invalid_response_retries=1,
    )
    usage = result["per_judge"]["only"]["usage"]
    assert usage["calls"] == 3
    assert usage["input_tokens"] == 3 * 1200


def test_estimated_cost_prices_cached_input_at_its_own_rate_or_the_input_rate() -> None:
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 400_000, "output_tokens": 100_000}
    prices = {"input_usd_per_mtok": 2.0, "output_usd_per_mtok": 10.0}
    assert estimated_cost_usd(usage, **prices, cached_input_usd_per_mtok=0.5) == pytest.approx(1.2 + 0.2 + 1.0)
    assert estimated_cost_usd(usage, **prices, cached_input_usd_per_mtok=None) == pytest.approx(2.0 + 1.0)
    assert (
        estimated_cost_usd(usage, input_usd_per_mtok=2.0, cached_input_usd_per_mtok=None, output_usd_per_mtok=None)
        is None
    )


def test_aggregate_metrics_sum_usage_and_omit_a_partial_cost_estimate() -> None:
    def rollout(per_judge: dict) -> dict:
        return {"judge_response": {"judge_usage": {"per_judge": per_judge}}}

    priced = {**empty_usage(), "calls": 4, "input_tokens": 100, "estimated_cost_usd": 0.5}
    unpriced = {**empty_usage(), "calls": 2, "input_tokens": 50, "reported_cost_usd": 0.1, "reported_cost_calls": 2}
    metrics = _judge_usage_metrics(
        [rollout({"a": priced, "b": unpriced}), rollout({"a": priced}), {"judge_response": {"error": "eval_missing"}}]
    )
    assert metrics["comparison/judge_usage/a/calls"] == 8
    assert metrics["comparison/judge_usage/a/estimated_cost_usd"] == pytest.approx(1.0)
    assert metrics["comparison/judge_usage/b/reported_cost_usd"] == pytest.approx(0.1)
    assert "comparison/judge_usage/b/estimated_cost_usd" not in metrics
    assert metrics["comparison/judge_usage/total/input_tokens"] == 250
    assert "comparison/judge_usage/total/estimated_cost_usd" not in metrics
