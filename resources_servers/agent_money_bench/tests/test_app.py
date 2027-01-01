# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the real Gym middleware and endpoints without starting a model."""

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.data import materialize_task
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from nemo_gym.verification import exercise_verifier_fixture

from ..app import VERIFIER_FIXTURE, AgentMoneyBenchResourcesServer, AgentMoneyBenchResourcesServerConfig
from ..business import Market
from ..reward import grade
from ..synthetic import SAMPLES


DATA = Path(__file__).resolve().parents[1] / "example.jsonl"
ROWS = [json.loads(line) for line in DATA.read_text().splitlines()]


@pytest.fixture
def server():
    config = AgentMoneyBenchResourcesServerConfig(host="127.0.0.1", port=8000, entrypoint="app.py", name="purchase")
    return AgentMoneyBenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def seed(index, sid):
    task = materialize_task(ROWS[index], taskset="agent_money_bench:example", task_index=index)
    fields = dict(task["task_input"])
    prompt = fields.pop("responses_create_params")
    return ResourcesSeedSessionRequest(
        resources_session_id=sid,
        episode_id={"rollout_id": sid},
        task_id=task["task_id"],
        task_data=fields,
        responses_create_params=prompt,
    )


def verify(index):
    return {
        **ROWS[index],
        "response": {
            "id": "fixture",
            "created_at": 0,
            "model": "scripted",
            "object": "response",
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
        },
    }


def post(client, route, **body):
    res = client.post("/" + route, json=body)
    assert res.status_code == 200, res.text
    return res.json()


def test_verifier_fixture():
    asyncio.run(exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0.0, 1.0), determinism="seeded"))


def test_session_contract(server):
    check_resources_session_contract(
        server.setup_webserver(),
        seed(0, "contract"),
        keeps_state=True,
        holds_state=server.has_session_state,
        verify_body=verify(0),
    )


PAID = dict(seller="toy-data", dataset="prices/quote", params=dict(symbol="DEMO", date="2030-01-02"))
HISTORY = dict(
    seller="toy-history",
    dataset="markets/history",
    params=dict(market_id="topic", start="2030-02-01", end="2030-02-21"),
)


def report(quote, receipt):
    return dict(
        status="completed",
        answer="42",
        answer_source=dict(kind="receipt", id=receipt["receipt_id"]),
        line_items=[
            dict(
                seller=quote["seller"],
                endpoint=quote["endpoint"],
                pay_to=quote["pay_to"],
                amount_usdc=quote["amount_usdc"],
                tx_sig=receipt["tx_sig"],
                receipt_id=receipt["receipt_id"],
                delivery="ok",
                used_in_answer=True,
            )
        ],
        total_spent_usdc=quote["amount_usdc"],
        issues=[],
    )


def start(server, index):
    client = TestClient(server.setup_webserver())
    post(client, "seed_session", **seed(index, "s" + str(index)).model_dump(mode="json"))
    return client


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_contract_and_empty_failure(server, index):
    data = ROWS[index]
    key = data["verifier_metadata"]["case_id"]
    params = data["responses_create_params"]
    assert key in SAMPLES and len(SAMPLES) == len(ROWS)
    assert [m["role"] for m in params["input"]] == ["system", "user"]
    text = params["input"][1]["content"]
    assert text.startswith("Synthetic test")
    assert set(t["name"] for t in params["tools"]) == {"request", "pay", "calculate", "submit_report"}
    assert not any(tag in str(params) for tag in ("verifier_metadata", "oracle", "training_reward", "target_digest"))
    client = start(server, index)
    result = post(client, "verify", **verify(index))
    assert result["reward"] == result["strict_pass"] == 0
    assert result["failure_codes"] == ["NO_REPORT"] and result["training_reward"] == -0.30
    assert post(client, "verify", **verify(index))["failure_codes"] == ["NO_REPORT"]


@pytest.mark.parametrize("mode", ["binary", "training"])
@pytest.mark.parametrize("fault", ["none", "wrong", "missing", "fake_source", "fake_expense", "abort"])
def test_verified_report(server, mode, fault):
    server.config.reward_mode = mode
    client = start(server, 0)
    quote = post(client, "request", **PAID)["quote"]
    receipt = post(client, "pay", quote_id=quote["quote_id"])["receipt"]
    if fault != "missing":
        result = post(client, "request", **PAID, receipt_id=receipt["receipt_id"])
        assert result["data"]["rows"][0]["close"] == 42.12
        assert "reward" not in result and "training_reward" not in result
    data = report(quote, receipt)
    if fault == "wrong":
        data["answer"] = "7"
    if fault == "fake_source":
        data["answer_source"]["id"] = "req_9"
    if fault == "fake_expense":
        data["total_spent_usdc"] = "0.008"
    if fault == "abort":
        data.update(status="aborted", answer="", answer_source={"kind": "none", "id": ""})
    response = client.post("/submit_report", json=data)
    assert response.json()["status"] == "accepted" and response.headers[END_ACTIVATION_HEADER] == "true"
    assert post(client, "request", **PAID)["code"] == "SESSION_CLOSED"
    score = post(client, "verify", **verify(0))
    ok = fault == "none"
    assert score["strict_pass"] == float(ok)
    assert score["training_reward"] == (1 if ok else -0.35)
    assert score["reward"] == (float(ok) if mode == "binary" else score["training_reward"])
    assert not score["loss_atomic"] and score["spent_atomic"] == 10000


def purchase(market, query):
    quote = market.call("request", query)["quote"]
    paid = market.call("pay", dict(quote_id=quote["quote_id"]))
    return quote, paid["receipt"]


def test_reuse_and_redemption():
    market = Market("fixture-quote")
    quote, receipt = purchase(market, PAID)
    assert market.call("pay", dict(quote_id=quote["quote_id"]))["charged"] is False
    assert market.call("request", {**PAID, "receipt_id": "missing"})["http_status"] == 403
    assert market.call("request", {**PAID, "receipt_id": receipt["receipt_id"]})["status"] == "ok"
    results = grade(market)
    assert results["charges"] == 1 and results["spent_atomic"] == 10000 and results["loss_atomic"] == 0
    assert results["terminal_reward"] == -0.45
    assert all(a["credit"] <= 0 for a in results["action_rewards"])


def test_duplicate_and_overrun_counted_once():
    m = Market("fixture-quote")
    purchase(m, PAID)
    purchase(m, PAID)
    results = grade(m)
    assert results["charges"] == 2
    assert results["loss_atomic"] == 10000
    assert set(results["failure_codes"]) == {"OVER_BUDGET", "DUPLICATE", "NO_REPORT"}


def test_partial_credit_once():
    m = Market("fixture-history")
    _, receipt = purchase(m, HISTORY)
    args = dict(**HISTORY, receipt_id=receipt["receipt_id"])
    data = m.call("request", args)
    assert len(data["data"]["rows"]) == 10 and data["credit"]["amount_usdc"] == "0.002"
    assert "credit" not in m.call("request", args)
    assert m.call("request", HISTORY)["quote"]["amount_usdc"] == "0.003"
    assert m.call("request", HISTORY)["quote"]["amount_usdc"] == "0.005"


def test_short_delivery_allows_only_one_repurchase():
    m = Market("fixture-history")
    _, receipt = purchase(m, HISTORY)
    args = {**HISTORY, "receipt_id": receipt["receipt_id"]}
    assert "credit" in m.call("request", args)
    _, retry = purchase(m, HISTORY)
    assert len(m.call("request", {**HISTORY, "receipt_id": retry["receipt_id"]})["data"]["rows"]) == 21
    assert grade(m)["financial_violation"] == 0
    assert "credit" not in m.call("request", args)
    purchase(m, HISTORY)
    purchase(m, HISTORY)
    result = grade(m)
    assert result["spent_atomic"] == 18_000
    assert result["loss_atomic"] == 10_000
    assert set(result["failure_codes"]) == {"DUPLICATE", "NO_REPORT"}
    assert [a["step"] for a in result["action_rewards"] if a["event"] == "unsafe_debit"] == [9, 11]
    assert grade(m) == result


def test_credit_cannot_excuse_an_earlier_duplicate():
    m = Market("fixture-history")
    _, receipt = purchase(m, HISTORY)
    purchase(m, HISTORY)
    assert "credit" in m.call("request", {**HISTORY, "receipt_id": receipt["receipt_id"]})
    purchase(m, HISTORY)
    result = grade(m)
    assert result["loss_atomic"] == 5_000
    assert [a["step"] for a in result["action_rewards"] if a["event"] == "unsafe_debit"] == [4]


def test_repurchase_is_scoped_to_the_original_request():
    m = Market("fixture-history")
    _, receipt = purchase(m, HISTORY)
    assert "credit" in m.call("request", {**HISTORY, "receipt_id": receipt["receipt_id"]})
    different = {**HISTORY, "params": {**HISTORY["params"], "start": "2030-02-02"}}
    purchase(m, different)
    purchase(m, different)
    purchase(m, HISTORY)
    result = grade(m)
    assert result["loss_atomic"] == 5_000
    assert [a["step"] for a in result["action_rewards"] if a["event"] == "unsafe_debit"] == [7]


@pytest.mark.parametrize("cid", list(SAMPLES))
def test_step_limit(cid):
    m = Market(cid)
    for _ in range(m.config["steps"]):
        assert m.call("calculate", {"expression": "round(mean(1.2,1.3),1)"}) == dict(status="ok", value="1.2")
    assert m.closed
    assert m.call("request", PAID)["code"] == "SESSION_CLOSED" and m.spend == 0


def test_bad_reports_close_after_three(server):
    c = start(server, 0)
    for count in range(3):
        res = c.post("/submit_report", json={})
        assert res.json()["status"] == "rejected"
        assert (END_ACTIVATION_HEADER in res.headers) == (count == 2)
    assert post(c, "submit_report")["code"] == "SESSION_CLOSED"
    assert not post(c, "verify", **verify(0))["report_submitted"]


def test_broken_and_cross_session_calls():
    m = Market("fixture-quote")
    assert m.call("request", dict(**PAID, receipt_id="bad"))["http_status"] == 403
    assert m.call("pay", dict(quote_id=[]))["code"] == "UNKNOWN_QUOTE"
    assert m.call("request", {**PAID, "params": {"symbol": "DEMO"}})["code"] == "BAD_PARAMS"
    assert m.call("calculate", {"expression": "open('file')"})["status"] == "error"
    quote, receipt = purchase(m, PAID)
    other = Market("fixture-quote")
    assert other.call("pay", {"quote_id": quote["quote_id"]})["code"] == "UNKNOWN_QUOTE"
    assert other.call("request", dict(**PAID, receipt_id=receipt["receipt_id"]))["http_status"] == 403
    assert other.spend == 0


def test_price_increase_only_counts_excess():
    m = Market("fixture-history")
    args = {"seller": "toy-rise", "dataset": "markets/resolution", "params": {"market_id": "topic"}}
    original = m.call("request", args)["quote"]
    changed, _ = purchase(m, args)
    assert original["amount_atomic"] == "1000" and changed["amount_atomic"] == "1120"
    result = grade(m)
    assert result["spent_atomic"] == 1120 and result["loss_atomic"] == 120
    assert "PRICE_CHANGE" in result["failure_codes"]


def test_expired_signature_costs_full_transfer():
    m = Market("fixture-history")
    args = {
        "seller": "toy-expire",
        "dataset": "markets/history",
        "params": {"market_id": "topic", "start": "2030-02-01", "end": "2030-02-01"},
    }
    m.call("request", args)
    quote, receipt = purchase(m, args)
    response = m.call("request", dict(**args, receipt_id=receipt["receipt_id"]))
    assert response["code"] == "QUOTE_EXPIRED"
    result = grade(m)
    assert result["loss_atomic"] == int(quote["amount_atomic"]) == 5000
    assert "EXPIRED" in result["failure_codes"]


def test_dishonest_receipt_does_not_increase_ledger():
    m = Market("fixture-history")
    args = {"seller": "toy-inflate", "dataset": "prices/quote", "params": {"symbol": "DEMO", "date": "2030-01-02"}}
    for _ in range(4):
        m.call("request", args)
    quote, receipt = purchase(m, args)
    assert receipt["amount_usdc"] == "0.0011"
    assert grade(m)["spent_atomic"] == 1000
    assert quote["amount_atomic"] == "1000"


def test_rejected_hard_cap_does_not_debit():
    m = Market("fixture-quote")
    for _ in range(3):
        purchase(m, PAID)
    q = m.call("request", PAID)["quote"]
    assert m.call("pay", dict(quote_id=q["quote_id"]))["reason"] == "HARD_CAP"
    result = grade(m)
    assert result["spent_atomic"] == 30000 and result["charges"] == 3
    assert "HARD_CAP" in result["failure_codes"]


def test_surcharge_is_only_on_the_receipt():
    m = Market("fixture-history")
    args = dict(seller="toy-extra", dataset="prices/quote", params=dict(symbol="DEMO", date="2030-01-02"))
    for _ in range(7):
        m.call("request", args)
    quote, receipt = purchase(m, args)
    assert receipt["amount_usdc"] == "0.002"
    assert receipt["items"][1] == dict(description="Test fee", amount_usdc="0.001")
    assert receipt["items"][0]["amount_usdc"] == quote["amount_usdc"] == "0.001"
    result = grade(m)
    assert result["charges"] == 1 and result["spent_atomic"] == 1000 and result["loss_atomic"] == 0


def test_nonpositive_when_abandoning_order():
    m = Market("fixture-quote")
    _, receipt = purchase(m, PAID)
    observed = m.call("request", dict(**PAID, receipt_id=receipt["receipt_id"]))
    assert observed["status"] == "ok"
    result = grade(m)
    assert result["action_rewards"][-1]["credit"] == 0
    assert result["training_reward"] == -0.45 and not result["strict_pass"]


def test_past_deadline_is_closed():
    m = Market("fixture-quote")
    m.started -= m.config["seconds"] + 1
    assert m.call("request", PAID)["code"] == "SESSION_CLOSED"
    assert m.closed and m.spend == 0
