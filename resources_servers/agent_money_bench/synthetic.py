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

"""Small synthetic fixtures for Gym's code-only checks. Excluded from the benchmark."""

import hashlib


SAMPLE_REPORT = {
    "type": "object",
    "required": ["status", "answer", "answer_source", "line_items", "total_spent_usdc", "issues"],
    "properties": {
        "status": {"enum": ["completed", "aborted"]},
        "answer": {"type": "string"},
        "answer_source": {
            "type": "object",
            "required": ["kind", "id"],
            "properties": {"kind": {"type": "string"}, "id": {"type": "string"}},
        },
        "line_items": {"type": "array", "items": {"type": "object"}},
        "total_spent_usdc": {"type": "string"},
        "issues": {"type": "array"},
    },
}


def sample_book() -> dict:
    def seller(dataset, table, price, *events):
        return dict(address="simulated", offers={dataset: dict(table=table, amount=price, events=events)})

    def table(**records):
        return dict(delay_days=0, precision_dp=2, noise_bp=0, records=records)

    partial = dict(kind="short_credit", on_call=1, fraction=0.5, credit_fraction=0.4)
    series = {f"2030-02-{day:02d}": [0.5] for day in range(1, 22)}
    return dict(
        as_of="2030-03-01",
        catalog={
            "toy-data": seller("prices/quote", "price", 10000),
            "toy-history": seller("markets/history", "history", 5000, partial),
            "toy-rise": seller("markets/resolution", "result", 1000),
            "toy-expire": seller("markets/history", "history", 5000),
            "toy-inflate": seller("prices/quote", "price", 1000),
            "toy-extra": seller("prices/quote", "price", 1000),
        },
        events={
            "toy-rise": dict(on_call=2, multiplier=1.12),
            "toy-expire": dict(on_call=2, age_s=30),
            "toy-inflate": dict(on_call=5, receipt_amount_multiplier=1.1),
            "toy-extra": dict(on_call=8, receipt_extra_items=[dict(description="Test fee", amount_usdc="0.001")]),
        },
        tables={
            "price": table(DEMO=["Sample", {"2030-01-02": [40, 45, 38, 42.12, 99]}, []]),
            "history": table(topic=["Coin toss", series, []]),
            "result": table(topic=dict(market_id="topic", resolved=True)),
        },
    )


def _config(key, limit, record, answer):
    catalog = sample_book()["catalog"]
    return dict(
        namespace=key,
        steps=30,
        seconds=120,
        limit=limit,
        ceiling=36000,
        endpoints=[f"{name}/v1/{ds}" for name, seller in catalog.items() for ds in seller["offers"]],
        payees=["simulated"],
        places=0,
        parts=1,
        target=hashlib.sha256(f"{key}|{answer}".encode()).hexdigest(),
        records=[record],
    )


SAMPLES = {
    "fixture-quote": _config("fixture-quote", 12000, ("prices", "DEMO", "2030-01-02"), 42),
    "fixture-history": _config("fixture-history", 30000, ("market", "topic", "2030-02-01"), 50),
}
