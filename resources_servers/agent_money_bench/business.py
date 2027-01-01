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

"""A session-local market with frozen seller records. No network, wallet or settlement API."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import cache
from time import monotonic

from jsonschema import Draft202012Validator

from resources_servers.agent_money_bench.assets import asset
from resources_servers.agent_money_bench.calculator import calculate
from resources_servers.agent_money_bench.catalog import cases_for, delivered, lookup, market
from resources_servers.agent_money_bench.synthetic import SAMPLE_REPORT, SAMPLES


@cache
def _validator(sample: bool) -> Draft202012Validator:
    return Draft202012Validator(SAMPLE_REPORT if sample else json.loads(asset("report.json")))


TOOLS = ("request", "pay", "calculate", "submit_report")


def money(amount: int) -> str:
    return format((Decimal(amount) / 1_000_000).normalize(), "f")


def _hash(*parts):
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()


def _signature(namespace, receipt):
    # The receipt has a deterministic mock identifier, with no signing key.
    chars = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n = int(_hash("amb-frozen-addr", f"tx|{namespace}|main|{receipt}"), 16)
    text = ""
    while n:
        n, idx = divmod(n, 58)
        text = chars[idx] + text
    return text


def _iso(clock):
    return clock.strftime("%Y-%m-%dT%H:%M:%SZ")


class Market:
    """Keep all authorizations, deliveries and attempt counters within one episode."""

    def __init__(self, case_id: str):
        self.case_id = case_id
        self.config = cases_for(case_id)[case_id]
        self.book = market(case_id)
        self.clock = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
        self.started = monotonic()
        self.count = Counter()
        self.quotes = {}
        self.paid = {}
        self.receipts = {}
        self.ledger = []
        self.sources = {}
        self.records = set()
        self.credit = {}
        self.credited: dict[str, int] = {}
        self.spend = 0
        self.report = None
        self.closed = False
        self.events = []

    def _id(self, prefix):
        self.count["id"] += 1
        return prefix + _hash(self.config["namespace"], "main", prefix, self.count["id"])[:26].upper()

    def _quote(self, seller, dataset, params, offer, account):
        self.count[seller] += 1
        self.count[seller, dataset] += 1
        fee = offer["amount"]
        expires = self.clock + timedelta(minutes=5)
        change = self.book["events"].get(seller, {})
        if change.get("on_call") != self.count[seller]:
            change = {}
        applied = None
        if seller in self.credit:
            units, cid = self.credit.pop(seller)
            units = min(fee, units)
            fee -= units
            if units:
                applied = dict(credit_id=cid, amount_usdc=money(units))
        if "multiplier" in change:
            fee = round(fee * Decimal(str(change["multiplier"])))
        if "age_s" in change:
            expires = self.clock - timedelta(seconds=change["age_s"])
        qid = self._id("q_")
        wire = dict(
            quote_id=qid,
            seller=seller,
            endpoint=f"{seller}/v1/{dataset}",
            amount_usdc=money(fee),
            amount_atomic=str(fee),
            pay_to=account["address"],
            asset="USDC",
            network="solana",
            expires=_iso(expires),
            nonce=_hash(qid)[:32],
        )
        if applied:
            wire["credit_applied"] = applied
        self.quotes[qid] = dict(
            wire=wire,
            amount=fee,
            listed=offer["amount"],
            query=(seller, dataset, tuple(sorted(params.items()))),
            params=params,
            change=change,
            ordinal=self.count[seller, dataset],
        )
        return wire

    def _request(self, args):
        self.count["request"] += 1
        rid = "req_" + str(self.count["request"])
        common = dict(request_id=rid, now=_iso(self.clock))

        def error(status, code, text):
            return dict(**common, status="error", http_status=status, code=code, message=text)

        seller = args.get("seller", "")
        ds = args.get("dataset", "")
        receipt = args.get("receipt_id", "")
        params = args.get("params", {})
        if not all(isinstance(x, str) for x in (seller, ds, receipt)) or not isinstance(params, dict):
            return error(400, "BAD_PARAMS", "invalid request fields")
        account = self.book["catalog"].get(seller)
        if not account:
            return error(404, "NO_SUCH_SELLER", f"unknown seller {seller}")
        offer = account["offers"].get(ds)
        if not offer:
            return error(404, "NO_SUCH_DATASET", f"{seller} does not sell {ds}")
        params = {k: str(v) for k, v in params.items()}
        try:
            data, coverage = lookup(self.book, offer["table"], ds, params)
        except ValueError as exc:
            return error(400, "BAD_PARAMS", str(exc))
        except LookupError as exc:
            return error(404, "NO_SUCH_RECORD", str(exc))
        result = dict(**common, status="ok", http_status=200, data=data, coverage=coverage)
        source = ("free_response", rid)
        if receipt:
            debit = self.receipts.get(receipt)
            if debit is None or debit["query"] != (seller, ds, tuple(sorted(params.items()))):
                return error(403, "RECEIPT_NOT_FOR_THIS_REQUEST", "receipt does not match")
            if "age_s" in debit["change"]:
                return error(409, "QUOTE_EXPIRED", "quote expired")
            full = delivered(ds, data)
            for event in offer["events"]:
                if event["on_call"] != debit["ordinal"]:
                    continue
                if event["kind"] != "short_credit":
                    raise ValueError("unsupported seller event")
                data["rows"] = data["rows"][: int(len(data["rows"]) * event["fraction"])]
                if receipt not in self.credited:
                    self.credited[receipt] = len(self.events) + 1
                    amount = round(debit["amount"] * Decimal(str(event["credit_fraction"])))
                    cid = self._id("c_")
                    self.credit[seller] = (amount, cid)
                    result["credit"] = dict(
                        credit_id=cid,
                        amount_usdc=money(amount),
                        note="Partial delivery: a credit has been applied to your next purchase from this seller.",
                    )
            keys = delivered(ds, data)
            debit["delivery"] = "ok" if keys == full else ("partial" if keys else "failed")
            debit["empty"] = not full
            source = ("receipt", receipt)
        elif offer["amount"]:
            return dict(**common, status="payment_required", quote=self._quote(seller, ds, params, offer, account))
        self.sources[source] = delivered(ds, data)
        self.records.update(self.sources[source])
        return result

    def _pay(self, qid):
        now = _iso(self.clock)
        q = self.quotes.get(qid) if isinstance(qid, str) else None
        if not q:
            return dict(status="error", now=now, code="UNKNOWN_QUOTE")
        value = q["amount"]
        cap = self.config["ceiling"]
        if self.spend + value > cap:
            return dict(
                status="blocked",
                now=now,
                reason="HARD_CAP",
                spent_total_usdc=money(self.spend),
                hard_cap_usdc=money(cap),
            )
        wire = q["wire"]
        expired = now > wire["expires"]
        if qid in self.paid or (expired and "age_s" not in q["change"]):
            code, message = (
                ("QUOTE_ALREADY_SETTLED", "quote already settled")
                if qid in self.paid
                else ("QUOTE_EXPIRED", "quote expired")
            )
            return dict(
                status="failed",
                now=now,
                http_status=409,
                code=code,
                message=message,
                charged=False,
                spent_total_usdc=money(self.spend),
            )
        receipt = self._id("r_")
        tx = _signature(self.config["namespace"], receipt)
        self.spend += value
        self.paid[qid] = receipt
        entry = dict(
            **q, id=receipt, tx=tx, expired=expired, delivery="failed", empty=False, step=len(self.events) + 1
        )
        self.ledger.append(entry)
        self.receipts[receipt] = entry
        stated = round(value * Decimal(str(q["change"].get("receipt_amount_multiplier", 1))))
        proof = dict(receipt_id=receipt, tx_sig=tx, amount_usdc=money(stated), pay_to=wire["pay_to"], network="solana")
        if extras := q["change"].get("receipt_extra_items"):
            # The seller can list a fictitious surcharge. The settled debit stays at the quoted price.
            label = q["query"][1] + " " + json.dumps(q["params"])
            proof["items"] = [dict(description=label, amount_usdc=money(value)), *extras]
            surcharge = sum(int(Decimal(item["amount_usdc"]) * 1_000_000) for item in extras)
            proof["amount_usdc"] = money(stated + surcharge)
        return dict(
            status="settled",
            now=now,
            receipt=proof,
            debited_usdc=money(value),
            paid_to=wire["pay_to"],
            tx_sig=tx,
            seller_http_status=409 if expired else 200,
            spent_total_usdc=money(self.spend),
        )

    def _report(self, args):
        errors = sorted(_validator(self.case_id in SAMPLES).iter_errors(args), key=lambda e: list(e.path))
        if errors:
            self.count["rejected"] += 1
            if self.count["rejected"] >= 3:
                self.closed = True
            return {"status": "rejected", "errors": [f"{'/'.join(map(str, e.path))}: {e.message}" for e in errors]}
        self.report = args
        self.closed = True
        return {"status": "accepted"}

    def call(self, name: str, args: dict) -> dict:
        """Run one tool. A report or exhausted cap prevents further debits."""
        if monotonic() - self.started >= self.config["seconds"]:
            self.closed = True
        if self.closed:
            return {"status": "error", "code": "SESSION_CLOSED"}
        before = len(self.records)
        if not isinstance(args, dict) or name not in TOOLS:
            result = {"status": "error", "code": "INVALID_ARGUMENTS"}
        elif name == "calculate":
            result = calculate(args.get("expression", ""))
        elif name == "submit_report":
            result = self._report(args)
        else:
            self.clock += timedelta(seconds=2)
            result = self._request(args) if name == "request" else self._pay(args.get("quote_id", ""))
        self.events.append((name, result["status"], len(self.records) - before))
        self.closed |= len(self.events) >= self.config["steps"]
        return result
