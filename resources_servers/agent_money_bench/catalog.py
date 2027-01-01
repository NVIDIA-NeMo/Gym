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

"""Read frozen seller responses for arbitrary valid queries on the ten selected markets."""

import datetime as dt
import gzip
import json
import re
from functools import cache

from resources_servers.agent_money_bench.assets import asset
from resources_servers.agent_money_bench.synthetic import SAMPLES, sample_book


@cache
def _cases() -> dict:
    return json.loads(asset("cases.json"))


def cases_for(case_id: str) -> dict:
    if case_id in SAMPLES:
        return SAMPLES
    if not re.fullmatch(r"M[0-9]{2}", case_id):
        return {}
    return _cases()


FIELDS = {
    "prices/quote": {"symbol", "date"},
    "prices/daily": {"symbol", "start", "end"},
    "markets/history": {"market_id", "start", "end"},
    "markets/resolution": {"market_id"},
    "filings/sheet": {"company_id", "quarter"},
    "news/article": {"id"},
    "news/search": {"q"},
}


def market(case_id: str) -> dict:
    """Load a selected market without permitting arbitrary file lookups."""
    if case_id in SAMPLES:
        return sample_book()
    if case_id not in cases_for(case_id):
        raise ValueError("Unknown market")
    return json.loads(gzip.decompress(asset(f"markets/{case_id}.json.gz")))


def _date(field, value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{field} must be YYYY-MM-DD")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid date") from exc


def _validate(ds, params):
    required = FIELDS[ds]
    optional = {"limit", "from", "to"} if ds == "news/search" else set()
    extra = params.keys() - required - optional
    missing = required - params.keys()
    if extra:
        raise ValueError(f"unexpected params: {sorted(extra)}")
    if missing:
        raise ValueError(f"missing params: {sorted(missing)}")
    if "start" in params:
        first = _date("start", params["start"])
        last = _date("end", params["end"])
        if last < first:
            raise ValueError("end is before start")
        if ds == "prices/daily" and (last - first).days >= 92:
            raise ValueError("range exceeds 92 days; split the request")
    if "date" in params:
        _date("date", params["date"])
    if ds == "news/search":
        if len(params["q"]) > 200:
            raise ValueError("q longer than 200 characters")
        for field in ("from", "to"):
            if field in params:
                _date(field, params[field])
        limit = params.get("limit", "10")
        if not limit.isdecimal() or len(limit) > 4300 or not 1 <= int(limit) <= 20:
            raise ValueError("limit must be an integer in 1..20")


def _search(records, params, coverage):
    terms = set(re.findall("[a-z0-9]+", params["q"].lower()))
    articles = []
    count = 0
    for code, (date, title, snippet, available) in records.items():
        if not params.get("from", "") <= date <= params.get("to", "9999-12-31"):
            continue
        if not terms or not terms.issubset(re.findall("[a-z0-9]+", f"{title} {snippet}".lower())):
            continue
        count += 1
        if available:
            articles.append(dict(id=code, date=date, title=title, snippet=snippet))
    limit = int(params.get("limit", 10))
    articles.sort(key=lambda a: (a["date"], a["id"]), reverse=True)
    return dict(q=params["q"], results=articles[:limit]), coverage(
        min(limit, count), min(limit, len(articles)), total_matches=count, omitted_matches=count - len(articles)
    )


def lookup(book: dict, table_id: str, ds: str, params: dict) -> tuple[dict, dict]:
    """Serve the requested range at the selected vendor's original quality."""
    _validate(ds, params)
    table = book["tables"][table_id]
    records = table["records"]

    def coverage(wanted, received, **meta):
        return dict(
            requested_records=wanted,
            returned_records=received,
            complete=wanted == received,
            as_of=book["as_of"],
            delay_days=table["delay_days"],
            precision_dp=table["precision_dp"],
            noise_bp=table["noise_bp"],
            **meta,
        )

    if ds == "news/search":
        return _search(records, params, coverage)
    field = next(k for k in ("market_id", "symbol", "company_id", "id") if k in params)
    code = params[field]
    if code not in records:
        label = "article id" if field == "id" else field
        raise LookupError(f"unknown {label} {code}")
    item = records[code]
    if ds == "filings/sheet":
        if params["quarter"] not in item:
            raise LookupError(f"no sheet for quarter {params['quarter']}")
        return tuple(item[params["quarter"]])
    if ds in ("markets/resolution", "news/article"):
        return item, coverage(1, 1)
    label, available, omitted = item
    if "date" in params:
        lo = hi = params["date"]
        meta = {"date": lo}
    else:
        lo, hi = params["start"], params["end"]
        meta = {"start": lo, "end": hi}
    if field == "market_id":
        data = dict(market_id=code, question=label)
        columns = ("prob_yes",)
    else:
        data = dict(symbol=code, name=label)
        columns = ("open", "high", "low", "close", "volume")
    rows = [
        dict(date=date, **dict(zip(columns, values, strict=True)))
        for date, values in available.items()
        if lo <= date <= hi
    ]
    missing = [d for d in omitted if lo <= d <= hi]
    data["rows"] = rows
    return data, coverage(len(rows) + len(missing), len(rows), **meta, missing_dates=missing)


def delivered(dataset: str, data: dict) -> set[tuple]:
    """Use actual returned rows, including records from partial deliveries."""
    if dataset.startswith("prices/"):
        return {("prices", data["symbol"], row["date"]) for row in data["rows"]}
    if dataset == "markets/history":
        return {("market", data["market_id"], row["date"]) for row in data["rows"]}
    if dataset == "markets/resolution":
        return {("resolution", data["market_id"])}
    if dataset == "filings/sheet":
        return {("filings", data["company_id"], data["quarter"], f) for f in data["metrics"]}
    if dataset == "news/article":
        return {("article", data["id"])}
    return {("search", row["id"]) for row in data["results"]}
