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
"""Gold results stored ahead of time, so a verification runs only the model's query.

A gold query's result on its SQLite database does not change, so the sandbox image can hold it as a file
(``build_sandbox_image.py --gold-queries``) instead of every verification running the query again. That removes
the gold query's time, and makes a gold query usable that needs longer than a verification's time limit. The
exception is a query that reads the clock or draws random numbers (``result_can_change``): its result is not
stored, and one an older image stored is not used.

A file holds exactly the rows ``eval_utils.execute_sqlite`` returned: ``None``, ``int``, ``float``, ``str`` and
``bytes`` values, each decoded back to the same type and value, so comparing against a stored result gives the
same answer as comparing against a fresh one. A result with any other value is not stored, and the gold query then
runs as before. Standard library only: the sandbox runner imports this module.
"""

import base64
import hashlib
import json
import math
import re
from typing import Any


ResultRow = tuple[Any, ...]

_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}

# SQLite's ways to read the clock or draw random numbers. The date and time functions also mean "now" when called
# without a time value: ``date()``, ``strftime('%Y')``.
_CLOCK_OR_RANDOM = re.compile(
    r"""'now'|"now"|\bcurrent_(?:date|time|timestamp)\b|\brandom(?:blob)?\s*\("""
    r"""|\b(?:date|time|datetime|julianday|unixepoch)\s*\(\s*\)|\bstrftime\s*\(\s*(?:'[^']*'|"[^"]*")\s*\)""",
    re.IGNORECASE,
)


def result_can_change(gold_sql: str) -> bool:
    """Whether the query reads the clock or draws random numbers, so its result differs from one run to another.

    BIRD has such gold queries (``strftime('%Y', 'now') - ...``): a result stored when the image was built is
    wrong on a later day. Matching is on the text, so a query that only mentions one of these in a string is also
    counted; it then runs on every verification, which costs time and nothing else.
    """
    return _CLOCK_OR_RANDOM.search(gold_sql) is not None


def gold_result_path(gold_results_dir: str, db_id: str, gold_sql: str) -> str:
    """Where a gold query's stored result lives: named by the SHA-256 of the query text, under its database."""
    digest = hashlib.sha256(gold_sql.encode("utf-8")).hexdigest()
    return f"{gold_results_dir.rstrip('/')}/{db_id}/{digest}.json"


def _encode_value(value: Any) -> Any:
    # bool is an int subclass, and SQLite never returns one: storing it as a number would change its type.
    if value is None or type(value) in (int, str):
        return value
    if type(value) is float:
        if math.isfinite(value):
            return value
        return {"f": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if type(value) is bytes:
        return {"b": base64.b64encode(value).decode("ascii")}
    raise TypeError(f"Cannot store a {type(value).__name__} value in a gold result")


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if "b" in value:
            return base64.b64decode(value["b"])
        return _NON_FINITE[value["f"]]
    return value


def encode_rows(rows: list[ResultRow]) -> str:
    """The rows as JSON text. Raises ``TypeError`` for a value that cannot be stored exactly."""
    return json.dumps({"rows": [[_encode_value(value) for value in row] for row in rows]}, allow_nan=False)


def decode_rows(text: str) -> list[ResultRow]:
    """The rows ``encode_rows`` stored, with every value's type and value as it was."""
    return [tuple(_decode_value(value) for value in row) for row in json.loads(text)["rows"]]


def same_rows(left: list[ResultRow], right: list[ResultRow]) -> bool:
    """Whether two results hold the same values of the same types in the same order (NaN equals NaN here)."""
    return repr(left) == repr(right)
