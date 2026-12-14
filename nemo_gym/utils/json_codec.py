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
"""Fast JSON to and from bytes, built on ``pydantic_core``.

Gym used ``orjson`` until it was found to have unpatched vulnerabilities (CVE-2026-111182 and others). This module
keeps the part of its API Gym used, and writes the same bytes for JSON values: compact separators, UTF-8 text,
the same float formatting, and ``null`` for NaN and infinities. So digests of rows written before the change still
match. Like ``orjson``, ``dumps`` refuses dictionary keys that are not strings and integers outside 64 bits, which
callers fall back from. Persistence opts into ``OPT_ALLOW_BIG_INTEGERS`` so dataset IDs round-trip without
changing the default fingerprint encoding. Unlike ``orjson``, ``loads`` reads wide integers as integers, not floats.
"""

import json
from typing import Any, Callable

import pydantic_core


OPT_INDENT_2 = 1
OPT_SORT_KEYS = 2
OPT_APPEND_NEWLINE = 4
# Write keys of other types as JSON scalars, as ``{None: 1}`` becomes ``{"null":1}``.
OPT_NON_STR_KEYS = 8
# Dataset and rollout persistence must round-trip the wider integers ``loads`` accepts.
OPT_ALLOW_BIG_INTEGERS = 16

# What ``loads`` raises for malformed input, so ``except json.JSONDecodeError`` and ``except ValueError`` catch it.
JSONDecodeError = json.JSONDecodeError


class JSONEncodeError(TypeError):
    """What ``dumps`` raises for a value it cannot write, such as a lone surrogate, a cycle or an unknown type."""


def dumps(value: Any, default: Callable[[Any], Any] | None = None, option: int = 0) -> bytes:
    try:
        if option & OPT_NON_STR_KEYS:
            value = _with_str_keys(value)
        value = _checked(
            value,
            sort_keys=bool(option & OPT_SORT_KEYS),
            allow_big_integers=bool(option & OPT_ALLOW_BIG_INTEGERS),
        )
        encoded = pydantic_core.to_json(
            value, indent=2 if option & OPT_INDENT_2 else None, inf_nan_mode="null", fallback=default
        )
    except pydantic_core.PydanticSerializationError as error:
        raise JSONEncodeError(str(error)) from error
    except RecursionError as error:
        raise JSONEncodeError("Recursion limit reached") from error
    return encoded + b"\n" if option & OPT_APPEND_NEWLINE else encoded


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    if isinstance(data, memoryview):
        data = data.tobytes()
    try:
        return pydantic_core.from_json(data, allow_inf_nan=False)
    except ValueError as error:
        if "recursion limit exceeded" not in str(error):
            raise JSONDecodeError(str(error), "", 0) from None
    # pydantic_core stops at about 200 levels of nesting, which valid rows can exceed. The standard library goes as deep
    # as Python's recursion limit allows. Like pydantic_core above, it rejects NaN and infinities.
    try:
        return json.loads(data, parse_constant=_reject_constant)
    except RecursionError:
        raise JSONDecodeError("JSON is nested too deeply", "", 0) from None


def _reject_constant(name: str) -> Any:
    raise JSONDecodeError(f"{name} is not valid JSON", name, 0)


_INT_MIN = -(2**63)
_INT_MAX = 2**64 - 1
_CONTAINERS = (dict, list, tuple)


def _checked(value: Any, sort_keys: bool, allow_big_integers: bool) -> Any:
    """Refuse what orjson refused and pydantic_core writes: keys other than strings and integers outside 64 bits.

    With ``sort_keys``, return the value with each dictionary's keys in code point order, which is UTF-8 byte order
    and what orjson's OPT_SORT_KEYS wrote. Lists of numbers, such as token IDs and log probabilities, are checked in C
    and never copied. A cycle ends in ``RecursionError``.
    """
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise JSONEncodeError("Dict key must be str")
        if sort_keys:
            return {key: _checked(value[key], sort_keys, allow_big_integers) for key in sorted(value)}
        _checked_items(value.values(), sort_keys, allow_big_integers)
        return value
    if isinstance(value, (list, tuple)):
        rebuilt = _checked_items(value, sort_keys, allow_big_integers)
        return value if rebuilt is None else rebuilt
    if (
        not allow_big_integers
        and isinstance(value, int)
        and not isinstance(value, bool)
        and not _INT_MIN <= value <= _INT_MAX
    ):
        raise JSONEncodeError("Integer exceeds 64-bit range")
    return value


def _checked_items(items: Any, sort_keys: bool, allow_big_integers: bool) -> list | None:
    """Check each item; return a new list only when sorting changed a dictionary inside it."""
    kinds = set(map(type, items))
    if kinds == {int}:
        if not allow_big_integers and (min(items) < _INT_MIN or max(items) > _INT_MAX):
            raise JSONEncodeError("Integer exceeds 64-bit range")
        return None
    if kinds <= {str, float, bool, type(None)}:
        return None
    if sort_keys and any(issubclass(kind, _CONTAINERS) for kind in kinds):
        return [_checked(item, sort_keys, allow_big_integers) for item in items]
    for item in items:
        _checked(item, sort_keys, allow_big_integers)
    return None


def _with_str_keys(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            encoded_key = key if isinstance(key, str) else json.dumps(key)
            if encoded_key in result:
                raise JSONEncodeError(f"Dict keys collide after JSON encoding: {encoded_key!r}")
            result[encoded_key] = _with_str_keys(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_with_str_keys(item) for item in value]
    return value
