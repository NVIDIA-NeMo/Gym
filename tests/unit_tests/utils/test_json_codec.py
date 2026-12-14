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
import json

import pytest

from nemo_gym.utils import json_codec


# A rollout line as orjson 3.13.0 wrote it. Rollout files and the digests of their rows depend on these exact bytes:
# shortest float forms such as 1e-7 and -0.000012, raw UTF-8, escaped control characters, and keys in insertion order.
ORJSON_LINE = (
    b'{"z":1e-7,"a":[-0.000012,1e+16,1000000000000000.0,0.1,-0.0,5e-324,18446744073709551615],'
    b'"\xc3\xa9":"\\u0000\\u001f\x7f\xe2\x80\xa8\xf0\x9f\x98\x80/\\\\\\"\\n","Z":{"b":null,"a":true}}'
)
# The same row as orjson wrote it with OPT_SORT_KEYS, in code point order, which rows are hashed in.
ORJSON_SORTED_LINE = (
    b'{"Z":{"a":true,"b":null},"a":[-0.000012,1e+16,1000000000000000.0,0.1,-0.0,5e-324,18446744073709551615],'
    b'"z":1e-7,"\xc3\xa9":"\\u0000\\u001f\x7f\xe2\x80\xa8\xf0\x9f\x98\x80/\\\\\\"\\n"}'
)


def test_rows_written_by_orjson_read_back_and_serialize_to_the_same_bytes() -> None:
    row = json_codec.loads(ORJSON_LINE)

    assert json_codec.dumps(row) == ORJSON_LINE
    assert json_codec.dumps(row, option=json_codec.OPT_SORT_KEYS) == ORJSON_SORTED_LINE
    assert json_codec.dumps(row, option=json_codec.OPT_APPEND_NEWLINE) == ORJSON_LINE + b"\n"


def test_indent_and_non_finite_floats_match_orjson() -> None:
    value = {"b": [1, {}], "a": float("nan"), "c": float("-inf")}

    assert json_codec.dumps(value, option=json_codec.OPT_INDENT_2 | json_codec.OPT_SORT_KEYS) == (
        b'{\n  "a": null,\n  "b": [\n    1,\n    {}\n  ],\n  "c": null\n}'
    )


@pytest.mark.parametrize(
    "value",
    [
        {1: "x"},
        {"nested": [{"a": 1, 2: "b"}]},
        [0, 2**64],
        {"tokens": [1, 2, -(2**63) - 1]},
        [1.5, "a", [True, 2**70]],
    ],
)
def test_keys_other_than_strings_and_integers_outside_64_bits_are_refused_as_orjson_did(value: object) -> None:
    # Callers fall back to the standard library for these, and the prompt fingerprint must not let 1 and "1" collide.
    with pytest.raises(json_codec.JSONEncodeError):
        json_codec.dumps(value)


def test_integers_at_the_64_bit_bounds_are_written() -> None:
    assert (
        json_codec.dumps({"a": [-(2**63), 2**64 - 1, True]})
        == b'{"a":[-9223372036854775808,18446744073709551615,true]}'
    )


def test_integers_wider_than_64_bits_load_as_integers() -> None:
    assert json_codec.loads(b"[18446744073709551616]") == [2**64]


def test_rows_nested_deeper_than_pydantic_core_allows_still_load() -> None:
    depth = 1000
    value = json_codec.loads(b"[" * depth + b"]" * depth)

    for _ in range(depth - 1):
        value = value[0]
    assert value == []


@pytest.mark.parametrize("raw", [b"NaN", b"[-Infinity]", b"1 2", b"", b'{"a":', b"\xff"])
def test_invalid_json_raises_the_decode_error(raw: bytes) -> None:
    with pytest.raises(json_codec.JSONDecodeError):
        json_codec.loads(raw)
    with pytest.raises(json.JSONDecodeError):
        json_codec.loads(raw)


def test_values_it_cannot_write_raise_the_encode_error() -> None:
    cycle: list = []
    cycle.append(cycle)

    for value in ["\ud800", cycle, {"a": cycle}, object(), {1: "a", "b": 2}]:
        with pytest.raises(json_codec.JSONEncodeError):
            json_codec.dumps(value, option=json_codec.OPT_SORT_KEYS)
    assert issubclass(json_codec.JSONEncodeError, TypeError)


def test_default_and_non_string_keys() -> None:
    class Opaque:
        def __str__(self) -> str:
            return "opaque"

    assert json_codec.dumps({"x": Opaque()}, default=str) == b'{"x":"opaque"}'
    assert json_codec.dumps({None: 1, 2: 2, True: 3}, option=json_codec.OPT_NON_STR_KEYS) == (
        b'{"null":1,"2":2,"true":3}'
    )


@pytest.mark.parametrize("value", [{True: "first", "true": "second"}, {"nested": [{None: 1, "null": 2}]}])
def test_converted_dictionary_key_collisions_are_rejected(value: object) -> None:
    with pytest.raises(json_codec.JSONEncodeError, match="collide"):
        json_codec.dumps(value, option=json_codec.OPT_NON_STR_KEYS)


@pytest.mark.parametrize("value", [2**64, -(2**63) - 1, [0, 2**64], {"nested": [2**70, {"id": -(2**70)}]}])
def test_persistence_can_opt_in_to_round_trip_wide_integers(value: object) -> None:
    with pytest.raises(json_codec.JSONEncodeError, match="64-bit"):
        json_codec.dumps(value)
    for option in (0, json_codec.OPT_SORT_KEYS):
        encoded = json_codec.dumps(value, option=option | json_codec.OPT_ALLOW_BIG_INTEGERS)
        assert json_codec.loads(encoded) == value


def test_allowing_wide_integers_does_not_coerce_non_string_keys() -> None:
    with pytest.raises(json_codec.JSONEncodeError, match="key must be str"):
        json_codec.dumps({1: 2**64}, option=json_codec.OPT_ALLOW_BIG_INTEGERS)
