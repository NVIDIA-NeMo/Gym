# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A failure row is saved with references in place of its inline media, and with its saved answer exactly."""

import base64
import copy
import enum
import hashlib
import logging

import orjson
import pytest

from nemo_gym.artifacts.rollout_rows import _without_inline_media, dumps_row


IMAGE = base64.b64encode(bytes(range(256)) * 20).decode()  # 5,120 bytes
DATA_URL = f"data:image/png;base64,{IMAGE}"
REFERENCE = f"<omitted image/png: 5120 bytes, sha256 {hashlib.sha256(IMAGE.encode()).hexdigest()}>"


def request_with(*images: str) -> dict:
    """A Responses API request whose user message holds ``images``."""
    return {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": url} for url in images]}]}


def test_every_copy_of_an_image_outside_the_answer_becomes_a_reference():
    # A trajectory repeats an image in each model request after the one that added it.
    calls = [{"model_call_id": f"call-{i}", "request": request_with(*[DATA_URL] * (i + 1))} for i in range(3)]
    row = {
        "_ng_failure_class": "judge_failed",
        "ng_trajectory": {"model_calls": calls},
        "ng_agent_observations": {"records": [{"conversation": [{"content": [{"image_url": {"url": DATA_URL}}]}]}]},
        "responses_create_params": request_with(DATA_URL),
    }

    saved = _without_inline_media(row)

    assert [call["request"] for call in saved["ng_trajectory"]["model_calls"]] == [
        request_with(*[REFERENCE] * (i + 1)) for i in range(3)
    ]
    assert saved["ng_agent_observations"]["records"][0]["conversation"][0]["content"][0] == {
        "image_url": {"url": REFERENCE}
    }
    assert saved["responses_create_params"] == request_with(REFERENCE)
    assert [call["model_call_id"] for call in saved["ng_trajectory"]["model_calls"]] == ["call-0", "call-1", "call-2"]


def test_a_saved_answer_keeps_its_media_at_any_depth():
    answer = {"output": [{"type": "message", "content": []}], "_ng_trajectory": request_with(DATA_URL)}
    row = {
        "_ng_failure_class": "judge_failed",
        "response": answer,
        "_ng_failure_response": answer,
        "_ng_failure_partial_response": answer,
        "_ng_rejudged_failure_observations": {"_ng_failure_partial_response": answer, "evidence": DATA_URL},
    }

    saved = _without_inline_media(row)

    assert saved == row | {
        "_ng_rejudged_failure_observations": {"_ng_failure_partial_response": answer, "evidence": REFERENCE}
    }


def test_short_media_text_data_urls_and_other_values_are_kept():
    row = {
        "_ng_failure_class": "agent_run_error",
        "values": ["data:image/png;base64,iVBORw0KGgo=", "data:text/plain," + "a" * 2000, "x" * 5000, 7, None, True],
    }

    assert _without_inline_media(row) == row


@pytest.mark.parametrize("size", [3000, 3001, 3002], ids=["no padding", "two pad characters", "one pad character"])
def test_the_reference_names_the_decoded_size_and_the_payload_digest(size):
    payload = base64.b64encode(b"\0" * size).decode()

    saved = _without_inline_media({"image": f"data:image/jpeg;base64,{payload}"})

    assert saved == {
        "image": f"<omitted image/jpeg: {size} bytes, sha256 {hashlib.sha256(payload.encode()).hexdigest()}>"
    }


def test_the_row_given_is_not_changed():
    row = {
        "_ng_failure_class": "agent_run_error",
        "ng_trajectory": {"model_calls": [{"request": request_with(DATA_URL)}]},
    }
    before = copy.deepcopy(row)

    _without_inline_media(row)

    assert row == before


class _Level(enum.IntEnum):
    HIGH = 3


def tool_call_with(limit: object) -> dict:
    """A row whose tool call asks for ``limit`` lines, beside values orjson writes at the edge of its range."""
    return {"output": [{"arguments": {"limit": limit, "offset": 2**64 - 1, "lines": [limit, -(2**63), True]}}]}


@pytest.mark.parametrize(
    ("wide", "written_as"),
    [
        (2**64, float(2**64)),
        (-(2**63) - 1, float(-(2**63) - 1)),
        (10**30, 1e30),
        (10**400, None),
        (-(10**400), None),
    ],
    ids=["above the range", "below the range", "31 digits", "too large for a float", "too small for a float"],
)
def test_an_integer_outside_64_bits_is_written_as_a_float_and_replaced_in_the_row(wide, written_as, caplog):
    # A model can write an integer of any size into a tool call, and orjson refuses to write one outside 64 bits.
    row = {"_ng_task_index": 7, "_ng_rollout_index": 2, "level": _Level.HIGH, "pair": (wide, "kept")}
    row |= tool_call_with(wide)
    with pytest.raises(TypeError, match="64-bit"):
        orjson.dumps(row)

    with caplog.at_level(logging.WARNING, logger="nemo_gym.artifacts.rollout_rows"):
        line = dumps_row(row)

    expected = {"_ng_task_index": 7, "_ng_rollout_index": 2, "level": 3, "pair": [written_as, "kept"]}
    expected |= tool_call_with(written_as)
    assert orjson.loads(line) == expected
    # The row in memory is the row that was written, so a later write of it succeeds and agrees.
    assert row == expected and type(row["output"][0]["arguments"]["limit"]) is type(written_as)
    assert orjson.dumps(row) == line
    assert "(task 7, rollout 2) holds an integer outside 64 bits" in caplog.text


def test_a_row_orjson_writes_is_written_unchanged_and_without_a_warning(caplog):
    row = tool_call_with(2**64 - 1) | {"level": _Level.HIGH}
    before = copy.deepcopy(row)

    with caplog.at_level(logging.WARNING, logger="nemo_gym.artifacts.rollout_rows"):
        assert dumps_row(row) == orjson.dumps(before)

    assert row == before and caplog.text == ""


@pytest.mark.parametrize("wide_first", [False, True], ids=["unwritable value first", "wide integer first"])
def test_a_row_orjson_refuses_for_another_reason_still_raises(wide_first):
    row = tool_call_with(10**30) | {"unwritable": object()}
    if not wide_first:
        row = {"unwritable": row.pop("unwritable")} | row

    with pytest.raises(TypeError, match="not JSON serializable"):
        dumps_row(row)

    # orjson reports the first value it cannot write: the integers are replaced only when it met one of them first.
    assert row["output"][0]["arguments"]["limit"] == (1e30 if wide_first else 10**30)
    assert type(row["output"][0]["arguments"]["limit"]) is (float if wide_first else int)
