# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from nemo_gym.verification import combine_behavior_flags, parse_behavior_judgments


def test_parse_keeps_the_last_complete_reply_and_checks_evidence():
    first = {"asked": {"flag": False}, "confirmed": {"flag": False}}
    second = {"asked": {"flag": True, "events": ["reply-2"], "note": "Asked for a date"}, "confirmed": {"flag": False}}
    text = f"First {json.dumps(first)} and then {json.dumps(second)}."
    result = parse_behavior_judgments(text, ["asked", "confirmed"], ["reply-2"])
    assert result == {
        "asked": {"flag": True, "events": ["reply-2"], "note": "Asked for a date"},
        "confirmed": {"flag": False, "events": [], "note": ""},
    }


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("unstructured", "no JSON object"),
        ('{"other": {"flag": true}}', "no JSON object"),
        ('{"asked": {"flag": 1}}', "boolean flag"),
        ('{"asked": {"flag": true}}', "without citing"),
        ('{"asked": {"flag": true, "events": ["unseen"]}}', "not in the evidence"),
        ('{"asked": {"flag": false, "events": false}}', "not in the evidence"),
    ],
)
def test_unusable_judgments_raise(reply, message):
    with pytest.raises(ValueError, match=message):
        parse_behavior_judgments(reply, ["asked"], ["reply-2"])


def test_empty_behavior_list_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        parse_behavior_judgments("{}", [], [])


@pytest.mark.parametrize(
    ("flags", "result"),
    [
        ([True, True, None], True),
        ([True, False, None], None),
        ([True, False, False], False),
        ([False, None, None], None),
        ([False, False, None], False),
    ],
)
def test_missing_judgments_only_affect_an_undecided_outcome(flags, result):
    assert combine_behavior_flags(flags) is result
