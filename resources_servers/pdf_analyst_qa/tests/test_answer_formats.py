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

import pytest

from resources_servers.pdf_analyst_qa.verifiers.answer_formats import parse_answer


# One answer of each shape: a scalar with its unit, a date, and a compact list.
SHAPES = {
    "scalar": ("2.541", "millions of dollars"),
    "date": ("1965-11-26", None),
    "list": ('[["A", 3.50], ["B", 7.25]]', None),
}

# Reference answers as the task data renders them, for every format each shape uses.
RENDERED = [
    ("scalar", "bare_value", "2.541"),
    ("scalar", "tagged", "<REASONING></REASONING>\n<FINAL_ANSWER>2.541</FINAL_ANSWER>"),
    ("scalar", "json_object", '{"answer":"2.541","unit":"millions of dollars"}'),
    ("scalar", "value_with_unit", "2.541 million dollars"),
    ("scalar", "value_with_citation", "2.541 million dollars — treasury_bulletin_1941_02.pdf, PDF page 7"),
    ("date", "bare_value", "1965-11-26"),
    ("date", "tagged", "<REASONING></REASONING>\n<FINAL_ANSWER>1965-11-26</FINAL_ANSWER>"),
    ("list", "bracket_list", '[["A", 3.50], ["B", 7.25]]'),
    ("list", "tagged", '<REASONING></REASONING>\n<FINAL_ANSWER>[["A", 3.50], ["B", 7.25]]</FINAL_ANSWER>'),
]


@pytest.mark.parametrize("shape,answer_format,rendered", RENDERED)
def test_rendered_references_parse_back_to_their_value(shape, answer_format, rendered):
    # A reference that does not parse back to its value gives reward 0 to every right answer.
    value, unit = SHAPES[shape]
    parsed = parse_answer(rendered, answer_format=answer_format, expected_unit=unit, list_answer=shape == "list")
    assert parsed.value == value
    if answer_format in {"value_with_unit", "value_with_citation", "json_object"}:
        assert parsed.unit == unit


@pytest.mark.parametrize("shape", SHAPES)
def test_tagged_accepts_only_the_two_tags_around_the_bare_form(shape):
    # The tagged format asks for nothing outside the tags and the bare form inside them: the value without its
    # unit, the period, or the bracketed list.
    value, unit = SHAPES[shape]

    def parse(response):
        return parse_answer(response, answer_format="tagged", expected_unit=unit, list_answer=shape == "list").value

    assert parse(f"<REASONING>Read table 3.\nSum rows.</REASONING>\n<FINAL_ANSWER>\n{value}\n</FINAL_ANSWER>") == value
    rejected = [
        value,
        f"```\n{value}\n```",
        f"<REASONING>r</REASONING><FINAL_ANSWER>```\n{value}\n```</FINAL_ANSWER>",
        f"The answer is below.\n<REASONING>r</REASONING><FINAL_ANSWER>{value}</FINAL_ANSWER>",
        f"<REASONING>r</REASONING><FINAL_ANSWER>{value}</FINAL_ANSWER>\nHope this helps.",
        f"<FINAL_ANSWER>{value}</FINAL_ANSWER>",
        f"<REASONING>r</REASONING><FINAL_ANSWER>1</FINAL_ANSWER><FINAL_ANSWER>{value}</FINAL_ANSWER>",
    ]
    if shape == "scalar":
        rejected.append(f"<REASONING>r</REASONING><FINAL_ANSWER>{value} million dollars</FINAL_ANSWER>")
        rejected.append(f"<REASONING>r</REASONING><FINAL_ANSWER>{value} million dollars.</FINAL_ANSWER>")
    for response in rejected:
        with pytest.raises(ValueError):
            parse(response)


@pytest.mark.parametrize("response", ["2.541 million dollars", "2.541 million dollars."])
def test_bare_value_rejects_a_restated_unit_before_a_final_period(response):
    with pytest.raises(ValueError, match="restates the unit"):
        parse_answer(response, answer_format="bare_value", expected_unit="millions of dollars")
