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
from pathlib import Path

import pytest

from resources_servers.pdf_analyst_qa.task_data import PdfAnalystQaTask
from resources_servers.pdf_analyst_qa.tests.test_answer_formats import RENDERED, SHAPES
from resources_servers.pdf_analyst_qa.verifiers.verifier import answer_is_equivalent, grade_task_answer


REFERENCES = json.loads(Path(__file__).with_name("answer_references.json").read_text())


@pytest.mark.parametrize("reference", REFERENCES, ids=lambda r: r["task_id"])
def test_training_references_grade_correctly(reference):
    task = PdfAnalystQaTask.model_validate(reference)
    grade = grade_task_answer(task, task.final_answer)
    assert grade["semantic_correct"] and grade["format_compliant"]
    wrong = grade_task_answer(task, "this is not an answer")
    assert not wrong["semantic_correct"]


@pytest.mark.parametrize(
    "index,before,after,semantic",
    [
        (0, "1125", "1125.0", True),
        (1, "0.932", "0.9320", True),
        (1, "0.932", "0.9324", False),
        (2, "1.60", "1.6", True),
        (2, "1.60", "1.6000", True),
        (2, "1.60", "1.604", False),
    ],
)
def test_decimal_places_constrain_value_but_not_trailing_zeros(index, before, after, semantic):
    reference = PdfAnalystQaTask.model_validate(REFERENCES[index])
    candidate = reference.final_answer.replace(before, after, 1)
    grade = grade_task_answer(reference, candidate)
    assert grade["semantic_correct"] is semantic
    assert grade["format_compliant"] is True


def task(contract="bare_value", answer="210", units=None, question="fixture"):
    return PdfAnalystQaTask(
        task_id="task_" + "1" * 24,
        workspace_id="workspace_" + "2" * 24,
        data_split="rl",
        question=question,
        final_answer=answer,
        answer_contract=contract,
        units=units,
    )


@pytest.mark.parametrize(
    "candidate,reference,expected",
    [
        ("−1,234.00", "-1234", True),
        ("(1234)", "-1234", True),
        ("[21,34]", "[34,21]", False),
        ("210 billion dollars", "210 million dollars", False),
        ("210 mW", "210 MW", False),
        ("The answer is 210, revised to 215", "210", False),
        ('{"value":9,"value":10}', '{"value":10}', False),
        ('{"entity":"West","value":210}', '{"entity":"East","value":210}', False),
        ('{"value":210,"extra":true}', '{"value":210}', False),
    ],
)
def test_complete_result_comparison(candidate, reference, expected):
    assert answer_is_equivalent(candidate, reference) is expected


@pytest.mark.parametrize(
    "contract,gold,observed,semantic,compliant",
    [
        ("bare_value", "210", "210.00", True, True),
        ("bare_value", "210", "<FINAL_ANSWER>210</FINAL_ANSWER>", True, False),
        ("tagged", "<REASONING></REASONING><FINAL_ANSWER>210</FINAL_ANSWER>", "210", True, False),
        (
            "tagged",
            "<REASONING></REASONING><FINAL_ANSWER>210</FINAL_ANSWER>",
            "<REASONING>computed</REASONING><FINAL_ANSWER>215</FINAL_ANSWER>",
            False,
            True,
        ),
        ("json_object", '{"answer":"210","unit":null}', '{"answer":"210","unit":null}', True, True),
        ("value_with_citation", "210 — report.pdf, PDF page 2", "210 — report.pdf, PDF page 3", True, False),
        ("structured_json", '{"value":"10"}', '{"value":"9","value":"10"}', False, False),
    ],
)
def test_semantics_and_format(contract, gold, observed, semantic, compliant):
    grade = grade_task_answer(task(contract, gold), observed)
    assert grade["semantic_correct"] is semantic
    assert grade["format_compliant"] is compliant


def test_json_numeric_string_instruction_is_preserved():
    grade = grade_task_answer(
        task("structured_json", '[{"value":"10.00"}]', question="Write value as a decimal string."),
        '[{"value":10.00}]',
    )
    assert grade["semantic_correct"] and not grade["format_compliant"]


@pytest.mark.parametrize("unit,wrong", [("dollars", "€210"), ("percent", "$210"), (None, "210%")])
def test_wrong_units_rejected(unit, wrong):
    grade = grade_task_answer(task(units=unit), wrong)
    assert not grade["semantic_correct"] and not grade["format_compliant"]


@pytest.mark.parametrize(
    "candidate,semantic,compliant",
    [
        ('["001",1,10.0]', True, True),
        ("[1,1,10]", False, False),
        ('["001","1",10]', True, False),
        ('["001",2,10]', False, True),
    ],
)
def test_compact_labels_and_ranks(candidate, semantic, compliant):
    reference = task("bracket_list", '["001",1,10]').model_copy(
        update={
            "answer_program": PdfAnalystQaTask.model_validate(
                {
                    **task().model_dump(),
                    "answer_program": {
                        "nodes": [
                            {
                                "parameters": {
                                    "compact_columns": {"a": ["entity", "rank"]},
                                    "task": {"outputs": ["a"], "answer_shape": "entity_value"},
                                }
                            }
                        ]
                    },
                }
            ).answer_program,
        }
    )
    grade = grade_task_answer(reference, candidate)
    assert grade["semantic_correct"] is semantic
    assert grade["format_compliant"] is compliant


def with_slots(reference, shape, columns):
    program = {
        "nodes": [
            {"parameters": {"compact_columns": {"a": columns}, "task": {"outputs": ["a"], "answer_shape": shape}}}
        ]
    }
    return PdfAnalystQaTask.model_validate({**reference.model_dump(), "answer_program": program})


@pytest.mark.parametrize(
    "candidate,semantic,compliant",
    [
        ('<REASONING>r</REASONING><FINAL_ANSWER>[["001", 10.0]]</FINAL_ANSWER>', True, True),
        ("<REASONING>r</REASONING><FINAL_ANSWER>[[1, 10]]</FINAL_ANSWER>", False, False),
        ('[["001", 10]]', True, False),
    ],
)
def test_tagged_lists_use_slot_grading(candidate, semantic, compliant):
    # A scalar program has answer slots too, so only a list shape may route a tagged answer to the slot grader.
    reference = with_slots(
        task("tagged", '<REASONING></REASONING>\n<FINAL_ANSWER>[["001", 10]]</FINAL_ANSWER>'),
        "ordered_list",
        ["entity"],
    )
    grade = grade_task_answer(reference, candidate)
    assert grade["semantic_correct"] is semantic
    assert grade["format_compliant"] is compliant


@pytest.mark.parametrize(
    "candidate,semantic,compliant",
    [
        ("<REASONING>r</REASONING>\n<FINAL_ANSWER>174.0</FINAL_ANSWER>", True, True),
        ("<REASONING>r</REASONING><FINAL_ANSWER>174 million dollars</FINAL_ANSWER>", True, False),
        ("<REASONING>r</REASONING><FINAL_ANSWER>174 million dollars.</FINAL_ANSWER>", True, False),
        ("<REASONING>r</REASONING><FINAL_ANSWER>```\n174\n```</FINAL_ANSWER>", True, False),
        ("Answer below.\n<REASONING>r</REASONING><FINAL_ANSWER>174</FINAL_ANSWER>", False, False),
        ("<REASONING>r</REASONING><FINAL_ANSWER>174</FINAL_ANSWER>\nDone.", False, False),
        ("<FINAL_ANSWER>174</FINAL_ANSWER>", True, False),
        ("<REASONING>r</REASONING><FINAL_ANSWER>1</FINAL_ANSWER><FINAL_ANSWER>174</FINAL_ANSWER>", False, False),
    ],
)
def test_tagged_scalars_need_the_two_tags_around_the_bare_value(candidate, semantic, compliant):
    reference = with_slots(
        task("tagged", "<REASONING></REASONING>\n<FINAL_ANSWER>174</FINAL_ANSWER>", units="millions of dollars"),
        "scalar",
        [],
    )
    grade = grade_task_answer(reference, candidate)
    assert grade["format_compliant"] is compliant
    assert grade["semantic_correct"] is semantic


# Answer slot metadata as the task data writes it for each shape.
SHAPE_SLOTS = {"scalar": ("scalar", []), "date": ("date_or_period", []), "list": ("ordered_list", ["entity"])}


@pytest.mark.parametrize("shape,answer_format,rendered", RENDERED)
def test_rendered_references_grade_themselves_correct(shape, answer_format, rendered):
    # The server grades each reference against itself before an episode starts.
    _value, unit = SHAPES[shape]
    reference = with_slots(task(answer_format, rendered, units=unit), *SHAPE_SLOTS[shape])
    grade = grade_task_answer(reference, rendered)
    assert grade["semantic_correct"] and grade["format_compliant"]
