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
import asyncio
import json
from pathlib import Path

from benchmarks.ocsr.prepare import to_row
from nemo_gym.data import materialize_task
from nemo_gym.server_runtime import verifier_observability
from nemo_gym.trajectory import VerifierInvocation
from nemo_gym.verification import exercise_verifier_fixture

from ..app import VERIFIER_FIXTURE, OcsrVerifier, OcsrVerifyRequest
from ..chem import extract_answer, score, strip_reasoning
from ..task_data import TaskData


CASES = [json.loads(line) for line in (Path(__file__).parent / "verifier_cases.jsonl").open()]


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",
        )
    )


def _request(gold: str) -> OcsrVerifyRequest:
    body = dict(CASES[0]["request"])
    body["verifier_metadata"] = {"id": "x", "gold_smiles": gold}
    return OcsrVerifyRequest.model_validate(body)


def test_unusable_gold_is_masked_not_scored() -> None:
    for gold in ("", "C1CC("):
        out = asyncio.run(OcsrVerifier().verify(_request(gold)))
        assert out.mask_sample and out.reward == 0.0 and out.failure_kind == "ocsr:bad_gold"


def test_diagnostics_on_a_correct_answer() -> None:
    out = asyncio.run(OcsrVerifier().verify(OcsrVerifyRequest.model_validate(CASES[0]["request"])))
    assert (out.reward, out.exact, out.graph, out.inchikey, out.valid, out.format_ok) == (1.0,) * 6
    assert out.tanimoto == 1.0 and not out.mask_sample


def test_stereo_error_keeps_graph_credit() -> None:
    s = score("C[C@@H](C(=O)O)c1ccc2cc(OC)ccc2c1", "C[C@H](C(=O)O)c1ccc2cc(OC)ccc2c1")
    assert s["exact"] == 0.0 and s["graph"] == 1.0 and s["inchikey"] == 0.0


def test_extraction_rules() -> None:
    assert extract_answer('{"smiles": "CCO", "confidence": 1}') == ("CCO", "json")
    assert extract_answer('first {"smiles": "CC"} then {"smiles": "CCO"}') == ("CCO", "json")
    assert extract_answer("answer: `CCO` and `not a smiles((`") == ("CCO", "salvage")
    # a "smiles" field outside a parsable JSON object is used, but is not the requested format
    assert extract_answer('"smiles": "CCO"') == ("CCO", "salvage")
    assert extract_answer('{"smiles": "CCO", "confidence": }') == ("CCO", "salvage")
    assert extract_answer('<think>{"smiles": "CC"}</think>no answer') == (None, None)
    assert extract_answer("") == (None, None)
    # the whole answer is one SMILES string: used only when there is no JSON object and no backtick span
    assert extract_answer("CCO\n") == ("CCO", "salvage")
    assert extract_answer("<think>ethanol</think>CCO") == ("CCO", "salvage")
    assert extract_answer("```\nCCO\n```") == ("CCO", "salvage")
    assert extract_answer("```smiles\nCCO\n```") == ("CCO", "salvage")
    assert extract_answer("C1CC(") == (None, None)
    assert extract_answer("CCO is ethanol") == (None, None)
    assert strip_reasoning('reasoning only closed</think>{"smiles": "C"}') == '{"smiles": "C"}'


def _verify_under_invocation(request: OcsrVerifyRequest):
    invocation = VerifierInvocation(invocation_id="verify-test")
    token = verifier_observability._active_verifier.set(invocation)
    try:
        response = asyncio.run(OcsrVerifier().verify(request))
    finally:
        verifier_observability._active_verifier.reset(token)
    return response, invocation


def _with_answer(text: str) -> OcsrVerifyRequest:
    request = OcsrVerifyRequest.model_validate(CASES[0]["request"])
    request.response.output[0].content[0].text = text
    return request


def _with_messages(*texts: str) -> OcsrVerifyRequest:
    """The first fixture case with one assistant message per text, in order."""
    body = json.loads(json.dumps(CASES[0]["request"]))
    message = body["response"]["output"][0]
    body["response"]["output"] = [
        {**message, "id": f"fixture_message_{i}", "content": [{**message["content"][0], "text": text}]}
        for i, text in enumerate(texts)
    ]
    return OcsrVerifyRequest.model_validate(body)


def test_only_the_last_assistant_message_is_scored() -> None:
    answer, refusal = '{"smiles": "COc1ccc2cc([C@H](C)C(O)=O)ccc2c1"}', "I cannot read this image."
    refused = asyncio.run(OcsrVerifier().verify(_with_messages(answer, refusal)))
    assert refused.reward == 0.0 and refused.extracted_smiles is None and not refused.mask_sample
    answered = asyncio.run(OcsrVerifier().verify(_with_messages(refusal, answer)))
    assert answered.reward == 1.0 and answered.format_ok == 1.0


def test_a_loose_smiles_field_is_scored_but_is_not_the_requested_format() -> None:
    out = asyncio.run(OcsrVerifier().verify(_with_answer('"smiles": "COc1ccc2cc([C@H](C)C(O)=O)ccc2c1"')))
    assert out.reward == 1.0 and out.format_ok == 0.0


def test_a_prepared_row_carries_a_task_id_and_the_fields_the_schema_and_the_verifier_read() -> None:
    row = to_row("US0000000-20080101-C00001", b"\x89PNG fixture", "C[C@H](C(=O)O)c1ccc2cc(OC)ccc2c1", "fixture")
    assert row["task_id"] == row["verifier_metadata"]["id"] == "US0000000-20080101-C00001"
    assert materialize_task(row, taskset="ocsr")["task_id"]["task_id"] == "US0000000-20080101-C00001"
    # Every field of the row's metadata is declared by the schema, and the gold label is where the verifier reads it.
    task_data = TaskData.model_validate({"task_id": row["task_id"], **row["verifier_metadata"]})
    assert not task_data.model_extra and task_data.gold_smiles == row["verifier_metadata"]["gold_smiles"]
    request = _with_answer('{"smiles": "COc1ccc2cc([C@H](C)C(O)=O)ccc2c1"}')
    request.verifier_metadata = row["verifier_metadata"]
    assert asyncio.run(OcsrVerifier().verify(request)).reward == 1.0


def test_a_scored_verify_records_one_programmatic_grade_bound_to_the_response() -> None:
    right, right_invocation = _verify_under_invocation(_with_answer('{"smiles": "COc1ccc2cc([C@H](C)C(O)=O)ccc2c1"}'))
    wrong, wrong_invocation = _verify_under_invocation(_with_answer('{"smiles": "CCO"}'))
    assert right.reward == 1.0
    assert (
        wrong.reward == 0.0 and not wrong.mask_sample and wrong.failure_kind is None
    )  # a wrong answer is a plain zero
    [right_op] = right_invocation.grading_operations
    [wrong_op] = wrong_invocation.grading_operations
    for op in (right_op, wrong_op):
        assert op.kind == "programmatic_calculation" and op.outcome == "completed" and op.dependencies == []
    # The record is bound to the graded result: a different response gives a different binding.
    assert right_op.result_binding_sha256 != wrong_op.result_binding_sha256


def test_an_unusable_gold_label_records_no_grade() -> None:
    response, invocation = _verify_under_invocation(_request("C1CC("))
    assert response.mask_sample and response.failure_kind == "ocsr:bad_gold"
    assert invocation.grading_operations is None
