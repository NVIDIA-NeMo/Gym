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

"""Regression tests for VerifIF rule-validator return contracts and Italian Counter scoping."""

from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse
from resources_servers.verifif.app import (
    TuringVIFResourcesServer,
    TuringVIFResourcesServerConfig,
    TuringVIFVerifyRequest,
)
from resources_servers.verifif.vif_validators.validator import validate_instruction


def _create_server() -> TuringVIFResourcesServer:
    config = TuringVIFResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
    )
    return TuringVIFResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _build_verify_request(
    *,
    language: str,
    instructions: list[dict[str, object]],
    response_text: str,
) -> TuringVIFVerifyRequest:
    normalized = [
        {"uid": index, "source": "system", "is_misalignment_check": False, **instruction}
        for index, instruction in enumerate(instructions, start=1)
    ]
    response = NeMoGymResponse(
        id="resp_contract_test",
        created_at=0.0,
        model="dummy",
        object="response",
        output=[
            {
                "id": "msg_contract_test",
                "content": [{"annotations": [], "text": response_text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )
    return TuringVIFVerifyRequest(
        id=1,
        language=language,
        instructions=normalized,
        llm_judge=[],
        responses_create_params={"input": []},
        response=response,
    )


def test_italian_word_repetition_passes_when_within_limit() -> None:
    is_valid, message = validate_instruction(
        "La casa azzurra splende sotto il sole estivo.",
        "length_constraints:word_repetition",
        {"max_repeats": 2},
        language="it",
    )

    assert is_valid is True
    assert message == "No error."


def test_italian_word_repetition_fails_when_limit_exceeded() -> None:
    is_valid, message = validate_instruction(
        "casa casa casa sole.",
        "length_constraints:word_repetition",
        {"max_repeats": 2},
        language="it",
    )

    assert is_valid is False
    assert message == "Word 'casa' appears 3 times (limit 2)"


def test_italian_alliteration_preserves_phonetic_counter_behavior() -> None:
    matching = validate_instruction(
        "Casa calda corre con calma.",
        "keywords:alliteration",
        {"target_letter": "c", "relation": "at least", "num_alliteration": 3},
        language="it",
    )
    mismatched = validate_instruction(
        "Casa cerca cielo.",
        "keywords:alliteration",
        {"target_letter": "c", "relation": "at least", "num_alliteration": 2},
        language="it",
    )

    assert matching == (True, "No error.")
    assert mismatched[0] is False
    assert "Found 0 alliteration words" in mismatched[1]


@pytest.mark.asyncio
async def test_verify_italian_word_repetition_scores_compliant_and_misaligned_responses() -> None:
    server = _create_server()

    compliant = await server.verify(
        _build_verify_request(
            language="it",
            instructions=[{"instruction_id": "length_constraints:word_repetition", "max_repeats": 2}],
            response_text="Ogni parola appare una volta soltanto.",
        )
    )
    assert compliant.follow_all_instructions is True
    assert compliant.reward == 1.0
    assert compliant.validation_results[0].status == "Passed"

    # A user misalignment check must not invert an internal UnboundLocalError into a false-positive pass.
    misaligned = await server.verify(
        _build_verify_request(
            language="it",
            instructions=[
                {
                    "instruction_id": "length_constraints:word_repetition",
                    "max_repeats": 2,
                    "source": "user",
                    "is_misalignment_check": True,
                }
            ],
            response_text="Ogni parola appare una volta soltanto.",
        )
    )
    assert misaligned.follow_all_instructions is False
    assert misaligned.reward == 0.0
    assert misaligned.validation_results[0].status == "Failed"


@pytest.mark.parametrize("language", ["en", "de", "fre", "it", "es", "pt-BR"])
@pytest.mark.parametrize("response_text", ["", "12345 !!!"])
def test_case_ratio_without_letters_returns_tuple_without_stdout_noise(
    language: str,
    response_text: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = validate_instruction(
        response_text,
        "change_case:case_ratio",
        {"min_fraction": "1/2", "max_fraction": "2/1"},
        language=language,
    )

    assert isinstance(result, tuple)
    assert result == (False, "Validation failed: No letters found in the string.")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("language", ["en", "de", "fre", "it", "es", "pt-BR"])
def test_last_letter_with_wrapping_punctuation_only_last_token_returns_tuple(language: str) -> None:
    result = validate_instruction(
        'hello "()"',
        "change_case:last_letter",
        {"case": "lowercase"},
        language=language,
    )

    assert isinstance(result, tuple)
    assert result == (False, "Empty last word")


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "de", "fre", "it"])
async def test_verify_case_validators_report_validation_reason_not_unpack_error(language: str) -> None:
    server = _create_server()

    no_letters = await server.verify(
        _build_verify_request(
            language=language,
            instructions=[
                {
                    "instruction_id": "change_case:case_ratio",
                    "min_fraction": "1/2",
                    "max_fraction": "2/1",
                }
            ],
            response_text="12345!",
        )
    )
    assert no_letters.follow_all_instructions is False
    assert no_letters.reward == 0.0
    assert no_letters.validation_results[0].message == "Validation failed: No letters found in the string."

    empty_last_word = await server.verify(
        _build_verify_request(
            language=language,
            instructions=[{"instruction_id": "change_case:last_letter", "case": "lowercase"}],
            response_text='hello "()"',
        )
    )
    assert empty_last_word.follow_all_instructions is False
    assert empty_last_word.reward == 0.0
    assert empty_last_word.validation_results[0].message == "Empty last word"
