# [CUSTOM] fixed_checkers (2026-12 code+IF environment audit): corrected checkers, looked up as "fixed:<id>".
import asyncio
from unittest.mock import MagicMock

import pytest

from nemo_gym.base_resources_server import NeMoGymResponse
from nemo_gym.server_utils import ServerClient
from resources_servers.instruction_following.app import (
    InstructionFollowingResourcesServer,
    InstructionFollowingResourcesServerConfig,
    InstructionFollowingVerifyRequest,
    _check_instructions,
)
from resources_servers.instruction_following.fixed_instructions import FIXED_PREFIX


def _check(instruction_id, kwargs, text, fixed):
    check_id = FIXED_PREFIX + instruction_id if fixed else instruction_id
    return _check_instructions([check_id], [kwargs], text)[0]


@pytest.mark.parametrize(
    "instruction_id,kwargs,text,original,fixed",
    [
        # lowercase_counting: per-word cap, case-folded
        ("count:lowercase_counting", {"N": 3}, "the cat sat on the mat and then slept.", False, True),
        ("count:lowercase_counting", {"N": 2}, "the the the cat", False, False),
        ("count:lowercase_counting", {"N": 2}, "THE THE THE CAT", True, False),  # capitals no longer dodge it
        # count_unique: punctuation is not a word; case-folded
        ("count:count_unique", {}, "Red, blue, green.", False, True),
        ("count:count_unique", {}, "Go go GO", True, False),
        # keyword_specific_position: commas do not shift the position; case-insensitive
        ("keywords:keyword_specific_position", {"keyword": "delivery", "n": 1, "m": 1}, "Delivery is fast.", False, True),
        ("keywords:keyword_specific_position", {"keyword": "fast", "n": 1, "m": 3}, "Well, it is fast.", False, False),
        ("keywords:keyword_specific_position", {"keyword": "is", "n": 1, "m": 3}, "Well, it is fast.", False, True),
        # word_once: "include" means at least once, whole word
        ("keywords:word_once", {"keyword": "version"}, "A new version, then version two.", False, True),
        ("keywords:word_once", {"keyword": "version"}, "We need a conversion.", True, False),
        ("keywords:word_once", {"keyword": "version"}, "The version is out.", True, True),
    ],
)
def test_fixed_checkers(instruction_id, kwargs, text, original, fixed):
    assert _check(instruction_id, kwargs, text, fixed=False) is original
    assert _check(instruction_id, kwargs, text, fixed=True) is fixed


def test_nth_paragraph_beyond_count_fails_deterministically():
    kwargs = {"num_paragraphs": 2, "nth_paragraph": 4, "first_word": "hello"}
    text = "hello there\n\nhello again"
    assert all(_check("length_constraints:nth_paragraph_first_word", kwargs, text, fixed=True) is False for _ in range(20))
    valid = {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "hello"}
    assert _check("length_constraints:nth_paragraph_first_word", valid, text, fixed=True) is True


def test_english_capital_uppercase_english():
    text = "THE MORNING SUN RAISED ABOVE THE HILLS AND THE BIRDS BEGAN TO SING IN THE TREES."
    assert _check("change_case:english_capital", {}, text, fixed=True) is True
    assert _check("change_case:english_capital", {}, text.lower(), fixed=True) is False


def _request(text):
    response = NeMoGymResponse(
        id="resp",
        created_at=0.0,
        model="dummy",
        object="response",
        output=[
            {
                "id": "msg",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )
    return InstructionFollowingVerifyRequest(
        id=1,
        instruction_id_list=["count:lowercase_counting", "punctuation:no_comma"],
        prompt="x",
        kwargs=[{"N": 3}, {}],
        responses_create_params={"input": [{"role": "user", "content": "x"}]},
        response=response,
    )


@pytest.mark.parametrize("flag,reward", [(False, 0.0), (True, 1.0)])
def test_verify_uses_fixed_checkers_only_with_flag(flag, reward):
    config = InstructionFollowingResourcesServerConfig(
        host="0.0.0.0", port=8080, entrypoint="", name="", fixed_checkers=flag
    )
    server = InstructionFollowingResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    result = asyncio.run(server.verify(_request("the cat sat on the mat and then slept.")))
    assert result.reward == reward
    # the response reports the row's own instruction ids
    assert result.instruction_id_list == ["count:lowercase_counting", "punctuation:no_comma"]
