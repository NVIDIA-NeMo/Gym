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

from responses_api_agents.osworld_agent import canonical_prompt_parser, legacy_parser


_XML_CLICK = (
    "## Action:\nClick the corner.\n"
    "<tool_call><function=exec_py>"
    "<parameter=code_block>pyautogui.click(1.0, 1.0)</parameter>"
    "</function></tool_call>"
)
_FENCED_CLICK = "## Action:\nClick the corner.\n## Code:\n```python\npyautogui.click(1.0, 1.0)\n```"


@pytest.mark.parametrize(
    ("response", "thinking", "tool_name"),
    [
        ({"content": "", "reasoning": f"◁think▷Target found.◁/think▷{_XML_CLICK}"}, True, "exec_py"),
        ({"content": f"## Thought:\nTarget found.\n{_FENCED_CLICK}"}, False, None),
        (
            {
                "content": "## Action:\nClick the corner.\n## Code:\npyautogui.click(1.0, 1.0)",
                "reasoning_content": "Target found.",
            },
            True,
            "loose.pyautogui",
        ),
    ],
    ids=["xml-in-provider-reasoning", "fenced-code", "loose-pyautogui"],
)
def test_command_forms_project_to_the_last_pixel(
    response: dict[str, str], thinking: bool, tool_name: str | None
) -> None:
    expected_sections = {
        "thought": "Target found.",
        "action": "Click the corner.",
        "original_code": "pyautogui.click(1.0, 1.0)",
        "code": "pyautogui.click(1919, 1079)",
    }
    if tool_name:
        expected_sections["tool_name"] = tool_name
    assert canonical_prompt_parser.parse_response_to_cot_and_action(
        response, (1920, 1080), "relative", thinking=thinking
    ) == ("Click the corner.", ["pyautogui.click(1919, 1079)"], expected_sections)


@pytest.mark.parametrize(
    ("status", "action", "source"),
    [
        ("success", "DONE", "model_explicit"),
        ("failure", "FAIL", "model_explicit"),
        ("unknown", "FAIL", "parser_error"),
    ],
)
def test_xml_termination_distinguishes_model_failure_from_parse_error(status: str, action: str, source: str) -> None:
    content = (
        "End the task.\n"
        "<tool_call><function=computer.terminate>"
        f"<parameter=status>{status}</parameter>"
        "</function></tool_call>"
    )

    instruction, actions, sections = canonical_prompt_parser.parse_response_to_cot_and_action(
        {"content": content}, (1920, 1080), "relative", thinking=True
    )

    if status == "unknown":
        assert instruction == "<Error>: computer.terminate has unsupported status: 'unknown'"
    else:
        assert instruction == "End the task."
    assert actions == [action]
    assert sections == {
        "thought": "",
        "action": "End the task.",
        "code": action,
        "tool_name": "computer.terminate",
        "status": status,
        "termination_source": source,
    }


def test_standalone_legacy_parser_keeps_its_coordinate_convention() -> None:
    assert legacy_parser.parse_response_to_cot_and_action(
        {"content": _FENCED_CLICK, "reasoning_content": "Target found."}, (1920, 1080), "relative", thinking=True
    ) == (
        "Click the corner.",
        ["pyautogui.click(1920, 1080)"],
        {
            "thought": "Target found.",
            "action": "Click the corner.",
            "original_code": "pyautogui.click(1.0, 1.0)",
            "code": "pyautogui.click(1920, 1080)",
        },
    )


@pytest.mark.parametrize(
    ("response", "thinking"),
    [
        ({"content": _XML_CLICK, "reasoning_content": "Private thinking trace."}, True),
        ({"content": f"## Thought:\nPrivate non-thinking trace.\n{_FENCED_CLICK}"}, False),
    ],
    ids=["thinking", "non-thinking"],
)
def test_extracted_thought_is_logged_at_debug_not_info(
    caplog: pytest.LogCaptureFixture, response: dict[str, str], thinking: bool
) -> None:
    logger_name = canonical_prompt_parser.logger.name
    with caplog.at_level("DEBUG", logger=logger_name):
        canonical_prompt_parser.parse_response_to_cot_and_action(response, (1920, 1080), "relative", thinking=thinking)
    thought_records = [r for r in caplog.records if "Extracted thought" in r.getMessage()]
    assert len(thought_records) == 1
    assert thought_records[0].levelname == "DEBUG"
